"""Adapters carrying a policy's continuous gripper channel onto Viam components.

A VLA emits one continuous gripper value per tick. Viam offers several ways
to carry it at different fidelity, so the config picks one explicitly:

  arm_joint   gripper is joint N of the arm; value is a joint angle
              following ``action_units``, like every other joint.
  do_command  proportional control through DoCommand, for drivers that
              expose it there instead of the typed API
              (``devrel:so101:gripper``, ``viam:ufactory:gripper``).
  none        no gripper channel.

Unit convention: ``arm_joint`` is in degrees (or whatever ``action_units``
is); ``do_command`` is normalized 0.0-1.0, 0 = fully open,
matching how LeRobot datasets typically encode a gripper channel.

The typed ``Gripper`` API's ``get_current_inputs``/``go_to_inputs`` pair is
deliberately not supported. It is a *frame-system* interface -- one value per
kinematic DOF, in radians or meters -- and ``gripper.MakeModel`` builds a
zero-DOF model, so it carries no aperture at all for any driver here.
``do_command`` is the variant that works against a real proportional gripper.
"""

from __future__ import annotations

import abc
import asyncio
import math
from typing import Any, Mapping

from vla.config_util import ConfigError, VLAError, as_choice, as_float, as_int, as_str

GRIPPER_TYPES = ("arm_joint", "do_command", "none")

# Variants that resolve their own Viam resource, and so must be named in
# `ControllerConfig.dependencies()`. Lives here rather than in `config.py`
# because it is a fact about the adapters: `dependencies()` has to answer it
# before any adapter exists, so it cannot read `dependency_name` off an
# instance, but it can import the set from the module that owns the variants.
GRIPPER_TYPES_NEEDING_DEPENDENCY = frozenset({"do_command"})

_DEFAULT_READ_KEY = "position"

# The coercion helpers already raise ConfigError, which is what a bad gripper
# block is. Aliasing rather than defining a second class keeps `except
# GripperConfigError` working at every existing call site without a layer of
# wrappers whose only job was to re-label the exception.
GripperConfigError = ConfigError


class GripperRuntimeError(VLAError, RuntimeError):
    """Raised when a gripper adapter cannot perform a requested operation at
    runtime -- as opposed to a config-time mistake.

    Today this is `DoCommandGripper`'s read path: a driver whose DoCommand
    does not answer with the configured key, answers with a non-numeric or
    non-finite value, or reports a position far outside the configured
    endpoints. Each is only discoverable on an actual awaited call, and a
    bare KeyError/TypeError from deep inside is not an actionable message.
    """


def _clamp_unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class GripperAdapter(abc.ABC):
    """Base for every gripper variant.

    ``in_state`` says whether this adapter's value participates in the
    controller's observation/action vector at all (`False` only for
    ``none``). ``dependency_name`` is the Viam resource name this adapter
    needs as a dependency, or `None` when the channel rides the arm
    (``arm_joint``) or does not exist (``none``).
    """

    in_state: bool = True
    uses_degrees: bool = False
    dependency_name: str | None = None
    arm_joint_index: int | None = None

    @property
    def has_normalized_tail(self) -> bool:
        """Whether this adapter contributes a trailing 0.0-1.0 channel.

        True for every variant whose value is normalized (`do_command`);
        False for `arm_joint`, whose channel rides the arm's
        joint vector in ``action_units``, and for `none`, which contributes
        nothing.

        This exists so the fact has one name. It was previously re-derived at
        four call sites in three spellings, two of them De Morgan negations
        of each other -- a variant that set the underlying flags
        inconsistently would have made the safety layer and the tick loop
        silently disagree about units. That is the bug class the write-side
        conversion split exists to prevent; naming the predicate once is
        what keeps it prevented.
        """
        return self.in_state and self.arm_joint_index is None

    async def read(self) -> float:
        raise NotImplementedError

    async def write(self, value: float) -> None:
        raise NotImplementedError


class NoGripper(GripperAdapter):
    in_state = False

    async def read(self) -> float:  # pragma: no cover - never called
        raise GripperRuntimeError("no gripper configured; read() should never be called")

    async def write(self, value: float) -> None:  # pragma: no cover
        raise GripperRuntimeError("no gripper configured; write() should never be called")


class ArmJointGripper(GripperAdapter):
    """The arm already carries this channel; read/write ride the arm call.

    This adapter has no `read`/`write` of its own -- the controller reads
    and writes this joint index as part of the arm's own joint vector.
    """

    uses_degrees = True

    def __init__(self, joint_index: int) -> None:
        self.arm_joint_index = joint_index


class DoCommandGripper(GripperAdapter):
    """Proportional control through ``DoCommand``, for drivers that expose it
    there rather than through the typed API.

    Contract: any gripper whose ``DoCommand`` implements ``{"get": True}`` ->
    ``{read_key: number}`` and ``{"set": number}``. Both
    ``devrel:so101:gripper`` and ``viam:ufactory:gripper`` do, with the same
    request shape -- they differ only in the read response key and the value
    range.

    ``open_value``/``closed_value`` are the driver's own native values at the
    two extremes: percent for so-101 (95 / 0), raw units for xarm (840 / 2).
    Expressing the mapping in terms of the two *named endpoints* rather than a
    min/max ordering is what lets it carry a driver whose scale runs opposite
    to this module's ``0.0 = fully open`` convention -- which both of those
    drivers do, since for them a higher number means more open.
    """

    # How far outside [0, 1] a reading may fall before it is refused rather
    # than clamped. The clamp absorbs *calibration* slop -- so-101 declares
    # open at 95 while the servo travels to 100, ~5% of span -- which is small
    # by definition. A reading far outside the band means the configured
    # endpoints do not describe this driver's scale at all (the classic case:
    # so-101's 95/0 percent copied onto a driver reporting raw units), and
    # silently saturating it freezes the policy's gripper channel at a rail
    # forever.
    _READ_SLACK = 0.25

    def __init__(
        self,
        name: str,
        gripper: Any,
        *,
        open_value: float,
        closed_value: float,
        read_key: str,
        write_args: Mapping[str, Any],
    ) -> None:
        if open_value == closed_value:
            raise GripperConfigError(
                "gripper.open_value and gripper.closed_value must differ, both are "
                f"{open_value!r}"
            )
        # Checked here rather than in the factory because it is an invariant of
        # what `write()` does with `**self._write_args`, not a statement about
        # config shape -- the module's rule is cross-argument invariants in
        # __init__, raw-config coercion in the factory. Direct construction gets
        # it too this way.
        reserved = sorted({"get", "set"} & write_args.keys())
        if reserved:
            raise GripperConfigError(
                f"gripper.write_args must not contain {', '.join(repr(k) for k in reserved)}: "
                'these are the adapter\'s own protocol keys. A "set" entry would replace the '
                'setpoint computed from the policy\'s action; a "get" entry makes a driver '
                "that checks it first treat every write as a read. Either way the gripper "
                "silently stops tracking the policy."
            )
        self.dependency_name = name
        self._gripper = gripper
        self._open_value = open_value
        self._closed_value = closed_value
        self._read_key = read_key
        self._write_args = dict(write_args)

    async def read(self) -> float:
        res = await self._gripper.do_command({"get": True})
        if not isinstance(res, Mapping) or self._read_key not in res:
            got = sorted(res) if isinstance(res, Mapping) else res
            raise GripperRuntimeError(
                f"gripper {self.dependency_name!r} do_command({{'get': True}}) returned "
                f"no {self._read_key!r} key; got {got!r}. Set gripper.read_key to the key "
                "this driver actually returns."
            )
        value = res[self._read_key]
        # `isinstance(True, int)` is True, so bool has to be excluded by hand or a
        # driver returning a flag under this key reads as a legitimate position.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GripperRuntimeError(
                f"gripper {self.dependency_name!r} returned a non-numeric "
                f"{self._read_key!r}: {value!r} ({type(value).__name__})"
            )
        # Kept for its message, not for safety: the slack-band check below
        # already refuses every non-finite reading (nan fails both comparisons;
        # +/-inf normalize to -/+inf and fail too), so _clamp_unit can never see
        # one. But the band's message would read "normalizes to nan", which is
        # actively misleading, where this one names the actual fault.
        if not math.isfinite(value):
            raise GripperRuntimeError(
                f"gripper {self.dependency_name!r} returned a non-finite "
                f"{self._read_key!r}: {value!r}. A non-finite reading would clamp to a "
                "fabricated endpoint and report a confidently wrong aperture to the "
                "policy, so it is refused rather than silently normalized."
            )
        normalized = (float(value) - self._open_value) / (
            self._closed_value - self._open_value
        )
        if not -self._READ_SLACK <= normalized <= 1.0 + self._READ_SLACK:
            raise GripperRuntimeError(
                f"gripper {self.dependency_name!r} reported {self._read_key}={value!r}, "
                f"which normalizes to {normalized:.3f} -- far outside [0, 1]. "
                f"gripper.open_value={self._open_value!r}/closed_value="
                f"{self._closed_value!r} do not describe this driver's scale; "
                "check them against the driver's actual range."
            )
        # Clamped, not refused, inside the band: the endpoints are a
        # *calibration*, not a hard travel limit -- so-101 calls 95 fully open
        # while the servo reaches 100, so an ordinary reading of 98 is a real
        # measurement slightly outside a declared range, not an error.
        return _clamp_unit(normalized)

    async def write(self, value: float) -> None:
        # No validation here, unlike read(): both callers guarantee a finite,
        # in-range input. The tick loop passes float(safe[-1]) from
        # SafetyLayer.apply, which validates and raises SafetyError on any
        # non-finite value in the action vector; _preflight_gripper writes back
        # what read() just returned, already refused-if-non-finite and clamped.
        # The _clamp_unit below is a backstop on an already-clamped value, not
        # a validation point -- do not turn it into one.
        raw = self._open_value + _clamp_unit(value) * (
            self._closed_value - self._open_value
        )
        await self._gripper.do_command({"set": raw, **self._write_args})


class GripperWriter:
    """Writes a gripper from a background task, latest wins.

    A driver whose `set` blocks until the jaws settle (viam:ufactory:gripper,
    up to ~10 s) would stall every arm write behind it if the control tick
    awaited the write. `submit` hands the value to a writer task instead: one
    write in flight, a value that arrives meanwhile replaces the waiting one
    (only the newest target matters). A failed or timed-out write is raised
    by the next `submit` or `check`, so it stays fatal to the run.
    """

    def __init__(self, gripper: GripperAdapter, timeout_s: float) -> None:
        self._gripper = gripper
        self._timeout_s = timeout_s
        self._pending: float | None = None
        self._task: asyncio.Task | None = None
        self._error: BaseException | None = None

    def check(self) -> None:
        """Raise the error a background write failed with, once."""
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    async def submit(self, value: float) -> None:
        self.check()
        self._pending = value
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
            # One yield lets the writer send its RPC now, in this tick, right
            # after the arm move, rather than after the tick's pacing sleep.
            await asyncio.sleep(0)

    async def _run(self) -> None:
        while self._pending is not None:
            value, self._pending = self._pending, None
            try:
                await asyncio.wait_for(self._gripper.write(value), self._timeout_s)
            except asyncio.TimeoutError:
                self._error = TimeoutError(f"gripper write did not return within {self._timeout_s:.2f}s")
                return
            except Exception as exc:  # noqa: BLE001 - raised by the next submit/check
                self._error = exc
                return

    def drop(self) -> None:
        """Forget a pending value and error and cancel an in-flight write: a
        stale change must not fire after a stop, an error or a reconfigure."""
        self._pending = None
        self._error = None
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None


def make_gripper_adapter(
    raw: Mapping[str, Any] | None, dependencies: Mapping[str, Any]
) -> GripperAdapter:
    """Build the configured gripper adapter.

    ``raw`` is the ``gripper`` block from controller config (already a plain
    dict from ``struct_to_dict``); `None` or omitted means ``{"type":
    "none"}``. ``dependencies`` maps resource name -> resolved Viam
    component, exactly as the resource layer hands them to `reconfigure`.
    """
    raw = raw or {"type": "none"}
    if not isinstance(raw, Mapping):
        raise GripperConfigError(f"gripper must be an object, got {raw!r}")

    kind = as_choice(raw.get("type", "none"), "gripper.type", GRIPPER_TYPES)

    if kind == "none":
        return NoGripper()

    if kind == "arm_joint":
        if "joint_index" not in raw:
            raise GripperConfigError('gripper.type="arm_joint" requires joint_index')
        return ArmJointGripper(as_int(raw["joint_index"], "gripper.joint_index", minimum=0))

    name = raw.get("name")
    if not name:
        raise GripperConfigError(f"gripper.type={kind!r} requires name")
    name = as_str(name, "gripper.name")

    # kind == "do_command"
    missing = [field for field in ("open_value", "closed_value") if field not in raw]
    if missing:
        raise GripperConfigError(
            f'gripper.type="do_command" requires {", ".join(missing)}; it is the '
            "driver-native value at that extreme (so-101 open/closed: 95/0 percent, "
            "xarm: 840/2 raw units). There is no safe default -- a percentage guess "
            "silently saturates a raw-unit driver in the first percent of its travel."
        )
    write_args = raw.get("write_args", {})
    if not isinstance(write_args, Mapping):
        raise GripperConfigError(f"gripper.write_args must be an object, got {write_args!r}")
    return DoCommandGripper(
        name,
        dependencies.get(name),
        open_value=as_float(raw["open_value"], "gripper.open_value"),
        closed_value=as_float(raw["closed_value"], "gripper.closed_value"),
        read_key=as_str(raw.get("read_key", _DEFAULT_READ_KEY), "gripper.read_key"),
        write_args=write_args,
    )
