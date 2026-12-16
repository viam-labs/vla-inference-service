"""Configuration parsing and validation for viam-labs:vla:controller.

Every numeric/choice field goes through `vla.config_util`'s `as_int`/
`as_float`/`as_choice` with its range folded into the call: protobuf `Struct`
delivers every number as a double, so each field needs the same "accept 2.0,
reject 2.5, reject True, reject NaN" treatment.

One field carries non-obvious semantics:

  - `max_vel_degs_per_sec` is the operator-facing velocity knob;
    `max_joint_delta_degs` is derivable from it as `max_vel_degs_per_sec /
    fps`, and the safety layer's per-tick delta clamp is what actually
    enforces it (there is no `MoveOptions` path in any released viam-sdk).
    Both may appear in config, but if both are given they must agree --
    silently preferring one over a contradictory other would hide an
    operator mistake on a safety-critical limit.

`state_units`/`action_units` change *shape* with `action_space`. Under
`"joints"` (the default, and unchanged) they are a single unit string
validated against `units.SUPPORTED_UNITS`, so a "normalized" config fails here
with the field name rather than surviving to the first control tick. Under
`"delta-ee"` they are per-segment objects parsed into a `units.VectorUnits`,
because those vectors mix millimetres with rotation components and no single
string describes them.

`action_space: "delta-ee"` also *rejects* three things it could have ignored:
`state_joint_indices`, a non-`none` `gripper`, and every joint-space `safety`
key. Each would be inert on that path, and an inert safety limit or an inert
state layout is the kind of config an operator reasonably assumes is in
force. Rejection is symmetric: the Cartesian `safety` keys are refused under
`"joints"` for the same reason.

`action_space: "ee-pose"` likewise rejects top-level `arm`, `state_joint_indices`,
`state_units`/`action_units`, a non-`none` `gripper`, `arm_write: "stream"` and the
joints-only `safety` keys: the `limbs` carry the arms and grippers, and the row
layout is fixed (mm, rotation rows, normalized grips). Conversely `motion`,
`safety.max_start_delta_mm` and `safety.max_lead_mm` are rejected outside `"ee-pose"`, and `limbs`
outside `"ee-pose"` and `"joints"`.

`action_space: "joints"` with `limbs` (name, arm, a required `percent_open` or `do_command` gripper; no `frame` or
`reference_frame`) drives several arms in joint space. It rejects top-level `arm`,
`state_joint_indices`, `state_units`/`action_units`, a non-`none` `gripper`, `motion`
and `safety.joint_limits_degs` (indexed by one arm's action vector; give each limb its own
`limbs[].joint_limits_degs` instead, which `"ee-pose"` rejects). `arm_write: "stream"` opens one
trajectory stream per arm.

`smooth_rows` (default 7, 0 under `"delta-ee"`, `"ee-pose"` and joints limbs, where a non-zero value is refused) filters each landing chunk
with a zero-phase quadratic fit over that many rows, removing tick-to-tick
jitter in the policy's output without lag. The crossfade (`blend_s`), the
trigger's lead (`margin_s`) are fixed by parse(), not configured;
`inference_timeout_s` (default 30) and `rpc_timeout_s` (default `max(2, 10/fps)`,
or `max(5, 10/fps)` under `"delta-ee"`, `"ee-pose"`, with joints limbs or with a `percent_open`
or `do_command` gripper)
are the timing knobs an operator sets. See `reference_buffer.py` and `inference_loop.py`.
The keys they replace (`mode`, `merge`, `blend_ticks`, `queue_threshold`,
`actions_per_chunk`) are refused with their replacement; see `REMOVED_KEYS`.

`arm_write: "stream"` densifies each tick's target into `round(stream_hz / fps)`
servo setpoints over `move_through_joint_positions_streamed`; one setpoint per
tick buzzes on the xArm. `"setpoint"` stays the default for drivers without the
RPC. The real rate is `round(stream_hz / fps) * fps` (100 at 30 fps runs at 90 Hz).
A driver writes each streamed point at its stamp, so a servo that takes time to
respond arrives late; `stream_lead_s` (default 0, stream only) samples each
point from that far ahead on the plan to give it that time.
`stream_interp` (stream only) picks how each tick is densified: `"cubic"` (the
default) is a monotone cubic, so velocity doesn't step at every knot; `"linear"`
is the old constant-velocity segment.
README: "Smooth servo streaming".
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

from vla.config_util import ConfigError, as_bool, as_choice, as_float, as_int, as_str

from .gripper import GRIPPER_TYPES, GRIPPER_TYPES_NEEDING_DEPENDENCY
from .observation import DEFAULT_DURATION_WARN_S, STALE_FRAME_WARN_S
from .units import (
    ANGLE_UNITS,
    LENGTH_UNITS,
    SUPPORTED_UNITS,
    UnitSegment,
    VectorUnits,
)

__all__ = [
    "ConfigError",
    "SafetyConfig",
    "LimbConfig",
    "ControllerConfig",
    "ENCODINGS",
    "IMAGE_FITS",
    "DEFAULT_ARM_MOVE_EXTRA",
    "ACTION_SPACES",
    "JOINTS",
    "DELTA_EE",
    "EE_POSE",
    "ARM_WRITES",
    "STREAM_INTERPS",
]

ENCODINGS = ("jpeg", "png", "raw")

# "setpoint": one move_to_joint_positions per tick. "stream": interpolated
# points over move_through_joint_positions_streamed (README, Smooth servo streaming).
ARM_WRITES = ("setpoint", "stream")
# How each streamed tick is densified (README, Smooth servo streaming).
STREAM_INTERPS = ("linear", "cubic")

# Keys removed with the time-indexed buffer. A config that still sets one fails
# with its replacement, rather than being silently ignored by raw.get().
REMOVED_KEYS = {
    "mode": "inference overlaps execution, and runs whole chunks on its own when "
    "latency approaches the chunk duration",
    "merge": "chunks merge on the time axis with a two-tick crossfade",
    "blend_ticks": "the crossfade is fixed at two ticks",
    "queue_threshold": "inference fires on the buffer's remaining time and measured latency",
    "actions_per_chunk": "every row keeps its own time, so there is nothing to truncate",
}

# The two action spaces. `joints` is the original and the default: absolute
# joint angles in degrees, written with `move_to_joint_positions`. `delta-ee`
# carries a per-tick end-effector pose delta, composed onto the measured
# `EndPosition` and written with `move_to_position`. They differ in the
# observation they build, the arm call they make, the safety layer that
# clamps them, and the shape of their unit config -- and in nothing else:
# the reference buffer and the inference loop are shared.
JOINTS = "joints"
DELTA_EE = "delta-ee"
# `ee-pose` carries absolute end-effector poses for one or more limbs, streamed
# through the motion service's teleop DoCommands (see `LimbConfig`).
EE_POSE = "ee-pose"
ACTION_SPACES = (JOINTS, DELTA_EE, EE_POSE)

# "pad" mirrors smolvla's own training-time convention (resize_with_pad,
# lerobot/policies/common/vla_utils.py:218): scale to fit inside the declared
# (h, w) preserving aspect ratio, then pad black on the LEFT and TOP.
# "stretch_bicubic" squashes the whole frame onto the target with EVO1's
# resampler, and is the default under `action_space="delta-ee"`; see
# `_default_image_fit`.
IMAGE_FITS = ("pad", "stretch_bicubic")

# `extra` sent with every `move_to_joint_positions`. The control loop issues a
# new setpoint every tick and the next one supersedes this one, so the driver
# must return WITHOUT waiting for the arm to physically settle. Drivers spell
# that differently and silently ignore keys they do not know, so all three
# spellings ship together rather than making the operator pick:
#
#   wait          so-101's key. Its driver blocks until settled by default.
#   waitAtEnd     ufactory xArm's key (viam-ufactory-xarm arm/xarm.go:701-703).
#                 `wait` is NOT in its parsed set (speed_r, speed_d,
#                 acceleration_r, acceleration_d, direct, waitAtEnd,
#                 interpolate), so it was dropped and the default `true`
#                 applied: every tick ran the client-side interpolation to
#                 completion and then polled GetState every 10ms until the arm
#                 stopped (comm.go:1009-1030). Measured on an xArm at fps=10:
#                 ticks of 0.26-1.49s against a 0.100s budget, i.e. the arm
#                 replayed a 10Hz trajectory at roughly 2Hz.
#   interpolate   also xArm's. `waitAtEnd: false` alone still runs the
#                 client-side interpolation loop, which costs one 1/move_hz
#                 sleep per intermediate step and so still scales with the
#                 delta. `false` sends the goal as a single servo setpoint.
#                 Safe here because safety.py already clamps every per-tick
#                 delta to `max_vel_degs_per_sec / fps`, so a setpoint can
#                 never ask for more motion than one tick's worth.
#
# Override wholesale via the `arm_move_extra` config key for a driver that
# wants something else (xArm also accepts `direct: true` for point-to-point
# instead of servo mode). An empty dict restores stock blocking behavior.
DEFAULT_ARM_MOVE_EXTRA: dict[str, Any] = {
    "wait": False,
    "waitAtEnd": False,
    "interpolate": False,
}


def _parse_arm_move_extra(raw: Any) -> dict[str, Any]:
    """Validate `arm_move_extra`, defaulting to `DEFAULT_ARM_MOVE_EXTRA`.

    Absent means "use the default"; `{}` is a real, distinct choice meaning
    "send nothing", which restores whatever blocking behavior the driver
    defaults to. Keys must be strings because they cross a protobuf Struct.

    Deliberately NOT merged with the default: a driver needing a different
    motion mode may have to *remove* a key, and a merge would make that
    impossible. Whatever is configured is exactly what gets sent.
    """
    if raw is None:
        return dict(DEFAULT_ARM_MOVE_EXTRA)
    if not isinstance(raw, dict):
        raise ConfigError(f"arm_move_extra must be an object, got {type(raw).__name__}")
    bad = sorted(k for k in raw if not isinstance(k, str))
    if bad:
        raise ConfigError(f"arm_move_extra keys must be strings, got {bad}")
    return dict(raw)


# Sanity ceilings/floors, not physical limits: they turn an obvious typo (a
# negative fps, a negative stream_lead_s) into a config-time error.
_MIN_FPS = 1e-6
_MAX_FPS = 1000.0
_MIN_POSITIVE_DEG = 1e-6
_MIN_POSITIVE_MM = 1e-6
_MIN_POSITIVE_RAD = 1e-9


# Which `safety` keys belong to which action space. Keys are rejected rather
# than ignored when they appear under the wrong one: a `joint_limits_degs`
# silently doing nothing on the `move_to_position` path is exactly the kind of
# safety config an operator would assume is in force.
_JOINTS_ONLY_SAFETY_KEYS = (
    "max_joint_delta_degs",
    "max_start_delta_degs",
    "max_vel_degs_per_sec",
    "joint_limits_degs",
)
_DELTA_EE_ONLY_SAFETY_KEYS = (
    "max_tcp_delta_mm",
    "max_tcp_rot_delta_rads",
    "max_tcp_vel_mms_per_sec",
    "max_tcp_rot_vel_rads_per_sec",
)
_EE_POSE_ONLY_SAFETY_KEYS = ("max_start_delta_mm", "max_lead_mm")
# One limb's pose columns: [x, y, z (mm), r00, r01, r02, r10, r11, r12].
POSE_DIM = 9


@dataclass(frozen=True)
class SafetyConfig:
    max_joint_delta_degs: float = 8.0
    max_start_delta_degs: float = 15.0
    max_vel_degs_per_sec: float | None = None
    joint_limits_degs: list[tuple[float, float]] | None = None
    stop_on_error: bool = True
    # delta-ee only. Defaults come from the recorded per-tick statistics of
    # the dataset these checkpoints are trained on (`xarm-open-box-eedelta`,
    # 34,670 frames at 10 fps): translation median 9.31 mm, p99 28.4, max
    # 96.8; rotation median 0.0142 rad, p99 0.0807, max 0.3246. Each default
    # sits ~1.4x above the p99, so in-distribution motion never clamps and
    # `clamp_counts` stays a real signal, and well below the largest single
    # tick, which at 10 fps would be 968 mm/s of tool travel.
    max_tcp_delta_mm: float = 40.0
    max_tcp_rot_delta_rads: float = 0.12
    max_tcp_vel_mms_per_sec: float | None = None
    max_tcp_rot_vel_rads_per_sec: float | None = None
    # ee-pose only: largest first-tick distance from the measured pose.
    max_start_delta_mm: float = 50.0
    # ee-pose only: how far the last commanded pose may run ahead of the measured one.
    max_lead_mm: float = 100.0

    @staticmethod
    def parse(raw: dict[str, Any], *, fps: float, action_space: str = JOINTS) -> "SafetyConfig":
        if not isinstance(raw, dict):
            raise ConfigError(f"safety must be an object, got {raw!r}")

        if action_space == JOINTS:
            wrong_space = _DELTA_EE_ONLY_SAFETY_KEYS + _EE_POSE_ONLY_SAFETY_KEYS
        elif action_space == DELTA_EE:
            wrong_space = _JOINTS_ONLY_SAFETY_KEYS + _EE_POSE_ONLY_SAFETY_KEYS
        else:
            wrong_space = _JOINTS_ONLY_SAFETY_KEYS
        for key in wrong_space:
            if raw.get(key) is not None:
                raise ConfigError(
                    f"safety.{key} does not apply to action_space={action_space!r} and "
                    "would be silently ignored; remove it"
                )

        stop_on_error = as_bool(raw.get("stop_on_error", True), "safety.stop_on_error")
        if action_space in (DELTA_EE, EE_POSE):
            cartesian = SafetyConfig._parse_cartesian(raw, fps=fps, stop_on_error=stop_on_error)
            if action_space == EE_POSE:
                cartesian = dataclasses.replace(
                    cartesian,
                    max_start_delta_mm=as_float(
                        raw.get("max_start_delta_mm", 50.0), "safety.max_start_delta_mm", minimum=0.0
                    ),
                    max_lead_mm=as_float(raw.get("max_lead_mm", 100.0), "safety.max_lead_mm", minimum=0.0),
                )
            return cartesian

        max_vel = None
        if raw.get("max_vel_degs_per_sec") is not None:
            max_vel = as_float(
                raw["max_vel_degs_per_sec"],
                "safety.max_vel_degs_per_sec",
                minimum=_MIN_POSITIVE_DEG,
            )

        declared_delta = None
        if raw.get("max_joint_delta_degs") is not None:
            declared_delta = as_float(
                raw["max_joint_delta_degs"],
                "safety.max_joint_delta_degs",
                minimum=_MIN_POSITIVE_DEG,
            )

        return SafetyConfig(
            max_joint_delta_degs=_resolve_per_tick(
                max_vel,
                declared_delta,
                fps,
                default=8.0,
                delta_field="safety.max_joint_delta_degs",
                vel_field="safety.max_vel_degs_per_sec",
            ),
            max_start_delta_degs=as_float(
                raw.get("max_start_delta_degs", 15.0), "safety.max_start_delta_degs", minimum=0.0
            ),
            max_vel_degs_per_sec=max_vel,
            joint_limits_degs=_parse_joint_limits(raw.get("joint_limits_degs")),
            stop_on_error=stop_on_error,
        )

    @staticmethod
    def _parse_cartesian(
        raw: dict[str, Any], *, fps: float, stop_on_error: bool
    ) -> "SafetyConfig":
        """The delta-EE half: two magnitude ceilings, each velocity-derivable.

        Structurally identical to the joints half -- an operator-facing speed
        knob, a per-tick ceiling derived from it, and a refusal if both are
        given and disagree -- because the per-tick clamp *is* the speed limit
        in both action spaces. There is no `max_start_*` counterpart: a
        delta-EE action is already a delta, so the first tick's magnitude is
        the same quantity every later tick's clamp measures, and a second
        threshold on it would be the same check under a second name.
        """
        max_tcp_vel = None
        if raw.get("max_tcp_vel_mms_per_sec") is not None:
            max_tcp_vel = as_float(
                raw["max_tcp_vel_mms_per_sec"],
                "safety.max_tcp_vel_mms_per_sec",
                minimum=_MIN_POSITIVE_MM,
            )
        declared_tcp_delta = None
        if raw.get("max_tcp_delta_mm") is not None:
            declared_tcp_delta = as_float(
                raw["max_tcp_delta_mm"], "safety.max_tcp_delta_mm", minimum=_MIN_POSITIVE_MM
            )

        max_rot_vel = None
        if raw.get("max_tcp_rot_vel_rads_per_sec") is not None:
            max_rot_vel = as_float(
                raw["max_tcp_rot_vel_rads_per_sec"],
                "safety.max_tcp_rot_vel_rads_per_sec",
                minimum=_MIN_POSITIVE_RAD,
            )
        declared_rot_delta = None
        if raw.get("max_tcp_rot_delta_rads") is not None:
            declared_rot_delta = as_float(
                raw["max_tcp_rot_delta_rads"],
                "safety.max_tcp_rot_delta_rads",
                minimum=_MIN_POSITIVE_RAD,
            )

        return SafetyConfig(
            stop_on_error=stop_on_error,
            max_tcp_delta_mm=_resolve_per_tick(
                max_tcp_vel,
                declared_tcp_delta,
                fps,
                default=40.0,
                delta_field="safety.max_tcp_delta_mm",
                vel_field="safety.max_tcp_vel_mms_per_sec",
            ),
            max_tcp_rot_delta_rads=_resolve_per_tick(
                max_rot_vel,
                declared_rot_delta,
                fps,
                default=0.12,
                delta_field="safety.max_tcp_rot_delta_rads",
                vel_field="safety.max_tcp_rot_vel_rads_per_sec",
            ),
            max_tcp_vel_mms_per_sec=max_tcp_vel,
            max_tcp_rot_vel_rads_per_sec=max_rot_vel,
        )


def _resolve_per_tick(
    max_vel: float | None,
    declared_delta: float | None,
    fps: float,
    *,
    default: float,
    delta_field: str,
    vel_field: str,
) -> float:
    """Resolve a per-tick ceiling from whichever knob the operator gave.

    The velocity knob is authoritative when both are given, but only after
    confirming the two agree. Both arrive through as_float (already finite
    doubles), so the tolerances below only need to cover ordinary
    floating-point division error, not operator rounding.

    Parameterized by field name because both action spaces need exactly this
    rule -- the per-tick clamp is the velocity limit in each -- and two copies
    would be two chances for the agreement check to drift.
    """
    if max_vel is None:
        return default if declared_delta is None else declared_delta

    derived_delta = max_vel / fps
    if declared_delta is None:
        return derived_delta

    if not math.isclose(declared_delta, derived_delta, rel_tol=1e-6, abs_tol=1e-6):
        raise ConfigError(
            f"{delta_field}={declared_delta} is inconsistent with "
            f"{vel_field} / fps = {max_vel} / {fps} = {derived_delta}; "
            f"{vel_field.split('.')[-1]} is the operator-facing knob -- omit "
            f"{delta_field.split('.')[-1]}, or set it to match the derived value"
        )
    return derived_delta


def _parse_joint_limits(limits: Any, key: str = "safety.joint_limits_degs") -> list[tuple[float, float]] | None:
    if limits is None:
        return None
    if not isinstance(limits, list):
        raise ConfigError(f"{key} must be a list, got {limits!r}")
    parsed: list[tuple[float, float]] = []
    for i, pair in enumerate(limits):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ConfigError(f"{key}[{i}] must be [min, max]")
        lo = as_float(pair[0], f"{key}[{i}][0]")
        hi = as_float(pair[1], f"{key}[{i}][1]")
        if hi <= lo:
            raise ConfigError(
                f"{key}[{i}]: min {lo} must be below max {hi}"
            )
        parsed.append((lo, hi))
    return parsed


def check_joint_limits_len(limits, n_indices: int, gripper_type: str) -> None:
    """One limit pair per action dimension in degrees: the joints, plus an arm_joint gripper.

    The trailing pair exists only when the gripper channel is itself in degrees,
    which is exactly the arm_joint case -- every other variant is normalized
    [0, 1] and gets its own clamp in safety.py.
    """
    expected = n_indices + (1 if gripper_type == "arm_joint" else 0)
    if len(limits) != expected:
        raise ConfigError(
            f"safety.joint_limits_degs has {len(limits)} entries, "
            f"expected {expected} (one per action dimension in degrees)"
        )


def _parse_state_joint_indices(raw: Any, *, delta_ee: bool) -> list[int]:
    """Parse `state_joint_indices`: optional for joints, forbidden for delta-EE.

    Rejected rather than ignored under delta-EE. The field's whole job is to
    say which arm joints the observation vector is built from, and a delta-EE
    observation is built from `EndPosition` instead -- an operator who left it
    behind while switching action spaces is describing a state layout that no
    longer exists, and would otherwise get no signal at all.
    """
    if delta_ee:
        if raw:
            raise ConfigError(
                f"state_joint_indices does not apply to action_space={DELTA_EE!r}: the "
                "observation is built from the arm's EndPosition, not from selected joints. "
                "Remove it."
            )
        return []

    indices_raw = raw or []
    if not indices_raw:
        return []  # resolved from the policy's specs.state_names at start (vla.controller.wiring)
    indices = [
        as_int(v, f"state_joint_indices[{i}]", minimum=0) for i, v in enumerate(indices_raw)
    ]
    if len(set(indices)) != len(indices):
        raise ConfigError(f"state_joint_indices contains duplicate entries: {indices}")
    return indices


def _default_image_fit(action_space: str) -> str:
    """The `image_fit` an action space gets when the operator names none.

    Different because the two policy families resize differently *inside* the
    policy, and the controller's job is to hand each one the geometry its
    training data had.

    smolvla pads: `resize_with_pad` runs on the dataset frame at train time,
    so a controller that stretched a 16:9 camera into a square declared shape
    would present geometry training never saw. Hence "pad".

    EVO1 does not pad. `_batched_resize_01`
    (lerobot/policies/evo1/internvl3_embedder.py) resizes straight to
    `(image_size, image_size)`, bicubic with antialiasing, explicitly
    mirroring InternVL3's reference PIL preprocessing -- so training saw the
    full dataset frame squashed to a square, with no bars. Padding here would
    feed the policy black borders that then get squashed along with the
    picture. Hence a stretch, with the bicubic resampler the policy itself
    uses so a controller-side resize compounds as little as possible.
    """
    return "stretch_bicubic" if action_space == DELTA_EE else "pad"


# The delta-EE vector layouts, fixed by the dataset contract and not
# configurable: `observation.state` is 3 position components followed by the
# first two ROWS of the tool's rotation matrix, and `action` is a translation
# delta followed by a body-frame axis-angle rotation delta. Only the *units*
# of those segments vary between checkpoints, which is what `state_units` and
# `action_units` describe here.
DELTA_EE_STATE_DIM = 9
DELTA_EE_ACTION_DIM = 6


def _parse_segment_units(
    raw: Any, field_name: str, *, rotation_units: tuple[str, ...], rotation_default: str
) -> VectorUnits:
    """Parse a delta-EE `state_units`/`action_units` block into a `VectorUnits`.

    Rejects the plain-string form the joints path uses. A delta-EE vector
    mixes lengths with rotation components, so a single unit string cannot
    describe it -- and silently reading `"radians"` as "the whole vector" is
    how a translation in millimetres gets multiplied by pi/180.
    """
    if raw is None:
        raw = {}
    if isinstance(raw, str):
        raise ConfigError(
            f"{field_name} must be an object under action_space={DELTA_EE!r} (got the string "
            f"{raw!r}): the vector mixes lengths with rotation components, so one unit cannot "
            'describe it -- use e.g. {"translation": "millimeters", "rotation": '
            f'"{rotation_default}"}}'
        )
    if not isinstance(raw, dict):
        raise ConfigError(f"{field_name} must be an object, got {raw!r}")
    unknown = sorted(set(raw) - {"translation", "rotation"})
    if unknown:
        raise ConfigError(
            f"{field_name} has unknown key(s) {unknown}; expected 'translation' and 'rotation'"
        )

    translation = as_choice(
        raw.get("translation", "millimeters"), f"{field_name}.translation", LENGTH_UNITS
    )
    rotation = as_choice(
        raw.get("rotation", rotation_default), f"{field_name}.rotation", rotation_units
    )
    rotation_size = DELTA_EE_STATE_DIM - 3 if rotation_units == ("unitless",) else 3
    return VectorUnits((UnitSegment(3, translation), UnitSegment(rotation_size, rotation)))


@dataclass(frozen=True)
class LimbConfig:
    """One limb under action_space="ee-pose" or "joints": the arm that moves it, its gripper
    block (`percent_open` or `do_command`, as gripper.py builds them) and, under ee-pose only, the
    frame whose world pose the policy reads and commands (teleop streams this component).
    `frame` is "" under joints."""

    name: str
    arm: str
    frame: str
    gripper: dict[str, Any]
    # ee-pose only: the frame poses are read and commanded in. Use `<arm>_origin` for a
    # checkpoint trained on the arm's `EndPosition`.
    reference_frame: str = "world"
    # joints only: one [min, max] pair (degrees) per joint of this arm, grip excluded; None = no limit.
    joint_limits_degs: list[tuple[float, float]] | None = None


_LIMB_GRIPPER_TYPES = ("percent_open", "do_command")


def _parse_limbs(raw: Any, *, action_space: str = EE_POSE) -> tuple[LimbConfig, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(
            f'limbs is required under action_space="{EE_POSE}" and must be a non-empty list'
            if action_space == EE_POSE
            else f'limbs must be a non-empty list under action_space="{action_space}"'
        )
    joints = action_space == JOINTS
    limbs = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ConfigError(f"limbs[{i}] must be an object, got {entry!r}")
        if not joints and "joint_limits_degs" in entry:
            raise ConfigError(f'limbs[{i}].joint_limits_degs only applies to action_space="{JOINTS}"')
        if joints:
            for key in ("frame", "reference_frame"):
                if key in entry:
                    raise ConfigError(f'limbs[{i}].{key} only applies to action_space="{EE_POSE}"')
        for key in ("name", "arm") if joints else ("name", "arm", "frame"):
            if not entry.get(key):
                raise ConfigError(f"limbs[{i}].{key} is required")
        if not joints and not entry.get("reference_frame", "world"):
            raise ConfigError(f"limbs[{i}].reference_frame must not be empty")
        grip = entry.get("gripper")
        if not isinstance(grip, dict):
            raise ConfigError(
                f'limbs[{i}].gripper is required: {{"type": "percent_open", "name"}} or a '
                '(deprecated) do_command gripper {"name", "open_value", "closed_value"}; '
                "every limb carries a grip channel"
            )
        # An omitted type means do_command, so limb configs that name only the
        # do_command endpoints keep parsing.
        kind = grip.get("type", "do_command")
        if kind not in _LIMB_GRIPPER_TYPES:
            raise ConfigError(
                f"limbs[{i}].gripper.type must be one of {list(_LIMB_GRIPPER_TYPES)} "
                f"(every limb grip is a normalized gripper channel), got {kind!r}"
            )
        required = ("name",) if kind == "percent_open" else ("name", "open_value", "closed_value")
        for key in required:
            if key not in grip:
                raise ConfigError(f"limbs[{i}].gripper.{key} is required")
        gripper = {**grip, "type": kind, "name": as_str(grip["name"], f"limbs[{i}].gripper.name")}
        if kind == "do_command":
            gripper["open_value"] = as_float(grip["open_value"], f"limbs[{i}].gripper.open_value")
            gripper["closed_value"] = as_float(
                grip["closed_value"], f"limbs[{i}].gripper.closed_value"
            )
        limbs.append(
            LimbConfig(
                name=as_str(entry["name"], f"limbs[{i}].name"),
                arm=as_str(entry["arm"], f"limbs[{i}].arm"),
                frame="" if joints else as_str(entry["frame"], f"limbs[{i}].frame"),
                gripper=gripper,
                reference_frame="world"
                if joints
                else as_str(entry.get("reference_frame", "world"), f"limbs[{i}].reference_frame"),
                joint_limits_degs=_parse_joint_limits(entry.get("joint_limits_degs"), f"limbs[{i}].joint_limits_degs"),
            )
        )
    for key in ("name", "arm") if joints else ("name", "frame"):
        values = [getattr(lb, key) for lb in limbs]
        if len(set(values)) != len(values):
            raise ConfigError(f"limbs[].{key} must be unique, got {values}")
    grippers = [lb.gripper["name"] for lb in limbs]
    if len(set(grippers)) != len(grippers):
        raise ConfigError(f"limbs[].gripper.name must be unique: one gripper per limb, got {grippers}")
    if clash := set(grippers) & {lb.arm for lb in limbs}:
        raise ConfigError(f"limbs[].gripper.name must not name an arm, got {sorted(clash)}")
    return tuple(limbs)


@dataclass(frozen=True)
class ControllerConfig:
    policy_service: str
    arm: str
    cameras: dict[str, str]
    state_joint_indices: list[int]
    gripper: dict[str, Any] = field(default_factory=lambda: {"type": "none"})
    cameras_inferred: bool = False
    task: str = ""
    fps: float = 10.0
    # Not configurable: parse() sets these two. Seconds a landing chunk takes
    # to crossfade in from the old plan: 2/fps, or 0 under delta-ee (deltas
    # cannot be blended).
    blend_s: float = 0.2
    # Extra lead on the inference trigger beyond the expected latency and blend: 2/fps.
    margin_s: float = 0.2
    # Rows in the zero-phase quadratic filter applied to each chunk on landing
    # (0 or 1: off); parse() defaults it to 7, or 0 under delta-ee.
    smooth_rows: int = 7
    # A wait for a chunk longer than this fails the tick; _infer passes no
    # DoCommand timeout, so without it a hung policy hangs the controller.
    # Configurable: a slow policy (diffusion on a small GPU) may need more.
    inference_timeout_s: float = 30.0
    # Bound on one per-tick arm or gripper RPC. A read that exceeds it skips the
    # tick (counted toward starvation_grace_ticks); a move or write is fatal.
    # parse() defaults it to max(2, 10/fps), or max(5, 10/fps) under delta-ee,
    # ee-pose, joints limbs or with a percent_open or do_command gripper.
    rpc_timeout_s: float = 2.0
    starvation_grace_ticks: int = 3
    policy_ready_timeout_s: int = 600
    # A plain unit string under action_space="joints" (a joint vector is one
    # quantity end to end), a per-segment `VectorUnits` under "delta-ee" (its
    # vectors mix lengths with rotation components). See units.py.
    state_units: str | VectorUnits = "degrees"
    action_units: str | VectorUnits = "degrees"
    image_encoding: str = "jpeg"
    jpeg_quality: int = 90
    image_fit: str = "pad"
    arm_move_extra: dict[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_ARM_MOVE_EXTRA)
    )
    action_space: str = JOINTS
    arm_write: str = "setpoint"
    stream_hz: float = 100.0
    # Seconds ahead of its stamp each streamed point is sampled: the servo's
    # response time, which a point written at its stamp otherwise arrives late by.
    stream_lead_s: float = 0.0
    # "cubic": monotone cubic Hermite per tick, velocity continuous at knots
    # (trajectory.cubic_tick). parse() defaults it to "cubic" under stream and
    # "linear" otherwise, where it has no effect.
    stream_interp: str = "linear"
    # Operator-configurable rather than fixed module defaults: a checkpoint
    # run at 2 Hz and one at 10 Hz imply very different "this tick is late"
    # and "this frame is stale" thresholds. Defaults match observation.py's
    # own constants, so an operator who never sets these sees no change.
    duration_warn_s: float = DEFAULT_DURATION_WARN_S
    stale_frame_warn_s: float = STALE_FRAME_WARN_S
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    # ee-pose or joints-with-limbs (empty otherwise): the limbs. `motion` (the service that
    # streams them) is ee-pose only ("" otherwise).
    limbs: tuple[LimbConfig, ...] = ()
    motion: str = ""

    @staticmethod
    def parse(raw: dict[str, Any]) -> "ControllerConfig":
        policy_service = raw.get("policy_service")
        if not policy_service:
            raise ConfigError("policy_service is required")
        policy_service = as_str(policy_service, "policy_service")

        removed = sorted(k for k in REMOVED_KEYS if k in raw)
        if removed:
            raise ConfigError(
                "; ".join(f"{k} was removed: {REMOVED_KEYS[k]}" for k in removed)
            )

        action_space = as_choice(raw.get("action_space", JOINTS), "action_space", ACTION_SPACES)
        delta_ee = action_space == DELTA_EE
        ee_pose = action_space == EE_POSE

        joint_limbs = action_space == JOINTS and raw.get("limbs") is not None

        if ee_pose:
            for key in ("arm", "state_joint_indices", "state_units", "action_units"):
                if raw.get(key) is not None:
                    raise ConfigError(
                        f'{key} does not apply to action_space="{EE_POSE}": the limbs carry the arms '
                        "and the row layout is fixed (mm, rotation rows, normalized grips). Remove it."
                    )
            arm = ""
            limbs = _parse_limbs(raw.get("limbs"))
            motion = as_str(raw.get("motion", "builtin"), "motion")
        elif joint_limbs:
            for key in ("arm", "state_joint_indices", "state_units", "action_units", "motion"):
                if raw.get(key) is not None:
                    raise ConfigError(
                        f'{key} does not apply to action_space="{JOINTS}" with limbs: the limbs '
                        "carry the arms and grippers. Remove it."
                    )
            arm = ""
            limbs = _parse_limbs(raw["limbs"], action_space=JOINTS)
            motion = ""
        else:
            if raw.get("limbs") is not None:
                raise ConfigError(
                    f'limbs only applies to action_space="{EE_POSE}" or "{JOINTS}", '
                    f'not "{action_space}". Remove it.'
                )
            if raw.get("motion") is not None:
                raise ConfigError(f'motion only applies to action_space="{EE_POSE}". Remove it.')
            limbs, motion = (), ""
            arm = raw.get("arm")
            if not arm:
                raise ConfigError("arm is required")
            arm = as_str(arm, "arm")

        cameras_raw = raw.get("cameras") or {}
        cameras_inferred = isinstance(cameras_raw, list)
        if cameras_inferred:
            # Names only; the feature-key mapping is resolved against specs at start.
            names = [as_str(n, "cameras[]") for n in cameras_raw]
            for n in names:
                if names.count(n) > 1:
                    raise ConfigError(f"cameras lists {n!r} more than once")
            cameras_raw = {n: n for n in names}
        if not isinstance(cameras_raw, dict) or not cameras_raw:
            raise ConfigError("cameras must name at least one camera")
        cameras = {
            as_str(k, "cameras key"): as_str(v, f"cameras[{k!r}]")
            for k, v in cameras_raw.items()
        }

        indices = _parse_state_joint_indices(
            raw.get("state_joint_indices"), delta_ee=delta_ee or ee_pose
        )

        fps = as_float(raw.get("fps", 10.0), "fps", minimum=_MIN_FPS, maximum=_MAX_FPS)

        gripper = dict(raw.get("gripper") or {"type": "none"})
        gripper_type = as_choice(gripper.get("type", "none"), "gripper.type", GRIPPER_TYPES)
        gripper["type"] = gripper_type
        if ee_pose and gripper_type != "none":
            raise ConfigError(
                f'gripper does not apply to action_space="{EE_POSE}": each limb names its own gripper'
            )
        if joint_limbs and gripper_type != "none":
            raise ConfigError("gripper does not apply with limbs: each limb names its own gripper")
        if delta_ee and gripper_type != "none":
            # The recording captured EndPosition and six joint values, no
            # gripper component and no seventh joint, so the checkpoint has no
            # jaw channel to carry. Configuring an adapter here would make
            # _check_action_dim demand a 7th action dimension the policy never
            # emits; drive the jaws out of band instead.
            raise ConfigError(
                f"gripper.type={gripper_type!r} is not supported under "
                f"action_space={DELTA_EE!r}: the action space has no gripper channel. "
                'Set gripper.type="none" and command the gripper separately.'
            )

        safety = SafetyConfig.parse(
            raw.get("safety") or {}, fps=fps, action_space=action_space
        )

        if joint_limbs and safety.joint_limits_degs is not None:
            raise ConfigError(
                "safety.joint_limits_degs does not apply with limbs: it is indexed by one arm's "
                "action vector. Give each limb its own limbs[].joint_limits_degs"
            )
        if safety.joint_limits_degs is not None and indices:
            check_joint_limits_len(safety.joint_limits_degs, len(indices), gripper_type)

        smooth_rows = as_int(
            raw.get("smooth_rows", 0 if (delta_ee or ee_pose or joint_limbs) else 7), "smooth_rows", minimum=0
        )
        if smooth_rows and smooth_rows % 2 == 0:
            raise ConfigError(
                f"smooth_rows={smooth_rows} must be odd (a window centred on each row) or 0 for off"
            )
        if joint_limbs and smooth_rows:
            raise ConfigError(
                f"smooth_rows={smooth_rows} is not supported with limbs yet: smoothing would overshoot "
                "the interleaved grip columns"
            )
        if delta_ee and smooth_rows:
            raise ConfigError(
                f"smooth_rows={smooth_rows} is not supported under action_space={DELTA_EE!r}: its "
                "rows are per-tick deltas, and smoothing them would change how far the arm moves. "
                "Remove it."
            )
        arm_write = as_choice(raw.get("arm_write", "setpoint"), "arm_write", ARM_WRITES)
        stream_hz = as_float(raw.get("stream_hz", 100.0), "stream_hz", minimum=1.0, maximum=1000.0)
        stream_lead_s = as_float(
            raw.get("stream_lead_s", 0.0), "stream_lead_s", minimum=0.0, maximum=1.0
        )
        if stream_lead_s and arm_write != "stream":
            raise ConfigError(
                f'stream_lead_s={stream_lead_s} only applies to arm_write="stream": a setpoint '
                "is already sent a tick before it is due. Remove it."
            )
        stream_interp = as_choice(
            raw.get("stream_interp", "cubic" if arm_write == "stream" else "linear"),
            "stream_interp",
            STREAM_INTERPS,
        )
        if stream_interp != "linear" and arm_write != "stream":
            raise ConfigError(
                f'stream_interp="{stream_interp}" only applies to arm_write="stream". Remove it.'
            )
        if arm_write == "stream":
            if stream_hz < fps:
                raise ConfigError(
                    f"stream_hz={stream_hz} is below fps={fps}: interpolation needs at "
                    "least one point per tick"
                )
            if ee_pose:
                raise ConfigError(
                    'arm_write="stream" does not apply to action_space="ee-pose": '
                    "poses stream through the motion service"
                )
            if delta_ee:
                raise ConfigError(
                    f'arm_write="stream" does not apply to action_space={DELTA_EE!r}: the '
                    "pose path writes with move_to_position"
                )

        def positive(key: str, default: float) -> float:
            value = as_float(raw.get(key, default), key, minimum=0.0)
            if value == 0.0:
                raise ConfigError(f"{key} must be > 0, got 0.0")
            return value

        inference_timeout_s = positive("inference_timeout_s", 30.0)
        # move_to_position runs the arm's motion planner, and set_percent_open
        # or a do_command gripper's "set" may block until the jaws stop; all
        # are slow on a healthy machine, so their floor is higher.
        slow_rpcs = delta_ee or ee_pose or joint_limbs or gripper_type in ("percent_open", "do_command")
        rpc_timeout_s = positive("rpc_timeout_s", max(5.0 if slow_rpcs else 2.0, 10.0 / fps))

        return ControllerConfig(
            policy_service=policy_service,
            arm=arm,
            cameras=cameras,
            state_joint_indices=indices,
            gripper=gripper,
            cameras_inferred=cameras_inferred,
            task=as_str(raw.get("task", ""), "task"),
            fps=fps,
            blend_s=0.0 if delta_ee else 2.0 / fps,
            margin_s=2.0 / fps,
            inference_timeout_s=inference_timeout_s,
            rpc_timeout_s=rpc_timeout_s,
            smooth_rows=smooth_rows,
            starvation_grace_ticks=as_int(
                raw.get("starvation_grace_ticks", 3), "starvation_grace_ticks", minimum=0
            ),
            policy_ready_timeout_s=as_int(
                raw.get("policy_ready_timeout_s", 600), "policy_ready_timeout_s", minimum=1
            ),
            state_units=(
                _parse_segment_units(
                    raw.get("state_units"),
                    "state_units",
                    # The rotation half of the state is two rows of a rotation
                    # matrix -- direction cosines, dimensionless by
                    # construction. It is spelled out as a one-choice field
                    # rather than hidden so that an operator who writes
                    # "radians" here gets told it is wrong instead of having
                    # it quietly ignored.
                    rotation_units=("unitless",),
                    rotation_default="unitless",
                )
                if delta_ee
                else as_choice(raw.get("state_units", "degrees"), "state_units", SUPPORTED_UNITS)
            ),
            action_units=(
                _parse_segment_units(
                    raw.get("action_units"),
                    "action_units",
                    rotation_units=ANGLE_UNITS,
                    rotation_default="radians",
                )
                if delta_ee
                else as_choice(
                    raw.get("action_units", "degrees"), "action_units", SUPPORTED_UNITS
                )
            ),
            image_encoding=as_choice(raw.get("image_encoding", "jpeg"), "image_encoding", ENCODINGS),
            jpeg_quality=as_int(raw.get("jpeg_quality", 90), "jpeg_quality", minimum=0, maximum=100),
            image_fit=as_choice(
                raw.get("image_fit", _default_image_fit(action_space)), "image_fit", IMAGE_FITS
            ),
            action_space=action_space,
            arm_write=arm_write,
            stream_hz=stream_hz,
            stream_lead_s=stream_lead_s,
            stream_interp=stream_interp,
            arm_move_extra=_parse_arm_move_extra(raw.get("arm_move_extra")),
            duration_warn_s=as_float(
                raw.get("duration_warn_s", DEFAULT_DURATION_WARN_S), "duration_warn_s", minimum=0.0
            ),
            stale_frame_warn_s=as_float(
                raw.get("stale_frame_warn_s", STALE_FRAME_WARN_S), "stale_frame_warn_s", minimum=0.0
            ),
            safety=safety,
            limbs=limbs,
            motion=motion,
        )

    def dependencies(self) -> list[str]:
        if self.limbs:
            deps = [self.policy_service, *self.cameras.values()]
            if self.action_space == EE_POSE:
                deps.append(self.motion)
            for limb in self.limbs:
                deps += [limb.arm, limb.gripper["name"]]
            return list(dict.fromkeys(deps))
        deps = [self.policy_service, self.arm, *self.cameras.values()]
        name = self.gripper.get("name")
        if self.gripper.get("type") in GRIPPER_TYPES_NEEDING_DEPENDENCY and name:
            deps.append(name)
        return deps
