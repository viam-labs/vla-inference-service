"""viam-labs:vla:controller -- the observation/inference/actuation loop.

Two action spaces share this loop. They differ in four places -- the
observation's state half, the safety layer, the arm call, and the unit
conversion -- and in nothing else: the reference buffer, the inference loop,
pacing, starvation bounds, and status reporting are common.

``action_space="joints"`` (the default) commands the arm via ``await
arm.move_to_joint_positions(JointPositions(values=...))`` -- a single
``JointPositions``, no options. No released viam-sdk ships
``move_through_joint_positions`` or ``move_through_joint_positions_streamed``,
so nothing consumes ``MoveOptions`` or a ``TrajectoryPoint``'s
``KinematicConstraints`` here; this module pins ``viam-sdk`` to a git commit
of ``main`` (0.81.0) that has them. The velocity ceiling therefore lives
entirely in the safety layer's per-tick ``max_joint_delta_degs`` clamp
(derived from ``max_vel_degs_per_sec`` by ``ControllerConfig``), logged once
at ``reconfigure()`` so an operator can see what their limit implies.

``action_space="delta-ee"`` reads the tool pose from ``get_end_position()``,
builds the 9-dim state the dataset stored, and treats the policy's 6-dim
output as a body-frame pose delta: it is composed onto the *measured* pose
with ``pose.state_compose`` and written with ``arm.move_to_position``. The
same "the per-tick clamp is the velocity limit" argument applies with more
force there, because ``move_to_position`` has no notion of a tick at all --
see ``CartesianSafetyLayer``. Joint limits on that path are enforced by the
arm driver's own IK rather than by this service; ``move_to_position`` is the
arm component method, not the motion service, so there is no obstacle
avoidance either.

A ``move_to_position`` refusal is the one arm-command failure this loop does
not treat as immediately fatal -- see ``_command_pose``.

``safety.stop_on_error`` governs exactly one boundary: whether a failure while
*producing the next action* (camera read, observation assembly, or the policy
call itself) halts the loop and stops the arm (``True``, the default) or is
logged and the tick skipped, leaving the loop running for the next tick
(``False``). Every other failure -- a safety refusal, or any failure of an
actual arm/gripper command -- is unconditionally fatal regardless of this
flag: those happen after inference already succeeded and are adjacent to
physical motion, so there is no "skip and try again next tick" that would be
safe. Skipping a tick is exactly the loop's ordinary next iteration; there is
no retry counter or backoff.

In a self-driven run the policy also writes the task it is sent: one subtask
prediction before anything moves, then more from a background task beside the
loop, so none blocks a tick. A failed first prediction fails the run; a later
one keeps the current instruction.

``stop_on_error=False`` is bounded: ``starvation_grace_ticks`` caps
*consecutive* tick failures, and more than that in a row stops the arm and
halts regardless of ``stop_on_error``, so a deployment that opts out of
per-failure halting still cannot spin forever reporting ``running`` while
every tick silently fails.

The write to the arm is a full-width target seeded from the *measured* joint
positions, not a dense positional list: ``state_joint_indices`` is an
arbitrary (possibly non-contiguous, possibly reordered) index list, and
``move_to_joint_positions`` has no notion of "only these joints" -- a
positional write would map clamped slot *i* onto arm joint *i* rather than
``state_joint_indices[i]``, scrambling the mapping and voiding the delta
clamp wherever the two differ (e.g. a 5-DoF policy on a 6-joint arm).
``state_joint_indices`` and ``gripper.joint_index`` are validated against the
arm's actual joint count once at ``_run()`` setup, before any motion --
config parsing has no access to the arm.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import time
from collections import deque
from typing import Any, Callable, ClassVar, Mapping, Self, Sequence

import numpy as np
from viam.proto.app.robot import ServiceConfig
from viam.proto.common import Pose
from viam.proto.component.arm import JointPositions
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import struct_to_dict

from ..config_util import as_bool
from ..wire import decode_matrix, encode_vector
from .config import (
    DELTA_EE,
    DELTA_EE_ACTION_DIM,
    DELTA_EE_STATE_DIM,
    EE_POSE,
    JOINTS,
    POSE_DIM,
    ControllerConfig,
    check_joint_limits_len,
)
from .ee_pose import Limbs
from .gripper import GripperAdapter, GripperWriter, NoGripper, make_gripper_adapter
from .inference_loop import InferenceLoop
from .instruction import Instruction
from .joint_limbs import JointLimbs
from .observation import Observation, ObservationBuilder, pose_state_from_proto
from .pose import orientation_vector, state_compose, state_rotation
from .reference_buffer import ReferenceBuffer
from .safety import CartesianSafetyLayer, SafetyLayer
from .trajectory import _CLOSE_TIMEOUT_S, ArmStream
from .wiring import resolve_cameras, resolve_state_indices
from .units import to_degrees, to_working

# Policy `status`/`specs` are cheap lookups, but a busy policy server can be slow
# to answer; this only has to catch one that never does.
_POLICY_STATUS_TIMEOUT_S = 10.0


class _ReadTimeout(TimeoutError):
    """A per-tick read RPC hung. The tick is skipped, not the run."""


async def _bounded(awaitable: Any, timeout_s: float, what: str) -> Any:
    """Await an RPC, failing with a message that names it if it hangs."""
    try:
        return await asyncio.wait_for(awaitable, timeout_s)
    except asyncio.TimeoutError:
        raise TimeoutError(f"{what} did not return within {timeout_s:.2f}s") from None


async def _bounded_read(awaitable: Any, timeout_s: float, what: str) -> Any:
    try:
        return await _bounded(awaitable, timeout_s, what)
    except TimeoutError as exc:
        raise _ReadTimeout(str(exc)) from None

LOGGER = logging.getLogger(__name__)


class TickSchedule:
    """Absolute tick deadlines: tick k starts at `anchor + k * period`.

    The anchor is taken lazily, by the first `nominal()` -- in the loop, at the
    top of a tick, and again after the wait for the first chunk (`restart()`),
    so the first inference is not a late tick. A tick that ends up to one period late
    shortens the next one and the loop catches up on the grid. A tick more
    than a period late, at its end or by the time it asks for its nominal
    start, re-anchors at now: replaying missed ticks would stamp them in the
    past and the driver would send them as a burst. Catching up is stream-only
    (`catch_up=False` restarts the grid after any late tick): without a stamped
    grid, shortened ticks would pack arm commands closer than a full period.

    A tick later than `max_late_s` raises instead: the process was frozen or
    starved (SIGSTOP, swap, a long pause) and resuming would drive the arms from
    a stale chunk. No RPC timeout catches that, since nothing ran meanwhile.
    """

    def __init__(
        self,
        period: float,
        clock: Callable[[], float],
        *,
        catch_up: bool = True,
        max_late_s: float = math.inf,
    ) -> None:
        self._catch_up = catch_up
        self._max_late_s = max_late_s
        self.period = period
        self._clock = clock
        self._anchor: float | None = None
        self._k = 0
        self.reanchors = 0

    def nominal(self) -> float:
        """Nominal start of the current tick."""
        now = self._clock()
        if self._anchor is None:
            self._anchor = now
        elif now - (self._anchor + self._k * self.period) > self.period:
            self._reanchor(now, now - (self._anchor + self._k * self.period))
        return self._anchor + self._k * self.period

    def advance(self) -> float:
        """End the current tick; return the seconds to sleep before the next."""
        now = self._clock()
        if self._anchor is None:
            self._anchor = now
        deadline = self._anchor + (self._k + 1) * self.period
        if now - deadline > self.period:
            self._reanchor(now, now - deadline)
            return 0.0
        if not self._catch_up and now > deadline:
            # No streamed grid to honour: start the next tick now rather than
            # shortening it, so arm commands are never packed closer than the
            # tick's own work -- the per-tick safety clamp assumes a full period.
            self._anchor, self._k = now, 0
            return 0.0
        self._k += 1
        return max(0.0, deadline - now)

    def _reanchor(self, now: float, late_by: float) -> None:
        if late_by > self._max_late_s:
            raise RuntimeError(
                f"control loop ran {late_by:.2f}s late (max {self._max_late_s:.2f}s, "
                "2 x rpc_timeout_s): the process was frozen or starved; stopping "
                "rather than resuming from a stale chunk"
            )
        LOGGER.warning(
            "tick overran its slot by %.4fs (more than one %.4fs period); re-anchoring "
            "the tick schedule rather than replaying the missed ticks as a burst",
            late_by,
            self.period,
        )
        self._anchor, self._k = now, 0
        self.reanchors += 1

    def restart(self) -> None:
        """Forget the grid after a deliberate wait (a chunk landing); the next
        tick anchors at now. Not an overrun, so not counted in `reanchors`."""
        self._anchor, self._k = None, 0


class VLAController(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "vla"), "controller")

    def __init__(self, name: str):
        super().__init__(name)
        self._cfg: ControllerConfig | None = None
        # As parsed, before start-time wiring; every run resolves from this.
        self._parsed_cfg: ControllerConfig | None = None
        self._deps: Mapping[str, Any] = {}
        self._state = "idle"
        self._last_error: str | None = None
        self._task: asyncio.Task | None = None
        self._instruction = self._new_instruction()
        # Set while the loop runs, which is when subtasks are refreshed.
        self._builder: ObservationBuilder | None = None
        self._refresh: asyncio.Task | None = None
        self._safety: SafetyLayer | None = None
        self._specs: dict[str, Any] | None = None
        # (round_trip_s, server_s | None, compute_s | None) per inference, most
        # recent 50; None where an older policy module does not report it.
        self._timings: deque[tuple[float, float | None, float | None]] = deque(maxlen=50)
        self._seq = 0
        # The last 3000 ticks (100 s at 30 fps, 30 s at 100 fps): (nominal_t, sample_t,
        # commanded, measured, clamped). nominal_t is the tick's scheduled start;
        # sample_t is the buffer time its target was sampled at, the instant it is
        # due at the arm (nominal_t + 2/fps streamed, + 1/fps setpoint, unless the
        # tick re-anchored between the two reads). `measured` is read before
        # `commanded` is sent, so line up measured[i+1] against commanded[i]. Joint
        # space only: delta-ee records nothing. send_t is the clock just before the
        # target is handed to the arm (queued, under stream); send_t - nominal_t is
        # the reads' share of the tick, and on a stream's first row, how late the
        # driver's clock is anchored against the stamps. Every value is already in
        # hand in _command_joints, so recording costs no RPC. Dumped by the `trace`
        # DoCommand (tools/dump_trace.py).
        self._trace: deque[tuple[float, float, list[float], list[float], bool, float]] = deque(
            maxlen=3000
        )
        self._measured_fps = 0.0
        self._starved_ticks = 0
        self._obs_gaps: list[float] = []
        self._schedule: TickSchedule | None = None
        self._buffer: ReferenceBuffer | None = None
        self._inference: InferenceLoop | None = None
        self._stop_task: asyncio.Task | None = None
        # `stop` commands (and close()) still running, and how many there have
        # ever been: see _refuse_start_over_a_stop. Not reset by reconfigure.
        self._stops_running = 0
        self._stops_asked = 0
        self._limbs: Limbs | JointLimbs | None = None
        # (sample_t, value) for the gripper channel, written once the arm
        # reaches that row's time; see _write_gripper.
        self._gripper_queue: deque[tuple[float, float]] = deque()
        # Sends due gripper values in the background; see _flush_gripper.
        self._gripper_writer: GripperWriter | None = None
        self._stream: ArmStream | None = None
        self._stream_points_sent = 0
        # Every pacing and scheduling decision reads this, so the smoothness
        # harness can run the real loop on a virtual clock (tests/smoothness.py).
        # Set it before start: the buffer, the inference loop and the tick
        # schedule all read it.
        self._clock = time.perf_counter

    def _new_instruction(self) -> Instruction:
        return Instruction(clock=lambda: self._clock())

    @classmethod
    def new(cls, config: ServiceConfig, dependencies: Mapping[Any, ResourceBase]) -> Self:
        svc = cls(config.name)
        svc.reconfigure(config, dependencies)
        return svc

    @classmethod
    def validate_config(cls, config: ServiceConfig) -> tuple[Sequence[str], Sequence[str]]:
        cfg = ControllerConfig.parse(struct_to_dict(config.attributes))
        return cfg.dependencies(), []

    def reconfigure(self, config: ServiceConfig, dependencies) -> None:
        """Rebuild from config. Never auto-resumes motion after a config change."""
        was_running = self._task is not None and not self._task.done()
        # Capture the arm currently in motion before rebinding _cfg/_deps below,
        # or the scheduled stop would target the *new* arm.
        old_arm = self._deps.get(self._cfg.arm) if (was_running and self._cfg) else None
        # Likewise the open stream: cancelling the loop does not close it, and
        # the reset below drops the last reference to it.
        old_stream = self._stream if was_running else None
        old_limbs = self._limbs if was_running else None
        self._stop_loop_sync()
        self._drop_gripper_writes()
        if old_limbs is not None:
            self._stop_task = asyncio.create_task(old_limbs.stop())
        elif old_arm is not None:
            # reconfigure is sync, so the stop is scheduled rather than awaited.
            # Cancelling the loop alone leaves the arm executing its last
            # command. Keep a reference: CPython may otherwise garbage-collect
            # a bare task handle before it ever runs.
            self._stop_task = asyncio.create_task(
                self._halt(old_arm, old_stream, self._cfg.rpc_timeout_s)
            )

        self._cfg = self._parsed_cfg = ControllerConfig.parse(struct_to_dict(config.attributes))
        self._deps = {self._key(k): v for k, v in dependencies.items()}
        self._specs = None
        self._buffer = None
        self._inference = None
        self._stream = None
        self._stream_points_sent = 0
        self._limbs = None
        self._safety = None
        self._timings.clear()
        self._seq = 0
        self._trace.clear()
        self._measured_fps = 0.0
        self._starved_ticks = 0
        self._obs_gaps = []
        self._schedule = None
        self._instruction = self._new_instruction()
        self._state = "idle"
        self._last_error = None
        self._log_velocity_budget()

    def _log_velocity_budget(self) -> None:
        if self._cfg.action_space in (DELTA_EE, EE_POSE):
            self._log_cartesian_budget()
            return
        s = self._cfg.safety
        if s.max_vel_degs_per_sec is not None:
            LOGGER.info(
                "safety: max_vel_degs_per_sec=%.4f deg/s at fps=%.4f implies a per-tick "
                "budget of max_joint_delta_degs=%.6f deg",
                s.max_vel_degs_per_sec,
                self._cfg.fps,
                s.max_joint_delta_degs,
            )
        else:
            LOGGER.info(
                "safety: max_joint_delta_degs=%.6f deg per tick at fps=%.4f "
                "(no max_vel_degs_per_sec configured)",
                s.max_joint_delta_degs,
                self._cfg.fps,
            )
        ticks_ahead = self._sample_lead_s() * self._cfg.fps
        if ticks_ahead != 1.0:
            LOGGER.info(
                "safety: targets are sampled %.3f ticks ahead under arm_write=%s, so the "
                "delta clamp allows %.6f deg against the measured position",
                ticks_ahead,
                self._cfg.arm_write,
                s.max_joint_delta_degs * ticks_ahead,
            )

    def _log_cartesian_budget(self) -> None:
        """The delta-EE half of the same disclosure.

        Logged in both directions -- the configured ceiling and the tool speed
        it implies -- because `move_to_position` accepts no speed argument, so
        the per-tick clamp times fps is the only speed limit there is, and an
        operator has no other place to read it off.
        """
        s = self._cfg.safety
        fps = self._cfg.fps
        LOGGER.info(
            "safety: max_tcp_delta_mm=%.6f mm and max_tcp_rot_delta_rads=%.6f rad per tick "
            "at fps=%.4f, implying at most %.4f mm/s of tool travel and %.4f rad/s of tool "
            "rotation (%s); joint limits on this path are enforced by the arm driver's IK, "
            "not by this service",
            s.max_tcp_delta_mm,
            s.max_tcp_rot_delta_rads,
            fps,
            s.max_tcp_delta_mm * fps,
            s.max_tcp_rot_delta_rads * fps,
            "derived from the configured velocities"
            if (s.max_tcp_vel_mms_per_sec is not None or s.max_tcp_rot_vel_rads_per_sec is not None)
            else "no max_tcp_vel_mms_per_sec / max_tcp_rot_vel_rads_per_sec configured",
        )

    @staticmethod
    def _key(dep_key: Any) -> str:
        return getattr(dep_key, "name", str(dep_key))

    def _resource(self, name: str) -> Any:
        if name not in self._deps:
            raise RuntimeError(f"dependency {name!r} was not resolved")
        return self._deps[name]

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs):
        name = command.get("command")
        if name == "start":
            return await self._start(command)
        if name == "stop":
            await self._stop()
            return {"ok": True}
        if name == "set_instruction":
            return self._set_instruction(command)
        if name == "resume_self_driven":
            return self._resume_self_driven()
        if name == "status":
            return self._status()
        if name == "trace":
            return self._trace_dump()
        raise ValueError(f"unknown command {name!r}")

    def _timing_status(self) -> dict[str, float | None]:
        """Means over recent inferences. Transport is the round trip minus the
        policy's own time; unknown (None) for a policy that does not report it."""

        def mean(values) -> float | None:
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None

        return {
            "round_trip_s": mean(r for r, _, _ in self._timings),
            "server_s": mean(s for _, s, _ in self._timings),
            "compute_s": mean(c for _, _, c in self._timings),
            "transport_s": mean(r - s for r, s, _ in self._timings if s is not None),
        }

    def _trace_dump(self) -> dict[str, Any]:
        rows = list(self._trace)
        return {
            "fps": self._cfg.fps if self._cfg else 0.0,
            "nominal_t": [r[0] for r in rows],
            "sample_t": [r[1] for r in rows],
            "commanded": [r[2] for r in rows],
            "measured": [r[3] for r in rows],
            "clamped": [r[4] for r in rows],
            "send_t": [r[5] for r in rows],
        }

    def _status(self) -> dict[str, Any]:
        inf, buf = self._inference, self._buffer
        return {
            "state": self._state,
            # Observation-to-landing, recent mean: what the trigger plans around.
            "avg_latency_s": float(np.mean(inf.latencies)) if inf and inf.latencies else 0.0,
            "expected_latency_s": inf.expected_latency if inf else 0.0,
            # "overlap" fires on buffer time; "sequential" waits for the plan to run
            # out and observes at rest, because latency is too close to the chunk.
            "regime": inf.regime if inf else "",
            "rebases": buf.rebases if buf else 0,
            "skipped_rows": buf.skipped_rows if buf else 0,
            "timing": self._timing_status(),
            "measured_fps": self._measured_fps,
            "clamp_counts": dict(self._safety.clamp_counts) if self._safety else {},
            # Ticks lost waiting for a chunk to land after the plan ran out (the
            # very first fill is not counted). Cumulative, like clamp_counts, so
            # an operator can see the loop quietly stalling without reading logs.
            "starved_ticks": self._starved_ticks,
            # Last observation burst's t_obs gaps (empty when n_obs_steps is 1).
            "obs_gaps_s": list(self._obs_gaps),
            # Ticks that ran more than a period late and re-anchored the schedule,
            # resuming from now instead of replaying them as a burst.
            "reanchors": self._schedule.reanchors if self._schedule else 0,
            "arm_write": self._cfg.arm_write if self._cfg else "",
            "stream_interp": self._cfg.stream_interp if self._cfg else "",
            # Live while the stream is open; the final total after it closes.
            "stream_points_sent": (
                self._limbs.points_sent if isinstance(self._limbs, JointLimbs)
                else self._stream.points_sent if self._stream is not None else self._stream_points_sent
            ),
            "last_error": self._last_error or "",
            "goal": self._instruction.goal,
            "instruction": self._instruction.text,
            "instruction_source": self._instruction.source,
            "instruction_age_s": self._instruction.age_s(),
            "self_driven": self._instruction.self_driven,
            "subtask_failures": self._instruction.failures,
        }

    def _refuse_start_over_a_stop(self, stops_asked: int) -> None:
        """A stop goes on stopping the arm and writing the state after the loop
        task is done, and it outranks any start sent before it returned."""
        if self._stops_running or self._stops_asked != stops_asked:
            raise RuntimeError("start: a stop is in progress; try again once it returns")

    async def _start(self, command: Mapping[str, Any]) -> dict[str, Any]:
        stops_asked = self._stops_asked
        self._refuse_start_over_a_stop(stops_asked)
        # A reconfigure schedules the old run's halt without awaiting it; an
        # arm.stop landing after this start's first move would kill it.
        if self._stop_task is not None and not self._stop_task.done():
            wait_s = _CLOSE_TIMEOUT_S + self._cfg.rpc_timeout_s + 1.0
            try:
                await asyncio.wait_for(asyncio.shield(self._stop_task), wait_s)
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"previous halt still pending after {wait_s:.1f}s; refusing to start"
                ) from None
        # Again: a stop may have arrived during that wait. No await from here
        # to create_task, so none can arrive unseen.
        self._refuse_start_over_a_stop(stops_asked)
        if self._task and not self._task.done():
            raise RuntimeError("already running")
        assert self._cfg is not None
        goal = command.get("task") or self._cfg.task
        if not goal:
            raise ValueError("no task instruction: pass 'task' or configure a default")
        self._instruction.begin(goal, as_bool(command.get("self_driven", False), "self_driven"))
        self._last_error = None
        # A restart must not report the *previous* run's telemetry as live:
        # without this, status would show yesterday's measured_fps/
        # avg_latency_s/clamp_counts as if they belonged to a run that
        # hasn't produced a single tick yet.
        self._specs = None
        self._buffer = None
        self._inference = None
        self._stream = None
        self._stream_points_sent = 0
        self._limbs = None
        self._safety = None
        self._timings.clear()
        self._seq = 0
        self._trace.clear()
        self._measured_fps = 0.0
        self._starved_ticks = 0
        self._obs_gaps = []
        self._schedule = None
        self._drop_gripper_writes()
        self._state = "waiting_for_policy"
        # Ack immediately: waiting out policy_ready_timeout_s inline would
        # exceed the deadline most DoCommand callers use, so the "still
        # loading" error would never reach anyone.
        self._task = asyncio.create_task(self._run())
        return {"ok": True}

    def _require_run(self, name: str) -> None:
        # A run being stopped or halted by an error still has a task for a moment.
        if (
            self._task is None
            or self._task.done()
            or self._instruction.ended
            or self._state not in ("waiting_for_policy", "running")
        ):
            raise RuntimeError(f"{name}: nothing is running")

    def _set_instruction(self, command: Mapping[str, Any]) -> dict[str, Any]:
        self._require_run("set_instruction")
        text = command.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("set_instruction needs 'text', a non-blank string")
        self._instruction.command(text.strip())
        self._cancel_refresh()
        return {"ok": True}

    def _resume_self_driven(self) -> dict[str, Any]:
        self._require_run("resume_self_driven")
        if not self._instruction.started_self_driven:
            raise RuntimeError("resume_self_driven: this run was not started with self_driven")
        self._instruction.resume()
        self._restart_refresh(0.0)
        return {"ok": True}

    async def _stop(self) -> None:
        self._stops_asked += 1
        self._stops_running += 1
        try:
            await self._stop_run()
        finally:  # however it ends, a raise or a cancel included
            self._stops_running -= 1

    async def _stop_run(self) -> None:
        # "stopped" is a distinct state from "idle": it means a run was
        # actually halted by this command, not merely that none was ever
        # started (or already halted). Capture that before awaiting the
        # task below, which can itself let a concurrent state change (e.g.
        # a failure landing on "error") run first.
        was_active = self._state in ("waiting_for_policy", "running")
        self._stop_loop_sync()
        self._drop_gripper_writes()
        if self._task:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001
                # _run() already handles its own exceptions internally
                # (transitioning to state="error"); this is defense in depth
                # so _stop() itself never raises.
                LOGGER.exception("loop task raised while stopping")
        if self._inference is not None:
            # Normally a no-op: _run's `finally` already closed the inference
            # loop, cancelling a request poll() fired that was not on the loop
            # task's call stack. Kept as a backstop, and only after the loop
            # task is done: close() must never race a `wait()` still blocked
            # on that request.
            await self._inference.close()
        stream = self._stream
        if stream is not None:
            # Half-close so the driver waits for motion to stop; cancelling the
            # loop task alone does not tear the stream down.
            await stream.close()
            # An overlapping stop or a reconfigure may have dropped it meanwhile.
            if self._stream is stream:
                self._stream_points_sent = stream.points_sent
                self._stream = None
        # Dropped with the loop: a stale change must not fire after the stop.
        self._drop_gripper_writes()
        await self._safe_stop_arm()
        if was_active and self._state != "error":
            self._state = "stopped"

    def _stop_loop_sync(self) -> None:
        self._cancel_refresh()
        self._instruction.end()
        if self._task and not self._task.done():
            self._task.cancel()

    @staticmethod
    async def _stop_arm(arm: Any, timeout_s: float) -> None:
        if arm is None:
            return
        try:
            await _bounded(arm.stop(), timeout_s, "arm.stop")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("failed to stop arm: %s", exc)

    @classmethod
    async def _halt(cls, arm: Any, stream: ArmStream | None, timeout_s: float) -> None:
        # Half-close first, as _stop does, so the driver ends the trajectory
        # before the arm is told to stop.
        if stream is not None:
            await stream.close()
        await cls._stop_arm(arm, timeout_s)

    async def _safe_stop_arm(self) -> None:
        if not self._cfg:
            return
        if self._limbs is not None:
            await self._limbs.stop()
            return
        await self._stop_arm(self._deps.get(self._cfg.arm), self._cfg.rpc_timeout_s)

    async def _await_policy(self) -> dict[str, Any]:
        cfg = self._cfg
        policy = self._resource(cfg.policy_service)
        deadline = time.monotonic() + cfg.policy_ready_timeout_s
        delay = 0.05
        while True:
            try:
                status = await _bounded(
                    policy.do_command({"command": "status"}),
                    _POLICY_STATUS_TIMEOUT_S,
                    "policy status",
                )
            except TimeoutError:
                # A busy policy server: not ready yet, keep polling to the deadline.
                status = {}
            state = status.get("state")
            if state == "ready":
                return await _bounded(
                    policy.do_command({"command": "specs"}), _POLICY_STATUS_TIMEOUT_S, "policy specs"
                )
            if state == "failed":
                raise RuntimeError(f"policy failed to load: {status.get('error')}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"policy not ready after {cfg.policy_ready_timeout_s}s")
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, 5.0)

    def _blend_dims(self, specs: dict[str, Any], gripper: GripperAdapter) -> int:
        """How many leading action columns the buffer interpolates and crossfades.

        The gripper channel, when there is one, is always the last action
        column -- `_command_joints` appends it after the driven joints and
        reads it back as `safe[-1]`, `arm_joint` included -- and must take the
        new value outright. Every delta-EE column is a continuous delta.
        """
        if self._cfg.action_space == EE_POSE:
            return POSE_DIM * len(self._cfg.limbs)
        if self._cfg.limbs and self._cfg.action_space == JOINTS:
            # interleaved grips are 0-1 and interpolate with the joints
            return int(specs["action_dim"])
        if self._cfg.action_space == DELTA_EE:
            return DELTA_EE_ACTION_DIM
        return int(specs["action_dim"]) - (1 if gripper.in_state else 0)

    def _sample_lead_s(self) -> float:
        """How far past a tick's nominal start its target is sampled.

        It is the instant the target is due at the arm: a setpoint is reached
        within the tick; ArmStream stamps a tick's final point nominal + lead +
        n*step = nominal + 2/fps. A streamed point is written at its stamp, so
        stream_lead_s samples further ahead for the servo to respond in; the
        stamps are unchanged.
        """
        cfg = self._cfg
        if cfg.arm_write == "stream":
            return 2.0 / cfg.fps + cfg.stream_lead_s
        return 1.0 / cfg.fps

    def _build_safety(self, gripper: GripperAdapter) -> SafetyLayer | CartesianSafetyLayer:
        s = self._cfg.safety
        if self._cfg.action_space in (DELTA_EE, EE_POSE):
            return CartesianSafetyLayer(s)
        # The delta clamp measures a target against where the arm is now, and
        # the target is sampled _sample_lead_s() ahead. max_joint_delta_degs is
        # a per-tick budget (max_vel / fps), so scale it by that many ticks, or
        # under stream max_vel_degs_per_sec would cap motion at a third of itself.
        ticks_ahead = self._sample_lead_s() * self._cfg.fps
        s = dataclasses.replace(s, max_joint_delta_degs=s.max_joint_delta_degs * ticks_ahead)
        return SafetyLayer(s, gripper_in_degrees=not gripper.has_normalized_tail and not self._cfg.limbs)

    def _check_joint_limbs(self, specs: dict[str, Any], limbs: JointLimbs) -> None:
        limbs.check_limits()
        width = limbs.width
        action_dim, state_dim = int(specs["action_dim"]), specs.get("state_dim")
        if action_dim != width or state_dim is None or int(state_dim) != width:
            raise RuntimeError(
                f"joints limbs need a policy whose state and action are {width} dimensions "
                f"({' + '.join(f'{n}+1' for n in limbs.joint_counts)}); the policy declares "
                f"action_dim={action_dim}, state_dim={state_dim!r}"
            )
        names = specs.get("state_names")
        if names:
            got = [str(n).split(".", 1)[0] for n in names]
            if got != limbs.components:
                raise RuntimeError(
                    f"the checkpoint's state is laid out as {got}, but the limbs give {limbs.components}: "
                    "order limbs as the arms were passed to training (--arms), each gripper with its arm"
                )
        else:
            LOGGER.warning(
                "the checkpoint declares no state_names, so the limb order cannot be checked: "
                "limbs must be in the order the arms were passed to training (--arms)"
            )

    def _check_action_dim(self, specs: dict[str, Any], gripper: GripperAdapter) -> None:
        cfg = self._cfg
        if cfg.action_space == EE_POSE:
            width = (POSE_DIM + 1) * len(cfg.limbs)
            action_dim, state_dim = int(specs["action_dim"]), specs.get("state_dim")
            if action_dim != width or state_dim is None or int(state_dim) != width:
                raise RuntimeError(
                    f'action_space="ee-pose" with {len(cfg.limbs)} limb(s) needs a policy whose state and '
                    f"action are {width} dimensions ({POSE_DIM} pose + 1 grip per limb); the policy declares "
                    f"action_dim={action_dim}, state_dim={state_dim!r}"
                )
            return
        if cfg.action_space == DELTA_EE:
            self._check_delta_ee_dims(specs)
            return
        expected_dim = len(cfg.state_joint_indices) + (1 if gripper.in_state else 0)
        actual_dim = int(specs["action_dim"])
        if actual_dim == expected_dim:
            return
        if not gripper.in_state and actual_dim == expected_dim + 1:
            # A specific, named case of the mismatch below: the checkpoint's
            # extra dimension is exactly one channel, and gripper.type="none"
            # means there is nowhere configured for it to go. Calling this
            # out by name beats leaving an operator to reverse-engineer it
            # from a bare "expected 5, got 6".
            raise RuntimeError(
                f"the checkpoint emits a gripper channel (action_dim={actual_dim}, "
                f"configured joints={len(cfg.state_joint_indices)}) but gripper.type "
                '="none"; configure a gripper adapter (gripper.type) to receive it'
            )
        raise RuntimeError(
            f"action_dim mismatch: policy emits {actual_dim} dimensions but config "
            f"describes {expected_dim} ({len(cfg.state_joint_indices)} joints + "
            f"{'1 gripper' if gripper.in_state else 'no gripper'})"
        )

    @staticmethod
    def _check_delta_ee_dims(specs: dict[str, Any]) -> None:
        """Refuse a checkpoint whose vectors are not the delta-EE layout.

        Both widths are fixed by the dataset contract rather than by config,
        so this is a straight equality check and not the negotiation
        `_check_action_dim` performs for joints. It earns its place because
        every downstream mistake it prevents is silent: a 7-dim action would
        have its extra channel dropped by `state_compose`'s slicing, and a
        state of the wrong width would be Gram-Schmidt'd out of whatever six
        numbers happened to land in `state[3:9]` -- both produce arm motion.

        `state_dim` is `None` for a checkpoint that declares no
        `observation.state` feature at all, which cannot be a delta-EE
        checkpoint; it is reported as the mismatch it is rather than skipped.
        """
        action_dim = int(specs["action_dim"])
        if action_dim != DELTA_EE_ACTION_DIM:
            raise RuntimeError(
                f"action_dim mismatch: action_space={DELTA_EE!r} needs a checkpoint emitting "
                f"{DELTA_EE_ACTION_DIM} dimensions [dx, dy, dz, drx, dry, drz], but the policy "
                f"emits {action_dim}"
            )
        state_dim = specs.get("state_dim")
        if state_dim is None or int(state_dim) != DELTA_EE_STATE_DIM:
            raise RuntimeError(
                f"state_dim mismatch: action_space={DELTA_EE!r} needs a checkpoint whose "
                f"observation.state is {DELTA_EE_STATE_DIM} dimensions "
                "[x, y, z, r00, r01, r02, r10, r11, r12], but the policy declares "
                f"{state_dim!r}"
            )

    def _check_joint_indices(self, measured: list[float], gripper: GripperAdapter) -> None:
        """Refuse before any motion if config references a joint the arm
        does not have.

        `state_joint_indices` and `gripper.joint_index` are only checked for
        `>= 0` at config-parse time -- config parsing has no access to the
        arm, so it cannot know how many joints it actually has. This is the
        first point in the lifecycle that does.
        """
        cfg = self._cfg
        n = len(measured)
        bad = sorted({i for i in cfg.state_joint_indices if i >= n})
        if bad:
            raise RuntimeError(
                f"state_joint_indices {bad} exceed the arm's {n} joints "
                f"(arm reports joints 0..{n - 1})"
            )
        if gripper.arm_joint_index is not None and gripper.arm_joint_index >= n:
            raise RuntimeError(
                f"gripper.joint_index {gripper.arm_joint_index} exceeds the arm's "
                f"{n} joints (arm reports joints 0..{n - 1})"
            )

    async def _preflight_gripper(self, gripper: GripperAdapter) -> None:
        """Probe the gripper before any arm motion, so a driver that cannot
        be read or written fails here rather than on the first real tick,
        after the arm has already been commanded once -- the
        refuse-before-motion discipline every other `_run()` check keeps.

        Reads the gripper's own current value and writes it straight back: a
        usually a no-op for `DoCommandGripper` --
        but not always, since its `read()` clamps to [0, 1], so a driver
        resting outside its configured endpoints reads as an endpoint rather
        than its true position (an so-101 resting at 98% with open_value=95
        reads 0.0, and writing that back commands 95, a real ~3% aperture
        move). `arm_joint`/`none` have no separate component to probe.
        """
        if not gripper.has_normalized_tail:
            return
        rpc_s = self._cfg.rpc_timeout_s
        value = await _bounded(gripper.read(), rpc_s, "gripper read")
        await _bounded(gripper.write(value), rpc_s, "gripper write")

    @staticmethod
    def _consumed_image_size(specs: dict[str, Any]) -> tuple[int, int] | None:
        """(height, width) from `specs.preprocess_image_size`, or None.

        Absent for a policy service older than the field, and null for a
        checkpoint whose policy does no resize of its own. Both mean the
        same thing here: fall back to the declared shape.
        """
        raw = specs.get("preprocess_image_size")
        if not raw:
            return None
        return (int(raw[0]), int(raw[1]))

    def _image_sizes(self, specs: dict[str, Any]) -> dict[str, tuple[int, int]]:
        cfg = self._cfg
        # int() is mandatory, not defensive. specs arrives via
        # GenericClient.do_command -> struct_to_dict, and protobuf Struct
        # stores every number as a double, so [3, 224, 224] comes back as
        # [3.0, 224.0, 224.0]. PIL's resize() raises "TypeError: integer
        # argument expected, got float" on a bare float.
        declared = {
            key: (int(specs["input_features"][key][1]), int(specs["input_features"][key][2]))
            for key in specs["image_feature_keys"]
        }
        # The declared shape is what the checkpoint *claims*; a fine-tune
        # inherits its base model's claim verbatim regardless of the
        # resolution it was actually trained on. When the policy reports the
        # size its own preprocessing consumes, that is the one training
        # really used -- resizing to the declared shape first would resample
        # twice and discard detail the policy is about to ask for anyway.
        consumed = self._consumed_image_size(specs)
        sizes = {key: consumed for key in declared} if consumed else declared
        for key, shape in declared.items():
            if consumed and shape != consumed:
                LOGGER.info(
                    "feeding %r at %dx%d (the size the policy's own preprocessing "
                    "consumes) rather than the %dx%d it declares in input_features",
                    key,
                    consumed[0],
                    consumed[1],
                    shape[0],
                    shape[1],
                )
        missing = set(sizes) - set(cfg.cameras)
        if missing:
            raise RuntimeError(
                f"the policy expects camera feature(s) {sorted(missing)} that are not "
                f"mapped in `cameras` (configured: {sorted(cfg.cameras)})"
            )
        return sizes

    @staticmethod
    def _resolve_wiring(
        cfg: ControllerConfig, specs: dict[str, Any], gripper: GripperAdapter
    ) -> ControllerConfig:
        """Fill what the operator left unset from the policy's specs (vla.controller.wiring)."""
        trained_fps = specs.get("fps")
        if trained_fps and abs(float(trained_fps) - cfg.fps) > 1e-6:
            LOGGER.warning(
                "policy was trained at %g fps; controller runs at %g fps (not overridden)",
                float(trained_fps),
                cfg.fps,
            )
        changes: dict[str, Any] = {}
        if cfg.cameras_inferred:
            changes["cameras"] = resolve_cameras(
                list(specs["image_feature_keys"]), list(cfg.cameras)
            )
        if cfg.action_space not in (DELTA_EE, EE_POSE) and not cfg.limbs and not cfg.state_joint_indices:
            indices = resolve_state_indices(
                specs.get("state_names"),
                arm=cfg.arm,
                gripper_name=gripper.dependency_name if gripper.has_normalized_tail else None,
                arm_joint_index=gripper.arm_joint_index,
            )
            if cfg.safety.joint_limits_degs is not None:
                check_joint_limits_len(
                    cfg.safety.joint_limits_degs, len(indices), cfg.gripper.get("type", "none")
                )
            changes["state_joint_indices"] = indices
        return dataclasses.replace(cfg, **changes) if changes else cfg

    async def _run(self) -> None:
        # Drop the last run's resolved wiring: a start that fails to resolve must not show it.
        cfg = self._cfg = self._parsed_cfg
        instruction = self._instruction  # reconfigure replaces it
        # The loop failed on its own, not as the way a stop's cancel surfaced.
        loop_failed = False
        try:
            specs = await self._await_policy()
            self._specs = dict(specs)
            if self._instruction.started_self_driven and not specs.get("supports_subtasks"):
                raise RuntimeError("self_driven: the policy cannot generate subtasks")

            ee_pose = cfg.action_space == EE_POSE
            joint_limbs = cfg.action_space == JOINTS and bool(cfg.limbs)
            arm = None
            if ee_pose:
                gripper = NoGripper()
                self._gripper_writer = None
                cfg = self._cfg = self._resolve_wiring(self._parsed_cfg, specs, gripper)
                self._check_action_dim(specs, gripper)
                image_sizes = self._image_sizes(specs)
                # The same object Limbs counts clamps on: status.clamp_counts reads self._safety.
                self._safety = self._build_safety(gripper)
                adapters = [make_gripper_adapter(l.gripper, self._deps) for l in cfg.limbs]
                limbs = self._limbs = Limbs(
                    cfg.limbs,
                    motion=self._resource(cfg.motion),
                    motion_name=cfg.motion,
                    arms={l.arm: self._resource(l.arm) for l in cfg.limbs},
                    grippers=adapters,
                    safety=self._safety,
                    start_limit_mm=cfg.safety.max_start_delta_mm,
                    lead_limit_mm=cfg.safety.max_lead_mm,
                    rpc_timeout_s=cfg.rpc_timeout_s,
                )
                try:
                    await limbs.read_state()  # refuse before motion if a pose or grip cannot be read
                except Exception as exc:
                    self._limbs = None  # nothing was started; there is nothing to stop
                    raise RuntimeError(f'action_space="ee-pose" could not read the limbs: {exc}') from exc
                for adapter in adapters:
                    await self._preflight_gripper(adapter)
            elif joint_limbs:
                gripper = NoGripper()
                self._gripper_writer = None
                cfg = self._cfg = self._resolve_wiring(self._parsed_cfg, specs, gripper)
                image_sizes = self._image_sizes(specs)
                # JointLimbs counts clamps on this one layer: status.clamp_counts reads it.
                self._safety = self._build_safety(gripper)
                adapters = [make_gripper_adapter(l.gripper, self._deps) for l in cfg.limbs]
                limbs = JointLimbs(
                    cfg.limbs,
                    arms={l.arm: self._resource(l.arm) for l in cfg.limbs},
                    grippers=adapters,
                    safety=self._safety,
                    rpc_timeout_s=cfg.rpc_timeout_s,
                    arm_move_extra=cfg.arm_move_extra,
                    stream=(
                        {"fps": cfg.fps, "stream_hz": cfg.stream_hz, "interp": cfg.stream_interp}
                        if cfg.arm_write == "stream" else None
                    ),
                )
                try:
                    await limbs.read_state()  # refuse before motion if an arm or grip cannot be read
                except Exception as exc:
                    raise RuntimeError(f"joints limbs could not read the arms: {exc}") from exc
                self._check_joint_limbs(specs, limbs)
                self._limbs = limbs
                for adapter in adapters:
                    await self._preflight_gripper(adapter)
            else:
                gripper = make_gripper_adapter(cfg.gripper, self._deps)
                cfg = self._cfg = self._resolve_wiring(self._parsed_cfg, specs, gripper)
                self._gripper_writer = GripperWriter(gripper, cfg.rpc_timeout_s)
                self._check_action_dim(specs, gripper)
                image_sizes = self._image_sizes(specs)

                arm = self._resource(cfg.arm)
                if cfg.action_space == DELTA_EE:
                    # The delta-EE equivalent of the joint-index check below:
                    # refuse before any motion if the arm cannot supply the one
                    # reading this action space is built on. A driver that does
                    # not implement `get_end_position` (or returns something that
                    # is not a Pose) must fail here, not on the first tick after
                    # the loop has already reported "running".
                    await self._check_end_position(arm)
                else:
                    measured = list((await arm.get_joint_positions()).values)
                    self._check_joint_indices(measured, gripper)
                await self._preflight_gripper(gripper)

                if cfg.arm_write == "stream":
                    # `measured` is bound: config rejects "stream" with delta-ee. start()
                    # sends nothing; a driver without the RPC fails on tick one's check().
                    self._stream = ArmStream(
                        arm,
                        fps=cfg.fps,
                        stream_hz=cfg.stream_hz,
                        extra=dict(cfg.arm_move_extra),
                        interp=cfg.stream_interp,
                    )
                    await self._stream.start(measured)

            # Only cameras the policy actually asked for: a camera configured
            # but not among specs.image_feature_keys must never be read or
            # sent -- it has no entry in image_sizes, so ObservationBuilder
            # would fail trying to resize/encode it for a resolution nothing
            # declared, for a feed the policy never asked to see.
            n_obs = int(specs.get("n_obs_steps", 1))
            if n_obs < 1:
                raise ValueError(f"policy specs report n_obs_steps={n_obs}; it must be >= 1")
            builder = ObservationBuilder(
                clock=self._clock,
                cameras={key: self._resource(cfg.cameras[key]) for key in image_sizes},
                arm=arm,
                gripper=gripper,
                state_joint_indices=cfg.state_joint_indices,
                state_units=cfg.state_units,
                image_sizes=image_sizes,
                image_encoding=cfg.image_encoding,
                jpeg_quality=cfg.jpeg_quality,
                image_fit=cfg.image_fit,
                action_space=cfg.action_space,
                duration_warn_s=cfg.duration_warn_s,
                stale_frame_warn_s=cfg.stale_frame_warn_s,
                n_obs_steps=n_obs,
                fps=cfg.fps,
                state_reader=self._limbs.read_state if self._limbs is not None else None,
            )
            if not ee_pose and not joint_limbs:
                self._safety = self._build_safety(gripper)
            self._buffer = ReferenceBuffer(
                cfg.fps,
                blend_s=cfg.blend_s,
                interp_cols=self._blend_dims(specs, gripper),
                consume=cfg.action_space == DELTA_EE,
                smooth_rows=cfg.smooth_rows,
            )
            inference = self._inference = InferenceLoop(
                lambda: self._infer(builder),
                self._buffer,
                chunk_s=int(specs["n_action_steps"]) / cfg.fps,
                blend_s=cfg.blend_s,
                margin_s=cfg.margin_s,
                timeout_s=cfg.inference_timeout_s,
                clock=self._clock,
                capture_s=(n_obs - 1) / cfg.fps,
            )

            await self._first_subtask(builder)

            # One full round trip before motion, its chunk discarded. The policy's
            # own warm-up feeds synthetic input straight to the model, so the
            # first real request still pays first camera frames, image encoding,
            # decode and resize, and the real task's tokenization. Landed, that
            # outlier would be the only latency sample, and it alone picks the
            # regime: a slow one runs the whole session sequential. Best effort:
            # a failure here is the first real request's to report, under the
            # loop's own stop_on_error handling.
            try:
                await asyncio.wait_for(self._infer(builder), cfg.inference_timeout_s)
            except asyncio.TimeoutError:
                LOGGER.warning(
                    "warm-up inference did not return within inference_timeout_s=%s; "
                    "starting anyway",
                    cfg.inference_timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("warm-up inference failed: %s; starting anyway", exc)
            if instruction.ended:  # stopped, but the cancel surfaced as that failure
                raise asyncio.CancelledError
            self._timings.clear()

            try:
                if ee_pose or joint_limbs:
                    await limbs.start()
                self._state = "running"
                self._builder = builder
                # The interval runs from the first prediction, so the warm-up counts
                # against it. A resume during the warm-up is owed one at once.
                self._restart_refresh(
                    0.0
                    if instruction.prediction_owed
                    else max(0.0, cfg.subtask_interval_s - instruction.age_s())
                )
                await self._loop(inference, self._buffer, gripper)
            except Exception:
                loop_failed = not instruction.ended  # asked before `finally` ends it
                raise
            finally:
                # Every way out of the loop -- a failure, a stop, a reconfigure --
                # cancels a request poll() fired, which is not on this task's call
                # stack. The local reference matters: reconfigure clears
                # self._inference before this cancelled task gets to run.
                # The refresh is not waited for: a call that sits on its cancel
                # must not hold up the arm stop.
                instruction.end()
                self._builder = None
                self._cancel_refresh()
                await inference.close()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            # A stop or reconfigure ended the run and its cancel came back as this
            # error. Whoever ended it stops the arm; state and arm are theirs now.
            if instruction.ended and not loop_failed:
                raise asyncio.CancelledError from exc
            instruction.end()
            self._state = "error"
            self._last_error = str(exc)
            LOGGER.error("controller stopped: %s", exc)
            if self._stream is not None:
                await self._stream.close()
                self._stream_points_sent = self._stream.points_sent
                self._stream = None
            self._drop_gripper_writes()
            await self._safe_stop_arm()

    @staticmethod
    def _wire_observation(obs: Observation) -> tuple[dict[str, Any], Any]:
        """`images` and `state` as `infer` and `next_subtask` both take them."""
        if obs.history:
            images = {k: [f.images[k] for f in obs.history] for k in obs.images}
            return images, [encode_vector(f.state) for f in obs.history]
        return obs.images, encode_vector(obs.state)

    async def _next_subtask(self, builder: ObservationBuilder) -> str:
        """Ask the policy for the next subtask towards the goal, within inference_timeout_s."""

        async def ask() -> Any:
            images, state = self._wire_observation(await builder.build())
            return await self._resource(self._cfg.policy_service).do_command(
                {"command": "next_subtask", "images": images, "state": state, "goal": self._instruction.goal}
            )

        out = await _bounded(ask(), self._cfg.inference_timeout_s, "next_subtask")
        text = out.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"next_subtask returned an empty or non-string text: {text!r}")
        return text

    async def _first_subtask(self, builder: ObservationBuilder) -> None:
        """Get a self-driven run its first instruction before anything moves.

        A prediction overtaken by set_instruction or resume_self_driven is
        dropped, its failure included; after a resume, ask again.
        """
        instruction = self._instruction
        while instruction.awaiting_prediction:
            token = instruction.token()
            try:
                text = await self._next_subtask(builder)
            except Exception as exc:
                if instruction.token() == token:
                    raise RuntimeError(f"first subtask prediction failed: {exc}") from exc
            else:
                instruction.accept(text, token)
        if instruction.ended:  # stopped, whatever the cancelled call raised
            raise asyncio.CancelledError

    async def _refresh_subtasks(self, builder: ObservationBuilder, delay_s: float) -> None:
        """Replace the instruction every subtask_interval_s, beside the control loop.

        Returns once a prediction is overtaken: whoever overtook it cancelled
        this task too, but that can surface as an ordinary exception.
        """
        instruction = self._instruction
        while True:
            await asyncio.sleep(delay_s)
            delay_s = self._cfg.subtask_interval_s
            token = instruction.token()
            try:
                text = await self._next_subtask(builder)
            except Exception as exc:  # noqa: BLE001
                # The arm is mid-task: keep the instruction it has rather than stop.
                if not instruction.fail(token):
                    return
                self._last_error = f"next_subtask failed: {exc}"
                LOGGER.warning("%s; keeping the instruction %r", self._last_error, instruction.text)
            else:
                if not instruction.accept(text, token):
                    return

    def _restart_refresh(self, delay_s: float) -> None:
        """Drop any refresh under way; start over if the loop is running and self-driven."""
        self._cancel_refresh()
        if self._builder is not None and self._instruction.self_driven:
            self._refresh = asyncio.create_task(self._refresh_subtasks(self._builder, delay_s))

    def _cancel_refresh(self) -> None:
        if self._refresh is not None:
            self._refresh.cancel()

    async def _infer(self, builder: ObservationBuilder) -> tuple[np.ndarray, float]:
        """One observation in, one postprocessed chunk and its t_obs out.

        The policy also returns `raw_actions` (its own action space, for RTC
        callers); this controller does not run RTC and ignores them.
        """
        obs = await builder.build()
        self._seq += 1
        self._obs_gaps = list(obs.gaps)
        images, state = self._wire_observation(obs)
        payload: dict[str, Any] = {
            "command": "infer",
            "images": images,
            "state": state,
            # Read at send time, so a change made while observing is not missed.
            "task": self._instruction.text,
            "seq": self._seq,
            "t_obs": obs.t_obs,
        }
        started = self._clock()
        out = await self._resource(self._cfg.policy_service).do_command(payload)
        self._timings.append((self._clock() - started, out.get("server_s"), out.get("compute_s")))
        return decode_matrix(out["actions"]), obs.t_obs

    def _record_tick(self, last_tick: float) -> float:
        now = self._clock()
        elapsed = now - last_tick
        if elapsed > 0:
            self._measured_fps = 1.0 / elapsed
        return now

    async def _pace(self, schedule: TickSchedule) -> None:
        delay = schedule.advance()
        if delay > 0:
            await asyncio.sleep(delay)

    async def _loop(
        self, inference: InferenceLoop, buffer: ReferenceBuffer, gripper: GripperAdapter
    ) -> None:
        cfg = self._cfg
        arm = None if cfg.limbs else self._resource(cfg.arm)
        # A tick may legitimately carry a read and a write, each bounded by
        # rpc_timeout_s; later than both together, the process itself stalled.
        schedule = self._schedule = TickSchedule(
            1.0 / cfg.fps,
            self._clock,
            catch_up=cfg.arm_write == "stream",
            max_late_s=2 * cfg.rpc_timeout_s,
        )
        lead = self._sample_lead_s()
        delta_ee = cfg.action_space == DELTA_EE
        first = True
        last_tick = self._clock()
        consecutive_failures = 0
        consecutive_rejected_moves = 0
        consecutive_read_timeouts = 0

        instruction = self._instruction
        while True:
            # viam-sdk's grpclib turns a cancel that coincides with a dropped
            # connection into an ordinary error, which a tolerated failure would
            # swallow and keep driving the arm after a stop.
            if instruction.ended:
                raise asyncio.CancelledError
            # The sample time is fixed at the top of the tick. The stream stamp
            # asks schedule.nominal() again right before the send (see
            # _command_joints): same value unless reads made the tick re-anchor.
            t = schedule.nominal() + lead
            try:
                # Before sampling: a raise here must not use up this tick's sample.
                # Reads the previous tick's last_sampled, which is fine. A
                # background failure raised here costs this tick under
                # stop_on_error=false: it is skipped like any other failure.
                inference.poll()
                if buffer.exhausted(t):
                    # Nothing to command until a chunk lands. Wait for it, then
                    # restart the tick: the sample and the stamp must use a time
                    # after the wait, or the stamp goes out past due as a burst.
                    waited_from = self._clock()
                    await self._wait_for_chunk(inference, gripper)
                    if buffer.last_sampled > -math.inf:  # not the first fill
                        self._starved_ticks += round((self._clock() - waited_from) * cfg.fps)
                    schedule.restart()
                    continue
                action = buffer.take(t) if delta_ee else buffer.sample(t)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if instruction.ended:  # a stop's cancel, surfacing as this error
                    raise asyncio.CancelledError from exc
                # Camera reads, observation assembly, the policy call itself,
                # and an inference that did not land within inference_timeout_s
                # all surface here (InferenceLoop re-raises a background
                # failure from poll()/wait()). Gated by stop_on_error:
                # by default this is fatal (stop the arm, halt); an operator
                # who opts out gets the tick skipped and the loop kept alive
                # for the next one -- never a retry counter or a backoff, just
                # the loop's ordinary next iteration. But that opt-out is
                # bounded: starvation_grace_ticks caps how many *consecutive*
                # failures are tolerated before this escalates to fatal
                # regardless of stop_on_error, so a bad deployment cannot
                # spin forever reporting "running" while every tick silently
                # fails.
                consecutive_failures += 1
                self._last_error = str(exc)
                LOGGER.error(
                    "tick failed while producing the next action (%d consecutive): %s",
                    consecutive_failures,
                    exc,
                )
                if cfg.safety.stop_on_error:
                    raise
                if consecutive_failures > cfg.starvation_grace_ticks:
                    raise RuntimeError(
                        f"{consecutive_failures} consecutive tick failures exceeded "
                        f"starvation_grace_ticks={cfg.starvation_grace_ticks}; stopping "
                        "regardless of stop_on_error"
                    ) from exc
                last_tick = self._record_tick(last_tick)
                await self._pace(schedule)
                continue

            consecutive_failures = 0

            if action is None:
                # delta-ee only: the next row is not due yet. Hold; not starved.
                last_tick = self._record_tick(last_tick)
                await self._pace(schedule)
                continue

            try:
                if self._limbs is not None:
                    nominal_t, send_t = schedule.nominal(), self._clock()
                    clamped = await self._limbs.command(action, first=first, nominal=schedule.nominal)
                    first = False
                    measured = getattr(self._limbs, "last_measured", None)  # joints limbs only
                    self._trace.append((
                        nominal_t,
                        t,
                        [float(v) for v in self._limbs.last_sent],
                        [] if measured is None else [float(v) for v in measured],
                        clamped,
                        send_t,
                    ))
                elif delta_ee:
                    if await self._command_pose(arm, action):
                        consecutive_rejected_moves = 0
                    else:
                        consecutive_rejected_moves += 1
                        if consecutive_rejected_moves > cfg.starvation_grace_ticks:
                            raise RuntimeError(
                                f"{consecutive_rejected_moves} consecutive move_to_position "
                                "refusals exceeded starvation_grace_ticks="
                                f"{cfg.starvation_grace_ticks}; stopping"
                            )
                else:
                    await self._command_joints(
                        arm, gripper, action, check_start=first, nominal=schedule.nominal, sample_t=t
                    )
                    first = False
                consecutive_read_timeouts = 0
            except _ReadTimeout as exc:
                # A read hung before anything was commanded: skip the tick, like a
                # sampling failure, and escalate only if it keeps happening.
                consecutive_read_timeouts += 1
                self._last_error = str(exc)
                LOGGER.error(
                    "tick skipped (%d consecutive): %s", consecutive_read_timeouts, exc
                )
                if consecutive_read_timeouts > cfg.starvation_grace_ticks:
                    raise RuntimeError(
                        f"{consecutive_read_timeouts} consecutive read timeouts exceeded "
                        f"starvation_grace_ticks={cfg.starvation_grace_ticks}: {exc}"
                    ) from exc
                # Due gripper values are not held through a skipped tick.
                await self._flush_gripper(gripper)

            last_tick = self._record_tick(last_tick)
            await self._pace(schedule)

    async def _command_joints(
        self,
        arm: Any,
        gripper: GripperAdapter,
        action: np.ndarray,
        *,
        check_start: bool,
        nominal: Callable[[], float],
        sample_t: float,
    ) -> None:
        """One tick of `action_space="joints"`: clamp, then write joint angles."""
        cfg = self._cfg

        # Convert the *driven joints* only. A normalized gripper channel
        # (every variant except `arm_joint`) is already 0.0-1.0 and must
        # not be scaled: under `action_units="radians"` an unconditional
        # conversion multiplies it by ~57.3, so a policy output of 0.5
        # becomes 28.6, the safety layer clamps it to 1.0, and the gripper
        # sits fully closed on every tick. `observation.py`'s read side
        # already splits this way (see its `# already normalized` tail);
        # the write side has to match or the two disagree about units.
        raw_action = np.asarray(action, dtype=np.float32)
        head = len(raw_action) - (1 if gripper.has_normalized_tail else 0)
        degrees = np.concatenate(
            [to_degrees(raw_action[:head], cfg.action_units), raw_action[head:]]
        )

        # Every joint the arm has, not just the driven ones: `positions`
        # below seeds from the *measured* values so an un-driven joint
        # (state_joint_indices need not be contiguous, or cover every
        # joint -- a 5-DoF policy on a 6-joint arm is a legitimate
        # config) holds its measured position rather than being sent an
        # implicit 0.0, and so each driven value lands on the joint it
        # was actually clamped against.
        rpc_s = cfg.rpc_timeout_s
        measured = list(
            (await _bounded_read(arm.get_joint_positions(), rpc_s, "arm.get_joint_positions")).values
        )
        joint_current = [measured[i] for i in cfg.state_joint_indices]
        if gripper.arm_joint_index is not None:
            joint_current.append(measured[gripper.arm_joint_index])
        elif gripper.in_state:
            joint_current.append(await _bounded_read(gripper.read(), rpc_s, "gripper read"))
        current = np.asarray(joint_current, dtype=np.float32)

        if check_start:
            # Unconditionally fatal, not gated by stop_on_error: refusing
            # beats slowly moving somewhere nobody asked for, and there is
            # no tick to "skip" before the very first command.
            self._safety.check_start(degrees, current)

        # Joint clamps only: the gripper clamp is not in `commanded`.
        counts = self._safety.clamp_counts
        clamps_before = counts.get("delta", 0) + counts.get("limit", 0)
        safe = self._safety.apply(degrees, current)
        clamped = counts.get("delta", 0) + counts.get("limit", 0) != clamps_before

        # Positional writes silently mis-map: `move_to_joint_positions`
        # has no notion of "only these joints", so a dense list built
        # from `safe` alone would land clamped slot i on arm joint i --
        # not arm joint `state_joint_indices[i]` -- scrambling the
        # mapping and voiding the delta clamp whenever the two differ.
        # Building `target` from `measured` and overwriting only the
        # driven slots keeps every value on the joint it was computed
        # for, and holds every other joint at its measured position.
        target = list(measured)
        for slot, joint_idx in enumerate(cfg.state_joint_indices):
            target[joint_idx] = float(safe[slot])
        if gripper.arm_joint_index is not None:
            target[gripper.arm_joint_index] = float(safe[-1])

        # Arm/gripper command failures are unconditionally fatal too: by
        # this point inference already succeeded and safety already
        # cleared the action, so there is no "try again next tick" that
        # would be safe -- the arm itself is reporting the fault.
        #
        # setpoint: `arm_move_extra` makes the driver return without waiting to
        # settle, since the next tick supersedes this target (DEFAULT_ARM_MOVE_EXTRA).
        # stream: `extra` went with the stream open; the target is densified.
        if self._stream is not None:
            self._stream.check()
            # Asked for here, after the reads above and right before the send: a
            # tick more than a period late re-anchors in this call, which keeps
            # the first stamp (nominal + lead + step) at least `step` in the future.
            nominal_t = nominal()
            send_t = self._clock()
            await self._stream.send(target, nominal_t)
        else:
            nominal_t = nominal()
            send_t = self._clock()
            await _bounded(
                arm.move_to_joint_positions(
                    JointPositions(values=target), extra=dict(cfg.arm_move_extra)
                ),
                rpc_s,
                "arm.move_to_joint_positions",
            )
        self._trace.append((nominal_t, sample_t, target, measured, clamped, send_t))
        if gripper.has_normalized_tail:
            await self._write_gripper(gripper, sample_t, float(safe[-1]))

    async def _write_gripper(
        self, gripper: GripperAdapter, sample_t: float, value: float
    ) -> None:
        """Write the gripper value that is due now, not the one just sampled.

        The row sampled at `sample_t` is reached by the arm at about `sample_t`
        (see `_sample_lead_s`), but the gripper takes its write straight away, so
        writing at sample time fires one lead early. Queue it and write the
        latest value whose time has come. `arm_joint` rides the arm stream and
        never gets here.
        """
        self._gripper_queue.append((sample_t, value))
        await self._flush_gripper(gripper)

    async def _flush_gripper(self, gripper: GripperAdapter) -> None:
        # The slack absorbs float rounding: a tick paced to land on sample_t can
        # read the clock an ulp short of it, which would cost a whole tick.
        now = self._clock() + 1e-6
        due = None
        while self._gripper_queue and self._gripper_queue[0][0] <= now:
            due = self._gripper_queue.popleft()[1]
        # A write that failed in the background is as fatal as one that failed
        # in the tick used to be; it surfaces here, on the next tick.
        writer = self._gripper_writer
        if writer is None:  # ee-pose: each limb writes its own gripper
            return
        if due is None:
            writer.check()
        else:
            await writer.submit(due)

    def _drop_gripper_writes(self) -> None:
        """Forget queued and pending gripper values and cancel an in-flight write.
        A stale change must not fire after a stop, an error or a reconfigure."""
        self._gripper_queue.clear()
        if self._gripper_writer is not None:
            self._gripper_writer.drop()

    async def _wait_for_chunk(self, inference: InferenceLoop, gripper: GripperAdapter) -> None:
        """`inference.wait()`, writing queued gripper values as their rows come due.

        Sequential regime waits out a whole inference between chunks; the last
        rows' gripper changes must not sit in the queue until it lands.
        """
        waiter = asyncio.ensure_future(inference.wait())
        try:
            while True:
                timeout = None
                if self._gripper_queue:
                    timeout = max(0.0, self._gripper_queue[0][0] - self._clock())
                done, _ = await asyncio.wait({waiter}, timeout=timeout)
                if done:
                    return waiter.result()
                await self._flush_gripper(gripper)
        finally:
            if not waiter.done():
                waiter.cancel()
                try:
                    await waiter
                except asyncio.CancelledError:
                    pass

    async def _command_pose(self, arm: Any, action: np.ndarray) -> bool:
        """One tick of `action_space="delta-ee"`. Returns False if the arm refused.

        The composition is delegated to `pose.state_compose` rather than
        rewritten here, and that is load-bearing rather than tidiness. Two
        mistakes it forecloses both produce smooth, plausible, wrong motion:
        reading the state's six rotation numbers as matrix *columns* instead
        of rows (on the recorded data the two differ by 0.05-0.06, so neither
        a no-op nor obviously broken), and LEFT-multiplying the delta, which
        applies it in the world frame when the dataset's action is body-frame.

        Composed against the *measured* pose, freshly read, for the same
        reason the joints path clamps against measured joints: an arm that is
        lagging its setpoint must not have deltas accumulate on top of a
        position it never reached.

        A `move_to_position` refusal is bounded rather than fatal, which is
        the one place this path departs from "arm command failures are
        unconditionally fatal". The joints path can only be refused by
        hardware, because its target is the measured position plus a small
        clamped delta and is therefore always inside joint space. This call
        additionally runs the driver's inverse kinematics, which can refuse a
        kinematically unreachable pose or a singularity while the hardware is
        perfectly healthy -- and refuses *before* commanding motion, so the
        arm is stationary and safe. Since the action is relative, skipping the
        tick self-heals: the next tick re-reads the measured pose and composes
        a fresh delta onto it. `_loop` bounds consecutive refusals by
        `starvation_grace_ticks` (4 ticks, 400 ms at 10 fps, by default), so a
        genuinely stuck arm still halts promptly.
        """
        delta = to_working(np.asarray(action, dtype=np.float32), self._cfg.action_units)
        safe = self._safety.apply(delta)

        rpc_s = self._cfg.rpc_timeout_s
        pose = await _bounded_read(arm.get_end_position(), rpc_s, "arm.get_end_position")
        current = pose_state_from_proto(pose)
        target = state_compose(current, safe)
        vector = orientation_vector(state_rotation(target))
        commanded = Pose(
            x=float(target[0]),
            y=float(target[1]),
            z=float(target[2]),
            o_x=vector["o_x"],
            o_y=vector["o_y"],
            o_z=vector["o_z"],
            theta=vector["theta"],
        )

        # Same `arm_move_extra` as the joints path. Whether a driver honours it
        # here is the driver's business (viam:ufactory:xarm routes this call
        # through its configured motion service and ignores `extra`), but the
        # operator's setting must reach every arm command or it is a lie.
        try:
            await _bounded(
                arm.move_to_position(commanded, extra=dict(self._cfg.arm_move_extra)),
                rpc_s,
                "arm.move_to_position",
            )
        except (asyncio.CancelledError, TimeoutError):  # TimeoutError: see _bounded
            # A hang is not a refusal: the arm's state is unknown, so it is fatal.
            raise
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            LOGGER.error(
                "arm refused move_to_position for x=%.3f y=%.3f z=%.3f "
                "o=(%.4f, %.4f, %.4f) theta=%.3f deg: %s; holding position and "
                "recomposing from the measured pose next tick",
                commanded.x,
                commanded.y,
                commanded.z,
                commanded.o_x,
                commanded.o_y,
                commanded.o_z,
                commanded.theta,
                exc,
            )
            return False
        return True

    async def _check_end_position(self, arm: Any) -> None:
        """Refuse before any motion if the arm cannot supply an `EndPosition`.

        The delta-EE counterpart of `_check_joint_indices`: config parsing has
        no access to the arm, so this is the first point in the lifecycle that
        can find out whether the configured arm implements the one read this
        action space depends on. Doing the full decode (not merely calling the
        method) means a driver returning a degenerate orientation vector also
        fails here rather than on the first tick.
        """
        try:
            pose = await arm.get_end_position()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"action_space={DELTA_EE!r} needs the arm's end position, but "
                f"get_end_position() failed: {exc}"
            ) from exc
        try:
            pose_state_from_proto(pose)
        except (AttributeError, ValueError) as exc:
            raise RuntimeError(
                f"action_space={DELTA_EE!r} could not read a pose from the arm's "
                f"get_end_position() result {pose!r}: {exc}"
            ) from exc

    async def close(self) -> None:
        await self._stop()
