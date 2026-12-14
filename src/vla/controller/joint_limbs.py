"""action_space="joints" with several arms: one limb per arm, each with a do_command gripper.

Row layout, state and action alike, limbs in config order:

    [limb 0: its arm's joints (Viam order), its grip] ... [limb L-1: same]

the converter's multi-arm joints layout. Joints are degrees; each grip is normalized closure, 0 = open.

Each limb's `joint_limits_degs` (optional, one pair per arm joint, never the grip) is passed to that call, so its
clamps are counted under "limit" like single-arm's.
Each limb's slice is checked and clamped by one shared `SafetyLayer` (gripper_in_degrees=False: it treats a
slice's last channel as the grip), against that arm's measured joints, exactly as single-arm joints mode does;
sharing it keeps status.clamp_counts whole. Writes go out to every arm at once; any failure raises, and the
service's stop path stops every arm.
Under arm_write="stream" each arm gets its own `ArmStream`, opened by
`start()` and half-closed by `stop()` before the arms are stopped; a stream fault raises on the next command.
Grips are written when a row is commanded (as ee_pose.Limbs does), not queued until the arm reaches that row's
time as single-arm joints does, so under stream they land about one lead early. A read that hangs past rpc_timeout_s also stops the run: unlike
single-arm joints, there is no starvation_grace_ticks tolerance (as under ee-pose).

`command` returns whether anything was clamped; that counts grip clips too (like ee_pose.Limbs), where
single-arm joints mode counts only delta/limit clamps.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from viam.proto.component.arm import JointPositions

from .config import LimbConfig
from .ee_pose import _bounded
from .gripper import GripperAdapter, GripperWriter
from .safety import SafetyError, SafetyLayer
from .trajectory import ArmStream


class JointLimbs:
    def __init__(
        self,
        limbs: Sequence[LimbConfig],
        *,
        arms: Mapping[str, Any],
        grippers: Sequence[GripperAdapter],
        safety: SafetyLayer,
        rpc_timeout_s: float,
        arm_move_extra: Mapping[str, Any],
        stream: Mapping[str, Any] | None = None,
    ) -> None:
        """`stream`: ArmStream's fps, stream_hz and interp under arm_write="stream"; None writes setpoints."""
        if len(grippers) != len(limbs):
            raise ValueError("one gripper adapter per limb")
        self._limbs = list(limbs)
        self._arms = dict(arms)
        self._grippers = list(grippers)
        self._writers = [GripperWriter(g, rpc_timeout_s) for g in grippers]
        self._safety = safety
        self._rpc_s = rpc_timeout_s
        self._extra = dict(arm_move_extra)
        self._joints: list[int] | None = None  # joints per arm, from the first read
        self._pos: list[list[float]] = []  # each arm's joints from the latest read
        self._sent: np.ndarray | None = None
        self._measured: np.ndarray | None = None
        self._stream_cfg = dict(stream) if stream is not None else None
        self._streams: list[ArmStream] = []
        self._points_closed = 0

    @property
    def last_sent(self) -> np.ndarray | None:
        return self._sent

    @property
    def last_measured(self) -> np.ndarray | None:
        """The state row read for the last command (the trace's measured column)."""
        return self._measured

    @property
    def points_sent(self) -> int:
        return self._points_closed + sum(s.points_sent for s in self._streams)

    @property
    def width(self) -> int:
        if self._joints is None:
            raise RuntimeError("read_state() first: the width comes from the arms")
        return sum(n + 1 for n in self._joints)

    @property
    def components(self) -> list[str]:
        """The component behind each column: checked against the checkpoint's meta/info.json names."""
        return [c for l, n in zip(self._limbs, self.joint_counts) for c in [l.arm] * n + [l.gripper["name"]]]

    @property
    def joint_counts(self) -> list[int]:
        if self._joints is None:
            raise RuntimeError("read_state() first")
        return self._joints

    async def _read(self) -> list[np.ndarray]:
        joints = asyncio.gather(*(
            _bounded(self._arms[l.arm].get_joint_positions(), self._rpc_s, f"{l.arm}.get_joint_positions")
            for l in self._limbs))
        grips = asyncio.gather(*(_bounded(g.read(), self._rpc_s, "gripper read") for g in self._grippers))
        joints, grips = await asyncio.gather(joints, grips)
        self._joints = [len(j.values) for j in joints]
        self._pos = [list(j.values) for j in joints]
        return [np.array([*j.values, g], dtype=np.float64) for j, g in zip(joints, grips)]

    def check_limits(self) -> None:
        """After read_state, refuse a limb whose joint_limits_degs has the wrong length or that starts outside them.

        An arm outside its limits would be snapped back in one tick, past max_joint_delta_degs."""
        for limb, n, pos in zip(self._limbs, self.joint_counts, self._pos):
            lims = limb.joint_limits_degs
            if lims is None:
                continue
            if len(lims) != n:
                raise RuntimeError(
                    f'limb "{limb.name}" joint_limits_degs has {len(lims)} entries, but '
                    f"arm {limb.arm} has {n} joints: one [min, max] per joint, the grip excluded")
            for i, ((lo, hi), v) in enumerate(zip(lims, pos)):
                if not lo <= v <= hi:
                    raise RuntimeError(
                        f'limb "{limb.name}" joint {i} measures {v:.2f} deg, outside its joint_limits_degs '
                        f"[{lo}, {hi}]: move the arm inside the limits before starting")

    async def read_state(self) -> np.ndarray:
        return np.concatenate(await self._read())

    async def start(self) -> None:
        """Under stream, open one trajectory stream per arm from where it is now; a no-op for setpoints."""
        if self._stream_cfg is None:
            return
        cfg = self._stream_cfg
        for limb, cur in zip(self._limbs, await self._read()):
            stream = ArmStream(self._arms[limb.arm], fps=cfg["fps"], stream_hz=cfg["stream_hz"],
                               extra=dict(self._extra), interp=cfg["interp"])
            self._streams.append(stream)
            await stream.start(list(cur[:-1]))

    async def command(self, action: np.ndarray, *, first: bool, nominal: Callable[[], float] | None = None) -> bool:
        """Check, clamp and write one row. Returns whether any value was clamped.

        `nominal` is the tick's TickSchedule.nominal, asked after the reads and before any write (as single-arm
        does): a tick frozen during the reads stops here instead of sending a move from a stale chunk. Its value
        stamps streamed points."""
        current = await self._read()
        nominal_t = nominal() if nominal is not None else 0.0
        self._measured = np.concatenate(current)
        row = np.asarray(action, dtype=np.float64)
        if row.shape != (self.width,):
            raise SafetyError(f"a joints action for these limbs must have {self.width} dimensions, got {row.shape}")
        counts = self._safety.clamp_counts
        before = sum(counts.values())
        safe, start = [], 0
        for limb, cur in zip(self._limbs, current):
            seg = row[start:start + len(cur)]
            start += len(cur)
            if first:
                self._safety.check_start(seg, cur)
            safe.append(self._safety.apply(seg, cur, limb.joint_limits_degs))
        clamped = sum(counts.values()) != before
        self._sent = np.concatenate(safe)
        if self._streams:
            for stream in self._streams:
                stream.check()
            for stream, s in zip(self._streams, safe):
                await stream.send([float(v) for v in s[:-1]], nominal_t)
        else:
            await asyncio.gather(*(
                _bounded(self._arms[l.arm].move_to_joint_positions(JointPositions(values=[float(v) for v in s[:-1]]),
                                                                  extra=dict(self._extra)),
                         self._rpc_s, f"{l.arm}.move_to_joint_positions")
                for l, s in zip(self._limbs, safe)))
        for writer, s in zip(self._writers, safe):
            await writer.submit(float(s[-1]))
        return clamped

    async def stop(self) -> None:
        """Best effort: drop pending grip writes, half-close any streams, stop every arm."""
        for writer in self._writers:
            writer.drop()
        streams, self._streams = self._streams, []
        # Together, so one driver slow to end its trajectory does not leave the other arm running meanwhile.
        await asyncio.gather(*(s.close() for s in streams), return_exceptions=True)  # stopping must not raise
        self._points_closed += sum(s.points_sent for s in streams)
        await asyncio.gather(*(_bounded(arm.stop(), self._rpc_s, "arm.stop") for arm in self._arms.values()),
                             return_exceptions=True)
