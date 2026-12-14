"""Tests for action_space="joints" with several arms (limbs): layout, clamps, writes, stop."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from grpclib import GRPCError

from tests.fakes import FakeArm, FakeDoCommandGripper
from vla.controller.config import LimbConfig, SafetyConfig
from vla.controller.gripper import make_gripper_adapter
from vla.controller.joint_limbs import JointLimbs
from vla.controller.safety import SafetyError, SafetyLayer

pytestmark = pytest.mark.asyncio


def _limbs(max_joint_delta_degs=8.0, stream=None, left_limits=None):
    cfgs = [
        LimbConfig("left", "la", "", {"type": "do_command", "name": "lg", "open_value": 100.0, "closed_value": 0.0},
                   joint_limits_degs=left_limits),
        LimbConfig("right", "ra", "", {"type": "do_command", "name": "rg", "open_value": 100.0, "closed_value": 0.0}),
    ]
    arms = {"la": FakeArm(positions=[0.0] * 6), "ra": FakeArm(positions=[10.0] * 6)}
    grips = {"lg": FakeDoCommandGripper(position=100.0), "rg": FakeDoCommandGripper(position=0.0)}
    deps = {**arms, **grips}
    safety = SafetyLayer(SafetyConfig(max_joint_delta_degs=max_joint_delta_degs), gripper_in_degrees=False)
    limbs = JointLimbs(cfgs, arms=arms, grippers=[make_gripper_adapter(c.gripper, deps) for c in cfgs],
                       safety=safety, rpc_timeout_s=1.0, arm_move_extra={}, stream=stream)
    return limbs, arms, grips, safety


async def test_read_state_interleaves_joints_and_grips():
    limbs, *_ = _limbs()
    state = await limbs.read_state()
    np.testing.assert_allclose(state, [0.0] * 6 + [0.0] + [10.0] * 6 + [1.0])
    assert limbs.components == ["la"] * 6 + ["lg"] + ["ra"] * 6 + ["rg"]


async def test_command_splits_per_arm_and_writes_grips():
    limbs, arms, grips, _ = _limbs()
    action = np.array([1.0] * 6 + [1.0] + [11.0] * 6 + [0.0])
    assert await limbs.command(action, first=True) is False
    assert list(arms["la"].moves[-1].values) == [1.0] * 6 and list(arms["ra"].moves[-1].values) == [11.0] * 6
    assert grips["lg"].position == pytest.approx(0.0) and grips["rg"].position == pytest.approx(100.0)


async def test_each_limb_is_clamped_against_its_own_arm():
    limbs, arms, _, safety = _limbs(max_joint_delta_degs=2.0)
    action = np.array([5.0] * 6 + [0.0] + [10.0] * 6 + [1.0])
    assert await limbs.command(action, first=False) is True
    assert list(arms["la"].moves[-1].values) == [2.0] * 6 and list(arms["ra"].moves[-1].values) == [10.0] * 6
    assert safety.clamp_counts["delta"] >= 1


async def test_first_command_refuses_a_far_target():
    limbs, arms, *_ = _limbs()
    with pytest.raises(SafetyError):
        await limbs.command(np.array([0.0] * 6 + [0.0] + [90.0] * 6 + [1.0]), first=True)
    assert not arms["la"].moves and not arms["ra"].moves


async def test_wrong_width_is_refused():
    limbs, *_ = _limbs()
    with pytest.raises(SafetyError, match="14"):
        await limbs.command(np.zeros(13), first=False)


async def test_one_failed_write_raises_and_stop_stops_every_arm():
    limbs, arms, _, _ = _limbs()
    arms["ra"].fail_next_move = True
    with pytest.raises(RuntimeError, match="arm move failed"):
        await limbs.command(np.array([0.0] * 6 + [0.0] + [10.0] * 6 + [1.0]), first=False)
    await limbs.stop()
    assert arms["la"].stopped and arms["ra"].stopped


_STREAM = {"fps": 10.0, "stream_hz": 100.0, "interp": "linear"}


async def test_streamed_command_feeds_each_arm_its_own_stream():
    limbs, arms, grips, _ = _limbs(stream=_STREAM)
    await limbs.read_state()
    await limbs.start()
    await limbs.command(np.array([1.0] * 6 + [1.0] + [11.0] * 6 + [0.0]), first=True, nominal=lambda: 0.0)
    await limbs.command(np.array([2.0] * 6 + [1.0] + [12.0] * 6 + [0.0]), first=False, nominal=lambda: 0.1)
    await limbs.stop()  # half-closes the streams, so every queued batch reaches the arm
    for arm, start, last in ((arms["la"], 0.0, 2.0), (arms["ra"], 10.0, 12.0)):
        assert not arm.moves  # no move_to_joint_positions under stream
        assert list(arm.stream_points[0].positions) == [start] * 6  # the rest point
        assert list(arm.stream_points[-1].positions) == pytest.approx([last] * 6)
        assert len(arm.stream_points) == 1 + 2 * 10  # rest + 10 points per tick at 100 Hz / 10 fps
        assert arm.stopped
    assert limbs.points_sent == 2 * 21
    assert grips["lg"].position == pytest.approx(0.0) and grips["rg"].position == pytest.approx(100.0)


async def test_streamed_command_raises_a_stream_fault():
    limbs, arms, _, _ = _limbs(stream=_STREAM)
    await limbs.read_state()
    arms["ra"].fail_stream_after_points = 1
    await limbs.start()
    await limbs.command(np.array([0.0] * 6 + [0.0] + [10.0] * 6 + [1.0]), first=False, nominal=lambda: 0.0)
    for _ in range(100):  # until the fault lands
        if limbs._streams[1]._fault is not None:
            break
        await asyncio.sleep(0.01)
    with pytest.raises(GRPCError, match="arm fault"):
        await limbs.command(np.array([0.0] * 6 + [0.0] + [10.0] * 6 + [1.0]), first=False, nominal=lambda: 0.1)
    await limbs.stop()
    assert arms["la"].stopped and arms["ra"].stopped


async def test_stop_closes_every_stream_before_any_arm_waits_on_another():
    limbs, arms, _, _ = _limbs(stream=_STREAM)
    await limbs.read_state()
    await limbs.start()
    order = []
    for name, stream in zip(("la", "ra"), limbs._streams):
        async def close(name=name):
            order.append(f"close {name}")
            await asyncio.sleep(0.2)  # a driver slow to finish its motion-stop wait
            order.append(f"closed {name}")
        stream.close = close
    t0 = asyncio.get_running_loop().time()
    await limbs.stop()
    assert asyncio.get_running_loop().time() - t0 < 0.35  # closed together, not one after the other
    assert order[:2] == ["close la", "close ra"]
    assert arms["la"].stopped and arms["ra"].stopped


async def test_limb_joint_limits_clamp_that_arm_only_and_count():
    limbs, arms, grips, safety = _limbs(left_limits=[(-1.0, 1.0)] * 6)
    action = np.array([0.0, 3.0, -3.0, 0.5, 0.0, 0.0] + [1.0] + [13.0] * 6 + [0.0])
    assert await limbs.command(action, first=False) is True
    assert list(arms["la"].moves[-1].values) == [0.0, 1.0, -1.0, 0.5, 0.0, 0.0]
    assert list(arms["ra"].moves[-1].values) == [13.0] * 6  # no limits on the right arm
    assert safety.clamp_counts["limit"] == 2
    assert grips["lg"].position == pytest.approx(0.0)  # grip 1.0 = closed, never limited


async def test_limb_joint_limits_hold_under_stream():
    limbs, arms, _, _ = _limbs(stream=_STREAM, left_limits=[(-1.0, 1.0)] * 6)
    await limbs.start()
    await limbs.read_state()
    await limbs.command(np.array([3.0] * 6 + [0.0] + [10.0] * 6 + [1.0]), first=False)
    await limbs.stop()
    assert arms["la"].stream_points
    assert all(max(p.positions) <= 1.0 for p in arms["la"].stream_points)


async def test_a_tick_frozen_during_the_reads_stops_before_any_move():
    from vla.controller.service import TickSchedule

    limbs, arms, _, _ = _limbs()
    now = [0.0]
    schedule = TickSchedule(0.1, lambda: now[0], catch_up=False, max_late_s=2.0)
    schedule.nominal()
    read = arms["la"].get_joint_positions

    async def frozen(*a, **k):
        now[0] += 30.0
        return await read(*a, **k)

    arms["la"].get_joint_positions = frozen
    with pytest.raises(RuntimeError, match="late"):
        await limbs.command(np.array([1.0] * 6 + [0.0] + [11.0] * 6 + [1.0]), first=False, nominal=schedule.nominal)
    assert arms["la"].moves == [] and arms["ra"].moves == []
