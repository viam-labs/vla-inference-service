"""Tests for action_space="joints" with several arms (limbs): layout, clamps, writes, stop."""

from __future__ import annotations

import numpy as np
import pytest

from tests.fakes import FakeArm, FakeDoCommandGripper
from vla.controller.config import LimbConfig, SafetyConfig
from vla.controller.gripper import make_gripper_adapter
from vla.controller.joint_limbs import JointLimbs
from vla.controller.safety import SafetyError, SafetyLayer

pytestmark = pytest.mark.asyncio


def _limbs(max_joint_delta_degs=8.0):
    cfgs = [
        LimbConfig("left", "la", "", {"type": "do_command", "name": "lg", "open_value": 100.0, "closed_value": 0.0}),
        LimbConfig("right", "ra", "", {"type": "do_command", "name": "rg", "open_value": 100.0, "closed_value": 0.0}),
    ]
    arms = {"la": FakeArm(positions=[0.0] * 6), "ra": FakeArm(positions=[10.0] * 6)}
    grips = {"lg": FakeDoCommandGripper(position=100.0), "rg": FakeDoCommandGripper(position=0.0)}
    deps = {**arms, **grips}
    safety = SafetyLayer(SafetyConfig(max_joint_delta_degs=max_joint_delta_degs), gripper_in_degrees=False)
    limbs = JointLimbs(cfgs, arms=arms, grippers=[make_gripper_adapter(c.gripper, deps) for c in cfgs],
                       safety=safety, rpc_timeout_s=1.0, arm_move_extra={})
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
