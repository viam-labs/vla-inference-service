"""Tests for viam-labs:vla:controller's lifecycle and control loop.

Two corrections from the plan draft's Task 17 test listing, both load-bearing
(see the "BLOCKER RESOLVED" callout in the design plan): the arm is commanded
via ``arm.move_to_joint_positions(JointPositions(values=...))`` -- a single
``JointPositions``, no ``MoveOptions`` -- because no released viam-sdk ships
``move_through_joint_positions``/``MoveOptions`` (this module pins ``viam-sdk``
to a git commit of ``main``, 0.81.0, that has them, but the controller's
joints path still calls the plain ``move_to_joint_positions``, which takes no
options). Every test in the plan asserting on
``MoveOptions``/``options.HasField(...)`` is rewritten below to assert on the
single-``JointPositions`` call instead, and the
velocity-ceiling coverage moved to asserting the derived
``max_joint_delta_degs`` per-tick clamp (verifiable through ``ControllerConfig``
tests) plus the startup log line, rather than a ``MoveOptions`` payload that
has no enforcement path on this SDK.
"""

from __future__ import annotations

import asyncio
import time
import dataclasses
import logging
import math
from unittest.mock import patch

import numpy as np
import pytest
from google.protobuf.struct_pb2 import Struct
from viam.proto.app.robot import ServiceConfig

from tests.fakes import (
    FakeArm,
    FakeCamera,
    FakeDoCommandGripper,
    PoselessArm,
    RefusingArm,
    StalledArm,
    UnstreamableArm,
    default_pose,
)
from tests.smoothness import run_virtual
from vla.controller.config import DEFAULT_ARM_MOVE_EXTRA
from vla.controller.service import VLAController
from vla.controller.trajectory import interpolate
from tests.policy.fake_backend import FakePolicyBackend
from vla.policy.service import VLAPolicy
from vla.wire import decode_image, encode_matrix

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class FakePolicyClient:
    """Duck-types the policy service's DoCommand surface (Task 7)."""

    def __init__(
        self,
        action_dim=5,
        n=4,
        state="ready",
        relative=False,
        supports_rtc=True,
        image_feature_keys=("observation.images.top",),
        extra_image_shapes=None,
        preprocess_image_size=None,
        error="",
        action_value=0.0,
        state_dim=None,
        fps=None,
        state_names=None,
    ):
        self.fps = fps
        self.state_names = state_names
        self.action_dim = action_dim
        # Defaults to action_dim, matching FakePolicyBackend: for joints the
        # two are the same width. delta-ee is the first case where they are
        # not (9-dim state, 6-dim action), so it must be settable.
        self.state_dim = action_dim if state_dim is None else state_dim
        self.n = n
        self.state = state
        self.relative = relative
        self.supports_rtc = supports_rtc
        self.image_feature_keys = list(image_feature_keys)
        self.extra_image_shapes = extra_image_shapes or {}
        self.preprocess_image_size = preprocess_image_size
        self.last_infer = None
        self.error = error
        self.action_value = action_value
        self.infer_calls = 0
        self.fail_infer = False
        self.infer_delay_s = 0.0

    async def do_command(self, command, **kwargs):
        name = command.get("command")
        if name == "status":
            return {"state": self.state, "error": self.error}
        if name == "specs":
            input_features = {
                key: [3.0, 224.0, 224.0] for key in self.image_feature_keys
            }
            input_features.update(self.extra_image_shapes)
            input_features["observation.state"] = [float(self.state_dim)]
            # Numbers are floats on purpose. A real call crosses gRPC, and
            # protobuf Struct stores every number as a double, so the
            # controller never sees ints here. Returning ints would hide
            # that from tests.
            return {
                "policy_type": "fake",
                "action_dim": float(self.action_dim),
                "state_dim": float(self.state_dim),
                "n_action_steps": float(self.n),
                "input_features": input_features,
                "output_features": {"action": [float(self.action_dim)]},
                # Floats for the same reason as every other number here: a
                # real specs response crosses protobuf Struct.
                "preprocess_image_size": (
                    [float(v) for v in self.preprocess_image_size]
                    if self.preprocess_image_size
                    else None
                ),
                "image_feature_keys": self.image_feature_keys,
                "supports_rtc": self.supports_rtc,
                "rtc_enabled": False,
                "relative_actions": self.relative,
                "device": "cpu",
                "fps": self.fps,
                "state_names": self.state_names,
            }
        if name == "infer":
            self.infer_calls += 1
            self.last_infer = command
            if self.infer_delay_s:
                await asyncio.sleep(self.infer_delay_s)
            if self.fail_infer:
                raise RuntimeError("inference exploded")
            chunk = np.full((self.n, self.action_dim), self.action_value, dtype=np.float32)
            return {
                "actions": encode_matrix(chunk),
                "raw_actions": encode_matrix(chunk),
                "latency_s": 0.001,
            }
        raise ValueError(name)


# The one `do_command` gripper block every test below shares. so-101's scale:
# percent, counting *up* toward open, which is inverted from this module's
# `0.0 = fully open` convention -- so a fully-closed action of 1.0 maps to a
# driver setpoint of 0.0. The assertions depend on that pair.
_DO_COMMAND_GRIPPER = {
    "type": "do_command",
    "name": "g",
    "open_value": 95.0,
    "closed_value": 0.0,
}


def _config(**overrides):
    attrs = {
        "policy_service": "p",
        "arm": "a",
        "cameras": {"observation.images.top": "cam"},
        "state_joint_indices": [0, 1, 2, 3, 4],
        "fps": 50.0,
        "safety": {"max_start_delta_degs": 1000.0},
    }
    attrs.update(overrides)
    s = Struct()
    s.update(attrs)
    return ServiceConfig(
        name="c", api="rdk:service:generic", model="viam-labs:vla:controller", attributes=s
    )


def _deps(policy=None, arm=None, camera=None, **extra):
    deps = {
        "p": policy or FakePolicyClient(),
        "a": arm or FakeArm(positions=[0.0] * 6),
        "cam": camera or FakeCamera(),
    }
    deps.update(extra)
    return deps


def _svc(config=None, deps=None, **timing):
    """`timing` overrides fixed ControllerConfig fields (margin_s, ...) after parse."""
    svc = VLAController("c")
    svc.reconfigure(config or _config(), deps or _deps())
    if timing:
        svc._cfg = svc._parsed_cfg = dataclasses.replace(svc._cfg, **timing)
    return svc


async def _wait_until(predicate, what, timeout=2.0):
    """Poll `predicate` until it returns a truthy value; raise on timeout.

    Returns whatever the predicate returned, so a caller can both wait for
    and capture a value in one step.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        result = predicate()
        if result:
            return result
        await asyncio.sleep(0.002)
    raise AssertionError(f"timed out waiting for {what}")


async def _wait_for_state(svc, *states, timeout=2.0):
    """Poll status until it reaches one of `states`; raise on timeout.

    NOTE: `"running"` is set by `_run()` *before* the first tick executes,
    so reaching it does NOT mean the arm has been commanded yet. A test that
    asserts on `arm.moves` must wait for the move itself -- see
    `_wait_for_first_move`.
    """
    status: dict = {}
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        status = await svc.do_command({"command": "status"})
        if status["state"] in states:
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"never reached {states}: last status {status}")


async def _wait_for_first_move(arm, timeout=2.0):
    """Wait until the arm has actually been commanded at least once."""
    await _wait_until(lambda: arm.moves, "the arm's first move", timeout=timeout)


# ---------------------------------------------------------------------------
# validate_config / dependencies
# ---------------------------------------------------------------------------


async def test_validate_returns_dependencies():
    required, optional = VLAController.validate_config(_config())
    assert set(required) == {"p", "a", "cam"}
    assert optional == []


async def test_validate_config_raises_on_bad_config():
    bad = _config(cameras={})
    with pytest.raises(Exception, match="cameras"):
        VLAController.validate_config(bad)


# ---------------------------------------------------------------------------
# reconfigure / cold policy tolerance
# ---------------------------------------------------------------------------


async def test_reconfigure_succeeds_with_cold_policy():
    # First boot is the normal case; reconfigure must not fail on it.
    policy = FakePolicyClient(state="loading")
    svc = _svc(deps=_deps(policy=policy))
    assert (await svc.do_command({"command": "status"}))["state"] == "idle"


async def test_reconfigure_does_not_touch_the_policy_at_all():
    """reconfigure() must never call the policy service -- specs are fetched
    lazily after the first start(), not eagerly during reconfigure."""

    class ExplodingPolicy(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            raise AssertionError("policy must not be contacted during reconfigure()")

    # Must not raise.
    _svc(deps=_deps(policy=ExplodingPolicy()))


async def test_status_starts_idle():
    assert (await _svc().do_command({"command": "status"}))["state"] == "idle"


async def test_reconfigure_logs_derived_velocity_budget(caplog):
    with caplog.at_level(logging.INFO, logger="vla.controller.service"):
        _svc(config=_config(safety={"max_start_delta_degs": 1000.0, "max_vel_degs_per_sec": 40.0}))
    messages = [r.message for r in caplog.records]
    assert any("max_joint_delta_degs" in m and "max_vel_degs_per_sec" in m for m in messages), messages


async def test_reconfigure_logs_budget_even_without_max_vel_configured(caplog):
    with caplog.at_level(logging.INFO, logger="vla.controller.service"):
        _svc()
    messages = [r.message for r in caplog.records]
    assert any("max_joint_delta_degs" in m for m in messages), messages


# ---------------------------------------------------------------------------
# start() acks immediately / waiting_for_policy
# ---------------------------------------------------------------------------


async def test_start_acks_immediately_with_cold_policy():
    policy = FakePolicyClient(state="loading")
    svc = _svc(deps=_deps(policy=policy))
    out = await svc.do_command({"command": "start", "task": "t"})
    assert out["ok"] is True
    assert (await svc.do_command({"command": "status"}))["state"] == "waiting_for_policy"
    await svc.do_command({"command": "stop"})


async def test_start_ack_returns_before_policy_ready_timeout():
    """Acking must not depend on how long policy_ready_timeout_s is -- start()
    itself must return promptly even with an enormous configured timeout."""
    policy = FakePolicyClient(state="loading")
    svc = _svc(
        config=_config(policy_ready_timeout_s=600),
        deps=_deps(policy=policy),
    )
    started = asyncio.get_event_loop().time()
    await svc.do_command({"command": "start", "task": "t"})
    elapsed = asyncio.get_event_loop().time() - started
    assert elapsed < 0.5, f"start() blocked for {elapsed:.2f}s waiting on the policy"
    await svc.do_command({"command": "stop"})


async def test_starting_twice_while_running_raises():
    svc = _svc()
    await svc.do_command({"command": "start", "task": "t"})
    with pytest.raises(Exception, match="already running"):
        await svc.do_command({"command": "start", "task": "t"})
    await svc.do_command({"command": "stop"})


async def test_start_without_task_and_no_default_raises():
    svc = _svc()
    with pytest.raises(Exception, match="task"):
        await svc.do_command({"command": "start"})


async def test_start_uses_configured_default_task_when_omitted():
    policy = FakePolicyClient()
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(config=_config(task="pick up the block"), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert policy.infer_calls >= 1


async def test_policy_load_failure_surfaces_as_error():
    policy = FakePolicyClient(state="failed", error="checkpoint not found")
    svc = _svc(deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "checkpoint not found" in status["last_error"]


async def test_policy_timeout_surfaces_as_error_and_stops_arm():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(state="loading")
    svc = _svc(
        config=_config(policy_ready_timeout_s=1),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=5.0)
    assert "not ready" in status["last_error"] or "timed out" in status["last_error"].lower()
    assert arm.stopped >= 1


# ---------------------------------------------------------------------------
# The loop itself: runs, commands the arm, paces to fps.
# ---------------------------------------------------------------------------


async def test_loop_runs_and_commands_the_arm():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.3)
    await svc.do_command({"command": "stop"})
    assert policy.infer_calls >= 1
    assert len(arm.moves) >= 1


async def test_arm_commanded_via_move_to_joint_positions_single_call():
    # move_to_joint_positions is the joints-path method FakeArm implements;
    # the controller never calls the non-streamed move_through_joint_positions
    # here, even though the pinned SDK has it. A single positions object, not
    # a list wrapped in one. The write
    # is full-width (every arm joint, 6 here), not just the 5 driven ones --
    # see test_non_contiguous_state_joint_indices_map_to_the_correct_arm_joints
    # for why a narrower, purely-positional write is actually wrong.
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0, "max_vel_degs_per_sec": 30.0}),
        deps=_deps(arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    positions = arm.moves[0]
    assert hasattr(positions, "values")
    assert len(positions.values) == 6


async def test_non_contiguous_state_joint_indices_map_to_the_correct_arm_joints():
    # Exact repro from code review: state_joint_indices=[1,2,3,4,5] on a
    # 6-joint arm whose base (joint 0) the policy does not drive. A
    # positional write (clamped slot i -> arm joint i) would scramble every
    # joint by one, abandon joint 5 entirely, and blow the delta budget on
    # joint 0 to boot -- this is the exact bug this test guards against.
    arm = FakeArm(positions=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    policy = FakePolicyClient(action_dim=5, action_value=999.0)  # push hard, same direction
    svc = _svc(
        config=_config(
            state_joint_indices=[1, 2, 3, 4, 5],
            safety={"max_start_delta_degs": 1000.0},  # default max_joint_delta_degs=8
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    values = list(arm.moves[0].values)
    assert len(values) == 6
    # Joint 0 is never driven by this policy -- it must hold its measured
    # position exactly, never receive a clamped-but-misdirected value.
    assert values[0] == pytest.approx(10.0)
    # Joints 1..5 are each clamped by +8 from their OWN measured position
    # and must land on the joint they were actually computed against.
    assert values[1] == pytest.approx(28.0)
    assert values[2] == pytest.approx(38.0)
    assert values[3] == pytest.approx(48.0)
    assert values[4] == pytest.approx(58.0)
    assert values[5] == pytest.approx(68.0)


async def test_state_joint_indices_exceeding_arm_joint_count_refuses_to_start():
    arm = FakeArm(positions=[0.0] * 3)  # only 3 joints; state_joint_indices needs 0..4
    policy = FakePolicyClient(action_dim=5)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "state_joint_indices" in status["last_error"]
    # Not just "some error mentioning state_joint_indices" -- ObservationBuilder
    # (Task 14) independently re-checks this same bound on the very first
    # tick and produces a similarly-worded message, so a bare substring
    # check alone would still pass even with _check_joint_indices deleted
    # entirely (only the *timing* -- before vs. during the first tick -- and
    # exact wording would differ). This phrase is unique to this method.
    assert "arm reports joints 0.." in status["last_error"]
    assert len(arm.moves) == 0
    assert arm.stopped >= 1


async def test_gripper_joint_index_exceeding_arm_joint_count_refuses_to_start():
    arm = FakeArm(positions=[0.0] * 5)  # 5 joints; gripper wants index 5
    policy = FakePolicyClient(action_dim=6)
    svc = _svc(
        config=_config(
            gripper={"type": "arm_joint", "joint_index": 5},
            safety={"max_start_delta_degs": 1000.0},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "gripper.joint_index" in status["last_error"]
    assert len(arm.moves) == 0
    assert arm.stopped >= 1


async def test_delta_clamp_uses_measured_position_not_last_commanded():
    # With FakeArm (which snaps its measured position to whatever was last
    # commanded), "measured" and "last commanded" are indistinguishable --
    # this is structurally untestable without an arm whose measured position
    # never moves. Across several ticks, the commanded value must stay
    # clamped to +8 from the (never-moving) measured position of 0 every
    # time -- not accumulate (8, 16, 24, ...), which is what a controller-
    # level regression that fed the last commanded value back in as "current"
    # would produce.
    arm = StalledArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_dim=5, action_value=50.0)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),  # default max_joint_delta_degs=8
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 3
    for move in arm.moves:
        for v in list(move.values)[:5]:
            assert v == pytest.approx(8.0), list(move.values)


async def test_radians_conversion_does_not_scale_a_normalized_gripper_channel():
    """`action_units="radians"` must convert the driven joints only.

    The gripper channel of every non-`arm_joint` variant is already 0.0-1.0.
    Converting it too multiplies by ~57.3, so a policy output of 0.5 arrives as
    28.6, the safety layer clamps it to 1.0, and the gripper sits fully closed
    on every tick -- silently, with only a per-tick clamp warning. This is the
    documented SO-100/101 configuration (radians checkpoint, degrees driver),
    so it is the combination most likely to be run, and `observation.py`'s read
    side already splits the conversion the same way.
    """
    arm = FakeArm(positions=[0.0] * 5)
    g = FakeDoCommandGripper(position=95.0)
    policy = FakePolicyClient(action_dim=6, action_value=0.5)
    svc = _svc(
        config=_config(
            action_units="radians",
            safety={"max_start_delta_degs": 1000.0},
            gripper=_DO_COMMAND_GRIPPER,
        ),
        deps=_deps(policy=policy, arm=arm, g=g),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    sets = [c["set"] for c in g.commands if "set" in c]
    assert sets, g.commands
    # 0.5 normalized on a 95/0 scale is the midpoint, 47.5. Scaled by 57.3 it
    # would clamp to 1.0 and command 0.0 -- fully closed.
    assert sets[-1] == pytest.approx(47.5), sets


async def test_action_units_radians_are_converted_before_commanding_the_arm():
    # If action_units="radians" -> degrees conversion were skipped (an
    # identity mutation), a policy emitting pi/2 rad (~90deg) would be
    # commanded as ~1.57 "degrees" -- small enough to never even reach the
    # delta clamp. Converted correctly, it hits and is capped by the default
    # max_joint_delta_degs=8.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_dim=5, action_value=math.pi / 2)
    svc = _svc(
        config=_config(
            action_units="radians", safety={"max_start_delta_degs": 1000.0}
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    first_value = list(arm.moves[0].values)[0]
    assert abs(first_value - 8.0) < 0.5, first_value


async def test_check_start_applies_only_to_the_first_tick_not_every_tick():
    # A large jump mid-run must be clamped, never refused -- check_start only
    # gates the very first commanded action.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_dim=5, action_value=1.0)  # within default max_start_delta_degs=15
    svc = _svc(config=_config(safety={}), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.15)  # several ticks/chunks at the initial small value

    policy.action_value = 999.0  # far beyond max_start_delta_degs=15, mid-run
    await asyncio.sleep(0.2)  # enough for a fresh chunk to pick up the new value
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] != "error"
    assert len(arm.moves) >= 2


async def test_arm_joint_gripper_is_commanded_and_clamped():
    # gripper.type="arm_joint" is the spec's recommended default but was
    # otherwise never exercised end-to-end through the controller loop.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_dim=6, action_value=999.0)
    svc = _svc(
        config=_config(
            gripper={"type": "arm_joint", "joint_index": 5},
            safety={"max_start_delta_degs": 1000.0},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    values = list(arm.moves[0].values)
    assert len(values) == 6
    # The gripper joint (index 5) must actually be commanded -- not silently
    # dropped -- and must be clamped by the same degree-based delta clamp as
    # any other joint, not passed through raw (999).
    assert values[5] == pytest.approx(8.0), values


async def test_moved_joint_values_land_within_the_derived_delta_clamp():
    # With max_vel_degs_per_sec=30 at fps=50, max_joint_delta_degs = 0.6deg/tick.
    # A policy emitting large actions must still only move the arm by the
    # clamped amount per tick -- proof the velocity ceiling is enforced via
    # the safety layer, since there is no MoveOptions to carry it instead.
    arm = FakeArm(positions=[0.0] * 5 + [0.0])
    policy = FakePolicyClient(action_dim=5, action_value=999.0)
    svc = _svc(
        config=_config(
            fps=50.0, safety={"max_start_delta_degs": 1000.0, "max_vel_degs_per_sec": 30.0}
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    first_move = list(arm.moves[0].values)
    for v in first_move:
        assert abs(v - 0.0) <= 0.6 + 1e-6


async def test_gripper_write_happens_after_arm_move_for_non_arm_joint_gripper():
    arm = FakeArm(positions=[0.0] * 5)
    gripper = FakeDoCommandGripper(position=95.0)
    policy = FakePolicyClient(action_dim=6, action_value=0.5)
    svc = _svc(
        config=_config(gripper=_DO_COMMAND_GRIPPER),
        deps=_deps(policy=policy, arm=arm, g=gripper),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1
    # The first write is the pre-flight probe's write-back of the gripper's
    # own current value, which happens before the arm's first move -- the
    # real tick's value shows up afterward. 0.5 normalized against
    # open=95/closed=0 is 47.5 in the driver's own units.
    sets = [c["set"] for c in gripper.commands if "set" in c]
    assert len(sets) >= 2
    assert sets[-1] == pytest.approx(47.5)


async def test_gripper_write_order_is_after_arm_move_not_before():
    """Both happening is necessary but not sufficient -- prove the order too.

    Asserts on a prefix, not on events[first_arm_idx + 1]: with ~8 ticks in
    the sleep window, the looser index-based form is satisfied by the NEXT
    tick's gripper write even when the in-tick order is swapped (write then
    move) -- verified by mutation, see git history for this test. Only the
    preflight probe's own write may precede the first arm move; within a
    tick the gripper write must follow it immediately.
    """
    events: list[str] = []
    arm = FakeArm(positions=[0.0] * 5)
    gripper = FakeDoCommandGripper(position=95.0)

    real_move = arm.move_to_joint_positions
    real_do_command = gripper.do_command

    async def tracked_move(*a, **k):
        events.append("arm")
        return await real_move(*a, **k)

    async def tracked_do_command(command, *a, **k):
        if "set" in command:
            events.append("gripper")
        return await real_do_command(command, *a, **k)

    arm.move_to_joint_positions = tracked_move
    gripper.do_command = tracked_do_command

    policy = FakePolicyClient(action_dim=6, action_value=0.5)
    svc = _svc(
        config=_config(gripper=_DO_COMMAND_GRIPPER),
        deps=_deps(policy=policy, arm=arm, g=gripper),
    )
    orig_wait = svc._wait_for_chunk

    async def marked(*a, **k):
        events.append("wait>")
        try:
            return await orig_wait(*a, **k)
        finally:
            events.append("<wait")

    svc._wait_for_chunk = marked
    orig_pace = svc._pace

    async def paced(*a, **k):
        events.append("pace")
        return await orig_pace(*a, **k)

    svc._pace = paced
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})

    # Only the preflight write may precede the first arm move; within a tick
    # the gripper write must follow it. Asserting on a prefix rather than on
    # events[first_arm_idx + 1] is load-bearing: with ~8 ticks in the window,
    # the looser form is satisfied by the NEXT tick's write even when the
    # in-tick order is swapped.
    assert events[0] == "gripper", events
    # Only the preflight write may precede the first arm move. Outside a chunk wait,
    # a write is the in-tick one: it must directly follow its arm move and end its
    # tick (the pace marker). Inside a wait it is a deferred flush, with no arm move.
    in_wait, tick_writes = False, 0
    for i, e in enumerate(events):
        if e == "wait>":
            in_wait = True
        elif e == "<wait":
            in_wait = False
        elif e == "gripper" and i > 0 and not in_wait:
            assert events[i - 1] == "arm", events
            assert events[i + 1] == "pace", events  # the write ends its tick
            tick_writes += 1
    assert tick_writes >= 1, events


async def test_do_command_gripper_is_driven_through_a_real_tick():
    """5 driven joints + 1 gripper channel accounted for, and the gripper's
    own component actually receives the policy's action."""
    arm = FakeArm(positions=[0.0] * 5)
    g = FakeDoCommandGripper(position=95.0)
    policy = FakePolicyClient(action_dim=6, action_value=1.0)
    svc = _svc(
        config=_config(
            gripper=_DO_COMMAND_GRIPPER
        ),
        deps=_deps(policy=policy, arm=arm, g=g),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    # Status BEFORE stop, and via its own command: `stop` returns {"ok": True}
    # (service.py:171-172), so reading last_error off its result is a KeyError.
    # This is the established pattern -- see test_service.py:455.
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["last_error"] == ""
    # A policy action of 1.0 is fully closed, which on this driver's scale is 0.0.
    sets = [c["set"] for c in g.commands if "set" in c]
    assert sets, g.commands
    assert sets[-1] == pytest.approx(0.0)


async def test_do_command_gripper_write_order_is_after_arm_move_not_before():
    """Same ordering guarantee the other non-arm_joint variants have.

    See test_gripper_write_order_is_after_arm_move_not_before for why this
    asserts on a prefix rather than on events[first_arm_idx + 1]: with ~8
    ticks in the sleep window, the index-based form is satisfied by the
    NEXT tick's gripper write even when the in-tick order is swapped.
    """
    events = []
    arm = FakeArm(positions=[0.0] * 5)
    g = FakeDoCommandGripper(position=95.0)
    policy = FakePolicyClient(action_dim=6, action_value=1.0)

    real_move = arm.move_to_joint_positions
    real_do = g.do_command

    async def tracked_move(*a, **kw):
        events.append("arm")
        return await real_move(*a, **kw)

    async def tracked_do(command, **kw):
        if "set" in command:
            events.append("gripper")
        return await real_do(command, **kw)

    arm.move_to_joint_positions = tracked_move
    g.do_command = tracked_do

    svc = _svc(
        config=_config(
            gripper=_DO_COMMAND_GRIPPER
        ),
        deps=_deps(policy=policy, arm=arm, g=g),
    )
    orig_wait = svc._wait_for_chunk

    async def marked(*a, **k):
        events.append("wait>")
        try:
            return await orig_wait(*a, **k)
        finally:
            events.append("<wait")

    svc._wait_for_chunk = marked
    orig_pace = svc._pace

    async def paced(*a, **k):
        events.append("pace")
        return await orig_pace(*a, **k)

    svc._pace = paced
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    # Same prefix assertion as the sibling test above, for the same reason.
    assert events[0] == "gripper", events
    # Only the preflight write may precede the first arm move. Outside a chunk wait,
    # a write is the in-tick one: it must directly follow its arm move and end its
    # tick (the pace marker). Inside a wait it is a deferred flush, with no arm move.
    in_wait, tick_writes = False, 0
    for i, e in enumerate(events):
        if e == "wait>":
            in_wait = True
        elif e == "<wait":
            in_wait = False
        elif e == "gripper" and i > 0 and not in_wait:
            assert events[i - 1] == "arm", events
            assert events[i + 1] == "pace", events  # the write ends its tick
            tick_writes += 1
    assert tick_writes >= 1, events


@pytest.mark.parametrize(
    "gripper_block,gripper_factory,expected",
    [
        (
            _DO_COMMAND_GRIPPER,
            lambda: FakeDoCommandGripper(read_key="some_other_key"),
            "some_other_key",
        ),
    ],
    ids=["do_command-read-key-mismatch"],
)
async def test_a_failing_gripper_read_is_caught_before_any_arm_motion(
    gripper_block, gripper_factory, expected
):
    """Both refusals have to surface at *startup*, not mid-episode.

    `len(arm.moves) == 0` alone would pass even with `_preflight_gripper`
    deleted: both of these are `read()` failures, and the tick loop's own
    `gripper.read()` -- called from `ObservationBuilder.build()`, before any arm
    command -- fails for the identical reason on tick 1. `camera.reads == 0` is
    what actually pins it on the probe: `build()` reads the camera and the
    gripper concurrently via `asyncio.gather`, so a failure surfacing from the
    tick's own read would still show >= 1 camera read. Zero reads means the loop
    -- and its `ObservationBuilder` -- never ran at all, which only the
    pre-flight probe can produce. Adapter-level tests in `test_gripper.py`
    cannot prove any of this.

    `action_dim=6` matters: with 5 `state_joint_indices` and `in_state=True` the
    expected dim is 6, and a mismatch would raise in `_check_action_dim` before
    the probe -- passing the arm-motion assertion for entirely the wrong reason.
    """
    arm = FakeArm(positions=[0.0] * 5)
    camera = FakeCamera()
    policy = FakePolicyClient(action_dim=6)
    svc = _svc(
        config=_config(gripper=gripper_block),
        deps=_deps(policy=policy, arm=arm, camera=camera, g=gripper_factory()),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert expected in status["last_error"]
    assert len(arm.moves) == 0, "the arm must never move before the gripper probe fails"
    assert arm.stopped >= 1
    assert camera.reads == 0


async def test_extra_configured_camera_not_needed_by_policy_is_ignored():
    """A camera mapped in config but not requested by the policy's
    image_feature_keys must never be read, let alone cause a failure."""
    arm = FakeArm(positions=[0.0] * 5)
    policy = FakePolicyClient(image_feature_keys=("observation.images.top",))
    unused_camera = FakeCamera(fail=True)  # would blow up the tick if ever read
    svc = _svc(
        config=_config(
            cameras={
                "observation.images.top": "cam",
                "observation.images.wrist": "unused_cam",
            }
        ),
        deps=_deps(policy=policy, arm=arm, unused_cam=unused_camera),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running"
    assert unused_camera.reads == 0


# ---------------------------------------------------------------------------
# stop()
# ---------------------------------------------------------------------------


async def test_stop_halts_the_loop():
    policy = FakePolicyClient()
    svc = _svc(deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.do_command({"command": "stop"})
    calls = policy.infer_calls
    await asyncio.sleep(0.2)
    assert policy.infer_calls == calls


async def test_stop_transitions_to_stopped_not_idle():
    svc = _svc()
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert (await svc.do_command({"command": "status"}))["state"] == "stopped"


async def test_stop_before_any_start_is_safe():
    svc = _svc()
    await svc.do_command({"command": "stop"})  # must not raise
    assert (await svc.do_command({"command": "status"}))["state"] == "idle"


async def test_restart_after_stop_works():
    policy = FakePolicyClient()
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    calls_before_restart = policy.infer_calls
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})
    assert policy.infer_calls > calls_before_restart


# ---------------------------------------------------------------------------
# Error handling: inference failure -- stop_on_error (default True) stops
# the arm and halts.
# ---------------------------------------------------------------------------


async def test_inference_failure_stops_arm_and_records_error():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    policy.fail_infer = True
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "exploded" in status["last_error"]
    assert arm.stopped >= 1


async def test_camera_failure_stops_arm_and_records_error():
    arm = FakeArm(positions=[0.0] * 6)
    camera = FakeCamera(fail=True)
    svc = _svc(deps=_deps(arm=arm, camera=camera))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "camera" in status["last_error"].lower()
    assert arm.stopped >= 1
    assert len(arm.moves) == 0  # the failing tick must never have commanded a move


async def test_camera_failure_never_leaves_the_loop_dead_without_stopping():
    """The mutation this guards against: catching the tick's exception but
    forgetting to call arm.stop() before halting."""
    arm = FakeArm(positions=[0.0] * 6)
    camera = FakeCamera(fail=True)
    svc = _svc(deps=_deps(arm=arm, camera=camera))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "error")
    assert arm.stopped >= 1


async def test_stop_on_error_false_skips_a_single_tick_and_keeps_running():
    # fps=10 (period 0.1s) so a 0.05s sleep reliably captures exactly the
    # first tick's failure -- before a second tick, let alone escalation via
    # starvation_grace_ticks (default 3), can happen.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    policy.fail_infer = True
    svc = _svc(
        config=_config(
            fps=10.0, safety={"max_start_delta_degs": 1000.0, "stop_on_error": False}
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.05)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "running"
    assert "exploded" in status["last_error"]
    assert arm.stopped == 0
    assert len(arm.moves) == 0
    await svc.do_command({"command": "stop"})


async def test_stop_on_error_false_recovers_once_inference_starts_succeeding():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    policy.fail_infer = True
    svc = _svc(
        config=_config(
            # A generous grace bound: this test is about recovery mid-failure,
            # not about the escalation bound itself (see the dedicated
            # escalation test below).
            starvation_grace_ticks=100,
            safety={"max_start_delta_degs": 1000.0, "stop_on_error": False},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    policy.fail_infer = False
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1


async def test_stop_on_error_false_escalates_after_starvation_grace_ticks_exceeded():
    # 113 consecutive failures leaving the loop reporting "running" forever
    # is exactly the hole this bound closes: more than starvation_grace_ticks
    # consecutive failures must stop the arm and halt, regardless of
    # stop_on_error.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    policy.fail_infer = True
    svc = _svc(
        config=_config(
            fps=50.0,
            starvation_grace_ticks=2,
            safety={"max_start_delta_degs": 1000.0, "stop_on_error": False},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=2.0)
    assert "consecutive" in status["last_error"].lower()
    assert "starvation_grace_ticks" in status["last_error"]
    assert arm.stopped >= 1
    assert len(arm.moves) == 0


async def test_consecutive_failure_count_resets_on_a_successful_tick():
    # Without a reset, N-1 sporadic failures interspersed with successes
    # would eventually cross the same threshold as N-in-a-row -- which is
    # not what "consecutive" is supposed to mean. n=1 (one action per chunk)
    # makes every tick call infer(), so waiting for infer_calls to advance
    # gives an exact, non-timing-dependent handle on "exactly one tick has
    # happened since the flag was flipped" -- a blind sleep()-based toggle
    # can't guarantee that and risks two failures landing back to back by
    # scheduling luck alone.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01, n=1)
    svc = _svc(
        config=_config(
            fps=20.0,
            starvation_grace_ticks=1,
            safety={"max_start_delta_degs": 1000.0, "stop_on_error": False},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")

    async def _wait_for_call(target: int) -> None:
        await _wait_until(
            lambda: policy.infer_calls >= target, f"infer_calls to reach {target}"
        )

    for _ in range(6):
        policy.fail_infer = True
        await _wait_for_call(policy.infer_calls + 1)
        policy.fail_infer = False
        await _wait_for_call(policy.infer_calls + 1)

    status = await svc.do_command({"command": "status"})
    assert status["state"] == "running"
    assert arm.stopped == 0  # checked before the explicit stop() below, which legitimately stops it
    await svc.do_command({"command": "stop"})


# ---------------------------------------------------------------------------
# Error handling: arm command failure -- always stops immediately,
# regardless of stop_on_error.
# ---------------------------------------------------------------------------


async def test_arm_failure_stops_immediately():
    arm = FakeArm(positions=[0.0] * 6)
    arm.fail_next_move = True
    svc = _svc(deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert arm.stopped >= 1
    assert status["state"] == "error"


async def test_arm_failure_stops_immediately_even_with_stop_on_error_false():
    arm = FakeArm(positions=[0.0] * 6)
    arm.fail_next_move = True
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0, "stop_on_error": False}),
        deps=_deps(arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert arm.stopped >= 1
    assert status["state"] == "error"


# ---------------------------------------------------------------------------
# Refusals that must happen before any motion.
# ---------------------------------------------------------------------------


async def test_action_dim_mismatch_refuses_to_start():
    policy = FakePolicyClient(action_dim=99)
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "action_dim" in status["last_error"]
    assert len(arm.moves) == 0
    assert arm.stopped >= 1


async def test_gripper_channel_from_checkpoint_with_gripper_type_none_refuses():
    # 5 joints configured, gripper.type defaults to "none", but the policy's
    # action_dim is 6 -- exactly one channel too many. This is the specific,
    # named case (not the generic action_dim mismatch above).
    policy = FakePolicyClient(action_dim=6)
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    # Not just "gripper" (the generic action_dim mismatch message also
    # contains that word, in "no gripper") -- the specific named phrasing,
    # so a mutant that deletes this branch and falls through to the generic
    # message is actually caught.
    assert "checkpoint emits a gripper channel" in status["last_error"]
    assert len(arm.moves) == 0
    assert arm.stopped >= 1


async def test_camera_feature_not_mapped_refuses_and_names_it():
    policy = FakePolicyClient(
        image_feature_keys=("observation.images.top", "observation.images.wrist")
    )
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "observation.images.wrist" in status["last_error"]
    # Not just the key's presence (a bare, un-guarded KeyError on
    # cfg.cameras[key] would also mention the key in its repr) -- the
    # graceful, named phrasing that says *why* it's a problem.
    assert "not" in status["last_error"] and "mapped" in status["last_error"]
    assert len(arm.moves) == 0
    assert arm.stopped >= 1


async def _first_wire_image_shape(policy, arm):
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm, camera=FakeCamera(size=(480, 640))),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    return decode_image(policy.last_infer["images"]["observation.images.top"]).shape[:2]


async def test_frames_go_on_the_wire_at_the_size_the_policy_consumes():
    """The declared shape is what a fine-tune inherited from its base model;
    `preprocess_image_size` is what the policy actually resizes to before its
    vision encoder. Sending the smaller declared shape resamples twice and
    throws away detail the policy is about to ask for -- on smolvla-box-bot,
    256x256 on the wire against a 512x512 preprocess is a 4x pixel loss over
    the training path."""
    policy = FakePolicyClient(preprocess_image_size=(512, 512))
    shape = await _first_wire_image_shape(policy, FakeArm(positions=[0.0] * 6))
    # Not the declared 224x224 that FakePolicyClient reports in
    # input_features, and not the camera's native 480x640 either.
    assert shape == (512, 512)


async def test_declared_shape_is_used_when_the_policy_reports_no_preprocess_size():
    """A policy service older than the field, or a checkpoint whose policy
    does no resize of its own, must keep the previous behaviour rather than
    losing its resize entirely."""
    policy = FakePolicyClient()
    assert policy.preprocess_image_size is None
    shape = await _first_wire_image_shape(policy, FakeArm(positions=[0.0] * 6))
    assert shape == (224, 224)


async def test_first_action_far_from_current_pose_refuses_and_stops():
    # max_start_delta_degs defaults to 15 -- _config()'s own default override
    # (1000.0) must be cleared with safety={} to actually exercise that
    # default. The policy emits 999 for every dimension while the arm sits
    # at 0 -- refuse rather than moving there.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=999.0)
    svc = _svc(config=_config(safety={}), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "start" in status["last_error"].lower() or "pose" in status["last_error"].lower()
    assert len(arm.moves) == 0, "the arm must never have been commanded"
    assert arm.stopped >= 1


async def test_first_action_within_start_delta_is_accepted():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0)  # within default max_start_delta_degs=15
    svc = _svc(config=_config(), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.1)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] != "error"
    assert len(arm.moves) >= 1


# ---------------------------------------------------------------------------
# Mode handling.
# ---------------------------------------------------------------------------


async def test_the_loop_never_touches_rtc_fields():
    # The controller does not run RTC: it must not even look at
    # supports_rtc/relative_actions.
    policy = FakePolicyClient(supports_rtc=False, relative=True)
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.1)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] != "error"


# ---------------------------------------------------------------------------
# reconfigure while running.
# ---------------------------------------------------------------------------


async def test_reconfigure_while_running_stops_and_does_not_resume():
    arm = FakeArm(positions=[0.0] * 6)
    deps = _deps(arm=arm)
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    svc.reconfigure(_config(), deps)
    await asyncio.sleep(0.2)
    assert (await svc.do_command({"command": "status"}))["state"] == "idle"
    assert arm.stopped >= 1


async def test_reconfigure_while_waiting_for_policy_stops_cleanly():
    policy = FakePolicyClient(state="loading")
    arm = FakeArm(positions=[0.0] * 6)
    deps = _deps(policy=policy, arm=arm)
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    assert (await svc.do_command({"command": "status"}))["state"] == "waiting_for_policy"
    svc.reconfigure(_config(), deps)
    await asyncio.sleep(0.1)
    assert (await svc.do_command({"command": "status"}))["state"] == "idle"


async def test_reconfigure_resets_clamp_counts_and_latencies():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0)
    deps = _deps(arm=arm, policy=policy)
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    status_before = await svc.do_command({"command": "status"})
    assert status_before["avg_latency_s"] >= 0

    svc.reconfigure(_config(), deps)
    status_after = await svc.do_command({"command": "status"})
    assert status_after["avg_latency_s"] == 0.0
    assert status_after["clamp_counts"] == {}
    assert status_after["measured_fps"] == 0.0


async def test_can_start_again_shortly_after_reconfigure_cancelled_previous_run():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    deps = _deps(arm=arm, policy=policy)
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)
    svc.reconfigure(_config(), deps)
    await asyncio.sleep(0.1)  # let the cancellation actually settle
    out = await svc.do_command({"command": "start", "task": "t"})
    assert out["ok"] is True
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})


async def test_reconfigure_stops_the_old_arm_not_the_new_one():
    # Every other reconfigure test reuses one `deps` dict and one arm, which
    # cannot catch a mutation that moved the old-arm capture in reconfigure()
    # to *after* _cfg/_deps are rebound -- at that point "the arm named `a`"
    # already resolves to the new arm, and the stop would silently target
    # the wrong object. Two distinct FakeArm instances make that observable.
    old_arm = FakeArm(positions=[0.0] * 6)
    new_arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    svc = _svc(deps=_deps(policy=policy, arm=old_arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.1)

    new_deps = _deps(policy=policy, arm=new_arm)
    svc.reconfigure(_config(), new_deps)
    await asyncio.sleep(0.1)

    assert old_arm.stopped >= 1
    assert new_arm.stopped == 0


async def test_start_resets_telemetry_from_a_previous_run():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.15)
    await svc.do_command({"command": "stop"})
    status_before = await svc.do_command({"command": "status"})
    assert status_before["avg_latency_s"] > 0
    assert status_before["measured_fps"] > 0

    await svc.do_command({"command": "start", "task": "t"})
    status_immediately_after = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status_immediately_after["avg_latency_s"] == 0.0
    assert status_immediately_after["measured_fps"] == 0.0


async def test_last_error_is_cleared_on_start_after_a_previous_failure():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient()
    policy.fail_infer = True
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert status["last_error"] != ""

    policy.fail_infer = False
    await svc.do_command({"command": "start", "task": "t"})
    status_immediately_after = await svc.do_command({"command": "status"})
    assert status_immediately_after["last_error"] == ""
    await asyncio.sleep(0.1)
    await svc.do_command({"command": "stop"})


# ---------------------------------------------------------------------------
# close()
# ---------------------------------------------------------------------------


async def test_close_stops_the_arm():
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.close()
    assert arm.stopped >= 1


async def test_close_cancels_the_loop():
    policy = FakePolicyClient()
    svc = _svc(deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.close()
    calls = policy.infer_calls
    await asyncio.sleep(0.2)
    assert policy.infer_calls == calls


async def test_close_before_any_start_is_safe():
    svc = _svc()
    await svc.close()  # must not raise


async def test_close_while_waiting_for_policy_stops_the_arm():
    policy = FakePolicyClient(state="loading")
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await svc.close()
    assert arm.stopped >= 1


# ---------------------------------------------------------------------------
# status()
# ---------------------------------------------------------------------------


async def test_status_reports_clamp_counts():
    svc = _svc()
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    await svc.do_command({"command": "stop"})
    assert "clamp_counts" in await svc.do_command({"command": "status"})


async def test_status_reports_every_documented_field():
    svc = _svc()
    status = await svc.do_command({"command": "status"})
    for key in (
        "state",
        "avg_latency_s",
        "expected_latency_s",
        "regime",
        "rebases",
        "skipped_rows",
        "measured_fps",
        "clamp_counts",
        "starved_ticks",
        "reanchors",
        "arm_write",
        "stream_interp",
        "stream_points_sent",
        "timing",
        "last_error",
    ):
        assert key in status, f"missing status field: {key}"


async def test_status_last_error_is_empty_string_before_any_failure():
    svc = _svc()
    assert (await svc.do_command({"command": "status"}))["last_error"] == ""


async def test_status_avg_latency_reflects_recorded_latencies():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.2)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["avg_latency_s"] > 0


# ---------------------------------------------------------------------------
# Timing: measured_fps reflects reality; overrun warns; no busy-wait.
# ---------------------------------------------------------------------------


async def test_measured_fps_reflects_the_configured_pace():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(config=_config(fps=20.0), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.5)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    # Tight enough to catch a 2x pacing error (a mutant doubling `period`
    # would land near 10, not near 20) while still tolerating real scheduling
    # jitter under a test runner.
    assert 12.0 < status["measured_fps"] < 35.0


async def test_measured_fps_reflects_actual_pace_not_the_configured_target():
    # The single most misleading thing measured_fps could report: a
    # hardcoded `self._measured_fps = cfg.fps` would show ~200 here and this
    # must fail. fps=200 (period 5ms) is configured, but every tick is
    # forced to take ~50ms by the policy's own artificial delay, so the real
    # achieved pace is ~20fps -- nowhere near the configured target.
    # n=1: without this, the loop only waits out infer_delay_s once every
    # n_action_steps ticks -- the other ticks sample the landed chunk
    # almost instantly, and the *last* tick
    # before status() happens to be sampled could easily be one of those
    # fast ones, making measured_fps report near the configured target by
    # accident rather than the forced-slow actual pace.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01, n=1)
    policy.infer_delay_s = 0.05
    svc = _svc(config=_config(fps=200.0), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.sleep(0.3)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert 5.0 < status["measured_fps"] < 40.0


async def test_tick_overrun_warns_instead_of_silently_drifting(caplog):
    # A slow arm write, not a slow inference: waiting for a chunk restarts the
    # tick deliberately (TickSchedule.restart) and is not an overrun.
    class SlowArm(FakeArm):
        async def move_to_joint_positions(self, *a, **kw):
            await asyncio.sleep(0.05)  # much longer than the 1/200s budget below
            return await super().move_to_joint_positions(*a, **kw)

    arm = SlowArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(config=_config(fps=200.0), deps=_deps(policy=policy, arm=arm))
    with caplog.at_level(logging.WARNING, logger="vla.controller.service"):
        await svc.do_command({"command": "start", "task": "t"})
        await asyncio.sleep(0.2)
        await svc.do_command({"command": "stop"})
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("overran" in m for m in warnings), warnings


async def test_a_frozen_process_stops_the_run_instead_of_resuming():
    # SIGSTOP on the module: nothing in the process runs, so no RPC timeout can
    # fire; on resume the pending read returns at once. Blocking the event loop
    # with time.sleep inside a read reproduces that.
    class FreezingArm(FakeArm):
        reads = 0

        async def get_joint_positions(self, **kwargs):
            self.reads += 1
            if self.reads == 5:
                time.sleep(0.5)  # noqa: ASYNC251 - freezes the loop on purpose
            return await super().get_joint_positions(**kwargs)

    arm = FreezingArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(
            rpc_timeout_s=0.1,
            safety={"max_start_delta_degs": 1000.0, "stop_on_error": False},
        ),
        deps=_deps(policy=FakePolicyClient(action_value=0.01), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "late" in status["last_error"]
    assert arm.stopped >= 1


# ---------------------------------------------------------------------------
# The loop must not block the event loop -- responsiveness-ticker technique
# from Task 7 (tests/policy/test_service.py).
# ---------------------------------------------------------------------------


async def test_slow_infer_does_not_block_the_event_loop():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    policy.infer_delay_s = 0.3
    svc = _svc(config=_config(fps=5.0), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    await asyncio.sleep(0.3)
    ticker_task.cancel()
    try:
        await ticker_task
    except asyncio.CancelledError:
        pass

    await svc.do_command({"command": "stop"})

    assert ticks > 100, (
        f"event loop only ticked {ticks} times in 0.3s while a slow infer was in "
        "flight -- the controller loop is likely blocking the event loop"
    )


# ---------------------------------------------------------------------------
# Observation warn thresholds are wired through config, not hardcoded.
# ---------------------------------------------------------------------------


async def test_stale_frame_warn_threshold_is_configurable_through_the_controller(caplog):
    import datetime

    stale_camera = FakeCamera(
        captured_at=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)
    )
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(
        config=_config(stale_frame_warn_s=0.05),
        deps=_deps(policy=policy, arm=arm, camera=stale_camera),
    )
    with caplog.at_level(logging.WARNING, logger="vla.controller.observation"):
        await svc.do_command({"command": "start", "task": "t"})
        await asyncio.sleep(0.15)
        await svc.do_command({"command": "stop"})
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("stale" in m.lower() for m in warnings), warnings


async def test_high_stale_frame_warn_threshold_suppresses_the_warning(caplog):
    import datetime

    stale_camera = FakeCamera(
        captured_at=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)
    )
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(
        config=_config(stale_frame_warn_s=100.0),
        deps=_deps(policy=policy, arm=arm, camera=stale_camera),
    )
    with caplog.at_level(logging.WARNING, logger="vla.controller.observation"):
        await svc.do_command({"command": "start", "task": "t"})
        await asyncio.sleep(0.15)
        await svc.do_command({"command": "stop"})
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert not any("stale" in m.lower() for m in warnings), warnings


async def test_duration_warn_threshold_is_configurable_through_the_controller(caplog):
    # duration_warn_s=0.0 means any positive observation-assembly duration
    # warns -- proof the field is actually threaded through to
    # ObservationBuilder, not silently dropped.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(
        config=_config(duration_warn_s=0.0),
        deps=_deps(policy=policy, arm=arm),
    )
    with caplog.at_level(logging.WARNING, logger="vla.controller.observation"):
        await svc.do_command({"command": "start", "task": "t"})
        await asyncio.sleep(0.1)
        await svc.do_command({"command": "stop"})
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("observation assembly took" in m for m in warnings), warnings


async def test_high_duration_warn_threshold_suppresses_the_warning(caplog):
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=0.01)
    svc = _svc(
        config=_config(duration_warn_s=100.0),
        deps=_deps(policy=policy, arm=arm),
    )
    with caplog.at_level(logging.WARNING, logger="vla.controller.observation"):
        await svc.do_command({"command": "start", "task": "t"})
        await asyncio.sleep(0.1)
        await svc.do_command({"command": "stop"})
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert not any("observation assembly took" in m for m in warnings), warnings


# ---------------------------------------------------------------------------
# Dependency-key handling: production dependencies arrive keyed by an object
# with a `.name` attribute (a ResourceName), not always a bare string.
# ---------------------------------------------------------------------------


class _NamedKey:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"_NamedKey({self.name!r})"


async def test_dependency_keys_with_name_attribute_are_resolved():
    policy = FakePolicyClient()
    arm = FakeArm(positions=[0.0] * 6)
    camera = FakeCamera()
    deps = {
        _NamedKey("p"): policy,
        _NamedKey("a"): arm,
        _NamedKey("cam"): camera,
    }
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    await asyncio.sleep(0.1)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] != "error"


# ---------------------------------------------------------------------------
# Overlap regime -- end to end through the real controller loop.
# ---------------------------------------------------------------------------


async def test_overlap_regime_end_to_end_commands_the_arm():
    # n=50 at 50 fps is a 1 s chunk: a millisecond fake inference is far
    # inside the overlap bound, and margin_s=0.5 makes poll() fire the second
    # request about halfway through it, while the plan still runs.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(n=50)
    svc = _svc(config=_config(fps=50.0), margin_s=0.5, deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    # Call 1 is the controller's warm-up and call 2 the first fill, so call 3
    # is the one poll() fires mid-plan.
    await _wait_until(lambda: policy.infer_calls >= 3, "a poll-fired inference", timeout=1.5)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["regime"] == "overlap"
    assert status["starved_ticks"] == 0  # fired on buffer time, landed before the plan ran out
    assert len(arm.moves) >= 1


# ---------------------------------------------------------------------------
# unused_image_features (Task: smolvla_base inheritance) end-to-end: the
# REAL policy service (vla.policy.service.VLAPolicy) over FakePolicyBackend
# stands in for "p" here, not the duck-typed FakePolicyClient every other
# test in this file uses -- the point is to prove the actual
# PolicyConfig.unused_image_features -> LeRobotBackend/FakePolicyBackend ->
# specs.image_feature_keys pipeline, not a hand-rolled stand-in for it. No
# torch/lerobot required: FakePolicyBackend exists precisely so this is
# exercisable without either.
# ---------------------------------------------------------------------------


async def test_controller_runs_when_policy_declares_more_cameras_than_are_mapped(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_text("{}")

    declared_cameras = (
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    )
    policy = VLAPolicy("p")
    policy._backend_factory = lambda: FakePolicyBackend(
        action_dim=5, n_action_steps=4, camera_keys=declared_cameras
    )
    policy_attrs = Struct()
    policy_attrs.update({
        "model_path": str(tmp_path),
        # camera3 is a checkpoint artifact this robot never wires up --
        # exactly the smolvla_base 3-camera inheritance case.
        "unused_image_features": ["observation.images.camera3"],
    })
    policy.reconfigure(
        ServiceConfig(
            name="p",
            api="rdk:service:generic",
            model="viam-labs:vla:policy",
            attributes=policy_attrs,
        ),
        {},
    )
    await policy.await_ready()

    arm = FakeArm(positions=[0.0] * 5)
    svc = _svc(
        config=_config(
            cameras={
                "observation.images.camera1": "cam1",
                "observation.images.camera2": "cam2",
                # camera3 is deliberately unmapped: the controller must
                # never need to know it exists, let alone read/encode it.
            },
            state_joint_indices=[0, 1, 2, 3, 4],
        ),
        deps=_deps(
            policy=policy,
            arm=arm,
            cam1=FakeCamera(),
            cam2=FakeCamera(),
        ),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "running", "error")
    assert status["state"] == "running"
    # "running" is set before the first tick runs, so waiting for the move
    # itself is what makes this assertion deterministic -- stopping straight
    # off the state flip raced the first arm command.
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert len(arm.moves) >= 1


async def test_inferred_wiring_end_to_end_through_the_policy_service(tmp_path):
    from viam.utils import dict_to_struct, struct_to_dict

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_text("{}")
    n = 6
    policy = VLAPolicy("p")
    policy._backend_factory = lambda: FakePolicyBackend(
        action_dim=n,
        state_dim=n,
        n_action_steps=4,
        camera_keys=["observation.images.top_cam"],
        info={"fps": 50.0, "state_names": [f"joint_{i}" for i in range(n)]},
    )
    policy_attrs = Struct()
    policy_attrs.update({"model_path": str(tmp_path)})
    policy.reconfigure(
        ServiceConfig(
            name="p",
            api="rdk:service:generic",
            model="viam-labs:vla:policy",
            attributes=policy_attrs,
        ),
        {},
    )
    await policy.await_ready()

    # The wire contract: what a real gRPC hop does to the specs dict.
    specs = struct_to_dict(dict_to_struct(await policy.do_command({"command": "specs"})))
    assert isinstance(specs["state_names"], list)
    assert all(isinstance(x, str) for x in specs["state_names"])
    assert specs["fps"] == 50.0

    arm = FakeArm(positions=[0.0] * n)
    svc = _svc(
        config=_config(cameras=["top-cam"], state_joint_indices=[]),
        deps=_deps(policy=policy, arm=arm, **{"top-cam": FakeCamera()}),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "running", "error")
    assert status["state"] == "running"
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert svc._cfg.cameras == {"observation.images.top_cam": "top-cam"}
    assert svc._cfg.state_joint_indices == list(range(n))


async def test_stop_cancels_a_background_inference_not_on_the_call_stack():
    """The background inference is not always on the loop task's own await
    stack -- a request `poll()` fired while the plan still runs is not
    awaited by the loop, so cancelling the loop task alone does not reach
    it. `_stop()` must still reach it via `InferenceLoop.close()`, or it
    would keep running orphaned past the point the controller reports
    stopped."""

    class ControllablePolicy(FakePolicyClient):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.second_call_started = asyncio.Event()
            self.hang = asyncio.Event()

        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer":
                self.infer_calls += 1
                if self.infer_calls == 2:
                    self.second_call_started.set()
                    await self.hang.wait()  # never released in this test
                chunk = np.full((self.n, self.action_dim), self.action_value, dtype=np.float32)
                return {
                    "actions": encode_matrix(chunk),
                    "raw_actions": encode_matrix(chunk),
                    "latency_s": 0.001,
                }
            return await super().do_command(command, **kwargs)

    arm = FakeArm(positions=[0.0] * 6)
    # A 1 s chunk and margin_s=0.5: poll() fires the 2nd request with about
    # half the plan left, so the loop is still sampling, not in wait(), at stop.
    policy = ControllablePolicy(n=100)
    svc = _svc(
        config=_config(fps=100.0),
        margin_s=0.5,
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await asyncio.wait_for(policy.second_call_started.wait(), timeout=2.0)
    # The 2nd inference is now hung in the background, independent of
    # whatever tick the loop task itself happens to be suspended on.
    await asyncio.sleep(0.05)
    await svc.do_command({"command": "stop"})

    assert svc._inference._inflight is None


# ---------------------------------------------------------------------------
# status.starved_ticks: cumulative, distinct from the escalation counter.
# ---------------------------------------------------------------------------


async def test_status_reports_starved_ticks_zero_before_any_starvation():
    svc = _svc()
    assert (await svc.do_command({"command": "status"}))["starved_ticks"] == 0


async def test_status_starved_ticks_increments_while_holding_position():
    # n=4 at 50 fps is an 80 ms chunk against a 200 ms inference: the plan
    # runs out after every landing, and each wait for the next is starved.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(n=4)
    policy.infer_delay_s = 0.2
    svc = _svc(
        config=_config(fps=50.0, safety={"max_start_delta_degs": 1000.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_until(
        lambda: svc._status()["starved_ticks"] > 0 and svc._status(), "a starved wait"
    )
    await svc.do_command({"command": "stop"})
    assert status["starved_ticks"] > 0
    assert status["state"] == "running"  # starvation is not a failure


async def test_starved_ticks_does_not_carry_over_across_a_restart():
    # Same reasoning as the existing "restart must not report the previous
    # run's telemetry" guarantee for avg_latency_s/measured_fps/clamp_counts
    # -- a fresh start() must not report yesterday's starved_ticks as if
    # they belonged to a run that has not produced a single tick yet.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(n=4)
    policy.infer_delay_s = 0.2
    cfg = _config(fps=50.0, safety={"max_start_delta_degs": 1000.0})
    svc = _svc(config=cfg, deps=_deps(policy=policy, arm=arm))

    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: svc._status()["starved_ticks"] > 0, "a starved wait")
    await svc.do_command({"command": "stop"})

    # Restart the *same* controller instance directly (no reconfigure() in
    # between, which has its own reset) -- this isolates start()'s own
    # reset of starved_ticks specifically.
    await svc.do_command({"command": "start", "task": "t"})
    status = await svc.do_command({"command": "status"})
    assert status["starved_ticks"] == 0
    await svc.do_command({"command": "stop"})


@pytest.mark.parametrize("cls", [FakeArm, StalledArm])
async def test_fake_arm_records_the_extra_it_was_called_with(cls):
    """`extra` carries the driver-facing wait flag, so a fake that discards it
    cannot verify what the controller actually sent. Both arm fakes record it:
    `StalledArm` overrides the method wholesale, so its copy of the append is
    the one an edit will forget.
    """
    from viam.proto.component.arm import JointPositions

    arm = cls(positions=[0.0] * 6)
    await arm.move_to_joint_positions(JointPositions(values=[0.0] * 6), extra={"wait": False})
    assert arm.move_extras == [{"wait": False}]
    assert len(arm.moves) == len(arm.move_extras)

    arm2 = cls(positions=[0.0] * 6)
    await arm2.move_to_joint_positions(JointPositions(values=[0.0] * 6))
    assert arm2.move_extras == [None]
    assert len(arm2.moves) == len(arm2.move_extras)


async def _extras_from_a_run(config=None):
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(config=config or _config(), deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert arm.move_extras, "the arm was never commanded"
    return arm.move_extras


async def test_arm_move_asks_every_known_driver_not_to_wait_for_settle():
    """A driver that blocks until the arm settles burns the whole tick budget
    waiting for a setpoint the next tick is about to replace.

    All three spellings ship together because drivers disagree on the key and
    silently ignore ones they do not know. Sending only `wait` was measured
    against a ufactory xArm -- which parses `waitAtEnd`, not `wait` -- at
    ticks of 0.26-1.49s against a 0.100s budget.
    """
    extras = await _extras_from_a_run()
    for e in extras:
        assert e["wait"] is False, e          # so-101
        assert e["waitAtEnd"] is False, e     # ufactory xArm
        assert e["interpolate"] is False, e   # xArm: skip the interpolation loop


async def test_arm_move_extra_values_are_real_booleans_not_truthy_stand_ins():
    """xArm compares `extra["waitAtEnd"] == false` against an `any`, so `0` or
    `"false"` would not match and the arm would silently keep blocking."""
    for e in await _extras_from_a_run():
        for key in ("wait", "waitAtEnd", "interpolate"):
            assert isinstance(e[key], bool), (key, type(e[key]))


async def test_arm_move_extra_is_overridable_and_replaces_rather_than_merges():
    """A driver may need a different motion mode (xArm's `direct` for
    point-to-point instead of servo), which can require *removing* a default
    key. Merging would make that impossible."""
    extras = await _extras_from_a_run(
        _config(arm_move_extra={"direct": True, "waitAtEnd": False})
    )
    for e in extras:
        assert e == {"direct": True, "waitAtEnd": False}, e


async def test_empty_arm_move_extra_sends_nothing_rather_than_the_default():
    # `{}` is a real choice -- restore whatever the driver does by default --
    # and must be distinguishable from "key absent".
    for e in await _extras_from_a_run(_config(arm_move_extra={})):
        assert e == {}, e


# ---------------------------------------------------------------------------
# action_space="delta-ee"
#
# The joints path is exercised by everything above. These cover the four
# places the two spaces diverge -- observation source, safety layer, arm call,
# unit conversion -- plus the one behaviour that has no joints counterpart: a
# `move_to_position` refusal being survivable.
# ---------------------------------------------------------------------------


def _delta_ee_config(**overrides):
    attrs = {
        "policy_service": "p",
        "arm": "a",
        "cameras": {"observation.images.top": "cam"},
        "action_space": "delta-ee",
        "fps": 50.0,
    }
    attrs.update(overrides)
    s = Struct()
    s.update(attrs)
    return ServiceConfig(
        name="c", api="rdk:service:generic", model="viam-labs:vla:controller", attributes=s
    )


def _delta_ee_policy(**kw):
    """A checkpoint shaped like the xarm-open-box-eedelta one: 9 in, 6 out."""
    kw.setdefault("action_dim", 6)
    kw.setdefault("state_dim", 9)
    return FakePolicyClient(**kw)


async def _wait_for_first_pose_move(arm, timeout=2.0):
    await _wait_until(lambda: arm.pose_moves, "the arm's first pose move", timeout=timeout)


async def test_delta_ee_passes_arm_move_extra_to_move_to_position():
    """The pose path must carry the same non-blocking flags as the joints path.

    Without this, an operator's `arm_move_extra` is parsed and silently never
    sent under `delta-ee`, and a driver that blocks until settle burns the tick
    budget exactly as #8 measured on the joints path.
    """
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(arm_move_extra={"direct": True, "waitAtEnd": False}),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    assert arm.pose_move_extras, "the arm was never commanded"
    for e in arm.pose_move_extras:
        assert e == {"direct": True, "waitAtEnd": False}, e


async def test_delta_ee_commands_move_to_position_not_joint_positions():
    arm = FakeArm()
    svc = _svc(
        _delta_ee_config(),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    assert arm.pose_moves, "the delta-ee path must use move_to_position"
    assert arm.moves == [], "it must never write joint positions"


async def test_delta_ee_composes_the_delta_onto_the_measured_pose():
    """The end-to-end conversion, checked against the converter's own math.

    A zero delta is the sharpest version of this: the commanded pose must be
    the measured one, to floating point. Anything that transposes, inverts, or
    world-frames the rotation moves the tool while the policy asked for
    nothing.
    """
    from vla.controller.pose import orientation_vector, pose_state, state_rotation

    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    expected = orientation_vector(state_rotation(pose_state({"pose": {
        "x": 305.4, "y": -12.75, "z": 231.9,
        "o_x": 0.0139, "o_y": -0.0271, "o_z": -0.9995, "theta": 41.7,
    }})))
    commanded = arm.pose_moves[0]
    assert commanded.x == pytest.approx(305.4, abs=1e-4)
    assert commanded.y == pytest.approx(-12.75, abs=1e-4)
    assert commanded.z == pytest.approx(231.9, abs=1e-4)
    assert commanded.o_x == pytest.approx(expected["o_x"], abs=1e-6)
    assert commanded.o_y == pytest.approx(expected["o_y"], abs=1e-6)
    assert commanded.o_z == pytest.approx(expected["o_z"], abs=1e-6)
    assert commanded.theta == pytest.approx(expected["theta"], abs=1e-4)


async def test_delta_ee_translation_lands_where_state_compose_puts_it():
    """A non-zero translation delta, through the controller's own code path.

    `action_value=2.0` makes every channel 2.0, so the position must advance
    by exactly 2 mm on each axis. The ceilings are raised so nothing clamps
    and the composition itself is what is visible.
    """
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(
            safety={"max_tcp_delta_mm": 1000.0, "max_tcp_rot_delta_rads": 100.0}
        ),
        _deps(policy=_delta_ee_policy(action_value=2.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    commanded = arm.pose_moves[0]
    assert commanded.x == pytest.approx(307.4, abs=1e-3)
    assert commanded.y == pytest.approx(-10.75, abs=1e-3)
    assert commanded.z == pytest.approx(233.9, abs=1e-3)


async def test_delta_ee_ticks_compound_onto_the_previous_pose():
    """Relative actions only work if each tick reads the arm again."""
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(
            safety={"max_tcp_delta_mm": 1000.0, "max_tcp_rot_delta_rads": 100.0}
        ),
        _deps(policy=_delta_ee_policy(action_value=1.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.pose_moves) >= 3, "three pose moves")
    await svc.do_command({"command": "stop"})

    xs = [p.x for p in arm.pose_moves[:3]]
    assert xs[1] == pytest.approx(xs[0] + 1.0, abs=1e-3)
    assert xs[2] == pytest.approx(xs[1] + 1.0, abs=1e-3)


async def test_the_cartesian_clamp_fires_on_an_over_large_delta():
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(safety={"max_tcp_delta_mm": 5.0}),
        _deps(policy=_delta_ee_policy(action_value=100.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})

    assert status["clamp_counts"]["translation"] >= 1
    # 100 mm on each of three axes is a 173.2 mm step; clamped to a 5 mm
    # total, and along the same heading because the clamp scales rather than
    # clips.
    commanded = arm.pose_moves[0]
    step = np.linalg.norm([commanded.x - 305.4, commanded.y + 12.75, commanded.z - 231.9])
    assert float(step) == pytest.approx(5.0, abs=1e-3)


async def test_delta_ee_reports_clamp_counts_in_status_like_the_joints_path():
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["clamp_counts"] == {}


async def test_action_units_in_metres_and_degrees_are_converted_before_composing():
    """The per-segment conversion, proven end to end.

    Every channel is 0.002. Read as metres and degrees -- what this config
    declares -- the position advances 2 mm and the rotation by 3.5e-5 rad.
    Read as the working units instead, the position would advance 0.002 mm
    and the rotation by 0.002 rad: both are asserted against, because a
    conversion that fired on the wrong segment would hit exactly one of them.
    """
    arm = FakeArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(
            action_units={"translation": "meters", "rotation": "degrees"},
            safety={"max_tcp_delta_mm": 1000.0, "max_tcp_rot_delta_rads": 100.0},
        ),
        _deps(policy=_delta_ee_policy(action_value=0.002), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    from vla.controller.pose import pose_state, state_delta

    commanded = arm.pose_moves[0]
    assert commanded.x == pytest.approx(307.4, abs=1e-4)
    assert commanded.x != pytest.approx(305.402, abs=1e-4), "translation was not converted"

    before = pose_state({"pose": {
        "x": 305.4, "y": -12.75, "z": 231.9,
        "o_x": 0.0139, "o_y": -0.0271, "o_z": -0.9995, "theta": 41.7,
    }})
    after = pose_state({"pose": {
        "x": commanded.x, "y": commanded.y, "z": commanded.z,
        "o_x": commanded.o_x, "o_y": commanded.o_y,
        "o_z": commanded.o_z, "theta": commanded.theta,
    }})
    rotated = float(np.linalg.norm(state_delta(before, after)[3:]))
    assert rotated == pytest.approx(np.deg2rad(0.002) * np.sqrt(3), rel=1e-3)
    assert rotated != pytest.approx(0.002 * np.sqrt(3), rel=1e-3), "rotation read as radians"


async def test_the_policys_state_is_the_nine_dim_pose_vector():
    """What actually goes over the wire to the policy service."""
    from vla.wire import decode_vector

    class RecordingPolicy(FakePolicyClient):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.states = []

        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer":
                self.states.append(decode_vector(command["state"]))
            return await super().do_command(command, **kwargs)

    policy = RecordingPolicy(action_dim=6, state_dim=9, action_value=0.0)
    arm = FakeArm(pose=default_pose())
    svc = _svc(_delta_ee_config(), _deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_pose_move(arm)
    await svc.do_command({"command": "stop"})

    assert policy.states[0].shape == (9,)
    np.testing.assert_allclose(policy.states[0][:3], [305.4, -12.75, 231.9], rtol=1e-5)


# --- dimension and capability refusals, all before any motion --------------


async def test_refuses_a_checkpoint_whose_action_is_not_six_dimensional():
    arm = FakeArm()
    svc = _svc(
        _delta_ee_config(), _deps(policy=_delta_ee_policy(action_dim=7), arm=arm)
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "action_dim mismatch" in status["last_error"]
    assert arm.pose_moves == []


async def test_refuses_a_checkpoint_whose_state_is_not_nine_dimensional():
    arm = FakeArm()
    svc = _svc(
        _delta_ee_config(), _deps(policy=_delta_ee_policy(state_dim=6), arm=arm)
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "state_dim mismatch" in status["last_error"]
    assert arm.pose_moves == []


async def test_refuses_an_arm_that_cannot_report_its_end_position():
    """Before any motion, the way `_check_joint_indices` does for joints."""
    arm = PoselessArm()
    svc = _svc(_delta_ee_config(), _deps(policy=_delta_ee_policy(), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "get_end_position" in status["last_error"]
    assert arm.pose_moves == []


async def test_refuses_an_arm_whose_pose_has_a_degenerate_orientation():
    from viam.proto.common import Pose

    arm = FakeArm(pose=Pose(x=1.0, y=2.0, z=3.0, o_x=0.0, o_y=0.0, o_z=0.0, theta=0.0))
    svc = _svc(_delta_ee_config(), _deps(policy=_delta_ee_policy(), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "zero length" in status["last_error"]
    assert arm.pose_moves == []


# --- move_to_position refusals ---------------------------------------------


async def test_a_planning_failure_does_not_wedge_the_loop():
    """An unreachable target is survivable; the joints path has no analogue.

    `move_to_position` runs the driver's IK, which can decline a
    kinematically unreachable pose while the hardware is fine -- and declines
    before commanding motion. Because the action is relative, the next tick
    recomposes from the measured pose, so skipping is self-healing.
    """
    arm = RefusingArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(starvation_grace_ticks=100),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: arm.refusals >= 3, "three refused moves")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})

    assert status["state"] == "running", "a refusal must not halt the loop"
    assert arm.refusals >= 3, "the loop must keep trying"


async def test_consecutive_planning_failures_are_bounded():
    """Survivable is not unbounded: a genuinely stuck arm must still halt."""
    arm = RefusingArm(pose=default_pose())
    svc = _svc(
        _delta_ee_config(starvation_grace_ticks=2),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "move_to_position refusals" in status["last_error"]
    assert arm.stopped >= 1, "the arm must be stopped on the way out"


async def test_a_recovered_planning_failure_resets_the_counter():
    """One bad tick in the middle of a good episode must not accumulate."""
    arm = FakeArm(pose=default_pose())
    arm.fail_next_pose_move = True
    svc = _svc(
        _delta_ee_config(starvation_grace_ticks=1),
        _deps(policy=_delta_ee_policy(action_value=0.0), arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.pose_moves) >= 3, "three successful moves")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running"


async def test_the_startup_log_states_the_implied_tool_speed_and_the_joint_limit_source(caplog):
    """`move_to_position` takes no speed argument, so the log is the only
    place an operator can read what their per-tick ceiling implies."""
    with caplog.at_level(logging.INFO):
        _svc(_delta_ee_config(fps=10.0), _deps(policy=_delta_ee_policy()))
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("400.0000 mm/s" in m for m in messages)
    assert any("arm driver" in m for m in messages)


# ---------------------------------------------------------------------------
# arm_write: "stream"
# ---------------------------------------------------------------------------


def _stream_config(**overrides):
    return _config(
        fps=30.0,
        arm_write="stream",
        stream_hz=90.0,
        safety={"max_start_delta_degs": 1000.0, "max_vel_degs_per_sec": 3000.0},
        **overrides,
    )


class _IncrementingPolicy(FakePolicyClient):
    """A new, larger `action_value` on every `infer()` call.

    A constant action would clamp to the same target every tick here: under
    `arm_write: "stream"` the arm's measured position never changes (that
    path never calls `move_to_joint_positions`), so the safety clamp -- which
    measures against the *measured* position -- would recompute the identical
    target each time. Driving genuinely distinct, increasing targets is what
    makes the chaining assertion below actually exercise the interpolation
    math instead of trivially matching a value that never moved.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ticks = 0

    async def do_command(self, command, **kwargs):
        if command.get("command") == "infer":
            self._ticks += 1
            self.action_value = float(self._ticks)
        return await super().do_command(command, **kwargs)


async def test_stream_mode_sends_a_rest_point_then_densified_ticks():
    arm = FakeArm(positions=[0.0] * 6)
    policy = _IncrementingPolicy(n=1)  # one action per chunk: infer() every tick
    # Linear, so each group is exactly `interpolate`'s output; cubic chaining is
    # covered in test_trajectory.py.
    svc = _svc(config=_stream_config(stream_interp="linear"), deps=_deps(policy=policy, arm=arm))
    n = round(90.0 / 30.0)

    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.stream_points) >= 1 + 3 * n, "at least 3 ticks streamed")
    await svc.do_command({"command": "stop"})

    points = arm.stream_points
    assert points[0].time.total_seconds() == 0.0
    assert points[0].positions == [0.0] * 6
    assert len(points) > 1
    assert (len(points) - 1) % n == 0

    times = [p.time for p in points]
    assert all(a < b for a, b in zip(times, times[1:]))

    groups = [points[1 + i * n : 1 + (i + 1) * n] for i in range((len(points) - 1) // n)]
    for prev_group, next_group in zip(groups, groups[1:]):
        prev_target = prev_group[-1].positions
        next_target = next_group[-1].positions
        assert prev_target != next_target, "the policy must actually move between ticks"
        # The chaining assertion that matters: this group's points must be
        # exactly `interpolate(prev_target, next_target, n)` -- i.e. the
        # prior group's last (clamped) target really is the `prev` this
        # group interpolated from, not some stale or frozen value.
        assert [p.positions for p in next_group] == interpolate(prev_target, next_target, n)
        # Monotone within the group: every joint moves in one direction.
        for j in range(len(next_target)):
            column = [p.positions[j] for p in next_group]
            assert column == sorted(column) or column == sorted(column, reverse=True)

    assert arm.stream_extra == dict(DEFAULT_ARM_MOVE_EXTRA)
    assert arm.moves == []


async def test_stream_mode_stop_closes_the_stream_and_stops_the_arm():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0, n=4)
    svc = _svc(config=_stream_config(), deps=_deps(policy=policy, arm=arm))

    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.stream_points) > 1, "at least one streamed tick")
    status = await svc.do_command({"command": "status"})
    assert status["arm_write"] == "stream"
    assert status["stream_interp"] == "cubic"
    assert status["stream_points_sent"] > 1

    await svc.do_command({"command": "stop"})
    assert arm.stream_closed is True
    assert arm.stopped >= 1
    # The count must survive the stream being torn down and self._stream
    # going to None -- persisted in self._stream_points_sent.
    assert (await svc.do_command({"command": "status"}))["stream_points_sent"] > 1


async def test_stream_mode_reconfigure_closes_the_stream_before_stopping_the_arm():
    # Cancelling the loop does not tear the stream down, and reconfigure drops
    # the only reference to it: without an explicit close the driver RPC stays
    # open for the life of the process.
    class _OrderedArm(FakeArm):
        async def stop(self, **kwargs):
            self.closed_at_stop = self.stream_closed
            await super().stop(**kwargs)

    arm = _OrderedArm(positions=[0.0] * 6)
    deps = _deps(policy=FakePolicyClient(action_value=1.0, n=4), arm=arm)
    svc = _svc(config=_stream_config(), deps=deps)

    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.stream_points) > 1, "at least one streamed tick")
    svc.reconfigure(_stream_config(), deps)
    await _wait_until(lambda: arm.stopped >= 1, "the old arm stopped")

    assert arm.stream_closed is True
    assert arm.closed_at_stop is True


async def test_stream_mode_unstreamable_arm_refuses_before_motion():
    """The RPC is rejected before `check()` ever gets to `send()`: no rest
    point, no motion point, nothing reaches the arm."""
    arm = UnstreamableArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0, n=4)
    svc = _svc(config=_stream_config(), deps=_deps(policy=policy, arm=arm))

    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "arm_write" in status["last_error"]
    assert arm.stream_points == []
    assert arm.stopped >= 1


async def test_stream_mode_arm_fault_mid_trajectory_halts_and_stops_arm():
    arm = FakeArm(positions=[0.0] * 6)
    arm.fail_stream_after_points = 3
    policy = FakePolicyClient(action_value=1.0, n=4)
    svc = _svc(config=_stream_config(), deps=_deps(policy=policy, arm=arm))

    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "arm fault" in status["last_error"]
    assert arm.stopped >= 1


class _NeverDrainsArm(FakeArm):
    """Accepts the streamed RPC but never reads a batch off it -- a driver
    or transport that has stalled, as opposed to an outright refusal."""

    async def move_through_joint_positions_streamed(self, batches, *, extra=None, timeout=None, **kwargs):
        self.stream_extra = extra
        await asyncio.Event().wait()
        yield  # pragma: no cover -- makes this an async generator


async def test_stream_mode_stalled_driver_surfaces_as_a_tick_failure():
    arm = _NeverDrainsArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=1.0, n=4)
    svc = _svc(config=_stream_config(), deps=_deps(policy=policy, arm=arm))

    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=5.0)
    assert "not draining" in status["last_error"]
    await _wait_until(lambda: arm.stopped, "the arm to be stopped")


async def test_setpoint_mode_never_touches_the_streamed_path():
    extras = await _extras_from_a_run()
    assert extras  # sanity: the run actually commanded the arm
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(config=_config(), deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert arm.stream_points == []


async def test_status_reports_setpoint_arm_write_and_zero_points_sent():
    svc = _svc()
    status = await svc.do_command({"command": "status"})
    assert status["arm_write"] == "setpoint"
    assert status["stream_points_sent"] == 0


async def test_infer_request_carries_seq_and_t_obs():
    policy = FakePolicyClient()
    svc = _svc(deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: policy.infer_calls >= 2, "two inferences")
    await svc.do_command({"command": "stop"})
    assert policy.last_infer["seq"] >= 2
    assert isinstance(policy.last_infer["t_obs"], float)


async def test_status_reports_transport_from_server_time():
    class TimedPolicy(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            out = await super().do_command(command, **kwargs)
            if command.get("command") == "infer":
                out = {**out, "server_s": 0.01, "compute_s": 0.005}
            return out

    svc = _svc(deps=_deps(policy=TimedPolicy()))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    status = await _wait_until(
        lambda: svc._status()["timing"]["transport_s"] is not None and svc._status(),
        "a timed inference",
    )
    await svc.do_command({"command": "stop"})
    timing = status["timing"]
    assert timing["server_s"] == pytest.approx(0.01)
    assert timing["compute_s"] == pytest.approx(0.005)
    assert timing["transport_s"] == pytest.approx(timing["round_trip_s"] - 0.01)


async def test_status_timing_is_unknown_for_an_older_policy():
    svc = _svc()  # FakePolicyClient sends no server_s
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: svc._status()["timing"]["round_trip_s"] is not None, "an inference")
    await svc.do_command({"command": "stop"})
    assert svc._status()["timing"]["transport_s"] is None


async def test_trace_records_commanded_measured_and_clamps_per_tick():
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(action_value=50.0)  # far from 0: the delta clamp engages
    svc = _svc(
        config=_config(safety={"max_start_delta_degs": 1000.0, "max_joint_delta_degs": 1.0}),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(svc._trace) >= 3, "three ticks")
    await svc.do_command({"command": "stop"})
    trace = await svc.do_command({"command": "trace"})
    n = len(trace["nominal_t"])
    assert n >= 3
    assert len(trace["commanded"]) == len(trace["measured"]) == len(trace["clamped"]) == n
    assert len(trace["commanded"][0]) == 6
    assert trace["clamped"][0] is True
    assert trace["nominal_t"] == sorted(trace["nominal_t"])
    assert trace["measured"][0] == [0.0] * 6
    # Each row is what the arm actually received, in order.
    for i in range(n):
        assert trace["commanded"][i] == list(arm.moves[i].values)


async def test_trace_marks_no_clamp_when_the_action_is_within_limits():
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=FakePolicyClient(action_value=0.0), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(svc._trace) >= 3, "three ticks")
    await svc.do_command({"command": "stop"})
    trace = await svc.do_command({"command": "trace"})
    assert trace["clamped"] and not any(trace["clamped"])


async def test_status_reports_the_time_axis():
    svc = _svc()
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(svc._deps["a"])
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    for key in ("expected_latency_s", "regime", "rebases", "skipped_rows"):
        assert key in status, key
    assert status["rebases"] >= 1
    assert status["regime"] in ("overlap", "sequential")


async def test_a_failed_warm_up_is_logged_and_the_run_starts_anyway(caplog):
    class FailsFirst(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer" and self.infer_calls == 0:
                self.infer_calls += 1
                raise RuntimeError("cold start blew up")
            return await super().do_command(command, **kwargs)

    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=FailsFirst(), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.moves) >= 2, "two ticks after the warm-up")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running" and status["last_error"] == ""
    assert "warm-up inference failed: cold start blew up" in caplog.text


async def test_a_hung_policy_fails_the_run_after_inference_timeout_s():
    policy = FakePolicyClient()
    policy.infer_delay_s = 60.0
    svc = _svc(config=_config(), inference_timeout_s=0.05, deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "did not land" in status["last_error"]


async def test_trace_records_the_sample_time():
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.moves) >= 3, "three ticks")
    await svc.do_command({"command": "stop"})
    trace = await svc.do_command({"command": "trace"})
    # setpoint mode samples one tick ahead of the tick's nominal start
    for nominal, sample in zip(trace["nominal_t"], trace["sample_t"]):
        assert sample == pytest.approx(nominal + 1 / 50.0)


@pytest.mark.parametrize("stream", [False, True])
async def test_trace_records_when_each_target_was_sent(stream):
    # The send lags the tick's nominal start by the reads before it. Under
    # stream, the first row's lag is how late the driver's clock is anchored.
    class SlowReadArm(FakeArm):
        async def get_joint_positions(self, **kwargs):
            await asyncio.sleep(0.015)
            return await super().get_joint_positions(**kwargs)

    arm = SlowReadArm(positions=[0.0] * 6)
    config = _stream_config() if stream else _config(fps=20.0)
    svc = _svc(config=config, deps=_deps(policy=FakePolicyClient(n=8), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    done = (lambda: len(arm.stream_points) > 10) if stream else (lambda: len(arm.moves) >= 3)
    await _wait_until(done, "a few ticks")
    await svc.do_command({"command": "stop"})
    trace = await svc.do_command({"command": "trace"})
    assert len(trace["send_t"]) == len(trace["nominal_t"]) >= 2
    for nominal, sent in zip(trace["nominal_t"], trace["send_t"]):
        assert sent - nominal >= 0.015


async def test_buffer_gets_blend_and_holds_the_gripper_column():
    svc = _svc(
        config=_config(gripper=_DO_COMMAND_GRIPPER),
        blend_s=0.3,
        deps=_deps(policy=FakePolicyClient(action_dim=6), g=FakeDoCommandGripper()),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    buf = svc._buffer
    await svc.do_command({"command": "stop"})
    assert buf._blend_s == 0.3
    assert buf._interp_cols == 5  # 6 action dims minus the trailing gripper channel


async def test_a_failing_run_cancels_the_inference_poll_fired():
    # The arm faults while a request poll() fired is still hung. _run must
    # close the inference loop itself: _stop is never called on this path,
    # and the request is not on the loop task's call stack.
    class HangingPolicy(FakePolicyClient):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.second_call_started = asyncio.Event()
            self.cancelled = False

        async def do_command(self, command, **kwargs):
            # Call 0 is the controller's warm-up, call 1 the first fill.
            if command.get("command") == "infer" and self.infer_calls >= 2:
                self.infer_calls += 1
                self.second_call_started.set()
                try:
                    await asyncio.Event().wait()  # never set
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
            return await super().do_command(command, **kwargs)

    policy = HangingPolicy(n=100)

    class FaultingArm(FakeArm):
        async def move_to_joint_positions(self, *a, **kw):
            if policy.second_call_started.is_set():
                raise RuntimeError("arm fault")
            return await super().move_to_joint_positions(*a, **kw)

    # A 1 s chunk and margin_s=0.5: the second request fires mid-plan.
    svc = _svc(
        config=_config(fps=100.0),
        margin_s=0.5,
        deps=_deps(policy=policy, arm=FaultingArm(positions=[0.0] * 6)),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "arm fault" in status["last_error"]
    await _wait_until(lambda: policy.cancelled, "the hung request to be cancelled", timeout=0.5)


async def test_the_first_fill_is_not_counted_as_starvation():
    # Every run starts with an empty buffer and waits out one inference; only
    # a plan that ran out after commanding something is starved. A 1 s chunk
    # against 200 ms inference overlaps, so no later wait starves either.
    arm = FakeArm(positions=[0.0] * 6)
    policy = FakePolicyClient(n=50)
    policy.infer_delay_s = 0.2
    svc = _svc(config=_config(fps=50.0), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(arm.moves) >= 5, "five moves")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["starved_ticks"] == 0


@pytest.mark.parametrize(
    "write,lead,ticks_ahead",
    [({}, 0.0, 1.0), ({"arm_write": "stream", "stream_hz": 100.0}, 0.0, 2.0),
     ({"arm_write": "stream", "stream_hz": 100.0}, 0.05, 3.0)],
)
async def test_the_delta_clamp_allows_the_velocity_over_however_far_ahead_targets_are(
    write, lead, ticks_ahead
):
    # The clamp measures a target against the arm's position now, and a
    # streamed target is sampled 2/fps + stream_lead_s ahead, not 1/fps. A
    # per-tick budget there caps real motion at a fraction of
    # max_vel_degs_per_sec (SO-101: 120 deg/s clamped at ~40-55 deg/s).
    arm = FakeArm(positions=[0.0] * 6)
    config = _config(
        fps=20.0,
        safety={"max_start_delta_degs": 1000.0, "max_vel_degs_per_sec": 120.0},
        **write,
        **({"stream_lead_s": lead} if lead else {}),
    )
    svc = _svc(config=config, deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "running")
    budget = svc._safety.limits.max_joint_delta_degs
    await svc.do_command({"command": "stop"})
    assert budget == pytest.approx(120.0 / 20.0 * ticks_ahead)


# ---------------------------------------------------------------------------
# Bounded per-tick RPCs, halt-before-start
# ---------------------------------------------------------------------------


class _HangsOnce(FakeArm):
    """Behaves until its first move, then hangs `hang` forever."""

    def __init__(self, hang, **kw):
        super().__init__(**kw)
        self.hang = hang

    def _maybe_hang(self, name):
        return name == self.hang and self.moves

    async def get_joint_positions(self, **kw):
        if self._maybe_hang("get_joint_positions"):
            await asyncio.sleep(3600)
        return await super().get_joint_positions(**kw)

    async def move_to_joint_positions(self, positions, **kw):
        if self._maybe_hang("move_to_joint_positions"):
            await asyncio.sleep(3600)
        return await super().move_to_joint_positions(positions, **kw)


class _HangingGripper(FakeDoCommandGripper):
    async def do_command(self, command, **kw):
        if "set" in command and any("set" in c for c in self.commands):  # past the preflight write
            await asyncio.sleep(3600)
        return await super().do_command(command, **kw)


@pytest.mark.parametrize("hang", ["move_to_joint_positions", "gripper write"])
async def test_a_hung_move_or_write_errors_the_run_instead_of_hanging(hang):
    arm = _HangsOnce(None if hang == "gripper write" else hang, positions=[0.0] * 6)
    extra = {"g": _HangingGripper(position=95.0)} if hang == "gripper write" else {}
    svc = _svc(
        config=_config(rpc_timeout_s=0.05, **({"gripper": _DO_COMMAND_GRIPPER} if extra else {})),
        deps=_deps(policy=FakePolicyClient(action_dim=6) if extra else None, arm=arm, **extra),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=3.0)
    assert "did not return within" in status["last_error"]
    assert arm.stopped >= 1


class _SlowReads(FakeArm):
    """Hangs the control loop's own `get_joint_positions` calls.

    Only reads made by the loop task count (the preflight and the inference
    task's observation reads must work). `hang_loop_reads` holds the 0-based
    indices to hang, or None for all of them. Set `.svc` before starting.
    """

    def __init__(self, hang_loop_reads, **kw):
        super().__init__(**kw)
        self.hang_loop_reads = hang_loop_reads
        self.svc = None
        self.loop_reads = 0

    async def get_joint_positions(self, **kw):
        if self.svc._state == "running" and asyncio.current_task() is self.svc._task:
            n = self.loop_reads
            self.loop_reads += 1
            if self.hang_loop_reads is None or n in self.hang_loop_reads:
                await asyncio.sleep(3600)
        return await super().get_joint_positions(**kw)


async def test_one_read_timeout_skips_the_tick_and_the_run_continues():
    arm = _SlowReads({2}, positions=[0.0] * 6)
    svc = _svc(config=_config(rpc_timeout_s=0.05), deps=_deps(arm=arm))
    arm.svc = svc
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: arm.loop_reads > 6 and len(arm.moves) >= 5, "ticks past the timeout")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running"


async def test_read_timeouts_never_in_a_row_do_not_escalate():
    # More timeouts than starvation_grace_ticks allows, but never two in a row.
    arm = _SlowReads({2, 4, 6, 8}, positions=[0.0] * 6)
    svc = _svc(
        config=_config(rpc_timeout_s=0.02, starvation_grace_ticks=2), deps=_deps(arm=arm)
    )
    arm.svc = svc
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: arm.loop_reads > 12, "ticks past every timeout")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running"


async def test_consecutive_read_timeouts_escalate_after_starvation_grace_ticks():
    arm = _SlowReads(None, positions=[0.0] * 6)  # every read the loop makes hangs
    svc = _svc(
        config=_config(rpc_timeout_s=0.02, starvation_grace_ticks=2), deps=_deps(arm=arm)
    )
    arm.svc = svc
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=3.0)
    assert "3 consecutive read timeouts" in status["last_error"]
    assert not arm.moves
    assert arm.stopped >= 1


async def test_a_hung_policy_status_poll_is_not_ready_yet(monkeypatch):
    monkeypatch.setattr("vla.controller.service._POLICY_STATUS_TIMEOUT_S", 0.05)

    class Hung(FakePolicyClient):
        async def do_command(self, command, **kw):
            await asyncio.sleep(3600)

    svc = _svc(deps=_deps(policy=Hung()), policy_ready_timeout_s=0.3)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=3.0)
    assert "policy not ready" in status["last_error"]


async def test_a_hung_policy_specs_is_fatal(monkeypatch):
    monkeypatch.setattr("vla.controller.service._POLICY_STATUS_TIMEOUT_S", 0.05)

    class HungSpecs(FakePolicyClient):
        async def do_command(self, command, **kw):
            if command.get("command") == "specs":
                await asyncio.sleep(3600)
            return await super().do_command(command, **kw)

    svc = _svc(deps=_deps(policy=HungSpecs()))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error", timeout=3.0)
    assert "policy specs did not return" in status["last_error"]


async def test_a_hung_arm_stop_does_not_hang_stop():
    class HungStop(FakeArm):
        async def stop(self, **kw):
            await asyncio.sleep(3600)

    arm = HungStop(positions=[0.0] * 6)
    svc = _svc(config=_config(rpc_timeout_s=0.05), deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await asyncio.wait_for(svc.do_command({"command": "stop"}), 2.0)


async def test_start_is_refused_while_the_previous_halt_is_still_pending(monkeypatch):
    monkeypatch.setattr("vla.controller.service._CLOSE_TIMEOUT_S", 0.0)
    svc = _svc(config=_config(rpc_timeout_s=0.05))
    svc._stop_task = asyncio.create_task(asyncio.sleep(3600))
    try:
        with pytest.raises(RuntimeError, match="previous halt still pending"):
            await svc.do_command({"command": "start", "task": "t"})
    finally:
        svc._stop_task.cancel()


async def test_start_after_reconfigure_waits_for_the_old_halt():
    events = []

    class SlowStop(FakeArm):
        async def stop(self, **kw):
            events.append("stop_begin")
            await asyncio.sleep(0.1)
            events.append("stop_end")

        async def move_to_joint_positions(self, positions, **kw):
            events.append("move")
            return await super().move_to_joint_positions(positions, **kw)

    arm = SlowStop(positions=[0.0] * 6)
    svc = _svc(deps=_deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    svc.reconfigure(_config(), _deps(arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: events[events.index("stop_end"):].count("move") >= 1 if "stop_end" in events else False, "a move after the halt")
    await svc.do_command({"command": "stop"})
    # Nothing of the new run ran while the old arm.stop was in flight.
    between = events[events.index("stop_begin"):events.index("stop_end")]
    assert "move" not in between, events


class _SlowSetGripper(FakeDoCommandGripper):
    """A `set` that blocks like viam:ufactory:gripper's, past the preflight write."""

    def __init__(self, delay_s, **kw):
        super().__init__(**kw)
        self.delay_s = delay_s
        self.in_flight = 0
        self.max_in_flight = 0

    async def do_command(self, command, **kw):
        if "set" in command and any("set" in c for c in self.commands):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(self.delay_s)
            finally:
                self.in_flight -= 1
        return await super().do_command(command, **kw)


async def test_a_slow_gripper_write_does_not_stall_the_arm():
    arm = FakeArm(positions=[0.0] * 5)
    g = _SlowSetGripper(1.0, position=95.0)
    svc = _svc(
        config=_config(gripper=_DO_COMMAND_GRIPPER, rpc_timeout_s=5.0),
        deps=_deps(policy=FakePolicyClient(action_dim=6, action_value=0.5), arm=arm, g=g),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: g.in_flight == 1, "a slow write in flight")
    moves_at = len(arm.moves)
    await asyncio.sleep(0.4)  # the write is still running
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running" and status["last_error"] == ""
    assert len(arm.moves) - moves_at >= 3  # ticks kept moving the arm behind the write
    assert g.max_in_flight == 1  # one write at a time; newer values waited, latest wins


# ---------------------------------------------------------------------------
# action_space="ee-pose"
# ---------------------------------------------------------------------------

from tests.fakes import FakeMotion  # noqa: E402
from viam.proto.common import Pose  # noqa: E402

_EE_DOWN = dict(o_x=0.0, o_y=0.0, o_z=-1.0, theta=0.0)


def _ee_config(**overrides):
    attrs = {
        "action_space": "ee-pose",
        "policy_service": "p",
        "motion": "mo",
        "cameras": {"observation.images.top": "cam"},
        "limbs": [
            {"name": "left", "arm": "la", "frame": "lg",
             "gripper": {"name": "lgrip", "open_value": 100.0, "closed_value": 0.0}},
            {"name": "right", "arm": "ra", "frame": "rg",
             "gripper": {"name": "rgrip", "open_value": 100.0, "closed_value": 0.0}},
        ],
        "fps": 50.0,
    }
    attrs.update(overrides)
    s = Struct()
    s.update(attrs)
    return ServiceConfig(name="c", api="rdk:service:generic", model="viam-labs:vla:controller", attributes=s)


class _HoldPolicy(FakePolicyClient):
    """Answers every infer with the observed state repeated: hold still, open grips."""

    async def do_command(self, command, **kwargs):
        if command.get("command") == "infer":
            self.infer_calls += 1
            self.last_infer = command
            state = np.asarray(command["state"]["values"], dtype=np.float32)
            state[18:] = 0.0
            chunk = np.tile(state, (self.n, 1))
            return {"actions": encode_matrix(chunk), "raw_actions": encode_matrix(chunk), "latency_s": 0.001}
        return await super().do_command(command, **kwargs)


def _ee_deps(policy=None, motion=None):
    return {
        "p": policy or _HoldPolicy(action_dim=20, state_dim=20, n=8),
        "mo": motion or FakeMotion({"lg": Pose(x=300, y=300, z=400, **_EE_DOWN), "rg": Pose(x=300, y=-300, z=400, **_EE_DOWN)}),
        "cam": FakeCamera(),
        "la": FakeArm(positions=[0.0] * 6),
        "ra": FakeArm(positions=[0.0] * 6),
        "lgrip": FakeDoCommandGripper(position=100.0),
        "rgrip": FakeDoCommandGripper(position=100.0),
    }


async def test_ee_pose_infers_the_camera_map_from_a_list():
    deps = {**_ee_deps(), "top": FakeCamera()}
    svc = _svc(_ee_config(cameras=["top"]), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: any("teleop_move" in c for c in deps["mo"].commands), "a teleop move")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running", status
    assert svc._cfg.cameras == {"observation.images.top": "top"}
    assert svc._cfg.state_joint_indices == svc._parsed_cfg.state_joint_indices


async def test_ee_pose_runs_and_streams_both_limbs():
    deps = _ee_deps()
    svc = _svc(_ee_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    motion = deps["mo"]
    await _wait_until(lambda: sum("teleop_move" in c for c in motion.commands) >= 6, "teleop moves")
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "running", status
    starts = [c for c in motion.commands if "teleop_start" in c]
    assert len(starts) == 2
    moved = {c["component_name"] for c in motion.commands if "teleop_move" in c}
    assert moved == {"lg", "rg"}
    assert deps["lgrip"].position == pytest.approx(100.0)  # policy says open
    await svc.do_command({"command": "stop"})
    assert sum("teleop_stop" in c for c in motion.commands) >= 2  # start's clear + stop
    assert deps["la"].stopped and deps["ra"].stopped


async def test_ee_pose_refuses_wrong_policy_width():
    deps = _ee_deps(policy=_HoldPolicy(action_dim=6, state_dim=9, n=8))
    svc = _svc(_ee_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "20" in status["last_error"]
    assert not [c for c in deps["mo"].commands if "teleop_move" in c]
    assert not [c for c in deps["mo"].commands if "teleop_start" in c]


async def test_ee_pose_get_pose_failure_refuses_before_motion():
    motion = FakeMotion({"lg": Pose(x=300, y=300, z=400, **_EE_DOWN), "rg": Pose(x=300, y=-300, z=400, **_EE_DOWN)})
    motion.fail_get_pose = True
    deps = _ee_deps(motion=motion)
    svc = _svc(_ee_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "get_pose" in status["last_error"]
    assert not [c for c in motion.commands if "teleop_start" in c]


async def test_ee_pose_reconfigure_while_running_stops_limbs():
    deps = _ee_deps()
    svc = _svc(_ee_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: any("teleop_move" in c for c in deps["mo"].commands), "a teleop move")
    svc.reconfigure(_ee_config(), deps)
    await _wait_until(lambda: deps["la"].stopped and deps["ra"].stopped, "both arms stopped")


class _WalkPolicy(_HoldPolicy):
    """Each row steps the left pose `step_mm` further along x than the observed state."""

    def __init__(self, step_mm, **kw):
        super().__init__(**kw)
        self.step_mm = step_mm

    async def do_command(self, command, **kwargs):
        if command.get("command") == "infer":
            self.infer_calls += 1
            state = np.asarray(command["state"]["values"], dtype=np.float32)
            state[18:] = 0.0
            chunk = np.tile(state, (self.n, 1))
            chunk[:, 0] += self.step_mm * np.arange(1, self.n + 1)
            return {"actions": encode_matrix(chunk), "raw_actions": encode_matrix(chunk), "latency_s": 0.001}
        return await super().do_command(command, **kwargs)


async def test_ee_pose_lead_error_after_motion_stops_limbs():
    deps = _ee_deps(policy=_WalkPolicy(30.0, action_dim=20, state_dim=20, n=8))
    deps["mo"].follow = False  # the planner never moves the arm: the commanded pose runs away
    svc = _svc(_ee_config(safety={"max_lead_mm": 50.0}), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "max_lead_mm" in status["last_error"]
    cmds = deps["mo"].commands
    last_move = max(i for i, c in enumerate(cmds) if "teleop_move" in c)
    assert any("teleop_stop" in c for c in cmds[last_move + 1 :])
    assert deps["la"].stopped and deps["ra"].stopped


async def test_ee_pose_status_counts_clamps_made_in_limbs():
    deps = _ee_deps(policy=_WalkPolicy(500.0, action_dim=20, state_dim=20, n=8))
    svc = _svc(_ee_config(safety={"max_tcp_delta_mm": 10.0, "max_start_delta_mm": 1000.0}), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: any("teleop_move" in c for c in deps["mo"].commands), "a teleop move")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["clamp_counts"]["translation"] >= 1, status["clamp_counts"]


# ---------------------------------------------------------------------------
# action_space="joints" with limbs
# ---------------------------------------------------------------------------

_JL_NAMES = (
    [f"la.joint_{i}" for i in range(6)] + ["lgrip.position"]
    + [f"ra.joint_{i}" for i in range(6)] + ["rgrip.position"]
)


def _jl_config(**overrides):
    attrs = {
        "policy_service": "p",
        "cameras": {"observation.images.top": "cam"},
        "limbs": [
            {"name": "left", "arm": "la",
             "gripper": {"name": "lgrip", "open_value": 100.0, "closed_value": 0.0}},
            {"name": "right", "arm": "ra",
             "gripper": {"name": "rgrip", "open_value": 100.0, "closed_value": 0.0}},
        ],
        "fps": 50.0,
    }
    attrs.update(overrides)
    s = Struct()
    s.update(attrs)
    return ServiceConfig(name="c", api="rdk:service:generic", model="viam-labs:vla:controller", attributes=s)


class _EchoPolicy(FakePolicyClient):
    """Answers every infer with the observed state repeated: hold still, plus `offsets[i]` on arm i's six
    joints (grips untouched)."""

    def __init__(self, offsets=(0.0, 0.0), **kw):
        super().__init__(**kw)
        self.offsets = offsets

    async def do_command(self, command, **kwargs):
        if command.get("command") == "infer":
            self.infer_calls += 1
            state = np.asarray(command["state"]["values"], dtype=np.float32)
            chunk = np.tile(state, (self.n, 1))
            chunk[:, 0:6] += self.offsets[0]
            chunk[:, 7:13] += self.offsets[1]
            return {"actions": encode_matrix(chunk), "raw_actions": encode_matrix(chunk), "latency_s": 0.001}
        return await super().do_command(command, **kwargs)


def _jl_deps(action_dim=14, state_names=_JL_NAMES):
    return {
        "p": _EchoPolicy(action_dim=action_dim, state_dim=action_dim, n=8, state_names=state_names),
        "cam": FakeCamera(),
        "la": FakeArm(positions=[0.0] * 6),
        "ra": FakeArm(positions=[0.0] * 6),
        "lgrip": FakeDoCommandGripper(position=100.0),
        "rgrip": FakeDoCommandGripper(position=100.0),
    }


async def test_joints_limbs_run_both_arms_and_grippers():
    deps = _jl_deps()
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(deps["la"].moves) >= 3 and len(deps["ra"].moves) >= 3, "both arms moving")
    status = await svc.do_command({"command": "status"})
    assert svc._safety is svc._limbs._safety  # status.clamp_counts reads the layer that counts
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running", status
    assert deps["lgrip"].position == pytest.approx(100.0) and deps["rgrip"].position == pytest.approx(100.0)
    assert deps["la"].stopped and deps["ra"].stopped


async def test_joints_limbs_stream_runs_both_arms():
    deps = _jl_deps()
    svc = _svc(_jl_config(arm_write="stream"), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: len(deps["la"].stream_points) > 10 and len(deps["ra"].stream_points) > 10,
                      "both arms streaming")
    status = await svc.do_command({"command": "status"})
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running", status
    assert status["stream_points_sent"] > 0
    assert not deps["la"].moves and not deps["ra"].moves  # no move_to_joint_positions under stream
    assert deps["la"].stream_closed and deps["ra"].stream_closed
    assert deps["la"].stopped and deps["ra"].stopped


def _offset_deps(offsets):
    deps = _jl_deps()
    deps["p"] = _EchoPolicy(offsets=offsets, action_dim=14, state_dim=14, n=8, state_names=_JL_NAMES)
    deps["la"] = FakeArm(positions=[10.0] * 6)
    deps["ra"] = FakeArm(positions=[20.0] * 6)
    return deps


async def test_joints_limbs_each_arm_gets_its_own_slice():
    deps = _offset_deps((1.0, 2.0))
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: deps["la"].moves and deps["ra"].moves, "both arms moving")
    await svc.do_command({"command": "stop"})
    assert list(deps["la"].moves[0].values) == pytest.approx([11.0] * 6)
    assert list(deps["ra"].moves[0].values) == pytest.approx([22.0] * 6)


async def test_joints_limbs_far_first_target_refuses_without_moving():
    deps = _offset_deps((1.0, 170.0))
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "first action is" in status["last_error"] and "max_start_delta_degs" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves
    assert deps["la"].stopped >= 1 and deps["ra"].stopped >= 1


async def test_joints_limbs_read_failure_at_start_refuses_before_motion():
    deps = _jl_deps()

    async def boom(**kwargs):
        raise RuntimeError("arm offline")

    deps["ra"].get_joint_positions = boom
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "could not read" in status["last_error"] and "arm offline" in status["last_error"]
    assert svc._limbs is None
    assert not deps["la"].moves and not deps["ra"].moves


async def test_joints_limbs_refuse_state_dim_only_mismatch():
    deps = _jl_deps()
    deps["p"].state_dim = 13
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "14" in status["last_error"] and "state_dim=13" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves


async def test_joints_limbs_trace_records_the_measured_state():
    deps = _offset_deps((1.0, 2.0))
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    # a tick's trace row lands after its moves: a second move means the first row is in
    await _wait_until(lambda: len(deps["la"].moves) >= 2, "two moves")
    await svc.do_command({"command": "stop"})
    trace = await svc.do_command({"command": "trace"})
    assert trace["measured"][0] == pytest.approx([10.0] * 6 + [0.0] + [20.0] * 6 + [0.0])


async def test_joints_limbs_refuse_limits_not_matching_the_arm_before_moving():
    deps = _jl_deps()
    cfg = _jl_config(limbs=[
        {"name": "left", "arm": "la",
         "gripper": {"name": "lgrip", "open_value": 100.0, "closed_value": 0.0}},
        {"name": "right", "arm": "ra", "joint_limits_degs": [[-90, 90]] * 5,  # the arm has 6 joints
         "gripper": {"name": "rgrip", "open_value": 100.0, "closed_value": 0.0}},
    ])
    svc = _svc(cfg, deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert 'limb "right"' in status["last_error"] and "joint_limits_degs" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves


async def test_joints_limbs_refuse_an_arm_that_starts_outside_its_limits():
    deps = _jl_deps()
    deps["la"] = FakeArm(positions=[0.0, 0.0, 0.0, 0.0, 0.0, 100.0])
    cfg = _jl_config(arm_write="stream", limbs=[
        {"name": "left", "arm": "la", "joint_limits_degs": [[-90, 90]] * 6,
         "gripper": {"name": "lgrip", "open_value": 100.0, "closed_value": 0.0}},
        {"name": "right", "arm": "ra",
         "gripper": {"name": "rgrip", "open_value": 100.0, "closed_value": 0.0}},
    ])
    svc = _svc(cfg, deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert 'limb "left"' in status["last_error"] and "joint 5" in status["last_error"]
    assert "100" in status["last_error"] and "90" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves
    assert not deps["la"].stream_points and not deps["ra"].stream_points


async def test_joints_limbs_refuse_wrong_policy_width():
    deps = _jl_deps(action_dim=13, state_names=None)
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "14" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves


async def test_joints_limbs_refuse_state_names_in_the_wrong_order():
    deps = _jl_deps(state_names=_JL_NAMES[7:] + _JL_NAMES[:7])
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "laid out" in status["last_error"] and "'la'" in status["last_error"]
    assert not deps["la"].moves and not deps["ra"].moves


async def test_joints_limbs_move_failure_stops_both_arms():
    deps = _jl_deps()
    deps["ra"].fail_next_move = True
    svc = _svc(_jl_config(), deps)
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert status["last_error"]
    assert deps["la"].stopped >= 1 and deps["ra"].stopped >= 1


# ---------------------------------------------------------------------------
# Wiring inferred from the policy's specs
# ---------------------------------------------------------------------------


def _joint_names(n):
    return [f"joint_{i}" for i in range(n)]


async def test_inferred_wiring_drives_the_arm():
    policy = FakePolicyClient(
        action_dim=5,
        image_feature_keys=("observation.images.top_cam",),
        state_names=_joint_names(5),
    )
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(cameras=["top-cam"], state_joint_indices=[]),
        deps=_deps(policy=policy, arm=arm, **{"top-cam": FakeCamera()}),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert svc._cfg.cameras == {"observation.images.top_cam": "top-cam"}
    assert svc._cfg.state_joint_indices == [0, 1, 2, 3, 4]
    await svc.do_command({"command": "stop"})


async def test_explicit_config_is_never_overridden():
    policy = FakePolicyClient(action_dim=5, state_names=_joint_names(5))
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(state_joint_indices=[4, 3, 2, 1, 0]),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert svc._cfg.cameras == {"observation.images.top": "cam"}
    assert svc._cfg.state_joint_indices == [4, 3, 2, 1, 0]
    await svc.do_command({"command": "stop"})


async def test_restart_re_resolves_against_fresh_specs():
    policy = FakePolicyClient(
        action_dim=5,
        image_feature_keys=("observation.images.top_cam",),
        state_names=_joint_names(5),
    )
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(cameras=["top-cam", "wrist-cam"], state_joint_indices=[]),
        deps=_deps(
            policy=policy, arm=arm, **{"top-cam": FakeCamera(), "wrist-cam": FakeCamera()}
        ),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    policy.image_feature_keys = ["observation.images.wrist_cam"]  # another checkpoint
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(
        lambda: svc._cfg.cameras == {"observation.images.wrist_cam": "wrist-cam"},
        "re-resolve",
    )
    await svc.do_command({"command": "stop"})


async def test_a_failed_re_resolve_leaves_no_stale_wiring_or_gripper_writer():
    policy = FakePolicyClient(action_dim=6, state_names=[*(f"a.joint_{i}" for i in range(5)), "g.position"])
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(state_joint_indices=[], gripper=_DO_COMMAND_GRIPPER),
        deps=_deps(policy=policy, arm=arm, g=FakeDoCommandGripper(position=95.0)),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert svc._cfg.state_joint_indices == [0, 1, 2, 3, 4]
    policy.state_names = None  # another checkpoint, without meta/info.json
    svc._gripper_writer = None
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_state(svc, "error")
    assert svc._cfg is svc._parsed_cfg
    assert svc._gripper_writer is None


async def test_missing_state_names_refuse_to_start():
    policy = FakePolicyClient(action_dim=5, state_names=None)
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(config=_config(state_joint_indices=[]), deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "info.json" in status["last_error"]
    assert len(arm.moves) == 0


async def test_joint_limits_checked_against_resolved_indices():
    policy = FakePolicyClient(action_dim=5, state_names=_joint_names(5))
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(
        config=_config(
            state_joint_indices=[],
            safety={"max_start_delta_degs": 1000.0, "joint_limits_degs": [[-90, 90]] * 3},
        ),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    status = await _wait_for_state(svc, "error")
    assert "joint_limits_degs" in status["last_error"]
    assert len(arm.moves) == 0


async def test_do_command_gripper_is_matched_by_name():
    # 5 arm joints + a do_command gripper "g" -> action_dim 6; the arm is "a".
    policy = FakePolicyClient(
        action_dim=6, state_names=[f"a.joint_{i}" for i in range(5)] + ["g.position"]
    )
    arm = FakeArm(positions=[0.0] * 5)
    svc = _svc(
        config=_config(gripper=_DO_COMMAND_GRIPPER, state_joint_indices=[]),
        deps=_deps(policy=policy, arm=arm, g=FakeDoCommandGripper(position=95.0)),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert svc._cfg.state_joint_indices == [0, 1, 2, 3, 4]
    await svc.do_command({"command": "stop"})


async def test_arm_joint_gripper_indices_are_inferred():
    policy = FakePolicyClient(action_dim=7, state_names=_joint_names(7))
    arm = FakeArm(positions=[0.0] * 7)
    svc = _svc(
        config=_config(gripper={"type": "arm_joint", "joint_index": 6}, state_joint_indices=[]),
        deps=_deps(policy=policy, arm=arm),
    )
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert svc._cfg.state_joint_indices == [0, 1, 2, 3, 4, 5]
    await svc.do_command({"command": "stop"})


async def test_fps_mismatch_only_warns(caplog):
    caplog.set_level(logging.WARNING)
    policy = FakePolicyClient(action_dim=5, fps=30.0)
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))  # _config() runs at 50 fps
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert "trained at 30" in caplog.text
    assert svc._cfg.fps == 50.0
    await svc.do_command({"command": "stop"})


# ---------------------------------------------------------------------------
# Goal, instruction and self-driven mode
# ---------------------------------------------------------------------------


class _SubtaskPolicy(FakePolicyClient):
    """Adds `next_subtask`: replies are taken in order, the last one repeating.

    An Exception reply is raised. Calls numbered in `hold` (from 1) wait for
    `release`; `cancelled` counts the ones cancelled while waiting.
    """

    def __init__(self, *replies, supports=True, hold=(), **kw):
        super().__init__(**kw)
        self.replies = list(replies or ["pick up the cup"])
        self.supports = supports
        self.hold = set(hold)
        self.release = asyncio.Event()
        self.asked: list[dict] = []
        self.asked_at: list[float] = []
        self.cancelled = 0
        self.tasks: list[str] = []

    async def do_command(self, command, **kwargs):
        name = command.get("command")
        if name == "specs":
            return {**await super().do_command(command), "supports_subtasks": self.supports}
        if name == "infer":
            self.tasks.append(command["task"])
        if name == "next_subtask":
            self.asked.append(dict(command))
            self.asked_at.append(asyncio.get_running_loop().time())
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if len(self.asked) in self.hold:
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.cancelled += 1
                    raise
            if isinstance(reply, Exception):
                raise reply
            return {"text": reply, "compute_s": 0.001, "server_s": 0.001}
        return await super().do_command(command, **kwargs)


async def _self_driven(policy, *, interval=60.0, config=None, arm=None, goal="tidy up", **timing):
    arm = arm or FakeArm(positions=[0.0] * 6)
    svc = _svc(config=config, deps=_deps(policy=policy, arm=arm), subtask_interval_s=interval, **timing)
    await svc.do_command({"command": "start", "task": goal, "self_driven": True})
    return svc, arm


async def _status(svc):
    return await svc.do_command({"command": "status"})


async def _wait_for_infers(policy, n=2):
    target = len(policy.tasks) + n
    await _wait_until(lambda: len(policy.tasks) >= target, f"{n} more infers")


async def test_plain_start_sends_the_same_infer_and_never_asks_for_a_subtask():
    policy = _SubtaskPolicy()
    svc = _svc(deps=_deps(policy=policy), subtask_interval_s=0.01)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_infers(policy, 4)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert policy.asked == []
    assert set(policy.last_infer) == {"command", "images", "state", "task", "seq", "t_obs"}
    assert set(policy.tasks) == {"t"}
    assert (status["goal"], status["instruction"], status["instruction_source"]) == ("t", "t", "task")
    assert status["self_driven"] is False and status["subtask_failures"] == 0
    assert status["instruction_age_s"] > 0


async def test_status_instruction_fields_before_any_run():
    status = await _status(_svc())
    assert (status["goal"], status["instruction"], status["instruction_source"]) == ("", "", "")
    assert status["instruction_age_s"] == 0.0 and status["self_driven"] is False
    assert status["subtask_failures"] == 0


async def test_self_driven_predicts_before_anything_moves_and_infers_with_the_subtask():
    policy = _SubtaskPolicy("pick up the cup", hold={1})
    svc, arm = await _self_driven(policy)
    await _wait_until(lambda: policy.asked, "the first next_subtask")
    await asyncio.sleep(0.05)
    assert arm.moves == [] and policy.infer_calls == 0
    assert (await _status(svc))["state"] == "waiting_for_policy"
    policy.release.set()
    await _wait_for_first_move(arm)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert set(policy.tasks) == {"pick up the cup"}
    asked = policy.asked[0]
    assert set(asked) == {"command", "images", "state", "goal"}
    assert asked["goal"] == "tidy up"
    assert set(asked["images"]) == set(policy.last_infer["images"])
    assert asked["state"] == policy.last_infer["state"]
    assert (status["goal"], status["instruction"], status["instruction_source"]) == (
        "tidy up", "pick up the cup", "policy")
    assert status["self_driven"] is True
    assert len(policy.asked) == 1


async def test_refreshes_come_an_interval_apart():
    """On a virtual clock, so the spacing is exact and the test does not wait it out."""
    policy = _SubtaskPolicy("a", "b", "c", "d")

    async def session():
        svc = _svc(deps=_deps(policy=policy), subtask_interval_s=5.0)
        svc._clock = asyncio.get_running_loop().time
        await svc.do_command({"command": "start", "task": "tidy up", "self_driven": True})
        await asyncio.sleep(12.0)
        status = await _status(svc)
        await svc.do_command({"command": "stop"})
        return status

    async def inline(fn, /, *args, **kwargs):
        return fn(*args, **kwargs)

    def run():
        with patch("vla.controller.observation.to_thread", inline):
            return run_virtual(session())

    status = await asyncio.to_thread(run)
    assert np.diff(policy.asked_at) == pytest.approx([5.0, 5.0], abs=0.01)
    assert status["instruction"] == "c"
    assert status["instruction_age_s"] == pytest.approx(2.0, abs=0.01)


async def test_set_instruction_takes_over_until_resumed():
    policy = _SubtaskPolicy("first", "second")
    svc, _ = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) >= 2, "a refresh")
    assert await svc.do_command({"command": "set_instruction", "text": "put it down"}) == {"ok": True}
    calls, sent = len(policy.asked), len(policy.tasks)
    await _wait_until(lambda: len(policy.tasks) >= sent + 5, "infers with the command")
    await asyncio.sleep(0.1)
    assert len(policy.asked) == calls
    assert set(policy.tasks[sent:]) == {"put it down"}
    status = await _status(svc)
    assert (status["instruction"], status["instruction_source"], status["self_driven"]) == (
        "put it down", "command", False)
    await svc.do_command({"command": "stop"})


async def test_set_instruction_strips_surrounding_whitespace():
    policy = _SubtaskPolicy("first")
    svc, _ = await _self_driven(policy, interval=60.0)
    await _wait_for_state(svc, "running")
    await svc.do_command({"command": "set_instruction", "text": "  put it down \n"})
    with pytest.raises(ValueError, match="non-blank"):
        await svc.do_command({"command": "set_instruction", "text": " \t\n"})
    await _wait_until(lambda: policy.tasks and policy.tasks[-1] != "first", "an infer with the command")
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert policy.tasks[-1] == "put it down"
    assert status["instruction"] == "put it down"


async def test_resume_self_driven_predicts_at_once_from_the_original_goal():
    policy = _SubtaskPolicy("first", "second")
    svc, _ = await _self_driven(policy, interval=60.0)
    await _wait_for_state(svc, "running")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    assert await svc.do_command({"command": "resume_self_driven"}) == {"ok": True}
    await _wait_until(lambda: len(policy.asked) == 2, "an immediate prediction")
    await _wait_until(lambda: policy.tasks and policy.tasks[-1] == "second", "the new subtask in an infer")
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert policy.asked[1]["goal"] == "tidy up"
    assert (status["instruction_source"], status["self_driven"]) == ("policy", True)


async def test_a_refresh_in_flight_at_set_instruction_is_discarded():
    policy = _SubtaskPolicy("first", "stale", hold={2})
    svc, _ = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    policy.release.set()
    await _wait_for_infers(policy, 3)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert "stale" not in policy.tasks
    assert status["instruction"] == "put it down"


async def test_set_instruction_during_the_first_prediction_discards_it():
    policy = _SubtaskPolicy("stale", hold={1})
    svc, arm = await _self_driven(policy)
    await _wait_until(lambda: policy.asked, "the first next_subtask")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    policy.release.set()
    await _wait_for_first_move(arm)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert set(policy.tasks) == {"put it down"}
    assert status["instruction_source"] == "command"
    assert len(policy.asked) == 1


async def test_resume_during_the_first_prediction_still_predicts_before_moving():
    policy = _SubtaskPolicy("stale", "fresh", hold={1})
    svc, arm = await _self_driven(policy)
    await _wait_until(lambda: policy.asked, "the first next_subtask")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    await svc.do_command({"command": "resume_self_driven"})
    policy.release.set()
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert set(policy.tasks) == {"fresh"}


async def test_set_instruction_while_waiting_for_the_policy_is_used_by_the_first_infer():
    policy = _SubtaskPolicy(state="loading")
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await svc.do_command({"command": "set_instruction", "text": "other"})
    policy.state = "ready"
    await _wait_for_first_move(arm)
    await svc.do_command({"command": "stop"})
    assert set(policy.tasks) == {"other"}
    assert policy.asked == []


async def test_stop_during_a_prediction_then_start_never_shows_the_old_text():
    policy = _SubtaskPolicy("first", "old", "new", hold={2})
    svc, arm = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    await svc.do_command({"command": "stop"})
    assert policy.cancelled == 1
    policy.release.set()
    sent = len(policy.tasks)
    await svc.do_command({"command": "start", "task": "again", "self_driven": True})
    await _wait_for_infers(policy, 3)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert "old" not in policy.tasks
    assert policy.tasks[sent] == "new"
    assert status["goal"] == "again"


@pytest.mark.parametrize(
    "policy, reason",
    [
        (dict(supports=False), "cannot generate subtasks"),
        (dict(replies=[RuntimeError("generation exploded")]), "generation exploded"),
        (dict(replies=["  "]), "empty"),
        (dict(hold={1}), "did not return within"),
    ],
    ids=["unsupported", "fails", "blank", "hangs"],
)
async def test_no_first_subtask_is_an_error_without_moving(policy, reason):
    policy = _SubtaskPolicy(*policy.pop("replies", ()), **policy)
    svc, arm = await _self_driven(policy, inference_timeout_s=0.1)
    status = await _wait_for_state(svc, "error")
    assert reason in status["last_error"]
    assert arm.moves == [] and policy.infer_calls == 0


@pytest.mark.parametrize("reply", [RuntimeError("generation exploded"), "", None], ids=["raises", "blank", "none"])
async def test_a_failed_refresh_keeps_the_instruction_and_the_run(reply):
    policy = _SubtaskPolicy("first", reply, "third", hold={3})
    svc, _ = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 3, "the refresh after the failed one")
    await _wait_for_infers(policy, 3)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running"
    assert status["instruction"] == "first" and status["subtask_failures"] == 1
    assert "next_subtask" in status["last_error"]
    assert set(policy.tasks) == {"first"}


async def test_a_hung_refresh_does_not_hold_up_the_ticks_and_counts_as_a_failure():
    policy = _SubtaskPolicy("first", hold={2, 3, 4, 5, 6, 7, 8})
    svc, arm = await _self_driven(policy, interval=0.02, inference_timeout_s=0.2)
    await _wait_until(lambda: len(policy.asked) == 2, "a hung refresh")
    moves = len(arm.moves)
    await _wait_until(lambda: len(arm.moves) >= moves + 4, "ticks during the refresh")
    assert policy.cancelled == 0
    await _wait_until(lambda: svc._instruction.failures >= 1, "the refresh to time out")
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running" and status["instruction"] == "first"


@pytest.mark.parametrize("way_out", ["stop", "close", "reconfigure", "error"])
async def test_every_way_out_of_a_run_cancels_the_refresh(way_out):
    policy = _SubtaskPolicy("first", hold={2})
    svc, arm = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    if way_out == "stop":
        await svc.do_command({"command": "stop"})
    elif way_out == "close":
        await svc.close()
    elif way_out == "reconfigure":
        svc.reconfigure(_config(), svc._deps)
    else:
        arm.fail_next_move = True
        await _wait_for_state(svc, "error")
    await _wait_until(lambda: policy.cancelled == 1, "the refresh to be cancelled")
    await asyncio.sleep(0.1)
    assert len(policy.asked) == 2
    with pytest.raises(RuntimeError, match="nothing is running"):
        await svc.do_command({"command": "set_instruction", "text": "x"})


async def test_commands_are_refused_while_a_stop_is_in_progress():
    policy = _SubtaskPolicy("first")
    arm = StalledArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm), rpc_timeout_s=0.2, subtask_interval_s=0.02)
    await svc.do_command({"command": "start", "task": "tidy up", "self_driven": True})
    await _wait_for_state(svc, "running")
    stopping = asyncio.create_task(svc.do_command({"command": "stop"}))
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="nothing is running"):
        await svc.do_command({"command": "resume_self_driven"})
    await stopping


@pytest.mark.parametrize(
    "command",
    [{"command": "set_instruction", "text": "x"}, {"command": "resume_self_driven"}],
    ids=["set_instruction", "resume"],
)
async def test_instruction_commands_are_refused_when_nothing_is_running(command):
    svc = _svc()
    with pytest.raises(RuntimeError, match="nothing is running"):
        await svc.do_command(command)
    await svc.do_command({"command": "start", "task": "t"})
    await svc.do_command({"command": "stop"})
    with pytest.raises(RuntimeError, match="nothing is running"):
        await svc.do_command(command)
    assert (await _status(svc))["instruction"] == "t"


@pytest.mark.parametrize("extra", [{}, {"text": ""}, {"text": "  \n"}, {"text": 3.0}, {"text": None}])
async def test_set_instruction_refuses_blank_or_non_string_text(extra):
    policy = _SubtaskPolicy("first")
    svc, _ = await _self_driven(policy)
    await _wait_for_state(svc, "running")
    with pytest.raises(ValueError, match="text"):
        await svc.do_command({"command": "set_instruction", **extra})
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert (status["instruction"], status["self_driven"]) == ("first", True)


async def test_resume_is_refused_on_a_run_that_was_not_started_self_driven():
    policy = _SubtaskPolicy()
    svc = _svc(deps=_deps(policy=policy))
    await svc.do_command({"command": "start", "task": "t"})
    await svc.do_command({"command": "set_instruction", "text": "other"})
    with pytest.raises(RuntimeError, match="self_driven"):
        await svc.do_command({"command": "resume_self_driven"})
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert (status["instruction"], status["instruction_source"], status["self_driven"]) == ("other", "command", False)


@pytest.mark.parametrize("value", ["true", 1.0, None])
async def test_a_non_boolean_self_driven_starts_nothing(value):
    svc = _svc()
    with pytest.raises(ValueError, match="self_driven"):
        await svc.do_command({"command": "start", "task": "t", "self_driven": value})
    status = await _status(svc)
    assert status["state"] == "idle" and status["goal"] == ""


async def test_an_overtaken_first_prediction_that_fails_does_not_fail_the_run():
    policy = _SubtaskPolicy(RuntimeError("generation exploded"), hold={1})
    svc, arm = await _self_driven(policy)
    await _wait_until(lambda: policy.asked, "the first next_subtask")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    policy.release.set()
    await _wait_for_first_move(arm)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert status["state"] == "running" and status["subtask_failures"] == 0
    assert set(policy.tasks) == {"put it down"}


async def test_resume_during_the_warm_up_predicts_as_soon_as_the_loop_runs():
    class HeldWarmUp(_SubtaskPolicy):
        warm = asyncio.Event()

        async def do_command(self, command, **kwargs):
            out = await super().do_command(command, **kwargs)
            if command.get("command") == "infer" and len(self.tasks) == 1:
                await self.warm.wait()
            return out

    policy = HeldWarmUp("first", "second")
    svc, _ = await _self_driven(policy, interval=60.0)
    await _wait_until(lambda: policy.tasks, "the warm-up")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    await svc.do_command({"command": "resume_self_driven"})
    policy.warm.set()
    await _wait_until(lambda: len(policy.asked) == 2, "the owed prediction")
    await svc.do_command({"command": "stop"})


@pytest.mark.parametrize("way_out", ["stop", "error"])
async def test_the_end_of_a_run_refuses_predictions_asked_during_it(way_out):
    policy = _SubtaskPolicy("first")
    svc, arm = await _self_driven(policy)
    await _wait_for_state(svc, "running")
    token = svc._instruction.token()
    if way_out == "stop":
        await svc.do_command({"command": "stop"})
    else:
        arm.fail_next_move = True
        await _wait_for_state(svc, "error")
    assert not svc._instruction.accept("late", token)


# ---------------------------------------------------------------------------
# A dropped connection: viam-sdk's grpclib cancels the waiting task and raises
# StreamTerminatedError instead, so a cancel() of ours landing at the same time
# arrives as an ordinary exception.
# ---------------------------------------------------------------------------


async def _as_connection_lost(awaitable):
    try:
        return await awaitable
    except asyncio.CancelledError:
        raise RuntimeError("connection lost") from None


class _DroppingPolicy(_SubtaskPolicy):
    """Every cancelled `next_subtask` raises an ordinary exception."""

    async def do_command(self, command, **kwargs):
        if command.get("command") == "next_subtask":
            return await _as_connection_lost(super().do_command(command, **kwargs))
        return await super().do_command(command, **kwargs)


@pytest.mark.parametrize("way_out", ["stop", "error", "set_instruction"])
async def test_a_cancel_that_surfaces_as_an_error_still_ends_the_refresh(way_out):
    policy = _DroppingPolicy("first", "stale", "overrode", hold={2})
    svc, arm = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    if way_out == "stop":
        await asyncio.wait_for(svc.do_command({"command": "stop"}), 2.0)
    elif way_out == "error":
        arm.fail_next_move = True
        await _wait_for_state(svc, "error")
        await _wait_until(lambda: arm.stopped, "the arm stop")
    else:
        await svc.do_command({"command": "set_instruction", "text": "put it down"})
    await asyncio.sleep(0.15)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert len(policy.asked) == 2
    assert status["instruction"] == ("put it down" if way_out == "set_instruction" else "first")
    assert status["subtask_failures"] == 0


@pytest.mark.parametrize("way_out", ["stop", "error"])
async def test_the_arm_is_stopped_even_if_the_refresh_never_finishes(way_out):
    class Stuck(_SubtaskPolicy):
        unstick = asyncio.Event()

        async def do_command(self, command, **kwargs):
            try:
                return await super().do_command(command, **kwargs)
            except asyncio.CancelledError:
                while not self.unstick.is_set():  # ignores every further cancel too
                    try:
                        await self.unstick.wait()
                    except asyncio.CancelledError:
                        pass
                raise

    policy = Stuck("first", hold={2})
    svc, arm = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    try:
        if way_out == "stop":
            done, _ = await asyncio.wait({asyncio.create_task(svc.do_command({"command": "stop"}))}, timeout=2.0)
            assert done, "stop never returned"
        else:
            arm.fail_next_move = True
            await _wait_for_state(svc, "error")
        await _wait_until(lambda: arm.stopped, "the arm stop")
    finally:
        policy.unstick.set()


async def test_stop_during_a_first_prediction_that_surfaces_as_an_error_moves_nothing():
    policy = _DroppingPolicy("first", "second", hold={1})
    svc, arm = await _self_driven(policy)
    await _wait_until(lambda: policy.asked, "the first next_subtask")
    await asyncio.wait_for(svc.do_command({"command": "stop"}), 2.0)
    await asyncio.sleep(0.1)
    status = await _status(svc)
    assert arm.moves == [] and policy.infer_calls == 0 and len(policy.asked) == 1
    assert (status["state"], status["self_driven"]) == ("stopped", False)


async def test_stop_during_a_warm_up_that_surfaces_as_an_error_moves_nothing():
    class DroppingInfer(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer" and self.infer_calls == 0:
                self.infer_calls += 1
                await _as_connection_lost(asyncio.Event().wait())
            return await super().do_command(command, **kwargs)

    policy = DroppingInfer()
    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=policy, arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: policy.infer_calls, "the warm-up")
    await asyncio.wait_for(svc.do_command({"command": "stop"}), 2.0)
    assert arm.moves == []
    assert (await _status(svc))["state"] == "stopped"


async def test_stop_during_a_pose_move_that_surfaces_as_a_refusal_ends_the_loop():
    class DroppingPoseArm(FakeArm):
        calls = 0

        async def move_to_position(self, pose, **kwargs):
            self.calls += 1
            if self.calls == 2:
                await _as_connection_lost(asyncio.Event().wait())
            return await super().move_to_position(pose, **kwargs)

    arm = DroppingPoseArm(positions=[0.0] * 6)
    svc = _svc(config=_delta_ee_config(), deps=_deps(policy=_delta_ee_policy(), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: arm.calls == 2, "a move in flight")
    await asyncio.wait_for(svc.do_command({"command": "stop"}), 2.0)
    assert arm.calls == 2
    assert (await _status(svc))["state"] == "stopped"


async def test_a_dropped_call_the_run_survives_does_not_refuse_commands():
    class DropsWarmUp(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer" and self.infer_calls == 0:
                self.infer_calls += 1
                asyncio.current_task().cancel()  # as grpclib does; it never uncancels
                await _as_connection_lost(asyncio.sleep(1))
            return await super().do_command(command, **kwargs)

    arm = FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=DropsWarmUp(), arm=arm))
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_for_first_move(arm)
    assert svc._task.cancelling() == 1
    assert await svc.do_command({"command": "set_instruction", "text": "other"}) == {"ok": True}
    await svc.do_command({"command": "stop"})


async def test_commands_are_refused_while_a_failed_run_is_tearing_down():
    class SlowToCancel(_SubtaskPolicy):
        cancelling_infer = asyncio.Event()
        finish = asyncio.Event()

        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer" and len(self.tasks) == 2:
                self.tasks.append(command["task"])
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancelling_infer.set()
                    await self.finish.wait()
                    raise
            return await super().do_command(command, **kwargs)

    policy = SlowToCancel("first", n=100)
    arm = FakeArm(positions=[0.0] * 6)
    svc, _ = await _self_driven(policy, arm=arm, config=_config(fps=100.0), margin_s=0.5)
    await _wait_until(lambda: len(policy.tasks) == 3, "an infer in the background")
    arm.fail_next_move = True
    try:
        await asyncio.wait_for(policy.cancelling_infer.wait(), 2.0)
        status = await _status(svc)
        for command in ({"command": "set_instruction", "text": "x"}, {"command": "resume_self_driven"}):
            with pytest.raises(RuntimeError, match="nothing is running"):
                await svc.do_command(command)
        assert status["self_driven"] is False
    finally:
        policy.finish.set()
    await _wait_for_state(svc, "error")


@pytest.mark.parametrize("replies", [("first",), (RuntimeError("no"),)], ids=["running", "first fails"])
async def test_self_driven_is_false_once_the_run_has_ended(replies):
    policy = _SubtaskPolicy(*replies)
    svc, _ = await _self_driven(policy)
    if isinstance(replies[0], str):
        await _wait_for_state(svc, "running")
        await svc.do_command({"command": "stop"})
    else:
        await _wait_for_state(svc, "error")
    assert (await _status(svc))["self_driven"] is False


async def test_the_first_refresh_is_an_interval_after_the_first_prediction_not_the_warm_up():
    class SlowWarmUp(_SubtaskPolicy):
        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer" and not self.tasks:
                await asyncio.sleep(2.0)
            return await super().do_command(command, **kwargs)

    policy = SlowWarmUp("a", "b", "c")

    async def session():
        svc = _svc(deps=_deps(policy=policy), subtask_interval_s=5.0)
        svc._clock = asyncio.get_running_loop().time
        await svc.do_command({"command": "start", "task": "tidy up", "self_driven": True})
        await asyncio.sleep(12.0)
        await svc.do_command({"command": "stop"})

    async def inline(fn, /, *args, **kwargs):
        return fn(*args, **kwargs)

    def run():
        with patch("vla.controller.observation.to_thread", inline):
            run_virtual(session())

    await asyncio.to_thread(run)
    assert np.diff(policy.asked_at) == pytest.approx([5.0, 5.0], abs=0.01)


async def test_a_refresh_ends_even_if_its_cancelled_call_returns_normally():
    class Swallows(_SubtaskPolicy):
        async def do_command(self, command, **kwargs):
            try:
                return await super().do_command(command, **kwargs)
            except asyncio.CancelledError:
                return {"text": "stale"}

    policy = Swallows("first", "second", hold={2})
    svc, _ = await _self_driven(policy, interval=0.02)
    await _wait_until(lambda: len(policy.asked) == 2, "a refresh in flight")
    await svc.do_command({"command": "set_instruction", "text": "put it down"})
    await asyncio.sleep(0.15)
    status = await _status(svc)
    await svc.do_command({"command": "stop"})
    assert len(policy.asked) == 2 and status["instruction"] == "put it down"


async def test_reconfigure_during_a_warm_up_that_surfaces_as_an_error_stays_idle():
    class DroppingInfer(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            if command.get("command") == "infer":
                self.infer_calls += 1
                await _as_connection_lost(asyncio.Event().wait())
            return await super().do_command(command, **kwargs)

    policy = DroppingInfer()
    deps = _deps(policy=policy)
    svc = _svc(deps=deps)
    await svc.do_command({"command": "start", "task": "t"})
    await _wait_until(lambda: policy.infer_calls, "the warm-up")
    svc.reconfigure(_config(), deps)
    await asyncio.sleep(0.1)
    assert svc._task.done()
    assert (await _status(svc))["state"] == "idle"


# ---------------------------------------------------------------------------
# start while a stop is still finishing
# ---------------------------------------------------------------------------


class _SlowStopArm(FakeArm):
    """`stop` takes `stop_s`, then raises `stop_error` if set."""

    def __init__(self, stop_s=0.2, stop_error=None, **kw):
        super().__init__(**kw)
        self.stop_s = stop_s
        self.stop_error = stop_error

    async def stop(self, **kwargs):
        await asyncio.sleep(self.stop_s)
        await super().stop(**kwargs)
        if self.stop_error:
            raise self.stop_error


_START = {"command": "start", "task": "t"}
_STOP = {"command": "stop"}


async def _wait_for_motion(arm):
    await _wait_until(lambda: arm.moves or arm.stream_points, "the arm to be commanded")


async def _running(arm, config=None, **timing):
    svc = _svc(config=config, deps=_deps(arm=arm), **timing)
    await svc.do_command(_START)
    await _wait_for_motion(arm)
    return svc


async def _assert_starts_and_stops(svc, arm):
    arm.moves.clear()
    arm.stream_points.clear()
    assert await svc.do_command(_START) == {"ok": True}
    await _wait_for_motion(arm)
    assert await svc.do_command({"command": "set_instruction", "text": "x"}) == {"ok": True}
    await svc.do_command(_STOP)
    assert (await _status(svc))["state"] == "stopped"


async def test_start_is_refused_while_a_stop_is_finishing():
    arm = _SlowStopArm(positions=[0.0] * 6)
    svc = await _running(arm)
    stopping = asyncio.create_task(svc.do_command(_STOP))
    await asyncio.sleep(0.05)
    with pytest.raises(RuntimeError, match="stop is in progress.*try again once it returns"):
        await svc.do_command(_START)
    await stopping
    moves = len(arm.moves)
    await asyncio.sleep(0.2)
    assert len(arm.moves) == moves
    assert (await _status(svc))["state"] == "stopped"
    arm.stop_s = 0.0
    await _assert_starts_and_stops(svc, arm)


@pytest.mark.parametrize("way", ["arm_stop_raises", "arm_stop_times_out", "stop_cancelled", "stream_close_raises"])
async def test_start_is_accepted_again_after_a_stop_that_failed(way):
    arm = _SlowStopArm(positions=[0.0] * 6)
    svc = await _running(arm, config=_config(arm_write="stream"), rpc_timeout_s=0.5)
    if way == "arm_stop_raises":
        arm.stop_error = RuntimeError("no")
    elif way == "arm_stop_times_out":
        arm.stop_s = 5.0
    elif way == "stream_close_raises":
        close = svc._stream.close

        async def failing_close():
            await close()
            raise RuntimeError("close failed")

        svc._stream.close = failing_close
    stopping = asyncio.create_task(svc.do_command(_STOP))
    await asyncio.sleep(0.05)
    if way == "stop_cancelled":
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
    elif way == "stream_close_raises":
        with pytest.raises(RuntimeError, match="close failed"):
            await stopping
    else:
        await stopping
    arm.stop_s, arm.stop_error = 0.0, None
    await _assert_starts_and_stops(svc, arm)


async def test_start_is_refused_until_every_overlapping_stop_has_returned():
    arm = _SlowStopArm(positions=[0.0] * 6)
    svc = await _running(arm)
    first = asyncio.create_task(svc.do_command(_STOP))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(svc.do_command(_STOP))
    await first
    assert not second.done()
    with pytest.raises(RuntimeError, match="stop is in progress"):
        await svc.do_command(_START)
    await second
    assert (await _status(svc))["state"] == "stopped"
    await _assert_starts_and_stops(svc, arm)


async def test_overlapping_stops_of_a_streamed_run_both_return():
    arm = _SlowStopArm(stop_s=0.0, positions=[0.0] * 6)
    svc = await _running(arm, config=_config(arm_write="stream"))
    close = svc._stream.close

    async def slow_close():
        await asyncio.sleep(0.1)
        await close()

    svc._stream.close = slow_close
    assert await asyncio.gather(svc.do_command(_STOP), svc.do_command(_STOP)) == [{"ok": True}] * 2
    assert (await _status(svc))["state"] == "stopped"


@pytest.mark.parametrize("stop_s", [0.0, 0.5], ids=["stop_returned", "stop_still_running"])
async def test_a_stop_refuses_a_start_still_waiting_on_a_reconfigure_halt(stop_s):
    old_arm = _SlowStopArm(positions=[0.0] * 6)
    new_arm = _SlowStopArm(stop_s=stop_s, positions=[0.0] * 6)
    svc = await _running(old_arm)
    svc.reconfigure(_config(), _deps(arm=new_arm))
    starting = asyncio.create_task(svc.do_command(_START))
    await asyncio.sleep(0.02)
    stopping = asyncio.create_task(svc.do_command(_STOP))
    with pytest.raises(RuntimeError, match="try again once"):
        await starting
    await stopping
    await asyncio.sleep(0.1)
    assert new_arm.moves == []
    await _assert_starts_and_stops(svc, new_arm)


async def test_start_after_a_stop_during_a_reconfigure_still_waits_for_the_halt():
    old_arm = _SlowStopArm(positions=[0.0] * 6)
    new_arm = FakeArm(positions=[0.0] * 6)
    svc = await _running(old_arm)
    svc.reconfigure(_config(), _deps(arm=new_arm))
    await svc.do_command(_STOP)
    assert old_arm.stopped == 0  # the halt is still under way
    assert await svc.do_command(_START) == {"ok": True}
    assert old_arm.stopped == 1
    await svc.do_command(_STOP)


# ---------------------------------------------------------------------------
# A deliberate end whose cancel comes back as a dropped connection
# ---------------------------------------------------------------------------


class _Drop:
    """Hangs, and turns the cancel into an ordinary error, as grpclib does."""

    def __init__(self):
        self.armed = False
        self.waiting = asyncio.Event()

    async def maybe(self):
        if not self.armed:
            return
        self.armed = False
        self.waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise ConnectionError("connection lost") from None


@pytest.mark.parametrize("way_out", ["stop", "reconfigure"])
@pytest.mark.parametrize("call", ["status", "infer", "get_joint_positions"])
async def test_a_dropped_connection_on_the_way_out_is_not_an_error(call, way_out):
    drop = _Drop()

    class Policy(FakePolicyClient):
        async def do_command(self, command, **kwargs):
            if command.get("command") == call:
                await drop.maybe()
            return await super().do_command(command, **kwargs)

    class Arm(FakeArm):
        async def get_joint_positions(self, **kwargs):
            if call == "get_joint_positions":
                await drop.maybe()
            return await super().get_joint_positions(**kwargs)

    arm, new_arm = Arm(positions=[0.0] * 6), FakeArm(positions=[0.0] * 6)
    svc = _svc(deps=_deps(policy=Policy(), arm=arm))
    drop.armed = call == "status"
    await svc.do_command(_START)
    if call != "status":
        await _wait_for_first_move(arm)
        drop.armed = True
    await asyncio.wait_for(drop.waiting.wait(), 2.0)
    task = svc._task
    if way_out == "stop":
        await svc.do_command(_STOP)
    else:
        svc.reconfigure(_config(), _deps(arm=new_arm))
    await asyncio.wait([task], timeout=2.0)
    await asyncio.sleep(0.05)
    status = await _status(svc)
    assert (status["state"], status["last_error"]) == ("stopped" if way_out == "stop" else "idle", "")
    assert new_arm.stopped == 0


async def test_resume_during_the_warm_up_predicts_at_once():
    policy = _SubtaskPolicy("first", "second")
    policy.infer_delay_s = 0.2
    svc, _ = await _self_driven(policy, interval=60.0)
    await _wait_until(lambda: policy.tasks, "the warm-up infer")
    await svc.do_command({"command": "resume_self_driven"})
    await _wait_until(lambda: len(policy.asked) == 2, "an immediate prediction")
    await svc.do_command(_STOP)
