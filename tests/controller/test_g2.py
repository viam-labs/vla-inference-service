from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest
from viam.proto.app.robot import ServiceConfig
from viam.proto.common import Geometry, Pose, PoseInFrame, Transform
from viam.utils import dict_to_struct

from tests.fakes import FakeArm, FakeCamera
from vla.controller.g2 import ACTION, STATE, VIEWS, G2Controller
from vla.wire import decode_image


def controller(enabled=True):
    config = ServiceConfig(
        name="tabletop", attributes=dict_to_struct({"policy_service": "pi", "enable_motion": enabled})
    )
    names, _ = G2Controller.validate_config(config)
    d = {name: AsyncMock() for name in names}
    ctrl = G2Controller.new(config, {G2Controller.get_resource_name(k): v for k, v in d.items()})
    return ctrl


@pytest.fixture
def setup():
    ctrl = controller()
    d = ctrl.deps
    for name in VIEWS.values():
        d[name] = FakeCamera(size=(120, 160))
    for key, width in (("arm-left", 7), ("arm-right", 7), ("body", 5), ("head", 3)):
        d[key] = FakeArm(positions=list(range(width)))
    for side in ("left", "right"):
        d["gripper-" + side].is_holding_something.return_value = NS(meta={"jaw": -0.2275, "closed": -0.91})
    d["odometry"].get_linear_velocity.return_value = NS(x=10, y=0.2)
    d["odometry"].get_angular_velocity.return_value = NS(z=90)
    d["capture-session"].get_readings.return_value = {"active": False}
    d["navigation"].do_command.return_value = {"active": False}
    d["base"].do_command.return_value = {"pose": {"x": 10, "y": 20, "z": 0, "theta": 90}}
    for name in ("kitchen", "room"):
        d[name].get_geometries.return_value = [Geometry(label="table")]
    d["world-state"].list_uuids.return_value = [b"a", b"b"]
    d["world-state"].get_transform.side_effect = [
        Transform(
            reference_frame=name,
            pose_in_observer_frame=PoseInFrame(reference_frame="world", pose=Pose()),
            physical_object=Geometry(),
        )
        for name in ("other", "block")
    ]
    d["builtin"].move.return_value = True
    rows = np.tile(np.arange(27) / 100, (20, 1))
    rows[2:4, 15] = 0.7
    spec = {
        "policy_type": "pi05",
        "state_dim": 26,
        "action_dim": 27,
        "n_obs_steps": 1,
        "n_action_steps": 20,
        "relative_actions": False,
        "state_names": STATE,
        "action_names": ACTION,
        "image_feature_keys": list(VIEWS),
    }
    d["pi"].do_command.side_effect = lambda cmd, **kw: (
        spec if cmd["command"] == "specs" else {"actions": {"rows": rows.tolist()}}
    )
    return ctrl, d, rows, spec


async def test_predict_only(setup):
    ctrl, d, _rows, _ = setup
    reply = await ctrl.do_command({"command": "predict", "task": "pick up"})
    assert reply["executed"] == 0
    cmd = d["pi"].do_command.await_args.args[0]
    assert cmd["task"] == "pick up"
    assert set(cmd["images"]) == set(VIEWS)
    assert decode_image(cmd["images"]["observation.images.head"]).shape == (224, 224, 3)
    assert cmd["state"]["values"] == pytest.approx(
        [
            *np.deg2rad(range(7)),
            0.25,
            *np.deg2rad(range(7)),
            0.25,
            *np.deg2rad(range(5)),
            *np.deg2rad(range(3)),
            0.2,
            np.pi / 2,
        ]
    )
    d["builtin"].move.assert_not_awaited()
    d["gripper-right"].grab.assert_not_awaited()


async def test_step_ends_at_first_jaw_change(setup):
    ctrl, d, rows, _ = setup
    result = await ctrl.do_command({"command": "step", "task": "pick up"})
    assert result["executed"] == 3
    move = d["builtin"].move.await_args.kwargs
    assert len(move["extra"]["waypoints"]) == 2
    goal = move["extra"]["goal_state"]["configuration"]
    assert set(goal) == {"arm-left", "arm-right", "body", "head"}
    for name, sl in [
        ("arm-left", slice(0, 7)),
        ("arm-right", slice(8, 15)),
        ("body", slice(16, 21)),
        ("head", slice(21, 24)),
    ]:
        np.testing.assert_allclose(goal[name], rows[2, sl])
    origin = move["world_state"].transforms[0].pose_in_observer_frame.pose
    assert (origin.x, origin.y) == pytest.approx((-20, 10))
    allows = move["constraints"].collision_specification[0].allows
    assert sum(pair.frame1 == "sim-prop-1-block" for pair in allows) == 8
    d["gripper-right"].grab.assert_awaited_once()
    d["gripper-left"].grab.assert_not_awaited()
    d["base"].do_command.assert_awaited_once_with({"command": "get_true_pose"}, timeout=5)


async def test_no_grab_after_rejection(setup):
    ctrl, d, _, _ = setup
    d["builtin"].move.return_value = False
    with pytest.raises(RuntimeError, match="motion did not complete"):
        await ctrl.do_command({"command": "step", "task": "pick up"})
    d["gripper-right"].grab.assert_not_awaited()
    assert not ctrl.busy


@pytest.mark.parametrize(
    "bad", ["action_names", "state_names", "relative_actions", "nan", "width", "scene", "capture", "nav"]
)
async def test_refuse_before_motion(setup, bad):
    ctrl, d, rows, spec = setup
    if bad == "nan":
        rows[-1, -1] = np.nan
    elif bad == "width":
        d["head"].positions = [0, 0]
    elif bad == "scene":
        d["world-state"].list_uuids.return_value = [b"a"]
    elif bad == "capture":
        d["capture-session"].get_readings.return_value = {"active": True}
    elif bad == "nav":
        d["navigation"].do_command.return_value = {"active": True}
    else:
        spec[bad] = True if bad == "relative_actions" else spec[bad][::-1]
    with pytest.raises((ValueError, RuntimeError)):
        await ctrl.do_command({"command": "step", "task": "pick up"})
    d["builtin"].move.assert_not_awaited()


async def test_disabled():
    ctrl = controller(False)
    assert "builtin" not in ctrl.deps
    with pytest.raises(RuntimeError, match="disabled"):
        await ctrl.do_command({"command": "step", "task": "pick up"})


async def test_reconfigure_during_scene_read_prevents_move(setup):
    ctrl, d, _, _ = setup
    d["kitchen"].get_geometries.side_effect = lambda **kw: (
        setattr(ctrl, "deps", {}) or [Geometry(label="table")]
    )
    with pytest.raises(RuntimeError, match="reconfigured"):
        await ctrl.do_command({"command": "step", "task": "pick up"})
    d["builtin"].move.assert_not_awaited()


async def test_release_and_step_limit(setup):
    ctrl, d, rows, _ = setup
    d["gripper-left"].is_holding_something.return_value = NS(meta={"jaw": 3, "closed": 4})
    rows[:, 7] = 0.6
    rows[1, 7] = 0.1
    result = await ctrl.do_command({"command": "step", "task": "release", "steps": 2})
    assert result["executed"] == 2
    d["gripper-left"].open.assert_awaited_once()
    d["gripper-right"].grab.assert_not_awaited()


def test_world_state_client_registered():
    from viam.resource.registry import Registry

    # Importing just the protobufs leaves this dependency unresolved on viam-server.
    assert "rdk:service:world_state_store" in {str(api) for api in Registry.REGISTERED_APIS()}


async def test_zero_close_calibration_fails_before_inference(setup):
    ctrl, d, _, _ = setup
    d["gripper-left"].is_holding_something.return_value = NS(meta={"jaw": 0, "closed": 0})
    with pytest.raises(RuntimeError, match="Invalid jaw metadata"):
        await ctrl.do_command({"command": "step", "task": "pick up"})
    d["builtin"].move.assert_not_awaited()
