import pytest

from vla.controller.wiring import WiringError, resolve_cameras, resolve_state_indices


def test_cameras_match_by_normalized_name():
    keys = ["observation.images.overhead_cam", "observation.images.wrist_cam"]
    assert resolve_cameras(keys, ["wrist-cam", "overhead-cam"]) == {
        "observation.images.overhead_cam": "overhead-cam",
        "observation.images.wrist_cam": "wrist-cam",
    }


def test_camera_with_no_match_fails_naming_both_sides():
    with pytest.raises(WiringError, match=r"observation.images.top.*\['cam'\]"):
        resolve_cameras(["observation.images.top"], ["cam"])


def test_ambiguous_camera_match_fails():
    with pytest.raises(WiringError, match="ambiguous"):
        resolve_cameras(["observation.images.a_b"], ["a-b", "a.b"])


def test_single_segment_names_map_to_leading_joints():
    assert resolve_state_indices([f"joint_{i}" for i in range(6)], arm="xarm", gripper_name=None) == [0, 1, 2, 3, 4, 5]


def test_arm_plus_gripper_names_map_arm_joints_only():
    names = [f"my.arm.joint_{i}" for i in range(6)] + ["g.position"]
    assert resolve_state_indices(names, arm="my.arm", gripper_name="g") == [0, 1, 2, 3, 4, 5]


def test_trailing_gripper_name_must_match_configured_gripper():
    names = [f"xarm.joint_{i}" for i in range(6)] + ["other.position"]
    with pytest.raises(WiringError, match="gripper"):
        resolve_state_indices(names, arm="xarm", gripper_name="g")


def test_gripper_in_names_but_none_configured_fails():
    names = [f"xarm.joint_{i}" for i in range(6)] + ["g.position"]
    with pytest.raises(WiringError, match="gripper"):
        resolve_state_indices(names, arm="xarm", gripper_name=None)


def test_multi_arm_layout_is_refused():
    names = [f"left.joint_{i}" for i in range(6)] + [f"right.joint_{i}" for i in range(6)]
    with pytest.raises(WiringError, match="not supported"):
        resolve_state_indices(names, arm="left", gripper_name=None)


@pytest.mark.parametrize("missing", [None, 0, []])
def test_missing_names_explain_the_fix(missing):
    with pytest.raises(WiringError, match="info.json"):
        resolve_state_indices(missing, arm="xarm", gripper_name=None)


def test_arm_joint_gripper_is_excluded_from_state_indices():
    names = [f"joint_{i}" for i in range(7)]
    assert resolve_state_indices(names, arm="so101", gripper_name=None, arm_joint_index=6) == [0, 1, 2, 3, 4, 5]


def test_arm_joint_index_not_last_is_refused():
    with pytest.raises(WiringError, match="last"):
        resolve_state_indices([f"joint_{i}" for i in range(7)], arm="so101", gripper_name=None, arm_joint_index=3)


def test_arm_joint_index_with_arm_prefixed_names_is_refused():
    names = [f"xarm.joint_{i}" for i in range(6)]
    with pytest.raises(WiringError, match="arm_joint"):
        resolve_state_indices(names, arm="xarm", gripper_name=None, arm_joint_index=5)


def test_gripper_and_arm_joint_index_together_is_a_caller_bug():
    with pytest.raises(ValueError):
        resolve_state_indices(["joint_0"], arm="a", gripper_name="g", arm_joint_index=0)


def test_arm_name_mismatch_is_named():
    names = [f"trained.arm.joint_{i}" for i in range(6)]
    with pytest.raises(WiringError, match=r"arm 'trained.arm' but the configured arm is 'xarm'"):
        resolve_state_indices(names, arm="xarm", gripper_name=None)


def test_non_contiguous_joints_are_refused():
    with pytest.raises(WiringError, match="not supported"):
        resolve_state_indices(["joint_0", "joint_2"], arm="xarm", gripper_name=None)
    with pytest.raises(WiringError, match="not supported"):
        resolve_state_indices(["xarm.joint_0", "xarm.joint_2"], arm="xarm", gripper_name=None)


def test_no_image_features_fails():
    with pytest.raises(WiringError, match="no image features"):
        resolve_cameras([], ["cam"])


def test_feature_key_without_image_prefix_fails():
    with pytest.raises(WiringError, match="observation.state"):
        resolve_cameras(["observation.state"], ["cam"])
