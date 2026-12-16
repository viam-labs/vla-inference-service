"""Tests for viam-labs:vla:controller config parsing and validation.

Uses `vla.config_util`'s `ConfigError`/`as_int`/`as_float`/`as_choice`
throughout -- there is exactly one `ConfigError` type in this project, so a
caller only ever needs `except ConfigError` to cover every rejection path
here (and in `vla.policy.config`).

`MoveOptions`-derived fields (`max_acc_degs_per_sec2`,
`max_tcp_speed_m_per_sec`) do not exist in this config: no released viam-sdk
ships `move_through_joint_positions`/`MoveOptions` (this module pins
`viam-sdk` to a git commit of `main`, 0.81.0, that has them, but nothing in
this config consumes them yet), so those fields had no enforcement path and
were dropped rather than kept as knobs that silently do nothing.
`max_vel_degs_per_sec` is the one that survives, because the safety layer's
existing `max_joint_delta_degs` per-tick clamp is directly derivable from it
given `fps`.
"""

import pytest

from vla.controller.config import (
    DEFAULT_ARM_MOVE_EXTRA,
    ConfigError,
    ControllerConfig,
    SafetyConfig,
    check_joint_limits_len,
)
from vla.controller.gripper import GRIPPER_TYPES, make_gripper_adapter


BASE = {
    "policy_service": "vla-policy",
    "arm": "my-arm",
    "cameras": {"observation.images.top": "cam-top"},
    "state_joint_indices": [0, 1, 2, 3, 4],
}


# ---------------------------------------------------------------------------
# Minimal parse + defaults (assert defaults explicitly, not just overrides).
# ---------------------------------------------------------------------------


def test_parses_minimal_config():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.policy_service == "vla-policy"
    assert cfg.arm == "my-arm"
    assert cfg.cameras == {"observation.images.top": "cam-top"}
    assert cfg.state_joint_indices == [0, 1, 2, 3, 4]
    assert cfg.gripper == {"type": "none"}
    assert cfg.task == ""
    assert cfg.fps == 10.0
    assert cfg.starvation_grace_ticks == 3
    assert cfg.policy_ready_timeout_s == 600
    assert cfg.state_units == "degrees"
    assert cfg.action_units == "degrees"
    assert cfg.image_encoding == "jpeg"
    assert cfg.jpeg_quality == 90
    assert cfg.image_fit == "pad"


def test_default_safety_config():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.safety.max_joint_delta_degs == 8.0
    assert cfg.safety.max_start_delta_degs == 15.0
    assert cfg.safety.max_vel_degs_per_sec is None
    assert cfg.safety.joint_limits_degs is None
    assert cfg.safety.stop_on_error is True


def test_removed_move_options_fields_do_not_exist():
    # These knobs have no enforcement path: no released viam-sdk ships
    # move_through_joint_positions/MoveOptions (this module pins viam-sdk to
    # a git commit of main, 0.81.0, that has them, but nothing here consumes
    # them yet) -- a silent no-op knob is worse than an absent one, so they
    # were deleted rather than kept unused.
    cfg = ControllerConfig.parse(BASE)
    assert not hasattr(cfg.safety, "max_acc_degs_per_sec2")
    assert not hasattr(cfg.safety, "max_tcp_speed_m_per_sec")


# ---------------------------------------------------------------------------
# dependencies()
# ---------------------------------------------------------------------------


def test_dependencies_include_policy_arm_and_cameras():
    assert set(ControllerConfig.parse(BASE).dependencies()) == {
        "vla-policy",
        "my-arm",
        "cam-top",
    }


def test_do_command_gripper_adds_dependency():
    cfg = ControllerConfig.parse(
        {**BASE, "gripper": {"type": "do_command", "name": "g2", "open_value": 95, "closed_value": 0}}
    )
    assert "g2" in cfg.dependencies()


def test_percent_open_gripper_adds_dependency():
    cfg = ControllerConfig.parse({**BASE, "gripper": {"type": "percent_open", "name": "g2"}})
    assert "g2" in cfg.dependencies()


def test_arm_joint_gripper_adds_no_dependency():
    cfg = ControllerConfig.parse({**BASE, "gripper": {"type": "arm_joint", "joint_index": 5}})
    assert set(cfg.dependencies()) == {"vla-policy", "my-arm", "cam-top"}


def test_no_gripper_adds_no_dependency():
    assert set(ControllerConfig.parse(BASE).dependencies()) == {
        "vla-policy",
        "my-arm",
        "cam-top",
    }


# ---------------------------------------------------------------------------
# required fields
# ---------------------------------------------------------------------------


def test_requires_policy_service():
    with pytest.raises(ConfigError, match="policy_service"):
        ControllerConfig.parse({k: v for k, v in BASE.items() if k != "policy_service"})


def test_requires_arm():
    with pytest.raises(ConfigError, match="arm"):
        ControllerConfig.parse({k: v for k, v in BASE.items() if k != "arm"})


def test_requires_at_least_one_camera():
    with pytest.raises(ConfigError, match="cameras"):
        ControllerConfig.parse({**BASE, "cameras": {}})


def test_empty_state_joint_indices_parses_to_empty():
    assert ControllerConfig.parse({**BASE, "state_joint_indices": []}).state_joint_indices == []


# ---------------------------------------------------------------------------
# fps
# ---------------------------------------------------------------------------


def test_rejects_nonpositive_fps():
    with pytest.raises(ConfigError, match="fps"):
        ControllerConfig.parse({**BASE, "fps": 0})


def test_rejects_negative_fps():
    with pytest.raises(ConfigError, match="fps"):
        ControllerConfig.parse({**BASE, "fps": -10.0})


def test_accepts_fractional_fps():
    cfg = ControllerConfig.parse({**BASE, "fps": 7.5})
    assert cfg.fps == 7.5


def test_fps_as_protobuf_double_is_accepted():
    # Struct delivers every number as a double; 10 arrives as 10.0.
    cfg = ControllerConfig.parse({**BASE, "fps": 10.0})
    assert cfg.fps == 10.0


# ---------------------------------------------------------------------------
# arm_write / stream_hz
# ---------------------------------------------------------------------------


def test_arm_write_defaults_to_setpoint():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.arm_write == "setpoint"
    assert cfg.stream_hz == 100.0


def test_arm_write_stream_accepted():
    cfg = ControllerConfig.parse({**BASE, "arm_write": "stream", "fps": 30.0})
    assert cfg.arm_write == "stream"


def test_rejects_unknown_arm_write():
    with pytest.raises(ConfigError, match="arm_write"):
        ControllerConfig.parse({**BASE, "arm_write": "bogus"})


def test_rejects_stream_hz_below_fps():
    with pytest.raises(ConfigError, match="stream_hz"):
        ControllerConfig.parse({**BASE, "arm_write": "stream", "fps": 30.0, "stream_hz": 20.0})


def test_rejects_stream_arm_write_with_delta_ee():
    with pytest.raises(ConfigError, match="arm_write"):
        ControllerConfig.parse(
            {
                **{k: v for k, v in BASE.items() if k != "state_joint_indices"},
                "action_space": "delta-ee",
                "arm_write": "stream",
            }
        )


# ---------------------------------------------------------------------------
# state_joint_indices
# ---------------------------------------------------------------------------


def test_rejects_duplicate_joint_indices():
    with pytest.raises(ConfigError, match="duplicate"):
        ControllerConfig.parse({**BASE, "state_joint_indices": [0, 1, 1]})


def test_state_joint_indices_reordering_is_preserved():
    cfg = ControllerConfig.parse({**BASE, "state_joint_indices": [4, 3, 2, 1, 0]})
    assert cfg.state_joint_indices == [4, 3, 2, 1, 0]


def test_state_joint_indices_accepts_protobuf_double_form():
    cfg = ControllerConfig.parse({**BASE, "state_joint_indices": [0.0, 1.0, 2.0]})
    assert cfg.state_joint_indices == [0, 1, 2]


def test_state_joint_indices_rejects_fractional_value():
    with pytest.raises(ConfigError, match="state_joint_indices"):
        ControllerConfig.parse({**BASE, "state_joint_indices": [0, 1.5]})


# ---------------------------------------------------------------------------
# gripper block
# ---------------------------------------------------------------------------


def test_rejects_unknown_gripper_type():
    with pytest.raises(ConfigError, match="gripper"):
        ControllerConfig.parse({**BASE, "gripper": {"type": "claw"}})


# Keyed by kind, not a positional/chained-conditional shape, so that adding a
# new GRIPPER_TYPES entry without a matching key here fails loudly (KeyError)
# in every test below that indexes it, instead of silently falling through a
# stale branch the way an `if kind == ...` chain would.
GRIPPER_EXTRA = {
    "arm_joint": {"joint_index": 5},
    "gripper": {"name": "grip"},
    "percent_open": {"name": "grip"},
    "do_command": {"name": "grip", "open_value": 95.0, "closed_value": 0.0},
    "none": {},
}


@pytest.mark.parametrize("kind", GRIPPER_TYPES)
def test_accepts_every_known_gripper_type(kind):
    cfg = ControllerConfig.parse({**BASE, "gripper": {"type": kind, **GRIPPER_EXTRA[kind]}})
    assert cfg.gripper["type"] == kind


@pytest.mark.parametrize("kind", GRIPPER_TYPES)
def test_dependencies_cover_what_the_adapter_needs(kind):
    """`dependencies()` must name every resource the built adapter will ask for.

    It has to guess before any adapter exists, from a hardcoded tuple of type
    strings; the adapter's own `dependency_name` is the truth, available only
    after construction. Deriving the parametrization from GRIPPER_TYPES means a
    new variant whose type was never added to that tuple fails here, at CI,
    instead of as an AttributeError at robot start.
    """
    cfg = ControllerConfig.parse({**BASE, "gripper": {"type": kind, **GRIPPER_EXTRA[kind]}})
    adapter = make_gripper_adapter(cfg.gripper, {"grip": object()})
    if adapter.dependency_name:
        assert adapter.dependency_name in cfg.dependencies()


# ---------------------------------------------------------------------------
# joint_limits_degs (safety block) -- indexed in action-vector order, with a
# trailing gripper pair only when gripper.type == "arm_joint".
# ---------------------------------------------------------------------------


def test_joint_limits_length_must_match_arm_joint_gripper():
    with pytest.raises(ConfigError, match="joint_limits_degs"):
        ControllerConfig.parse(
            {
                **BASE,
                "gripper": {"type": "arm_joint", "joint_index": 5},
                "safety": {"joint_limits_degs": [[-90, 90]] * 5},  # needs 6
            }
        )


def test_joint_limits_length_matches_with_arm_joint_gripper():
    cfg = ControllerConfig.parse(
        {
            **BASE,
            "gripper": {"type": "arm_joint", "joint_index": 5},
            "safety": {"joint_limits_degs": [[-90, 90]] * 6},
        }
    )
    assert len(cfg.safety.joint_limits_degs) == 6


def test_joint_limits_length_matches_without_degree_gripper():
    cfg = ControllerConfig.parse(
        {
            **BASE,
            "gripper": {"type": "do_command", "name": "grip", "open_value": 95.0, "closed_value": 0.0},
            "safety": {"joint_limits_degs": [[-90, 90]] * 5},  # no trailing pair
        }
    )
    assert len(cfg.safety.joint_limits_degs) == 5


def test_joint_limits_length_matches_with_a_percent_open_gripper():
    cfg = ControllerConfig.parse(
        {
            **BASE,
            "gripper": {"type": "percent_open", "name": "grip"},
            "safety": {"joint_limits_degs": [[-90, 90]] * 5},  # no trailing pair
        }
    )
    assert len(cfg.safety.joint_limits_degs) == 5


def test_joint_limits_length_too_short_by_one_is_rejected():
    with pytest.raises(ConfigError, match="joint_limits_degs"):
        ControllerConfig.parse({**BASE, "safety": {"joint_limits_degs": [[-90, 90]] * 4}})


def test_joint_limits_length_too_long_by_one_is_rejected():
    with pytest.raises(ConfigError, match="joint_limits_degs"):
        ControllerConfig.parse({**BASE, "safety": {"joint_limits_degs": [[-90, 90]] * 6}})


def test_rejects_inverted_joint_limit():
    with pytest.raises(ConfigError, match="min"):
        ControllerConfig.parse({**BASE, "safety": {"joint_limits_degs": [[90, -90]] * 5}})


def test_rejects_equal_joint_limit_bounds():
    with pytest.raises(ConfigError, match="min"):
        ControllerConfig.parse({**BASE, "safety": {"joint_limits_degs": [[0, 0]] * 5}})


def test_no_joint_limits_by_default():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.safety.joint_limits_degs is None


# ---------------------------------------------------------------------------
# max_vel_degs_per_sec / max_joint_delta_degs -- see the Task 17 BLOCKER
# RESOLVED callout: MoveOptions velocity ceilings have no enforcement path
# on any released SDK, so the velocity bound lives entirely in the safety
# layer's existing per-tick delta clamp. max_vel_degs_per_sec is the
# operator-facing knob (reasoning in deg/s is what a human can actually do);
# max_joint_delta_degs is derived from it (= max_vel_degs_per_sec / fps) and
# is read-only when derived. Both may appear in config, but if both are
# given they must agree, or it's a config-time error.
# ---------------------------------------------------------------------------


def test_max_vel_derives_max_joint_delta():
    cfg = ControllerConfig.parse({**BASE, "fps": 20.0, "safety": {"max_vel_degs_per_sec": 100.0}})
    assert cfg.safety.max_vel_degs_per_sec == 100.0
    assert cfg.safety.max_joint_delta_degs == pytest.approx(5.0)  # 100 / 20


def test_max_joint_delta_alone_is_still_accepted():
    # Legacy / direct path: no velocity knob given at all.
    cfg = ControllerConfig.parse({**BASE, "safety": {"max_joint_delta_degs": 3.0}})
    assert cfg.safety.max_joint_delta_degs == 3.0
    assert cfg.safety.max_vel_degs_per_sec is None


def test_consistent_max_vel_and_max_joint_delta_are_both_accepted():
    cfg = ControllerConfig.parse(
        {
            **BASE,
            "fps": 10.0,
            "safety": {"max_vel_degs_per_sec": 50.0, "max_joint_delta_degs": 5.0},
        }
    )
    assert cfg.safety.max_joint_delta_degs == 5.0
    assert cfg.safety.max_vel_degs_per_sec == 50.0


def test_inconsistent_max_vel_and_max_joint_delta_is_rejected():
    with pytest.raises(ConfigError, match="max_vel_degs_per_sec"):
        ControllerConfig.parse(
            {
                **BASE,
                "fps": 10.0,
                # max_vel/fps = 5.0, but max_joint_delta_degs says 8.0.
                "safety": {"max_vel_degs_per_sec": 50.0, "max_joint_delta_degs": 8.0},
            }
        )


def test_default_max_joint_delta_when_neither_vel_nor_delta_given():
    cfg = ControllerConfig.parse({**BASE, "fps": 20.0})
    assert cfg.safety.max_joint_delta_degs == 8.0
    assert cfg.safety.max_vel_degs_per_sec is None


def test_rejects_nonpositive_max_vel_degs_per_sec():
    with pytest.raises(ConfigError, match="max_vel_degs_per_sec"):
        ControllerConfig.parse({**BASE, "safety": {"max_vel_degs_per_sec": 0}})


def test_rejects_negative_max_joint_delta_degs():
    with pytest.raises(ConfigError, match="max_joint_delta_degs"):
        ControllerConfig.parse({**BASE, "safety": {"max_joint_delta_degs": -1.0}})


def test_max_vel_degs_per_sec_derivation_uses_fractional_fps():
    cfg = ControllerConfig.parse(
        {**BASE, "fps": 7.5, "safety": {"max_vel_degs_per_sec": 15.0}}
    )
    assert cfg.safety.max_joint_delta_degs == pytest.approx(2.0)  # 15 / 7.5


# ---------------------------------------------------------------------------
# units -- state_units: "normalized" must be rejected at config time, not
# the first control tick. units.py's SUPPORTED_UNITS (degrees, radians) is
# what a config must validate against -- UNITS also includes "normalized",
# which units.py can accept as *configuration* but never actually convert.
# ---------------------------------------------------------------------------


def test_rejects_normalized_state_units_at_config_time():
    with pytest.raises(ConfigError, match="state_units"):
        ControllerConfig.parse({**BASE, "state_units": "normalized"})


def test_rejects_normalized_action_units_at_config_time():
    with pytest.raises(ConfigError, match="action_units"):
        ControllerConfig.parse({**BASE, "action_units": "normalized"})


def test_rejects_unknown_state_units():
    with pytest.raises(ConfigError, match="state_units"):
        ControllerConfig.parse({**BASE, "state_units": "furlongs"})


@pytest.mark.parametrize("unit", ["degrees", "radians"])
def test_accepts_every_supported_state_unit(unit):
    cfg = ControllerConfig.parse({**BASE, "state_units": unit})
    assert cfg.state_units == unit


@pytest.mark.parametrize("unit", ["degrees", "radians"])
def test_accepts_every_supported_action_unit(unit):
    cfg = ControllerConfig.parse({**BASE, "action_units": unit})
    assert cfg.action_units == unit


# ---------------------------------------------------------------------------
# image_encoding / jpeg_quality
# ---------------------------------------------------------------------------


def test_rejects_unknown_image_encoding():
    with pytest.raises(ConfigError, match="image_encoding"):
        ControllerConfig.parse({**BASE, "image_encoding": "webp"})


@pytest.mark.parametrize("encoding", ["jpeg", "png", "raw"])
def test_accepts_every_known_image_encoding(encoding):
    cfg = ControllerConfig.parse({**BASE, "image_encoding": encoding})
    assert cfg.image_encoding == encoding


def test_rejects_out_of_range_jpeg_quality():
    with pytest.raises(ConfigError, match="jpeg_quality"):
        ControllerConfig.parse({**BASE, "jpeg_quality": 101})


def test_rejects_negative_jpeg_quality():
    with pytest.raises(ConfigError, match="jpeg_quality"):
        ControllerConfig.parse({**BASE, "jpeg_quality": -1})


def test_accepts_boundary_jpeg_quality_values():
    assert ControllerConfig.parse({**BASE, "jpeg_quality": 0}).jpeg_quality == 0
    assert ControllerConfig.parse({**BASE, "jpeg_quality": 100}).jpeg_quality == 100


def test_jpeg_quality_as_protobuf_double_is_accepted():
    cfg = ControllerConfig.parse({**BASE, "jpeg_quality": 90.0})
    assert cfg.jpeg_quality == 90


def test_rejects_fractional_jpeg_quality():
    with pytest.raises(ConfigError, match="jpeg_quality"):
        ControllerConfig.parse({**BASE, "jpeg_quality": 90.5})


# ---------------------------------------------------------------------------
# image_fit -- "pad" (aspect-preserving, smolvla's resize_with_pad
# convention) is the default; "stretch_bicubic" is EVO1's. See observation.py.
# ---------------------------------------------------------------------------


def test_image_fit_defaults_to_pad():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.image_fit == "pad"


@pytest.mark.parametrize("fit", ["pad", "stretch_bicubic"])
def test_accepts_every_known_image_fit(fit):
    cfg = ControllerConfig.parse({**BASE, "image_fit": fit})
    assert cfg.image_fit == fit


def test_rejects_unknown_image_fit():
    with pytest.raises(ConfigError, match="image_fit"):
        ControllerConfig.parse({**BASE, "image_fit": "crop"})


# ---------------------------------------------------------------------------
# task, starvation_grace_ticks, policy_ready_timeout_s
# ---------------------------------------------------------------------------


def test_task_is_passed_through():
    cfg = ControllerConfig.parse({**BASE, "task": "pick up the red block"})
    assert cfg.task == "pick up the red block"


def test_starvation_grace_ticks_accepts_override():
    cfg = ControllerConfig.parse({**BASE, "starvation_grace_ticks": 7})
    assert cfg.starvation_grace_ticks == 7


def test_policy_ready_timeout_s_accepts_override():
    cfg = ControllerConfig.parse({**BASE, "policy_ready_timeout_s": 30})
    assert cfg.policy_ready_timeout_s == 30


def test_rejects_nonpositive_policy_ready_timeout_s():
    with pytest.raises(ConfigError, match="policy_ready_timeout_s"):
        ControllerConfig.parse({**BASE, "policy_ready_timeout_s": 0})


def test_stop_on_error_accepts_override():
    cfg = ControllerConfig.parse({**BASE, "safety": {"stop_on_error": False}})
    assert cfg.safety.stop_on_error is False


def test_stop_on_error_rejects_non_bool():
    with pytest.raises(ConfigError, match="stop_on_error"):
        ControllerConfig.parse({**BASE, "safety": {"stop_on_error": "false"}})


# ---------------------------------------------------------------------------
# duration_warn_s / stale_frame_warn_s -- operator-configurable pass-through
# to ObservationBuilder. Defaults must match observation.py's own module
# constants exactly, so a controller that never sets these observes no
# behavior change from before they existed as config fields.
# ---------------------------------------------------------------------------


def test_default_duration_warn_s_matches_observation_module_default():
    from vla.controller.observation import DEFAULT_DURATION_WARN_S

    cfg = ControllerConfig.parse(BASE)
    assert cfg.duration_warn_s == DEFAULT_DURATION_WARN_S


def test_default_stale_frame_warn_s_matches_observation_module_default():
    from vla.controller.observation import STALE_FRAME_WARN_S

    cfg = ControllerConfig.parse(BASE)
    assert cfg.stale_frame_warn_s == STALE_FRAME_WARN_S


def test_duration_warn_s_accepts_override():
    cfg = ControllerConfig.parse({**BASE, "duration_warn_s": 0.4})
    assert cfg.duration_warn_s == 0.4


def test_stale_frame_warn_s_accepts_override():
    cfg = ControllerConfig.parse({**BASE, "stale_frame_warn_s": 2.5})
    assert cfg.stale_frame_warn_s == 2.5


def test_duration_warn_s_accepts_protobuf_double_form():
    cfg = ControllerConfig.parse({**BASE, "duration_warn_s": 1.0})
    assert cfg.duration_warn_s == 1.0


def test_duration_warn_s_rejects_negative():
    with pytest.raises(ConfigError, match="duration_warn_s"):
        ControllerConfig.parse({**BASE, "duration_warn_s": -0.1})


def test_stale_frame_warn_s_rejects_negative():
    with pytest.raises(ConfigError, match="stale_frame_warn_s"):
        ControllerConfig.parse({**BASE, "stale_frame_warn_s": -0.1})


def test_duration_warn_s_accepts_zero():
    # A warn-on-everything setting is an extreme but legitimate operator
    # choice (maximum verbosity while debugging), so 0.0 is not an error.
    cfg = ControllerConfig.parse({**BASE, "duration_warn_s": 0.0})
    assert cfg.duration_warn_s == 0.0


def test_duration_warn_s_rejects_non_number():
    with pytest.raises(ConfigError, match="duration_warn_s"):
        ControllerConfig.parse({**BASE, "duration_warn_s": "slow"})


# ---------------------------------------------------------------------------
# ConfigError hierarchy: there must be exactly one ConfigError type shared
# with vla.config_util, not a second module-local one.
# ---------------------------------------------------------------------------


def test_config_error_is_the_shared_config_util_type():
    from vla.config_util import ConfigError as SharedConfigError

    assert ConfigError is SharedConfigError


# ---------------------------------------------------------------------------
# arm_move_extra: the driver-facing "don't block until settled" flags.
# ---------------------------------------------------------------------------


def test_arm_move_extra_defaults_to_the_non_blocking_flags():
    cfg = ControllerConfig.parse(BASE)
    assert cfg.arm_move_extra == DEFAULT_ARM_MOVE_EXTRA
    assert cfg.arm_move_extra == {"wait": False, "waitAtEnd": False, "interpolate": False}


def test_arm_move_extra_default_is_a_copy_not_the_shared_module_dict():
    """Two controllers must not share one mutable default -- mutating one
    config's extra would otherwise change every other controller's, and the
    dict is handed to a driver that may do anything with it."""
    a = ControllerConfig.parse(BASE)
    b = ControllerConfig.parse(BASE)
    a.arm_move_extra["wait"] = "poisoned"
    assert b.arm_move_extra["wait"] is False
    assert DEFAULT_ARM_MOVE_EXTRA["wait"] is False


def test_arm_move_extra_replaces_the_default_wholesale():
    cfg = ControllerConfig.parse({**BASE, "arm_move_extra": {"direct": True}})
    assert cfg.arm_move_extra == {"direct": True}, "must not merge with the default"


def test_empty_arm_move_extra_is_distinct_from_absent():
    assert ControllerConfig.parse({**BASE, "arm_move_extra": {}}).arm_move_extra == {}


def test_arm_move_extra_rejects_a_non_object():
    for bad in ([1, 2], "wait", 3):
        with pytest.raises(ConfigError, match="arm_move_extra"):
            ControllerConfig.parse({**BASE, "arm_move_extra": bad})


# ---------------------------------------------------------------------------
# action_space
#
# The first half of this section is the back-compat guard: every default an
# existing joints deployment relies on, asserted by value, so a change to the
# delta-ee branch that leaks into the shared path fails here.
# ---------------------------------------------------------------------------

DELTA_EE_BASE = {
    "policy_service": "vla-policy",
    "arm": "my-arm",
    "cameras": {"observation.images.top": "cam-top"},
    "action_space": "delta-ee",
}


def test_action_space_defaults_to_joints():
    assert ControllerConfig.parse(BASE).action_space == "joints"


def test_an_existing_joints_config_is_unaffected_in_every_field():
    """Byte-for-byte the config an already-deployed machine produces.

    Written out by value rather than compared against a golden object,
    because the failure this guards against is precisely a default silently
    moving -- and a golden built from the same code would move with it.
    """
    cfg = ControllerConfig.parse(BASE)
    assert cfg.action_space == "joints"
    assert cfg.state_joint_indices == [0, 1, 2, 3, 4]
    assert cfg.state_units == "degrees"
    assert cfg.action_units == "degrees"
    assert cfg.image_fit == "pad"
    assert cfg.safety.max_joint_delta_degs == 8.0
    assert cfg.safety.max_start_delta_degs == 15.0
    assert cfg.safety.max_vel_degs_per_sec is None
    assert cfg.safety.joint_limits_degs is None
    assert cfg.safety.stop_on_error is True


def test_rejects_an_unknown_action_space():
    with pytest.raises(ConfigError, match="action_space"):
        ControllerConfig.parse({**BASE, "action_space": "cartesian"})


def test_delta_ee_parses_with_no_state_joint_indices():
    cfg = ControllerConfig.parse(DELTA_EE_BASE)
    assert cfg.action_space == "delta-ee"
    assert cfg.state_joint_indices == []


def test_delta_ee_rejects_leftover_state_joint_indices():
    """Rejected, not ignored: the field describes a state layout that no
    longer exists on this path, and silence would be the only signal."""
    with pytest.raises(ConfigError, match="state_joint_indices"):
        ControllerConfig.parse({**DELTA_EE_BASE, "state_joint_indices": [0, 1, 2]})


@pytest.mark.parametrize("gripper_type", [t for t in GRIPPER_TYPES if t != "none"])
def test_delta_ee_rejects_every_gripper_variant(gripper_type):
    with pytest.raises(ConfigError, match="no gripper channel"):
        ControllerConfig.parse({**DELTA_EE_BASE, "gripper": {"type": gripper_type, "name": "g"}})


def test_delta_ee_accepts_an_explicit_none_gripper():
    assert ControllerConfig.parse({**DELTA_EE_BASE, "gripper": {"type": "none"}}).gripper == {
        "type": "none"
    }


# --- image_fit -------------------------------------------------------------


def test_delta_ee_defaults_image_fit_to_stretch_bicubic():
    """EVO1 does not pad; padding would feed it bars its training data lacked."""
    assert ControllerConfig.parse(DELTA_EE_BASE).image_fit == "stretch_bicubic"


def test_joints_still_defaults_image_fit_to_pad():
    assert ControllerConfig.parse(BASE).image_fit == "pad"


def test_an_explicit_image_fit_overrides_the_action_space_default():
    assert ControllerConfig.parse({**DELTA_EE_BASE, "image_fit": "pad"}).image_fit == "pad"
    assert (
        ControllerConfig.parse({**BASE, "image_fit": "stretch_bicubic"}).image_fit
        == "stretch_bicubic"
    )


# --- units -----------------------------------------------------------------


def test_delta_ee_units_default_to_the_converters_own():
    cfg = ControllerConfig.parse(DELTA_EE_BASE)
    assert [(s.size, s.unit) for s in cfg.state_units.segments] == [
        (3, "millimeters"),
        (6, "unitless"),
    ]
    assert [(s.size, s.unit) for s in cfg.action_units.segments] == [
        (3, "millimeters"),
        (3, "radians"),
    ]


def test_delta_ee_units_accept_a_checkpoint_in_metres_and_degrees():
    cfg = ControllerConfig.parse(
        {
            **DELTA_EE_BASE,
            "state_units": {"translation": "meters"},
            "action_units": {"translation": "meters", "rotation": "degrees"},
        }
    )
    assert [s.unit for s in cfg.state_units.segments] == ["meters", "unitless"]
    assert [s.unit for s in cfg.action_units.segments] == ["meters", "degrees"]


def test_delta_ee_rejects_the_plain_string_unit_form():
    """One unit cannot describe a vector that mixes mm with radians.

    Accepting the string and applying it to the whole vector is how a
    translation in millimetres gets multiplied by pi/180.
    """
    with pytest.raises(ConfigError, match="must be an object"):
        ControllerConfig.parse({**DELTA_EE_BASE, "action_units": "radians"})


def test_delta_ee_rejects_a_non_unitless_state_rotation():
    """The state's rotation half is direction cosines under every checkpoint."""
    with pytest.raises(ConfigError, match="state_units.rotation"):
        ControllerConfig.parse({**DELTA_EE_BASE, "state_units": {"rotation": "radians"}})


def test_delta_ee_rejects_an_unknown_units_key():
    with pytest.raises(ConfigError, match="unknown key"):
        ControllerConfig.parse({**DELTA_EE_BASE, "action_units": {"gripper": "normalized"}})


def test_delta_ee_rejects_a_nonsense_translation_unit():
    with pytest.raises(ConfigError, match="action_units.translation"):
        ControllerConfig.parse({**DELTA_EE_BASE, "action_units": {"translation": "radians"}})


def test_joints_units_are_still_plain_strings():
    cfg = ControllerConfig.parse({**BASE, "state_units": "radians", "action_units": "radians"})
    assert cfg.state_units == "radians"
    assert cfg.action_units == "radians"


# --- safety ----------------------------------------------------------------


def test_delta_ee_safety_defaults_come_from_the_recorded_statistics():
    s = ControllerConfig.parse(DELTA_EE_BASE).safety
    assert s.max_tcp_delta_mm == 40.0
    assert s.max_tcp_rot_delta_rads == 0.12
    assert s.max_tcp_vel_mms_per_sec is None
    assert s.max_tcp_rot_vel_rads_per_sec is None
    assert s.stop_on_error is True


def test_delta_ee_derives_the_per_tick_ceilings_from_the_velocity_knobs():
    """Same rule as the joints path: the velocity is the operator-facing knob."""
    s = ControllerConfig.parse(
        {
            **DELTA_EE_BASE,
            "fps": 20.0,
            "safety": {
                "max_tcp_vel_mms_per_sec": 300.0,
                "max_tcp_rot_vel_rads_per_sec": 1.0,
            },
        }
    ).safety
    assert s.max_tcp_delta_mm == pytest.approx(15.0)
    assert s.max_tcp_rot_delta_rads == pytest.approx(0.05)


def test_delta_ee_accepts_a_velocity_and_a_matching_per_tick_ceiling():
    s = ControllerConfig.parse(
        {
            **DELTA_EE_BASE,
            "fps": 10.0,
            "safety": {"max_tcp_vel_mms_per_sec": 400.0, "max_tcp_delta_mm": 40.0},
        }
    ).safety
    assert s.max_tcp_delta_mm == pytest.approx(40.0)
    assert s.max_tcp_vel_mms_per_sec == 400.0


def test_delta_ee_refuses_a_velocity_that_contradicts_the_per_tick_ceiling():
    with pytest.raises(ConfigError, match="max_tcp_vel_mms_per_sec"):
        ControllerConfig.parse(
            {
                **DELTA_EE_BASE,
                "fps": 10.0,
                "safety": {"max_tcp_vel_mms_per_sec": 400.0, "max_tcp_delta_mm": 12.0},
            }
        )


@pytest.mark.parametrize(
    "key", ["max_joint_delta_degs", "max_start_delta_degs", "max_vel_degs_per_sec"]
)
def test_delta_ee_rejects_joint_space_safety_knobs(key):
    with pytest.raises(ConfigError, match=key):
        ControllerConfig.parse({**DELTA_EE_BASE, "safety": {key: 5.0}})


def test_delta_ee_rejects_joint_limits_rather_than_silently_dropping_them():
    """`move_to_position` has no joint-limit hook, so this config would be
    inert; an inert safety limit is the worst possible outcome."""
    with pytest.raises(ConfigError, match="joint_limits_degs"):
        ControllerConfig.parse(
            {**DELTA_EE_BASE, "safety": {"joint_limits_degs": [[-90.0, 90.0]] * 6}}
        )


@pytest.mark.parametrize(
    "key",
    [
        "max_tcp_delta_mm",
        "max_tcp_rot_delta_rads",
        "max_tcp_vel_mms_per_sec",
        "max_tcp_rot_vel_rads_per_sec",
    ],
)
def test_joints_rejects_cartesian_safety_knobs(key):
    """Symmetric with the above -- an inert Cartesian knob is equally bad."""
    with pytest.raises(ConfigError, match=key):
        ControllerConfig.parse({**BASE, "safety": {key: 5.0}})


@pytest.mark.parametrize("key", ["max_tcp_delta_mm", "max_tcp_rot_delta_rads"])
def test_delta_ee_rejects_nonpositive_ceilings(key):
    with pytest.raises(ConfigError, match=key):
        ControllerConfig.parse({**DELTA_EE_BASE, "safety": {key: 0}})


def test_delta_ee_still_honours_stop_on_error():
    assert (
        ControllerConfig.parse({**DELTA_EE_BASE, "safety": {"stop_on_error": False}})
        .safety.stop_on_error
        is False
    )


def test_delta_ee_dependencies_are_the_policy_arm_and_cameras():
    assert ControllerConfig.parse(DELTA_EE_BASE).dependencies() == [
        "vla-policy",
        "my-arm",
        "cam-top",
    ]


def test_safety_config_parse_still_defaults_to_the_joints_action_space():
    """`SafetyConfig.parse` is called directly by existing tests and callers."""
    assert SafetyConfig.parse({"max_joint_delta_degs": 3.0}, fps=10.0).max_joint_delta_degs == 3.0


# ---------------------------------------------------------------------------
# Time-indexed buffer: fixed timing, removed keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key,value,hint",
    [
        ("mode", "async", "overlaps"),
        ("merge", "aligned", "crossfade"),
        ("blend_ticks", 3, "two ticks"),
        ("queue_threshold", 5, "measured latency"),
        ("actions_per_chunk", 10, "nothing to truncate"),
    ],
)
def test_removed_keys_fail_with_their_replacement(key, value, hint):
    with pytest.raises(ConfigError, match=f"{key} was removed.*{hint}"):
        ControllerConfig.parse({**BASE, key: value})


def test_blend_and_margin_default_to_two_ticks():
    cfg = ControllerConfig.parse({**BASE, "fps": 25.0})
    assert cfg.blend_s == pytest.approx(0.08)
    assert cfg.margin_s == pytest.approx(0.08)
    assert cfg.inference_timeout_s == 30.0


def test_delta_ee_fixes_blend_at_zero():
    assert ControllerConfig.parse(DELTA_EE_BASE).blend_s == 0.0


def test_smooth_rows_defaults_to_seven_and_zero_turns_it_off():
    assert ControllerConfig.parse(BASE).smooth_rows == 7
    assert ControllerConfig.parse({**BASE, "smooth_rows": 0}).smooth_rows == 0


@pytest.mark.parametrize("value", [-1, 4, 2.5])
def test_smooth_rows_must_be_odd_and_non_negative(value):
    with pytest.raises(ConfigError, match="smooth_rows"):
        ControllerConfig.parse({**BASE, "smooth_rows": value})


def test_delta_ee_defaults_smoothing_off_and_refuses_it():
    assert ControllerConfig.parse(DELTA_EE_BASE).smooth_rows == 0
    with pytest.raises(ConfigError, match="smooth_rows"):
        ControllerConfig.parse({**DELTA_EE_BASE, "smooth_rows": 5})


def test_stream_interp_defaults_to_cubic_under_stream_and_needs_stream():
    stream = {**BASE, "arm_write": "stream", "fps": 20.0}
    assert ControllerConfig.parse(stream).stream_interp == "cubic"
    assert ControllerConfig.parse({**stream, "stream_interp": "linear"}).stream_interp == "linear"
    assert ControllerConfig.parse(BASE).stream_interp == "linear"
    assert ControllerConfig.parse({**stream, "stream_interp": "cubic"}).stream_interp == "cubic"
    assert ControllerConfig.parse({**BASE, "stream_interp": "linear"}).stream_interp == "linear"
    with pytest.raises(ConfigError, match="stream_interp"):
        ControllerConfig.parse({**stream, "stream_interp": "spline"})
    with pytest.raises(ConfigError, match="stream_interp"):
        ControllerConfig.parse({**BASE, "stream_interp": "cubic"})


def test_stream_lead_s_defaults_to_zero_and_needs_stream():
    stream = {**BASE, "arm_write": "stream", "fps": 20.0}
    assert ControllerConfig.parse(stream).stream_lead_s == 0.0
    assert ControllerConfig.parse({**stream, "stream_lead_s": 0.05}).stream_lead_s == 0.05
    with pytest.raises(ConfigError, match="stream_lead_s"):
        ControllerConfig.parse({**stream, "stream_lead_s": -0.01})
    with pytest.raises(ConfigError, match="stream_lead_s"):
        ControllerConfig.parse({**BASE, "stream_lead_s": 0.05})


def test_inference_timeout_s_defaults_to_30_and_is_configurable():
    assert ControllerConfig.parse(BASE).inference_timeout_s == 30.0
    assert ControllerConfig.parse({**BASE, "inference_timeout_s": 90}).inference_timeout_s == 90.0


@pytest.mark.parametrize("value", [0, -1.0, True, "30"])
def test_inference_timeout_s_must_be_a_positive_number(value):
    with pytest.raises(ConfigError, match="inference_timeout_s"):
        ControllerConfig.parse({**BASE, "inference_timeout_s": value})


def test_rpc_timeout_s_defaults_to_max_of_2_and_10_periods_and_is_configurable():
    assert ControllerConfig.parse(BASE).rpc_timeout_s == 2.0  # fps 10
    assert ControllerConfig.parse({**BASE, "fps": 2.0}).rpc_timeout_s == 5.0
    assert ControllerConfig.parse({**BASE, "rpc_timeout_s": 0.7}).rpc_timeout_s == 0.7


@pytest.mark.parametrize(
    "grip",
    [
        {"type": "do_command", "name": "g", "open_value": 95, "closed_value": 0},
        {"type": "percent_open", "name": "g"},
    ],
    ids=["do_command", "percent_open"],
)
def test_rpc_timeout_s_floor_is_5_under_delta_ee_or_a_blocking_gripper(grip):
    assert ControllerConfig.parse(DELTA_EE_BASE).rpc_timeout_s == 5.0
    assert ControllerConfig.parse({**BASE, "gripper": grip}).rpc_timeout_s == 5.0
    assert ControllerConfig.parse({**BASE, "gripper": grip, "fps": 1.0}).rpc_timeout_s == 10.0
    assert ControllerConfig.parse({**DELTA_EE_BASE, "rpc_timeout_s": 1.5}).rpc_timeout_s == 1.5


@pytest.mark.parametrize("value", [0, -1.0, True, "2"])
def test_rpc_timeout_s_must_be_a_positive_number(value):
    with pytest.raises(ConfigError, match="rpc_timeout_s"):
        ControllerConfig.parse({**BASE, "rpc_timeout_s": value})


# --- action_space="ee-pose" -------------------------------------------------

def _ee(**overrides):
    raw = {
        "action_space": "ee-pose",
        "policy_service": "p",
        "cameras": {"top": "cam"},
        "limbs": [
            {"name": "left", "arm": "la", "frame": "lg",
             "gripper": {"name": "lg", "open_value": 100.0, "closed_value": 0.0}},
            {"name": "right", "arm": "ra", "frame": "rg",
             "gripper": {"name": "rg", "open_value": 100.0, "closed_value": 0.0}},
        ],
        "fps": 15.0,
    }
    raw.update(overrides)
    return raw


def test_ee_pose_parses_limbs_and_defaults():
    cfg = ControllerConfig.parse(_ee())
    assert cfg.action_space == "ee-pose"
    assert [l.name for l in cfg.limbs] == ["left", "right"]
    assert cfg.limbs[0].arm == "la" and cfg.limbs[0].frame == "lg"
    assert cfg.limbs[0].gripper == {"type": "do_command", "name": "lg", "open_value": 100.0, "closed_value": 0.0}
    assert cfg.motion == "builtin"
    assert cfg.arm == ""
    assert cfg.smooth_rows == 0
    assert cfg.blend_s == pytest.approx(2.0 / 15.0)
    assert cfg.rpc_timeout_s == pytest.approx(5.0)
    assert cfg.safety.max_start_delta_mm == 50.0
    assert cfg.safety.max_lead_mm == 100.0
    assert cfg.safety.max_tcp_delta_mm == 40.0


@pytest.mark.parametrize("make", [lambda: _ee(), lambda: _jl()], ids=["ee-pose", "joints"])
def test_limbs_accept_a_percent_open_gripper(make):
    raw = make()
    raw["limbs"][0]["gripper"] = {"type": "percent_open", "name": "lg"}
    cfg = ControllerConfig.parse(raw)
    assert cfg.limbs[0].gripper == {"type": "percent_open", "name": "lg"}
    assert cfg.limbs[1].gripper["type"] == "do_command"
    assert {"lg", "rg"} <= set(cfg.dependencies())


def test_ee_pose_percent_open_limb_gripper_requires_a_name():
    raw = _ee()
    raw["limbs"][0]["gripper"] = {"type": "percent_open"}
    with pytest.raises(ConfigError, match=r"limbs\[0\]\.gripper\.name"):
        ControllerConfig.parse(raw)


def test_ee_pose_explicit_do_command_limb_gripper_still_parses():
    raw = _ee()
    raw["limbs"][0]["gripper"]["type"] = "do_command"
    assert ControllerConfig.parse(raw).limbs[0].gripper["type"] == "do_command"


def test_ee_pose_dependencies():
    cfg = ControllerConfig.parse(_ee(motion="mo"))
    assert set(cfg.dependencies()) == {"p", "mo", "cam", "la", "ra", "lg", "rg"}


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"limbs": []}, "limbs"),
        ({"limbs": None}, "limbs"),
        ({"arm": "a"}, "arm"),
        ({"state_joint_indices": [0]}, "state_joint_indices"),
        ({"gripper": {"type": "do_command", "name": "g", "open_value": 1, "closed_value": 0}}, "gripper"),
        ({"state_units": {"translation": "meters"}}, "state_units"),
        ({"action_units": {"translation": "meters"}}, "action_units"),
        ({"arm_write": "stream"}, "arm_write"),
        ({"safety": {"max_joint_delta_degs": 5}}, "max_joint_delta_degs"),
    ],
)
def test_ee_pose_rejects(overrides, match):
    with pytest.raises(ConfigError, match=match):
        ControllerConfig.parse(_ee(**overrides))


@pytest.mark.parametrize(
    "limb_patch, match",
    [
        ({"arm": None}, "arm"),
        ({"frame": None}, "frame"),
        ({"gripper": None}, "gripper"),
        ({"gripper": {"name": "lg", "open_value": 1.0}}, "closed_value"),
    ],
)
def test_ee_pose_rejects_bad_limb(limb_patch, match):
    raw = _ee()
    limb = {**raw["limbs"][0], **limb_patch}
    raw["limbs"] = [{k: v for k, v in limb.items() if v is not None}, raw["limbs"][1]]
    with pytest.raises(ConfigError, match=match):
        ControllerConfig.parse(raw)


def test_ee_pose_reference_frame_defaults_to_world_and_is_kept():
    raw = _ee()
    assert [l.reference_frame for l in ControllerConfig.parse(raw).limbs] == ["world", "world"]
    raw["limbs"][0]["reference_frame"] = "left-arm_origin"
    cfg = ControllerConfig.parse(raw)
    assert [l.reference_frame for l in cfg.limbs] == ["left-arm_origin", "world"]
    for bad in (5, ""):
        raw["limbs"][0]["reference_frame"] = bad
        with pytest.raises(ConfigError, match=r"limbs\[0\]\.reference_frame"):
            ControllerConfig.parse(raw)


def test_ee_pose_rejects_duplicate_names_and_frames():
    raw = _ee()
    raw["limbs"][1]["name"] = "left"
    with pytest.raises(ConfigError, match="unique"):
        ControllerConfig.parse(raw)
    raw = _ee()
    raw["limbs"][1]["frame"] = "lg"
    with pytest.raises(ConfigError, match="unique"):
        ControllerConfig.parse(raw)


def test_limbs_motion_and_start_mm_rejected_outside_ee_pose():
    base = {"policy_service": "p", "arm": "a", "cameras": {"top": "cam"}, "state_joint_indices": [0]}
    with pytest.raises(ConfigError, match="limbs"):
        ControllerConfig.parse({**base, "limbs": _ee()["limbs"]})
    with pytest.raises(ConfigError, match="motion"):
        ControllerConfig.parse({**base, "motion": "builtin"})
    with pytest.raises(ConfigError, match="max_start_delta_mm"):
        ControllerConfig.parse({**base, "safety": {"max_start_delta_mm": 10}})
    with pytest.raises(ConfigError, match="max_lead_mm"):
        ControllerConfig.parse({**base, "safety": {"max_lead_mm": 10}})


@pytest.mark.parametrize("kind", ["arm_joint", "none"])
def test_ee_pose_rejects_a_limb_gripper_that_is_not_normalized(kind):
    raw = _ee()
    raw["limbs"][0]["gripper"]["type"] = kind
    with pytest.raises(ConfigError, match="percent_open.*do_command"):
        ControllerConfig.parse(raw)


# --- action_space="joints" with limbs ---------------------------------------

def _jl(**overrides):
    raw = {
        "policy_service": "p",
        "cameras": {"top": "cam"},
        "limbs": [
            {"name": "left", "arm": "la",
             "gripper": {"name": "lg", "open_value": 100.0, "closed_value": 0.0}},
            {"name": "right", "arm": "ra",
             "gripper": {"name": "rg", "open_value": 100.0, "closed_value": 0.0}},
        ],
    }
    raw.update(overrides)
    return raw


def test_joints_limbs_parse():
    cfg = ControllerConfig.parse(_jl())
    assert cfg.action_space == "joints"
    assert [l.name for l in cfg.limbs] == ["left", "right"]
    assert cfg.arm == "" and cfg.motion == ""
    assert all(l.frame == "" for l in cfg.limbs)


def test_joints_limbs_smooth_rows_defaults_off_and_refuses_nonzero():
    assert ControllerConfig.parse(_jl()).smooth_rows == 0
    assert ControllerConfig.parse(_jl(smooth_rows=0)).smooth_rows == 0
    with pytest.raises(ConfigError, match="smooth_rows.*limbs"):
        ControllerConfig.parse(_jl(smooth_rows=7))


def test_joints_limbs_accept_stream():
    cfg = ControllerConfig.parse(_jl(arm_write="stream"))
    assert cfg.arm_write == "stream" and cfg.stream_interp == "cubic"


def test_limbs_refuse_shared_gripper_or_gripper_named_like_an_arm():
    raw = _jl()
    raw["limbs"][1]["gripper"] = {**raw["limbs"][1]["gripper"], "name": raw["limbs"][0]["gripper"]["name"]}
    with pytest.raises(ConfigError, match="gripper.name must be unique"):
        ControllerConfig.parse(raw)
    raw = _jl()
    raw["limbs"][1]["gripper"] = {**raw["limbs"][1]["gripper"], "name": raw["limbs"][0]["arm"]}
    with pytest.raises(ConfigError, match="gripper.name"):
        ControllerConfig.parse(raw)


def test_joints_limbs_dependencies_and_rpc_timeout():
    cfg = ControllerConfig.parse(_jl())
    assert set(cfg.dependencies()) == {"p", "cam", "la", "lg", "ra", "rg"}
    assert cfg.rpc_timeout_s == pytest.approx(5.0)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"arm": "a"}, "arm"),
        ({"gripper": {"type": "do_command", "name": "g", "open_value": 1, "closed_value": 0}}, "gripper"),
        ({"state_joint_indices": [0]}, "state_joint_indices"),
        ({"state_units": "radians"}, "state_units"),
        ({"action_units": "radians"}, "action_units"),
        ({"safety": {"joint_limits_degs": [[-1, 1]]}}, r"limbs\[\]\.joint_limits_degs"),
        ({"motion": "builtin"}, "motion"),
    ],
)
def test_joints_limbs_rejects(overrides, match):
    with pytest.raises(ConfigError, match=match):
        ControllerConfig.parse(_jl(**overrides))


@pytest.mark.parametrize(
    "limb_patch, match",
    [
        ({"frame": "f"}, "frame"),
        ({"reference_frame": "world"}, "reference_frame"),
        ({"gripper": None}, "gripper"),
    ],
)
def test_joints_limbs_rejects_bad_limb(limb_patch, match):
    raw = _jl()
    limb = {**raw["limbs"][0], **limb_patch}
    raw["limbs"][0] = {k: v for k, v in limb.items() if v is not None}
    with pytest.raises(ConfigError, match=match):
        ControllerConfig.parse(raw)


def test_joints_limbs_rejects_duplicate_arms():
    raw = _jl()
    raw["limbs"][1]["arm"] = "la"
    with pytest.raises(ConfigError, match="unique"):
        ControllerConfig.parse(raw)


def test_delta_ee_rejects_limbs():
    with pytest.raises(ConfigError, match='"ee-pose" or "joints"'):
        ControllerConfig.parse(
            {**_jl(), "action_space": "delta-ee"}
        )


def test_ee_pose_limb_without_frame_refused():
    raw = _ee()
    del raw["limbs"][0]["frame"]
    with pytest.raises(ConfigError, match="frame is required"):
        ControllerConfig.parse(raw)


def test_joints_without_limbs_still_requires_arm():
    with pytest.raises(ConfigError, match="arm is required"):
        ControllerConfig.parse({"policy_service": "p", "cameras": {"top": "cam"}})


def test_cameras_as_a_list_parses_and_declares_dependencies():
    cfg = ControllerConfig.parse({**BASE, "cameras": ["overhead-cam", "wrist-cam"]})
    assert cfg.cameras_inferred
    assert cfg.cameras == {"overhead-cam": "overhead-cam", "wrist-cam": "wrist-cam"}
    assert {"overhead-cam", "wrist-cam"} <= set(cfg.dependencies())


def test_duplicate_camera_names_are_refused():
    with pytest.raises(ConfigError, match="more than once"):
        ControllerConfig.parse({**BASE, "cameras": ["cam-a", "cam-a"]})


def test_cameras_as_a_dict_is_not_inferred():
    assert not ControllerConfig.parse(BASE).cameras_inferred


def test_empty_camera_list_is_refused():
    with pytest.raises(ConfigError, match="cameras"):
        ControllerConfig.parse({**BASE, "cameras": []})


def test_state_joint_indices_may_be_omitted_for_joints():
    cfg = ControllerConfig.parse({k: v for k, v in BASE.items() if k != "state_joint_indices"})
    assert cfg.state_joint_indices == []


def test_joint_limits_with_omitted_indices_parse_and_are_checked_later():
    raw = {k: v for k, v in BASE.items() if k != "state_joint_indices"}
    cfg = ControllerConfig.parse({**raw, "safety": {"joint_limits_degs": [[-90, 90]] * 6}})
    assert cfg.state_joint_indices == []


def test_check_joint_limits_len_counts_an_arm_joint_gripper():
    check_joint_limits_len([[-90, 90]] * 6, 5, "arm_joint")  # 5 joints + 1 degree gripper
    with pytest.raises(ConfigError, match="expected 5"):
        check_joint_limits_len([[-90, 90]] * 6, 5, "none")


def test_joints_limbs_parse_per_limb_joint_limits():
    raw = _jl()
    raw["limbs"][0]["joint_limits_degs"] = [[-90, 90]] * 6
    cfg = ControllerConfig.parse(raw)
    assert cfg.limbs[0].joint_limits_degs == [(-90.0, 90.0)] * 6
    assert cfg.limbs[1].joint_limits_degs is None


@pytest.mark.parametrize(
    "bad, match",
    [
        ("x", r"limbs\[1\]\.joint_limits_degs must be a list"),
        ([[1]], r"limbs\[1\]\.joint_limits_degs\[0\] must be \[min, max\]"),
        ([[5, -5]], r"limbs\[1\]\.joint_limits_degs\[0\]: min"),
        ([["a", 1]], r"limbs\[1\]\.joint_limits_degs\[0\]\[0\]"),
    ],
)
def test_joints_limbs_reject_bad_limb_limits(bad, match):
    raw = _jl()
    raw["limbs"][1]["joint_limits_degs"] = bad
    with pytest.raises(ConfigError, match=match):
        ControllerConfig.parse(raw)


def test_ee_pose_limbs_reject_joint_limits():
    raw = _ee()
    raw["limbs"][0]["joint_limits_degs"] = [[-1, 1]]
    with pytest.raises(ConfigError, match=r"limbs\[0\]\.joint_limits_degs.*joints"):
        ControllerConfig.parse(raw)
