"""Infer the controller's camera map and state indices from a policy's specs.

Pure functions over the names `viam-sequence-to-lerobot` writes into the
dataset (and the training script ships as meta/info.json). Explicit config
always wins; these run only for what the operator left unset.
"""

from __future__ import annotations

import re

IMAGE_PREFIX = "observation.images."


class WiringError(RuntimeError):
    pass


def _feature_suffix(component: str) -> str:
    return component.replace("-", "_").replace(".", "_")


def resolve_cameras(feature_keys: list[str], camera_names: list[str]) -> dict[str, str]:
    if not feature_keys:
        raise WiringError("the policy declares no image features")
    mapping = {}
    for key in feature_keys:
        if not key.startswith(IMAGE_PREFIX):
            raise WiringError(f"policy image feature {key!r} does not start with {IMAGE_PREFIX!r}")
        suffix = key.removeprefix(IMAGE_PREFIX)
        matches = [n for n in camera_names if _feature_suffix(n) == suffix]
        if not matches:
            raise WiringError(
                f"no configured camera matches policy feature {key!r} (cameras: {camera_names}); "
                "rename the camera or give `cameras` as a {feature_key: camera} map"
            )
        if len(matches) > 1:
            raise WiringError(f"policy feature {key!r} is ambiguous between cameras {matches}")
        mapping[key] = matches[0]
    return mapping


def resolve_state_indices(
    state_names: list[str] | None,
    *,
    arm: str,
    gripper_name: str | None,
    arm_joint_index: int | None = None,
) -> list[int]:
    if gripper_name and arm_joint_index is not None:
        raise ValueError("gripper_name and arm_joint_index are mutually exclusive")
    # Falsy, not `is None`: over a Viam DoCommand a missing value arrives as 0.
    if not state_names:
        raise WiringError(
            "state_joint_indices is unset and the policy reports no state_names "
            "(the checkpoint ships no meta/info.json); set state_joint_indices"
        )
    state_names = list(state_names)
    n = len(state_names)
    if state_names == [f"joint_{i}" for i in range(n)]:
        if gripper_name:
            raise WiringError(
                f"gripper {gripper_name!r} is configured but the policy state has no gripper entry"
            )
        if arm_joint_index is None:
            return list(range(n))
        # The controller appends the arm_joint gripper last; any other slot would reorder it.
        if arm_joint_index != n - 1:
            raise WiringError(
                f"arm_joint_index is {arm_joint_index} but the policy state has {n} joints; "
                f"the controller appends the gripper last, so it must be {n - 1}"
            )
        return list(range(n - 1))
    if arm_joint_index is not None:
        raise WiringError(
            "arm_joint_index is set but the policy state is not a single joint_0..joint_n segment; "
            "an arm_joint gripper never records a separate gripper segment"
        )
    joints = [x for x in state_names if re.fullmatch(re.escape(arm) + r"\.joint_\d+", x)]
    k = len(joints)
    rest = state_names[k:]
    if not joints:
        m = re.fullmatch(r"(.+)\.joint_\d+", state_names[0])
        if m:
            raise WiringError(
                f"state names use arm {m.group(1)!r} but the configured arm is {arm!r}"
            )
    if joints != [f"{arm}.joint_{i}" for i in range(k)] or state_names[:k] != joints or len(rest) > 1:
        raise WiringError(
            f"state layout {state_names} is not supported by this controller "
            f"(one arm {arm!r} plus at most one gripper)"
        )
    if rest:
        if not gripper_name or not rest[0].startswith(f"{gripper_name}."):
            raise WiringError(
                f"policy state ends with gripper entry {rest[0]!r} but the configured gripper "
                f"is {gripper_name!r}"
            )
    elif gripper_name:
        raise WiringError(
            f"gripper {gripper_name!r} is configured but the policy state has no gripper entry"
        )
    return list(range(k))
