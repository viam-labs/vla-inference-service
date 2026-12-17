"""One observation and one bounded prediction or Motion request on the simulated G2."""

import asyncio
from typing import ClassVar

import numpy as np
from PIL import Image
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import struct_to_dict

from ..config_util import ConfigError, as_bool, as_int, as_str
from ..wire import decode_matrix, encode_vector
from .g2_motion import motion_request
from .gripper import NoGripper
from .observation import ObservationBuilder

VIEWS = {
    "observation.images.head": "camera-mouth",
    "observation.images.left_wrist": "camera-left-hand",
    "observation.images.right_wrist": "camera-right-hand",
}
JOINTS = {"arm-left": slice(0, 7), "arm-right": slice(8, 15), "body": slice(16, 21), "head": slice(21, 24)}
GRIPS = {"gripper-left": 7, "gripper-right": 15}
ARTICULATED = [
    *[f"left_arm.joint{i}" for i in range(1, 8)],
    "left_gripper.pos",
    *[f"right_arm.joint{i}" for i in range(1, 8)],
    "right_gripper.pos",
    *[f"body.joint{i}" for i in range(1, 6)],
    *[f"head.joint{i}" for i in range(1, 4)],
]
STATE = ARTICULATED + ["base.vx", "base.wz"]
ACTION = ARTICULATED + ["base.dx", "base.dy", "base.dyaw"]


def check_specs(spec):
    expected = {
        "policy_type": "pi05",
        "state_dim": 26,
        "action_dim": 27,
        "n_obs_steps": 1,
        "n_action_steps": 20,
        "relative_actions": False,
        "state_names": STATE,
        "action_names": ACTION,
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"G2 checkpoint {key} must be {value!r}, got {spec.get(key)!r}")
    if set(spec["image_feature_keys"]) != set(VIEWS):
        raise ValueError("G2 requires head and both wrist views")


class G2Observation(ObservationBuilder):
    @staticmethod
    def _resize_with_pad(arr, target_h, target_w):
        # Match the converter's PIL thumbnail, including no upscaling and top/left padding.
        image = Image.fromarray(arr)
        image.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h))
        canvas.paste(image, (target_w - image.width, target_h - image.height))
        return np.asarray(canvas)


async def read_state(deps):
    async def joints(name, sl):
        values = (await deps[name].get_joint_positions()).values
        if len(values) != sl.stop - sl.start:
            raise ValueError(f"Unexpected G2 joint count for {name}")
        return np.deg2rad(values)

    async def grip(name):
        meta = (await deps[name].is_holding_something()).meta
        # G2 closes toward -0.91. Match the trainer's signed jaw / closed ratio.
        if not np.isfinite([meta["jaw"], meta["closed"]]).all() or meta["closed"] == 0:
            raise ValueError(f"Invalid jaw metadata for {name}")
        return np.clip(meta["jaw"] / meta["closed"], 0, 1)

    odom = deps["odometry"]
    left, right, body, head, lg, rg, v, w = await asyncio.gather(
        *(joints(name, sl) for name, sl in JOINTS.items()),
        *(grip(name) for name in GRIPS),
        odom.get_linear_velocity(),
        odom.get_angular_velocity(),
    )
    state = np.r_[left, lg, right, rg, body, head, v.y, np.deg2rad(w.z)]
    if state.shape != (26,) or not np.isfinite(state).all():
        raise ValueError("Invalid G2 observation")
    return state


def config_values(config):
    attrs = struct_to_dict(config.attributes)
    policy = as_str(attrs.get("policy_service"), "policy_service").strip()
    if not policy or policy == config.name:
        raise ConfigError("Set policy_service to a separate G2 policy")
    return policy, as_bool(attrs.get("enable_motion", False), "enable_motion")


class G2Controller(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "vla"), "g2-controller")

    @classmethod
    def validate_config(cls, config):
        policy, enabled = config_values(config)
        deps = [policy, *VIEWS.values(), *JOINTS, *GRIPS, "odometry"]
        if enabled:
            deps.extend(
                ["builtin", "base", "world-state", "room", "kitchen", "capture-session", "navigation"]
            )
        return deps, []

    @classmethod
    def new(cls, config, dependencies):
        svc = cls(config.name)
        svc.busy = False
        svc.reconfigure(config, dependencies)
        return svc

    def reconfigure(self, config, dependencies):
        self.policy, self.enabled = config_values(config)
        self.deps = {k.name: v for k, v in dependencies.items()}

    async def close(self):
        self.deps = {}

    def _check_current(self, deps):
        if deps is not self.deps:
            raise RuntimeError("G2 controller closed or reconfigured during step")

    async def _step(self, deps, state, rows):
        # Stop at the first jaw transition so the next observation sees the result.
        grips = list(GRIPS.values())
        changed = (rows[:, grips] >= 0.5) != (state[grips] >= 0.5)
        transitions = np.flatnonzero(changed.any(axis=1))
        if transitions.size:
            rows = rows[: int(transitions[0]) + 1]
        path = [{name: row[sl].tolist() for name, sl in JOINTS.items()} for row in rows]
        request = await motion_request(deps, path)
        self._check_current(deps)
        if not await deps["builtin"].move(**request):
            raise RuntimeError("G2 motion did not complete")
        for i, (name, col) in enumerate(GRIPS.items()):
            if changed[len(rows) - 1, i]:
                self._check_current(deps)
                jaw = deps[name]
                method = jaw.grab if rows[-1, col] >= 0.5 else jaw.open
                await method(timeout=10)
        return len(rows)

    async def do_command(self, command, *, timeout=None, **kwargs):
        op = command.get("command")
        if op == "status":
            return {"busy": self.busy, "enable_motion": self.enabled, "policy_service": self.policy}
        if self.busy:
            raise RuntimeError("G2 controller busy")
        if op not in ("predict", "step", "reset"):
            raise ValueError("Expected predict, step, reset or status")
        if op == "step" and not self.enabled:
            raise RuntimeError("G2 motion is disabled")
        self.busy = True
        try:
            deps = self.deps
            policy = deps[self.policy]
            if op == "reset":
                return await policy.do_command({"command": "reset"}, timeout=10)
            task = as_str(command.get("task"), "task").strip()
            if not task:
                raise ValueError("A task is required")
            steps = as_int(command.get("steps", 5), "steps", minimum=1, maximum=20)
            check_specs(await policy.do_command({"command": "specs"}, timeout=10))
            builder = G2Observation(
                cameras={key: deps[name] for key, name in VIEWS.items()},
                image_sizes={key: (224, 224) for key in VIEWS},
                jpeg_quality=96,
                arm=None,
                gripper=NoGripper(),
                state_joint_indices=[],
                state_units="radians",
                state_reader=lambda: read_state(deps),
            )
            obs = await asyncio.wait_for(builder.build(), timeout=10)
            reply = await policy.do_command(
                {"command": "infer", "task": task, "state": encode_vector(obs.state), "images": obs.images},
                timeout=60,
            )
            rows = decode_matrix(reply["actions"])
            if rows.shape != (20, 27) or not np.isfinite(rows).all():
                raise ValueError("Expected 20 finite G2 actions of width 27")
            result = {"actions": reply["actions"], "state": encode_vector(obs.state), "executed": 0}
            if op == "step":
                self._check_current(deps)
                result["executed"] = await self._step(deps, obs.state, rows[:steps])
            return result
        finally:
            self.busy = False
