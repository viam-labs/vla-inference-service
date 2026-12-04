"""Contract: a checkpoint from the viam-lerobot-training script loads and infers
through the module's real VLAPolicy.

Produce one with the smoke test in viam-lerobot-training's tests/test_training.py
(the end-to-end act test), then run with VLA_TRAINED_CHECKPOINT=<its output dir>.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from google.protobuf.struct_pb2 import Struct
from viam.proto.app.robot import ServiceConfig

from vla.controller.wiring import resolve_cameras, resolve_state_indices
from vla.policy.service import VLAPolicy
from vla.wire import decode_matrix, encode_image, encode_vector

CHECKPOINT = os.environ.get("VLA_TRAINED_CHECKPOINT", "")

pytestmark = [
    pytest.mark.integration,
    # `not CHECKPOINT` first: Path("") is "." and so always a directory.
    pytest.mark.skipif(not CHECKPOINT or not Path(CHECKPOINT).is_dir(), reason="VLA_TRAINED_CHECKPOINT is not a directory"),
]


async def test_trained_checkpoint_loads_infers_and_wires():
    info = json.loads((Path(CHECKPOINT) / "meta" / "info.json").read_text())
    n = info["features"]["observation.state"]["shape"][0]

    attrs = Struct()
    attrs.update({"model_path": CHECKPOINT, "device": "cpu"})
    policy = VLAPolicy("p")
    policy.reconfigure(
        ServiceConfig(name="p", api="rdk:service:generic", model="viam-labs:vla:policy", attributes=attrs), {}
    )
    await policy.await_ready()
    try:
        specs = await policy.do_command({"command": "specs"})
        assert specs["image_feature_keys"] == ["observation.images.cam"]
        assert int(specs["state_dim"]) == n
        assert specs["state_names"] == [f"joint_{i}" for i in range(n)]
        assert specs["fps"] == 10.0
        assert specs["policy_type"] == "act"

        h, w, _ = info["features"]["observation.images.cam"]["shape"]  # the converter writes HWC
        out = await policy.do_command({
            "command": "infer",
            "images": {"observation.images.cam": encode_image(np.zeros((h, w, 3), dtype=np.uint8))},
            "state": encode_vector(np.zeros(n, dtype=np.float32)),
            "task": "",
        })
        actions = decode_matrix(out["actions"])
        assert actions.shape == (int(specs["n_action_steps"]), int(specs["action_dim"]))
        assert np.all(np.isfinite(actions))

        assert resolve_cameras(specs["image_feature_keys"], ["cam"]) == {"observation.images.cam": "cam"}
        assert resolve_state_indices(specs["state_names"], arm="follower-arm", gripper_name=None) == list(range(n))
    finally:
        close = getattr(policy, "close", None)
        if close:
            await close()
