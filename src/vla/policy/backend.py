"""What a loaded policy reports about itself, and the image-key rule every backend shares."""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config_util import ConfigError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PolicySpecs:
    """Everything a caller needs to know about a loaded policy."""

    policy_type: str
    action_dim: int
    state_dim: int
    n_action_steps: int
    # Observations per infer call. >1 means `images[key]` and `state` take a list
    # of this many entries, oldest first, spaced at the training fps.
    n_obs_steps: int
    input_features: dict[str, list[int]]
    output_features: dict[str, list[int]]
    image_feature_keys: list[str]
    # Everything the checkpoint itself declares as an image feature, before
    # `unused_image_features` subtracts the ones it never actually consumes
    # (see PolicyConfig.unused_image_features). `image_feature_keys` above
    # is always a subset of this. Kept distinct rather than reconstructed
    # by the caller so a checkpoint's full declared shape is always visible
    # on the wire, even once a feature has been dropped from the reduced set.
    declared_image_feature_keys: list[str]
    # (height, width) the policy's OWN preprocessing resizes every frame to
    # before the vision encoder sees it, or None when it does no such resize.
    # Distinct from `input_features`, which is only what the checkpoint
    # *declares*: a fine-tune inherits its base model's declared shape
    # verbatim (smolvla_base says 256x256 whatever the fine-tuning dataset
    # actually held), while training fed the dataset's native frames straight
    # into this resize. Feeding the declared shape therefore resamples twice
    # and, from a 720p/1080p recording, throws away three quarters of the
    # pixels the weights were fitted on -- so this is the size a caller
    # should put on the wire.
    preprocess_image_size: list[int] | None
    # Denoising steps in force (after any override); None if the policy type has none.
    num_steps: int | None
    supports_rtc: bool
    rtc_enabled: bool
    relative_actions: bool
    device: str
    dtype: str
    # From the dataset's LeRobot-native meta/info.json when the training
    # script shipped it beside config.json; None otherwise. The controller
    # uses the names to infer its wiring (vla.controller.wiring).
    fps: float | None = None
    state_names: list[str] | None = None
    action_names: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        # dataclasses.asdict rather than hand-enumerating fields: a field
        # added to the dataclass without a matching line here would
        # otherwise silently never reach the wire response or the
        # controller, with no test catching the omission.
        return dataclasses.asdict(self)


def read_dataset_info(checkpoint_dir) -> dict[str, Any]:
    """`fps`, `state_names`, `action_names` from a shipped meta/info.json, else {}.

    `meta/info.json` is where the training script puts it; a bare
    `info.json` at the root is accepted too. Only keys actually present are
    returned, so the caller can splat this into PolicySpecs.
    """
    root = Path(checkpoint_dir)
    path = next((p for p in (root / "meta" / "info.json", root / "info.json") if p.is_file()), None)
    if path is None:
        return {}
    out: dict[str, Any] = {}
    try:
        info = json.loads(path.read_text())
        if "fps" in info:
            out["fps"] = float(info["fps"])
        features = info.get("features", {})
        for key, field_name in (("observation.state", "state_names"), ("action", "action_names")):
            names = features.get(key, {}).get("names")
            if isinstance(names, list):
                out[field_name] = [str(n) for n in names]
            elif names is not None:
                LOGGER.debug("%s: %s names are not a flat list; skipping", path, key)
    except (ValueError, TypeError, AttributeError) as exc:
        raise ConfigError(f"{path}: malformed dataset info ({exc})") from exc
    return out


def resolve_image_feature_keys(
    declared: list[str], unused_image_features: frozenset[str]
) -> list[str]:
    """Subtract `unused_image_features` from a checkpoint's declared keys.

    Shared so `LeRobotBackend` and the test fake can never silently drift apart on what counts as
    "not declared" or "would leave zero cameras" -- both backends call this
    same function rather than each re-deriving the rule.
    """
    declared_set = set(declared)
    unknown = sorted(k for k in unused_image_features if k not in declared_set)
    if unknown:
        raise ConfigError(
            f"unused_image_features names key(s) {unknown} that this checkpoint does not "
            f"declare (declared image features: {declared})"
        )

    image_keys = [k for k in declared if k not in unused_image_features]
    # Gated on a non-empty `unused_image_features`, not on an empty result.
    # A checkpoint that declares no image features at all (a state-only
    # policy -- this module is generic over PreTrainedConfig, not
    # smolvla-specific) legitimately reduces to zero keys, and loaded fine
    # before this field existed. Raising there would fail such a checkpoint
    # with a message blaming a field the operator never set.
    if unused_image_features and not image_keys:
        raise ConfigError(
            "unused_image_features lists every image feature this checkpoint declares "
            f"({declared}); at least one camera key must remain -- lerobot's own "
            "prepare_images has no path for zero image inputs"
        )
    return image_keys
