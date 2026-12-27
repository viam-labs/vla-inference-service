"""LeRobot-backed policy backend.

`lerobot` is imported lazily inside methods so the module loads, validates
config, and reports status even when torch is unavailable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..config_util import ConfigError
from .backend import PolicySpecs, read_dataset_info, resolve_image_feature_keys
from .prefix import normalize_prefix_length

LOGGER = logging.getLogger(__name__)

# Policy types whose model reads `observation.state` as (B, n_obs_steps, D) and
# whose images carry a time axis. LeRobot gives every config an `n_obs_steps`
# field (ACT, smolvla, pi0 all have it at 1 and want a flat (B, D) state), so the
# field alone cannot say which convention a policy uses.
_TIME_AXIS_POLICIES = frozenset({"diffusion"})


def _usable(device: str) -> bool:
    """Check the device can actually execute a kernel, not merely that it exists.

    `torch.cuda.is_available()` only reports that a driver and a device were
    found -- it says nothing about whether this torch build carries kernels
    for that device's compute capability. On a Jetson Orin (sm_87) with a
    generic aarch64 wheel it returns True and then the first real kernel
    launch dies with "no kernel image is available for execution on the
    device", which under `device: "auto"` surfaced as a policy that failed to
    load at warmup rather than one that quietly ran on CPU.

    So probe with an actual tiny matmul. Cheap, and it is the same class of
    operation the model will do.
    """
    import torch

    try:
        a = torch.ones((2, 2), device=device)
        torch.mm(a, a).cpu()
        return True
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning(
            "%s reports as available but cannot execute a kernel (%s: %s); "
            "falling back. Set `device` explicitly to override this probe.",
            device,
            type(exc).__name__,
            exc,
        )
        return False


def _select_device(requested: str) -> str:
    import torch

    # An explicit request is honored without probing: an operator naming a
    # device wants to see it fail loudly, not be silently downgraded.
    if requested != "auto":
        return requested
    if torch.cuda.is_available() and _usable("cuda"):
        return "cuda"
    if torch.backends.mps.is_available() and _usable("mps"):
        return "mps"
    return "cpu"


# Policies whose modeling reads `config.dtype` when building the model, and whose configs
# reject anything but float32/bfloat16. Every PreTrainedConfig inherits a `dtype` field
# (default None), so hasattr() alone would also match act/diffusion/smolvla, which ignore it.
_DTYPE_POLICIES = frozenset({"pi05", "fineart_vla", "cosmos3_edge", "cosmos3_nano", "xvla"})

# Which argument of each saved processor step names the text tokenizer. FineART-VLA saves the
# first two (tokenizer_processor instead of the first when trained without a recipe).
_TOKENIZER_ARGS = {
    "fineart_vla_text_tokenizer": "tokenizer_name",
    "tokenizer_processor": "tokenizer_name",
    "action_tokenizer_processor": "paligemma_tokenizer_name",
}


class LeRobotBackend:
    """Loads a checkpoint and turns observations into action chunks.

    Safe to call concurrently from multiple requests: `predict_chunk` carries
    no state between calls.
    """

    def __init__(self) -> None:
        self._policy = None
        self._preprocessor = None
        self._postprocessor = None
        self._specs: PolicySpecs | None = None
        self._device = "cpu"
        self._execution_horizon = 10
        self._rtc_enabled = False
        self._time_axis = False
        self._warned_repeat = False

    def load(
        self,
        checkpoint_dir: str,
        *,
        device: str,
        dtype: str,
        rtc: Any | None,
        unused_image_features: frozenset[str] = frozenset(),
        num_steps: int | None = None,
    ) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
        self._check_history_supported(cfg)
        self._apply_num_steps(cfg, num_steps)
        self._apply_dtype(cfg, dtype)
        tokenizer_overrides = self._use_bundled_tokenizer(cfg, checkpoint_dir)
        policy_cls = get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(checkpoint_dir, config=cfg)

        resolved_device = _select_device(device)
        policy.to(resolved_device)
        policy.eval()

        # The device override is mandatory, not cosmetic. With `pretrained_path`,
        # the processor pipeline is deserialized from the checkpoint including a
        # DeviceProcessorStep carrying the *training* device. Its __post_init__
        # calls get_safe_torch_device, which RAISES rather than falling back
        # (device_utils.py:48) - so a CUDA-trained checkpoint fails outright on
        # the Apple Silicon dev machine. Even when it does not raise, the
        # preprocessor would move tensors to a different device than the model.
        device_override = {"device": resolved_device}
        preprocessor, postprocessor = make_pre_post_processors(
            cfg,
            pretrained_path=checkpoint_dir,
            preprocessor_overrides={"device_processor": device_override, **tokenizer_overrides},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )

        # After the processors: they say whether the checkpoint's actions are relative.
        supports_rtc = bool(policy.supports_rtc())
        if rtc is not None and rtc.enabled:
            if not supports_rtc:
                LOGGER.warning("rtc configured but %s does not support it; ignoring", cfg.type)
            elif self._detect_relative_actions(preprocessor, postprocessor):
                raise ConfigError(
                    "this is a relative-action checkpoint, which cannot run under RTC: the "
                    "fed-back prefix holds offsets from an old arm pose and this module does not "
                    "re-anchor them. Set rtc.enabled to false."
                )
            else:
                self._configure_rtc(policy, rtc)
                self._rtc_enabled = True
                self._execution_horizon = rtc.execution_horizon

        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._device = resolved_device
        self._time_axis = cfg.type in _TIME_AXIS_POLICIES
        self._warned_repeat = False
        self._specs = self._build_specs(
            cfg, policy, supports_rtc, preprocessor, resolved_device, unused_image_features,
            postprocessor=postprocessor, info=read_dataset_info(checkpoint_dir),
        )

    @staticmethod
    def _check_history_supported(cfg) -> None:
        n_obs = getattr(cfg, "n_obs_steps", 1)
        if n_obs > 1 and cfg.type not in _TIME_AXIS_POLICIES:
            raise ConfigError(
                f"policy type {cfg.type!r} has n_obs_steps={n_obs}, but observation history is "
                f"only verified for {sorted(_TIME_AXIS_POLICIES)}; its state/image layout is "
                "unchecked"
            )

    @staticmethod
    def _apply_num_steps(cfg, num_steps: int | None) -> None:
        """Write the override onto the config before the policy is built; refuse a
        type that has no such setting rather than ship an inert latency knob."""
        if num_steps is None:
            return
        # smolvla calls it num_steps; diffusion, pi05 and cosmos3 num_inference_steps; evo1
        # num_inference_timesteps; xvla num_denoising_steps.
        fields = (
            "num_steps", "num_inference_steps", "num_inference_timesteps", "num_denoising_steps"
        )
        field = next((f for f in fields if hasattr(cfg, f)), None)
        if field is None:
            raise ConfigError(
                f"num_steps={num_steps} was configured but policy type {cfg.type!r} has no "
                "num_steps setting; remove it"
            )
        LOGGER.info(
            "num_steps overridden: checkpoint declares %s=%s, running %d",
            field,
            getattr(cfg, field),
            num_steps,
        )
        setattr(cfg, field, num_steps)

    @staticmethod
    def _apply_dtype(cfg, dtype: str) -> None:
        """Set the config's `dtype` before `from_pretrained`, for policies that honor it
        (pi05, cosmos3), which then cast their own weights. Casting afterwards with
        `policy.to(dtype=...)` is deliberately avoided: the preprocessor keeps emitting
        float32 (its DeviceProcessorStep.float_dtype is None). Policies without the field
        (act, diffusion, smolvla) and `auto` keep the checkpoint's dtype."""
        if dtype == "auto":
            return
        if cfg.type not in _DTYPE_POLICIES or not hasattr(cfg, "dtype"):
            LOGGER.warning("dtype=%s ignored: %s does not apply it", dtype, cfg.type)
            return
        if dtype == "float16":
            raise ConfigError(f"policy type {cfg.type!r} supports dtype float32 or bfloat16, not float16")
        import torch

        cfg.dtype = getattr(torch, dtype)

    @staticmethod
    def _use_bundled_tokenizer(cfg, checkpoint_dir: str) -> dict[str, dict[str, str]]:
        """Point FineART-VLA at the `tokenizer/` its package carries.

        The checkpoint names a gated Hub repo, and a robot has no token. Sets
        `cfg.text_tokenizer_name`, which text generation reads, and returns the
        preprocessor overrides for the steps that load it by name.
        """
        bundled = Path(checkpoint_dir) / "tokenizer"
        if cfg.type != "fineart_vla" or not bundled.is_dir():
            return {}
        cfg.text_tokenizer_name = str(bundled)
        saved = json.loads((Path(checkpoint_dir) / "policy_preprocessor.json").read_text())
        # Only the steps actually saved: LeRobot raises on an override that matches none.
        return {
            name: {_TOKENIZER_ARGS[name]: str(bundled)}
            for name in (step.get("registry_name") for step in saved["steps"])
            if name in _TOKENIZER_ARGS
        }

    @staticmethod
    def _configure_rtc(policy, rtc) -> None:
        """Inject an RTCConfig and rewire the processor onto the loaded model.

        A downloaded checkpoint almost always has `rtc_config=None`, and
        `_rtc_enabled()` reads `config.rtc_config.enabled`. `init_rtc_processor`
        exists precisely to rewire an already-constructed model.
        """
        from lerobot.policies.rtc.configuration_rtc import RTCAttentionSchedule, RTCConfig

        policy.config.rtc_config = RTCConfig(
            enabled=True,
            execution_horizon=rtc.execution_horizon,
            max_guidance_weight=rtc.max_guidance_weight,
            # RTCAttentionSchedule members are UPPERCASE ("LINEAR", "EXP",
            # "ONES", "ZEROS"); config accepts the lowercase spelling.
            prefix_attention_schedule=RTCAttentionSchedule(rtc.prefix_attention_schedule.upper()),
        )
        policy.init_rtc_processor()

    @staticmethod
    def _detect_relative_actions(preprocessor, postprocessor=None) -> bool:
        # GR00T has no relative-action step: its own decode step makes the groups marked
        # `rep: relative` absolute, when its `use_relative_action` flag (from the base's
        # processor files, not `config.use_relative_actions`) is on. Duck-typed, so no
        # groot import.
        for step in getattr(postprocessor, "steps", ()):
            if not getattr(step, "use_relative_action", False):
                continue
            modality = getattr(step, "modality_config", None) or {}
            for group in modality.get("action", {}).get("action_configs", []):
                rep = group.get("rep") if isinstance(group, dict) else None
                if str(getattr(rep, "value", rep)).lower() == "relative":
                    return True
        try:
            from lerobot.processor import RelativeActionsProcessorStep
        except ImportError:  # pragma: no cover - older lerobot
            return False
        return any(
            isinstance(s, RelativeActionsProcessorStep) and getattr(s, "enabled", False)
            for s in preprocessor.steps
        )

    @staticmethod
    def _preprocess_image_size(cfg) -> list[int] | None:
        """(height, width) this policy resizes frames to before the encoder.

        smolvla's `prepare_images` resizes whatever it is handed to
        `config.resize_imgs_with_padding` -- training fed the dataset's
        native frames straight into it, so that pair, not the declared
        `input_features` shape, is the resolution the weights were fitted
        on. See `PolicySpecs.preprocess_image_size`.

        None for a policy with no such attribute: the caller then has only
        the declared shape to go on, which is the previous behaviour.
        """
        raw = getattr(cfg, "resize_imgs_with_padding", None)
        if raw is None or len(raw) != 2:
            return None
        # smolvla calls `resize_with_pad(img, raw[1], raw[0])` against a
        # `(img, height, width)` signature, so its pair is (width, height).
        # xvla passes `*raw`, so its pair is already (height, width).
        # Getting this wrong transposes every non-square checkpoint, silently.
        width, height = int(raw[0]), int(raw[1])
        if cfg.type == "xvla":
            width, height = height, width
        if width <= 0 or height <= 0:
            return None
        return [height, width]

    @staticmethod
    def _supports_subtasks(cfg, policy) -> bool:
        """Whether this checkpoint can write a subtask that is fit to send to a robot."""
        # Without a recipe LeRobot builds the pi0.5 pipeline, which ignores the query.
        if cfg.type != "fineart_vla" or cfg.recipe is None:
            return False
        # An unsupervised text head (text_loss_weight=0) still generates, just not instructions;
        # a memory checkpoint's replies need a controller this module does not have.
        if not policy.supports_text_generation() or cfg.memory_scratchpad:
            return False
        try:
            from lerobot.datasets.recipe import TrainingRecipe

            TrainingRecipe.from_dict(cfg.recipe).prompt_turns("subtask")
        except Exception as exc:  # noqa: BLE001 -- a bad recipe must not stop `infer` loading
            LOGGER.warning(
                "subtask generation is off: no subtask prompt in the checkpoint's recipe (%s)", exc
            )
            return False
        return True

    def _build_specs(
        self, cfg, policy, supports_rtc, preprocessor, device, unused_image_features,
        *, postprocessor=None, info: dict | None = None,
    ) -> PolicySpecs:
        input_features = {k: list(v.shape) for k, v in cfg.input_features.items()}
        output_features = {k: list(v.shape) for k, v in cfg.output_features.items()}
        action_dim = int(output_features["action"][0])
        state_shape = input_features.get("observation.state")
        state_dim = int(state_shape[0]) if state_shape else None
        # Classify on FeatureType.VISUAL rather than a key-prefix guess: the
        # naming is a checkpoint's choice (smolvla_base uses
        # observation.images.camera1/2/3), the feature type is not.
        declared_image_keys = sorted(cfg.image_features.keys())
        # A fine-tune of lerobot/smolvla_base inherits all three of its base
        # image features into config.json's input_features regardless of how
        # many cameras the fine-tuning dataset actually had (train.py:285
        # refuses rename_map without a pretrained checkpoint, so the
        # inherited features pass through verbatim) -- unused_image_features
        # is the operator's way of telling this backend which declared keys
        # are checkpoint artifacts, never fed at inference. Validated here,
        # not merely subtracted, so a typo'd key name fails loudly instead of
        # silently doing nothing.
        image_keys = resolve_image_feature_keys(declared_image_keys, unused_image_features)
        # dtype is deliberately read off a live parameter rather than echoing
        # the requested string: load() never casts weights (see the warning
        # above), so the requested dtype and the checkpoint's actual dtype
        # can diverge and a caller inspecting specs needs the truth.
        dtype = str(next(policy.parameters()).dtype).removeprefix("torch.")
        return PolicySpecs(
            policy_type=cfg.type,
            action_dim=action_dim,
            state_dim=state_dim,
            n_action_steps=int(cfg.n_action_steps),
            n_obs_steps=int(getattr(cfg, "n_obs_steps", 1)),
            input_features=input_features,
            output_features=output_features,
            image_feature_keys=image_keys,
            declared_image_feature_keys=declared_image_keys,
            preprocess_image_size=self._preprocess_image_size(cfg),
            num_steps=getattr(cfg, "num_steps", None),
            supports_rtc=supports_rtc,
            rtc_enabled=self._rtc_enabled,
            relative_actions=self._detect_relative_actions(preprocessor, postprocessor),
            supports_subtasks=self._supports_subtasks(cfg, policy),
            device=device,
            dtype=dtype,
            **(info or {}),
        )

    @property
    def specs(self) -> PolicySpecs | None:
        return self._specs

    def predict_chunk(self, images, state, task, rtc_kwargs):
        """Return `(processed_actions, raw_actions)`.

        `processed_actions` are postprocessed and ready for the robot, cut to
        `[n_action_steps, action_dim]`: `predict_action_chunk` returns the
        model's whole `chunk_size` horizon, and lerobot's own `select_action`
        executes only the first `n_action_steps` of it. The rows past that are
        the least reliable predictions, and a sequential controller would run
        them all. `raw_actions` keep the full `[chunk_size, action_dim]`: an
        RTC caller feeds back the unexecuted remainder, which can reach past
        `n_action_steps`.
        `raw_actions` are in the policy's own action space and are what an RTC
        caller must feed back as `prev_chunk_left_over`. They are deliberately
        distinct return values because confusing them is the likeliest RTC bug.
        """
        import torch

        if self._policy is None:
            raise RuntimeError("backend not loaded")

        batch = self._observation_batch(images, state, task)

        kwargs = {}
        if rtc_kwargs:
            prefix = rtc_kwargs.get("prev_chunk_left_over")
            if prefix is not None and prefix.size:
                # Must match execution_horizon, or denoise_step silently shrinks
                # the horizon to the prefix length and changes the guidance weights.
                prefix = normalize_prefix_length(prefix, self._execution_horizon)
                kwargs["prev_chunk_left_over"] = torch.from_numpy(prefix).to(self._device)
            kwargs["inference_delay"] = int(rtc_kwargs.get("inference_delay", 0))

        with torch.no_grad():
            preprocessed = self._preprocessor(batch)
            actions = self._policy.predict_action_chunk(preprocessed, **kwargs)
            raw = actions.squeeze(0).clone()
            processed = self._postprocessor(actions).squeeze(0)

        return (
            processed[: self._specs.n_action_steps].float().cpu().numpy().astype(np.float32),
            raw.float().cpu().numpy().astype(np.float32),
        )

    def generate_subtask(self, images, state, goal: str) -> str:
        """Ask the policy's language head for the next subtask towards `goal`."""
        if self._policy is None:
            raise RuntimeError("backend not loaded")

        import torch
        from lerobot.utils.constants import QUERY_KIND, QUERY_TEXT

        batch = self._observation_batch(images, state, goal)
        # The checkpoint's recipe step renders these into the prompt it was trained on.
        batch[QUERY_KIND] = "next_subtask"
        batch[QUERY_TEXT] = goal
        with torch.no_grad():
            # Not generate_text, which takes no limits: a subtask is a short phrase, and
            # the PaliGemma prior drifts to <locNNNN> tokens.
            return self._policy.select_message(
                self._preprocessor(batch), max_new_tokens=32, suppress_loc_tokens=True
            )

    def _observation_batch(self, images, state, task: str) -> dict[str, Any]:
        """One observation as the preprocessor takes it."""
        import torch

        n_obs = self._specs.n_obs_steps
        stacked = self._time_axis
        batch: dict[str, Any] = {"task": task}
        for key, img in images.items():
            frames = self._history(img, n_obs, f"images[{key!r}]")
            # HWC uint8 -> CHW float in [0, 1]; the preprocessor handles the
            # rest. `.float()` always allocates, so the caller's array is
            # never mutated by this call.
            t = torch.stack(
                [torch.from_numpy(f).permute(2, 0, 1).float().div_(255.0) for f in frames]
            )  # (T, C, H, W)
            batch[key] = t.unsqueeze(0).to(self._device) if stacked else t[0].unsqueeze(0).to(
                self._device
            )
        vecs = self._history(state, n_obs, "state")
        s = torch.from_numpy(np.stack([np.asarray(v, dtype=np.float32) for v in vecs]))  # (T, D)
        # Where LeRobot wants the time axis: the preprocessor does not add it
        # (AddBatchDimension only batches unbatched 1-D state / 3-D images, and its
        # normalizer broadcasts over leading dims), and DiffusionPolicy.predict_action_chunk
        # adds it to images only, in offline mode -- so state must arrive as (B, T, D).
        batch["observation.state"] = (s.unsqueeze(0) if stacked else s[0].unsqueeze(0)).to(
            self._device
        )
        return batch

    def _history(self, value, n_obs: int, what: str) -> list:
        """One observation or a list of `n_obs` (oldest first) -> list of `n_obs`."""
        if not isinstance(value, (list, tuple)):
            if n_obs > 1:
                if not self._warned_repeat:
                    self._warned_repeat = True
                    LOGGER.warning(
                        "policy expects n_obs_steps=%d but got a single observation; repeating "
                        "it (as LeRobot does on the first step). Send lists, oldest first, "
                        "spaced at the training fps.",
                        n_obs,
                    )
                return [value] * n_obs
            return [value]
        if len(value) != n_obs:
            raise ValueError(f"{what} has {len(value)} observation(s), expected n_obs_steps={n_obs}")
        return list(value)

    def reset(self) -> None:
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()
