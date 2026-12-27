"""Unit tests for LeRobotBackend logic that does not require torch/lerobot.

`LeRobotBackend.load()` imports torch and lerobot lazily inside itself (see
this module's own docstring), but `_build_specs` and the helpers it calls do
not -- `_detect_relative_actions` already guards its `lerobot.processor`
import with `except ImportError`. That means the `unused_image_features` validation this file
exercises -- the same validation `FakePolicyBackend` mirrors via
`resolve_image_feature_keys` -- can be driven directly with plain fakes,
with no `@pytest.mark.integration` and no checkpoint download.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vla.config_util import ConfigError
from vla.policy.lerobot_backend import _DTYPE_POLICIES, LeRobotBackend


class _FakeFeature:
    def __init__(self, shape):
        self.shape = shape


class _FakeParam:
    # str(dtype).removeprefix("torch.") is all _build_specs does with this;
    # a plain string stands in fine for a real torch.dtype here.
    dtype = "torch.float32"


class _FakePolicy:
    def parameters(self):
        yield _FakeParam()


def _fake_preprocessor(steps=()):
    return SimpleNamespace(steps=list(steps))


def _fake_cfg(*, image_keys, state_dim=6, action_dim=4, n_action_steps=5):
    image_shape = (3, 224, 224)
    input_features = {k: _FakeFeature(image_shape) for k in image_keys}
    input_features["observation.state"] = _FakeFeature((state_dim,))
    output_features = {"action": _FakeFeature((action_dim,))}
    return SimpleNamespace(
        type="fake_lerobot_policy",
        input_features=input_features,
        output_features=output_features,
        image_features={k: _FakeFeature(image_shape) for k in image_keys},
        n_action_steps=n_action_steps,
    )


def test_build_specs_reduces_image_feature_keys_but_keeps_full_declared_set():
    backend = LeRobotBackend()
    cfg = _fake_cfg(
        image_keys=[
            "observation.images.camera1",
            "observation.images.camera2",
            "observation.images.camera3",
        ]
    )
    specs = backend._build_specs(
        cfg,
        _FakePolicy(),
        True,
        _fake_preprocessor(),
        "cpu",
        frozenset({"observation.images.camera3"}),
    )
    assert specs.image_feature_keys == [
        "observation.images.camera1",
        "observation.images.camera2",
    ]
    assert specs.declared_image_feature_keys == [
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    ]


def test_build_specs_with_no_unused_image_features_keeps_everything():
    backend = LeRobotBackend()
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    specs = backend._build_specs(
        cfg, _FakePolicy(), True, _fake_preprocessor(), "cpu", frozenset()
    )
    assert specs.image_feature_keys == ["observation.images.top"]
    assert specs.declared_image_feature_keys == ["observation.images.top"]


def _specs(cfg):
    return LeRobotBackend()._build_specs(
        cfg, _FakePolicy(), True, _fake_preprocessor(), "cpu", frozenset()
    )


def test_build_specs_reports_the_size_the_policy_actually_resizes_to():
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    cfg.resize_imgs_with_padding = [512, 512]
    specs = _specs(cfg)
    # The declared shape stays 224 -- these answer different questions, and
    # collapsing them would lose the checkpoint's own claim.
    assert specs.preprocess_image_size == [512, 512]
    assert specs.input_features["observation.images.top"] == [3, 224, 224]


def test_preprocess_image_size_is_height_width_not_the_configs_width_height():
    # lerobot calls resize_with_pad(img, value[1], value[0]) into a
    # (img, height, width) signature, so the config pair is (width, height).
    # Passing it through verbatim transposes every non-square checkpoint --
    # invisible on the 512x512 one in reach today, which is exactly why this
    # is pinned with a non-square value.
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    cfg.resize_imgs_with_padding = [640, 480]
    assert _specs(cfg).preprocess_image_size == [480, 640]


def test_preprocess_image_size_for_xvla_is_already_height_width():
    # xvla calls resize_with_pad(img, *value), so its pair is (height, width).
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    cfg.type = "xvla"
    cfg.resize_imgs_with_padding = [480, 640]
    assert _specs(cfg).preprocess_image_size == [480, 640]


def test_preprocess_image_size_is_none_for_a_policy_that_does_no_resize():
    # No attribute at all: this module is generic over any LeRobot-registered
    # policy, and the caller must fall back to the declared shape rather than
    # get a fabricated one.
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    assert not hasattr(cfg, "resize_imgs_with_padding")
    assert _specs(cfg).preprocess_image_size is None


def test_preprocess_image_size_is_none_for_a_malformed_or_empty_value():
    for bad in (None, [], [512], [512, 512, 512], [0, 512]):
        cfg = _fake_cfg(image_keys=["observation.images.top"])
        cfg.resize_imgs_with_padding = bad
        assert _specs(cfg).preprocess_image_size is None, bad


def test_build_specs_rejects_a_key_the_checkpoint_never_declared():
    backend = LeRobotBackend()
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    with pytest.raises(ConfigError, match="observation.images.nonexistent"):
        backend._build_specs(
            cfg,
            _FakePolicy(),
            True,
            _fake_preprocessor(),
            "cpu",
            frozenset({"observation.images.nonexistent"}),
        )


def test_build_specs_rejects_listing_every_declared_image_feature():
    backend = LeRobotBackend()
    cfg = _fake_cfg(
        image_keys=["observation.images.camera1", "observation.images.camera2"]
    )
    with pytest.raises(ConfigError, match="every image feature"):
        backend._build_specs(
            cfg,
            _FakePolicy(),
            True,
            _fake_preprocessor(),
            "cpu",
            frozenset({"observation.images.camera1", "observation.images.camera2"}),
        )


def test_build_specs_tolerates_a_preprocessor_with_unrecognized_step_shapes():
    # The advisory unused_image_features check must never fail the load
    # over a processor step it doesn't recognize -- it just skips the hint.
    backend = LeRobotBackend()
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    specs = backend._build_specs(
        cfg, _FakePolicy(), True, _fake_preprocessor([object()]), "cpu", frozenset()
    )
    assert specs.image_feature_keys == ["observation.images.top"]


def test_build_specs_allows_a_checkpoint_that_declares_no_image_features():
    """A state-only checkpoint must still load.

    This module is generic over `PreTrainedConfig` (`policy_type` is read
    from the checkpoint, never configured), so a policy with no VISUAL
    features at all is a legitimate input, and it loaded fine before
    `unused_image_features` existed. The zero-remaining guard is gated on a
    non-empty `unused_image_features` precisely so this case does not fail
    with a message blaming a field the operator never set.
    """
    backend = LeRobotBackend()
    cfg = _fake_cfg(image_keys=[])
    specs = backend._build_specs(
        cfg, _FakePolicy(), True, _fake_preprocessor(), "cpu", frozenset()
    )
    assert specs.image_feature_keys == []
    assert specs.declared_image_feature_keys == []


# ---------------------------------------------------------------------------
# The advisory heuristic's true-positive path. Needs real lerobot processor
# step instances (the check is `isinstance`-based, so SimpleNamespace fakes
# can never reach it) but no checkpoint download -- the steps are built
# directly. Marked `differential` for the same reason every other
# lerobot-requiring test here is: pyproject defines that marker as
# "requires lerobot installed", and the fast suite deselects it.
# ---------------------------------------------------------------------------
# num_steps override: applied to the config before the policy is built.
# ---------------------------------------------------------------------------


def test_num_steps_override_is_written_onto_the_config():
    cfg = SimpleNamespace(type="smolvla", num_steps=10)
    LeRobotBackend._apply_num_steps(cfg, 4)
    assert cfg.num_steps == 4


def test_num_steps_is_refused_for_a_policy_type_without_one():
    """An inert latency knob is worse than an error: the operator would keep
    turning it waiting for a speedup that never comes."""
    cfg = SimpleNamespace(type="act")
    with pytest.raises(ConfigError, match="num_steps"):
        LeRobotBackend._apply_num_steps(cfg, 4)


def test_num_steps_maps_to_num_inference_steps():
    cfg = SimpleNamespace(type="cosmos3_edge", num_inference_steps=30)
    LeRobotBackend._apply_num_steps(cfg, 8)
    assert cfg.num_inference_steps == 8
    assert not hasattr(cfg, "num_steps")


def test_dtype_is_set_on_a_config_that_has_the_field():
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(type="pi05", dtype=torch.float32)
    LeRobotBackend._apply_dtype(cfg, "bfloat16")
    assert cfg.dtype is torch.bfloat16


def test_dtype_is_left_alone_when_auto_or_field_absent():
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(type="pi05", dtype=torch.float32)
    LeRobotBackend._apply_dtype(cfg, "auto")
    assert cfg.dtype is torch.float32
    plain = SimpleNamespace(type="diffusion")
    LeRobotBackend._apply_dtype(plain, "bfloat16")
    assert not hasattr(plain, "dtype")


def test_dtype_float16_is_refused_where_the_config_rejects_it():
    cfg = SimpleNamespace(type="pi05", dtype=None)
    with pytest.raises(ConfigError, match="float16"):
        LeRobotBackend._apply_dtype(cfg, "float16")


class _FakeTorch:
    """Enough torch surface for `_select_device`, with a controllable device.

    `is_available()` reporting True while a kernel launch raises is not a
    contrived combination -- it is exactly a Jetson Orin (sm_87) running a
    generic aarch64 wheel that carries no kernels for its compute capability.
    """

    class _Backends:
        class _MPS:
            def __init__(self, available):
                self._available = available

            def is_available(self):
                return self._available

        def __init__(self, mps_available):
            self.mps = self._MPS(mps_available)

    def __init__(self, *, cuda_available, cuda_works, mps_available=False, mps_works=True):
        self._works = {"cuda": cuda_works, "mps": mps_works}
        self.cuda = SimpleNamespace(is_available=lambda: cuda_available)
        self.backends = self._Backends(mps_available)
        self.launched = []

    def ones(self, shape, device):
        self.launched.append(device)
        if not self._works[device]:
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return SimpleNamespace(cpu=lambda: None)

    def mm(self, a, b):
        return a


def _select(monkeypatch, fake):
    import sys

    monkeypatch.setitem(sys.modules, "torch", fake)
    from vla.policy.lerobot_backend import _select_device

    return _select_device


def test_auto_falls_back_to_cpu_when_cuda_cannot_run_a_kernel(monkeypatch):
    fake = _FakeTorch(cuda_available=True, cuda_works=False)
    assert _select(monkeypatch, fake)("auto") == "cpu"
    assert fake.launched == ["cuda"], "must actually attempt a kernel, not just ask is_available()"


def test_auto_uses_cuda_when_a_kernel_actually_runs(monkeypatch):
    fake = _FakeTorch(cuda_available=True, cuda_works=True)
    assert _select(monkeypatch, fake)("auto") == "cuda"


def test_auto_falls_through_to_mps_when_cuda_is_unusable(monkeypatch):
    fake = _FakeTorch(cuda_available=True, cuda_works=False, mps_available=True, mps_works=True)
    assert _select(monkeypatch, fake)("auto") == "mps"
    assert fake.launched == ["cuda", "mps"]


def test_auto_reaches_cpu_when_neither_accelerator_works(monkeypatch):
    fake = _FakeTorch(cuda_available=True, cuda_works=False, mps_available=True, mps_works=False)
    assert _select(monkeypatch, fake)("auto") == "cpu"


def test_an_explicit_device_is_never_probed_or_downgraded(monkeypatch):
    # An operator naming a device wants it to fail loudly, not be silently
    # swapped for something that happens to work.
    fake = _FakeTorch(cuda_available=True, cuda_works=False)
    assert _select(monkeypatch, fake)("cuda") == "cuda"
    assert fake.launched == []


@pytest.mark.differential
def test_real_configs_expose_the_names_we_map():
    """Meta-device check at the pinned lerobot: no weights, no download."""
    torch = pytest.importorskip("torch")
    from lerobot.policies.cosmos3.configuration_cosmos3 import Cosmos3EdgeConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    for cfg in (PI05Config(), Cosmos3EdgeConfig()):
        LeRobotBackend._apply_dtype(cfg, "bfloat16")
        LeRobotBackend._apply_num_steps(cfg, 3)
        assert cfg.dtype is torch.bfloat16 and cfg.num_inference_steps == 3
    d = DiffusionConfig()
    LeRobotBackend._apply_dtype(d, "bfloat16")
    LeRobotBackend._apply_num_steps(d, 3)
    assert d.dtype is None and d.num_inference_steps == 3


def test_num_steps_maps_to_evo1_num_inference_timesteps():
    cfg = SimpleNamespace(type="evo1", num_inference_timesteps=32)
    LeRobotBackend._apply_num_steps(cfg, 8)
    assert cfg.num_inference_timesteps == 8


def test_num_steps_maps_to_xvla_num_denoising_steps():
    cfg = SimpleNamespace(type="xvla", num_denoising_steps=10)
    LeRobotBackend._apply_num_steps(cfg, 4)
    assert cfg.num_denoising_steps == 4


def test_dtype_is_set_on_xvla():
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(type="xvla", dtype=torch.float32)
    LeRobotBackend._apply_dtype(cfg, "bfloat16")
    assert cfg.dtype is torch.bfloat16


def test_build_specs_carries_dataset_info():
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    specs = LeRobotBackend()._build_specs(
        cfg, _FakePolicy(), True, _fake_preprocessor(), "cpu", frozenset(),
        info={"fps": 10.0, "state_names": ["joint_0"]},
    )
    assert specs.fps == 10.0
    assert specs.state_names == ["joint_0"]
    assert specs.to_dict()["state_names"] == ["joint_0"]


def test_build_specs_without_info_leaves_fields_none():
    specs = _specs(_fake_cfg(image_keys=["observation.images.top"]))
    assert specs.fps is None and specs.state_names is None


# ---------------------------------------------------------------------------
# FineART-VLA: the bundled tokenizer, and text generation. torch and lerobot are
# stubbed, so these run in the fast suite.
# ---------------------------------------------------------------------------


def _stub_modules(monkeypatch, **modules):
    for name, attrs in modules.items():
        monkeypatch.setitem(sys.modules, name.replace("__", "."), SimpleNamespace(**attrs))


class _StubRecipe:
    """TrainingRecipe as `load` uses it; `supervises` names the bindings with a target."""

    def __init__(self, supervises):
        self._supervises = supervises

    @classmethod
    def from_dict(cls, data):
        if "malformed" in data:
            raise TypeError("unexpected keyword argument 'malformed'")
        return cls(data.get("supervises", ["subtask"]))

    def prompt_turns(self, binding):
        if binding not in self._supervises:
            raise ValueError(f"Recipe has no assistant target turn supervising ${{{binding}}}.")
        return []


def _load(
    monkeypatch, checkpoint, policy_type, steps=(), *, text_head=True,
    backend=None, rtc=None, supports_rtc=False, processor_steps=(), post_steps=(), **cfg_fields,
):
    """Run `load` on a fake checkpoint; return what LeRobot was handed."""
    cfg = _fake_cfg(image_keys=["observation.images.top"])
    cfg.type = policy_type
    cfg.text_tokenizer_name = "google/paligemma-3b-pt-224"
    cfg.memory_scratchpad = False
    for key, value in cfg_fields.items():
        setattr(cfg, key, value)
    (checkpoint / "policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": s} for s in steps]})
    )
    seen = {}

    class Policy(_FakePolicy):
        def to(self, device):
            pass

        def eval(self):
            pass

        def supports_rtc(self):
            return supports_rtc

        def supports_text_generation(self):
            return text_head

    class PolicyClass:
        @staticmethod
        def from_pretrained(path, config):
            seen["tokenizer_name_at_build"] = config.text_tokenizer_name
            return Policy()

    def make_processors(config, **kwargs):
        seen.update(kwargs)
        return _fake_preprocessor(processor_steps), _fake_preprocessor(post_steps)

    _stub_modules(
        monkeypatch,
        torch={},
        lerobot__processor={"RelativeActionsProcessorStep": _RelativeStep},
        lerobot__datasets__recipe={"TrainingRecipe": _StubRecipe},
        lerobot__configs__policies={
            "PreTrainedConfig": SimpleNamespace(from_pretrained=lambda path: cfg)
        },
        lerobot__policies__factory={
            "get_policy_class": lambda kind: PolicyClass,
            "make_pre_post_processors": make_processors,
        },
    )
    backend = backend or LeRobotBackend()
    backend.load(str(checkpoint), device="cpu", dtype="auto", rtc=rtc)
    seen["cfg"], seen["specs"] = cfg, backend.specs
    return seen


class _RelativeStep:
    def __init__(self, enabled):
        self.enabled = enabled


_RTC_ON = SimpleNamespace(enabled=True, execution_horizon=7)


def test_load_refuses_a_relative_action_checkpoint_under_rtc(monkeypatch, tmp_path):
    configured = []
    monkeypatch.setattr(LeRobotBackend, "_configure_rtc", lambda *a: configured.append(a))
    backend = LeRobotBackend()
    with pytest.raises(ConfigError, match=r"relative-action.*rtc\.enabled"):
        _load(
            monkeypatch, tmp_path, "smolvla", backend=backend, rtc=_RTC_ON,
            supports_rtc=True, processor_steps=[_RelativeStep(enabled=True)],
        )
    assert backend.specs is None
    assert backend._policy is None and backend._preprocessor is None
    assert backend._rtc_enabled is False
    assert configured == []


@pytest.mark.parametrize(
    "rtc,supports_rtc,enabled,rtc_enabled",
    [
        (None, True, True, False),  # relative actions without RTC
        (_RTC_ON, True, False, True),  # the step is there but off, as in every pi05 base
        (_RTC_ON, False, True, False),  # RTC the policy lacks is only ignored
    ],
    ids=["rtc-off", "step-disabled", "rtc-unsupported"],
)
def test_load_accepts_every_other_combination_of_rtc_and_relative_actions(
    monkeypatch, tmp_path, rtc, supports_rtc, enabled, rtc_enabled
):
    monkeypatch.setattr(LeRobotBackend, "_configure_rtc", lambda *a: None)
    specs = _load(
        monkeypatch, tmp_path, "smolvla", rtc=rtc, supports_rtc=supports_rtc,
        processor_steps=[_RelativeStep(enabled)],
    )["specs"]
    assert specs.rtc_enabled is rtc_enabled
    assert specs.relative_actions is enabled


def _groot_decode_step(use_relative_action, *reps):
    """GrootN17ActionDecodeStep, as far as detection reads it."""
    return SimpleNamespace(
        use_relative_action=use_relative_action,
        modality_config={"action": {"action_configs": [{"rep": r} for r in reps]}},
    )


@pytest.mark.parametrize(
    "rep", ["relative", "RELATIVE", SimpleNamespace(value="relative")],
    ids=["str", "upper", "enum"],
)
def test_groots_own_relative_actions_are_refused_under_rtc(monkeypatch, tmp_path, rep):
    monkeypatch.setattr(LeRobotBackend, "_configure_rtc", lambda *a: None)
    steps = [_groot_decode_step(True, "absolute", rep)]
    with pytest.raises(ConfigError, match="relative-action"):
        _load(monkeypatch, tmp_path, "groot", rtc=_RTC_ON, supports_rtc=True, post_steps=steps)
    # Without RTC it loads, and says so: `infer` refuses a prefix on this flag.
    specs = _load(monkeypatch, tmp_path, "groot", supports_rtc=True, post_steps=steps)["specs"]
    assert specs.relative_actions is True


@pytest.mark.parametrize(
    "step",
    [
        _groot_decode_step(True, "absolute"),
        _groot_decode_step(False, "relative"),
        SimpleNamespace(use_relative_action=True, modality_config=None),  # decodes nothing
    ],
    ids=["only-absolute-groups", "flag-off", "no-modality-config"],
)
def test_groot_absolute_actions_are_not_called_relative(monkeypatch, tmp_path, step):
    monkeypatch.setattr(LeRobotBackend, "_configure_rtc", lambda *a: None)
    specs = _load(
        monkeypatch, tmp_path, "groot", rtc=_RTC_ON, supports_rtc=True, post_steps=[step]
    )["specs"]
    assert specs.relative_actions is False
    assert specs.rtc_enabled is True


_RECIPE_STEPS = ("fineart_vla_text_tokenizer", "action_tokenizer_processor", "device_processor")


def test_fineart_loads_its_bundled_tokenizer_everywhere(monkeypatch, tmp_path):
    (tmp_path / "tokenizer").mkdir()
    seen = _load(monkeypatch, tmp_path, "fineart_vla", _RECIPE_STEPS, recipe={"blend": {}})
    bundled = str(tmp_path / "tokenizer")
    assert seen["preprocessor_overrides"] == {
        "device_processor": {"device": "cpu"},
        "fineart_vla_text_tokenizer": {"tokenizer_name": bundled},
        "action_tokenizer_processor": {"paligemma_tokenizer_name": bundled},
    }
    assert seen["postprocessor_overrides"] == {"device_processor": {"device": "cpu"}}
    assert seen["tokenizer_name_at_build"] == bundled
    assert seen["cfg"].text_tokenizer_name == bundled
    assert seen["specs"].supports_subtasks is True


@pytest.mark.parametrize(
    "steps,overridden",
    [
        # FAST loss disabled at training: no FAST step to redirect.
        (("fineart_vla_text_tokenizer",), {"fineart_vla_text_tokenizer"}),
        # No recipe: LeRobot saves the pi0.5 pipeline, with its own text step.
        (("tokenizer_processor",), {"tokenizer_processor"}),
    ],
)
def test_fineart_only_overrides_steps_the_checkpoint_saved(monkeypatch, tmp_path, steps, overridden):
    # LeRobot raises on an override for a step the pipeline does not have.
    (tmp_path / "tokenizer").mkdir()
    seen = _load(monkeypatch, tmp_path, "fineart_vla", steps, recipe=None)
    assert set(seen["preprocessor_overrides"]) == {"device_processor", *overridden}
    assert seen["specs"].supports_subtasks is False


@pytest.mark.parametrize("policy_type,bundled", [("pi05", True), ("fineart_vla", False)])
def test_no_tokenizer_overrides_otherwise(monkeypatch, tmp_path, policy_type, bundled):
    if bundled:
        (tmp_path / "tokenizer").mkdir()
    seen = _load(monkeypatch, tmp_path, policy_type, _RECIPE_STEPS, recipe={"blend": {}})
    assert seen["preprocessor_overrides"] == {"device_processor": {"device": "cpu"}}
    assert seen["cfg"].text_tokenizer_name == "google/paligemma-3b-pt-224"
    assert seen["specs"].supports_subtasks is (policy_type == "fineart_vla")


@pytest.mark.parametrize(
    "unsuitable",
    [
        # text_loss_weight=0: the head was never supervised, yet the default recipe is there.
        {"text_head": False},
        # LeRobot refuses to generate from these on every call.
        {"memory_scratchpad": True},
        {"recipe": {"supervises": ["memory"]}},
        # A recipe this LeRobot cannot parse must not cost the model its `infer`.
        {"recipe": {"malformed": True}},
    ],
    ids=["no-text-head", "memory-scratchpad", "no-subtask-prompt", "unreadable-recipe"],
)
def test_fineart_that_cannot_write_subtasks_loads_without_advertising_them(
    monkeypatch, tmp_path, unsuitable
):
    fields = {"recipe": {"blend": {}}, **unsuitable}
    seen = _load(monkeypatch, tmp_path, "fineart_vla", _RECIPE_STEPS, **fields)
    assert seen["specs"].policy_type == "fineart_vla"
    assert seen["specs"].supports_subtasks is False


@pytest.mark.differential
def test_real_recipes_decide_subtask_support():
    """The stub above stands in for this: LeRobot's own recipe class and default recipe."""
    pytest.importorskip("lerobot")
    from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig

    policy = SimpleNamespace(supports_text_generation=lambda: True)
    cfg = FineARTVLAConfig()
    assert LeRobotBackend._supports_subtasks(cfg, policy) is True
    cfg.recipe = {
        "messages": [
            {"role": "user", "content": "${task}", "stream": "high_level"},
            {"role": "assistant", "content": "${memory}", "stream": "high_level", "target": True},
        ]
    }
    assert LeRobotBackend._supports_subtasks(cfg, policy) is False


def test_fineart_honors_dtype():
    assert "fineart_vla" in _DTYPE_POLICIES


def test_generate_subtask_asks_for_the_next_subtask_of_the_goal(monkeypatch):
    _stub_modules(
        monkeypatch,
        torch={"no_grad": contextlib.nullcontext},
        lerobot__utils__constants={"QUERY_KIND": "query_kind", "QUERY_TEXT": "query_text"},
    )
    backend = LeRobotBackend()
    seen = {}

    def observation_batch(images, state, task):
        return {"images": images, "state": state, "task": task}

    def preprocess(batch):
        seen["batch"] = batch
        return "preprocessed"

    def select_message(batch, **limits):
        seen["generated_from"], seen["limits"] = batch, limits
        return "pick up the cup"

    monkeypatch.setattr(backend, "_observation_batch", observation_batch)
    backend._preprocessor = preprocess
    backend._policy = SimpleNamespace(select_message=select_message)

    assert backend.generate_subtask("imgs", "state", "tidy up") == "pick up the cup"
    assert seen["batch"] == {
        "images": "imgs", "state": "state", "task": "tidy up",
        "query_kind": "next_subtask", "query_text": "tidy up",
    }
    assert seen["generated_from"] == "preprocessed"
    # A subtask is a short phrase: no runaway reply, no PaliGemma <locNNNN> drift.
    assert seen["limits"] == {"max_new_tokens": 32, "suppress_loc_tokens": True}


def test_generate_subtask_before_load_errors():
    with pytest.raises(RuntimeError, match="not loaded"):
        LeRobotBackend().generate_subtask({}, None, "goal")


def _byte_tokenizer(path) -> str:
    """A local stand-in for the gated PaliGemma tokenizer; decodes back to the exact text."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    special = {"pad_token": "<pad>", "eos_token": "<eos>", "bos_token": "<bos>"}
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        [""],
        trainers.BpeTrainer(
            special_tokens=list(special.values()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, **special).save_pretrained(path)
    return str(path)


@pytest.mark.differential
def test_fineart_text_matches_what_the_default_recipe_trains_on(tmp_path):
    """Our `infer` and `next_subtask` batches through LeRobot's real preprocessor, against its own
    training render."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig
    from lerobot.policies.fineart_vla.modeling_fineart_vla import FineARTVLAPolicy
    from lerobot.policies.fineart_vla.processor_fineart_vla import (
        make_fineart_vla_pre_post_processors,
    )
    from transformers import AutoTokenizer

    tokenizer_dir = _byte_tokenizer(tmp_path)
    cfg = FineARTVLAConfig(
        text_tokenizer_name=tokenizer_dir,
        device="cpu",
        tokenizer_max_length=256,
        enable_fast_action_loss=False,  # its tokenizer is fitted from a dataset
    )
    cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(3,)),
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
    unit = {k: -torch.ones(3) for k in ("min", "q01")}
    unit |= {k: torch.ones(3) for k in ("max", "q99", "std")}
    unit["mean"] = torch.zeros(3)
    preprocessor, _ = make_fineart_vla_pre_post_processors(
        cfg, dataset_stats={"observation.state": unit, "action": unit}
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    rendered = []

    def capture(batch):
        ids = batch["observation.language.tokens"][0]
        rendered.append(tokenizer.decode(ids[batch["observation.language.attention_mask"][0]]))

    def predict_action_chunk(batch):
        capture(batch)
        return torch.zeros(1, 4, 3)

    def select_message(batch, **limits):
        # Binds against LeRobot's signature, so a renamed limit fails here.
        inspect.signature(FineARTVLAPolicy.select_message).bind(None, batch, **limits)
        capture(batch)
        return "x"

    backend = LeRobotBackend()
    backend._device = "cpu"
    backend._specs = SimpleNamespace(n_obs_steps=1, n_action_steps=4)
    backend._preprocessor = preprocessor
    backend._postprocessor = lambda actions: actions
    backend._policy = SimpleNamespace(
        predict_action_chunk=predict_action_chunk, select_message=select_message
    )

    goal, subtask = "put the red block in the bin", "pick up the red block"
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.array([-0.5, 0.0, 0.5], dtype=np.float32)
    backend.predict_chunk({"observation.images.top": image}, state, subtask, None)
    backend.generate_subtask({"observation.images.top": image}, state, goal)
    infer_text, query_text = rendered
    assert infer_text == f"User: {subtask}, State: 64 128 192;\n"
    assert query_text == f"User: {goal}\nAssistant:"

    row = {"camera": None, "tool_calls": None, "timestamp": 0.0}
    language = [
        {"role": "assistant", "content": subtask, "style": "subtask", **row},
        {"role": "user", "content": goal, "style": "task_aug", **row},
    ]
    # The recipe blends action and text samples by index; a few indices cover both.
    for index in range(12):
        sample = {
            "observation.images.top": torch.zeros(1, 3, 8, 8),
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            "action": torch.zeros(1, 4, 3),
            "task": [goal],
            "language_persistent": [language],
            "language_events": [[]],
            "timestamp": torch.tensor([0.5]),
            "index": torch.tensor([index]),
        }
        capture(preprocessor(sample))

    trained = set(rendered[2:])
    assert trained == {infer_text, f"{query_text} {subtask}<eos>\n"}
