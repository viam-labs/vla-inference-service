import asyncio
import logging
import threading
import time

import numpy as np
import pytest
from viam.proto.app.robot import ServiceConfig
from google.protobuf.struct_pb2 import Struct

from vla.policy import installer as ins
from vla.policy.config import PolicyConfig
from tests.policy.fake_backend import FakePolicyBackend
from vla.policy.service import VLAPolicy
from vla.wire import WireError, encode_image, encode_matrix, encode_vector, decode_matrix


def _config(attrs: dict) -> ServiceConfig:
    s = Struct()
    s.update(attrs)
    return ServiceConfig(name="p", api="rdk:service:generic", model="viam-labs:vla:policy",
                         attributes=s)


def _make_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_text("{}")
    return tmp_path


async def _ready_service(tmp_path, **backend_kwargs) -> VLAPolicy:
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(**backend_kwargs)
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()
    return svc


# ---------------------------------------------------------------------------
# Tests given in the plan (Task 7, Step 1)
# ---------------------------------------------------------------------------


def test_validate_returns_no_dependencies(tmp_path):
    required, optional = VLAPolicy.validate_config(_config({"model_path": str(tmp_path)}))
    assert required == []
    assert optional == []


def test_validate_rejects_missing_source():
    with pytest.raises(Exception, match="exactly one"):
        VLAPolicy.validate_config(_config({}))


async def test_reconfigure_returns_before_load_completes(tmp_path):
    """reconfigure must not block on a slow load, or viam-server can time out."""
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            if not release.wait(timeout=5):
                raise AssertionError("load was never released")
            super().load(*a, **k)

    svc._backend_factory = SlowBackend

    started = time.perf_counter()
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5, f"reconfigure blocked for {elapsed:.2f}s"
    assert (await svc.do_command({"command": "status"}))["state"] == "loading"

    release.set()
    await svc.await_ready()
    assert (await svc.do_command({"command": "status"}))["state"] == "ready"


async def test_infer_before_ready_errors(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    with pytest.raises(Exception, match="not ready"):
        await svc.do_command({"command": "infer", "images": {}, "state": [], "task": "t"})


async def test_status_reports_ready(tmp_path):
    svc = await _ready_service(tmp_path)
    assert (await svc.do_command({"command": "status"}))["state"] == "ready"


async def test_specs_shape(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    specs = await svc.do_command({"command": "specs"})
    assert specs["action_dim"] == 6
    assert specs["n_action_steps"] == 50
    assert specs["supports_rtc"] is True
    assert specs["relative_actions"] is False


async def test_infer_returns_both_action_arrays(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    out = await svc.do_command({
        "command": "infer",
        "images": {"observation.images.top": encode_image(img)},
        "state": encode_vector(np.zeros(6, dtype=np.float32)),
        "task": "pick up the block",
    })
    actions = decode_matrix(out["actions"])
    raw = decode_matrix(out["raw_actions"])
    assert actions.shape == (50, 6)
    assert raw.shape == (50, 6)
    assert not np.array_equal(actions, raw)
    assert out["compute_s"] >= 0


async def test_infer_passes_rtc_kwargs_to_backend(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=10)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    prefix = np.ones((3, 4), dtype=np.float32)
    await svc.do_command({
        "command": "infer",
        "images": {"observation.images.top": encode_image(img)},
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
        "task": "t",
        "rtc": {"inference_delay": 2, "prev_chunk_left_over": encode_matrix(prefix)},
    })
    assert svc._backend.last_rtc["inference_delay"] == 2
    np.testing.assert_array_equal(svc._backend.last_rtc["prev_chunk_left_over"], prefix)


async def test_unknown_command_errors(tmp_path):
    svc = await _ready_service(tmp_path)
    with pytest.raises(Exception, match="unknown command"):
        await svc.do_command({"command": "teleport"})


async def test_failed_load_surfaces_in_status(tmp_path):
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend   # reconfigure constructs the backend eagerly
    svc.reconfigure(_config({"model_path": str(tmp_path / "absent")}), {})
    await svc.await_ready(expect_failure=True)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "does not exist" in status["error"]


# ---------------------------------------------------------------------------
# Additional coverage per "standing test requirements" / Additional required
# work in the task description.
# ---------------------------------------------------------------------------


# --- 1. close() ---


async def test_close_cancels_in_flight_load_without_waiting_for_it(tmp_path):
    """close() must not hang until the underlying (uncancellable) thread finishes."""
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            if not release.wait(timeout=5):
                raise AssertionError("load was never released")
            super().load(*a, **k)

    svc._backend_factory = SlowBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})

    # Let the background thread actually start and block on release.wait().
    await asyncio.sleep(0.05)

    started = time.perf_counter()
    await asyncio.wait_for(svc.close(), timeout=1.0)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, f"close() blocked for {elapsed:.2f}s while a load was in flight"
    # close() must await the task's settlement, not just request cancellation
    # and return: a coroutine with no internal await runs to completion
    # without ever giving the event loop a chance to deliver the
    # CancelledError, so this would still be False if close() forgot to
    # await it.
    assert svc._load_task.done()

    release.set()  # let the orphaned thread finish so it doesn't leak into other tests


async def test_loads_of_different_services_never_overlap(tmp_path):
    """Load + warmup is serialized process-wide: transformers flips torch's
    global default dtype during from_pretrained, so two services loading at
    once (ACT next to a bf16 GR00T) would build one model in the other's dtype."""
    _make_checkpoint(tmp_path)
    inside = []
    overlaps = []

    class RecordingBackend(FakePolicyBackend):
        def load(self, *a, **k):
            inside.append(self)
            if len(inside) > 1:
                overlaps.append(len(inside))
            time.sleep(0.05)
            super().load(*a, **k)

        def predict_chunk(self, *a, **k):
            if len(inside) > 1:
                overlaps.append(len(inside))
            out = super().predict_chunk(*a, **k)
            if self.call_count == 2:  # default warmup_inferences
                inside.remove(self)
            return out

    svcs = [VLAPolicy(f"p{i}") for i in range(3)]
    for svc in svcs:
        svc._backend_factory = RecordingBackend
        svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await asyncio.gather(*(svc.await_ready() for svc in svcs))
    assert overlaps == []


async def test_inference_waits_while_another_service_loads(tmp_path):
    """A load flips torch's global default dtype, so a ready policy's inference must not run meanwhile."""
    ready = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    loading, release = threading.Event(), threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            loading.set()
            release.wait(timeout=5)
            super().load(*a, **k)

    other = VLAPolicy("other")
    other._backend_factory = SlowBackend
    other.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await asyncio.to_thread(loading.wait, 5)
    infer = asyncio.create_task(ready.do_command({
        "command": "infer",
        "images": {"observation.images.top": encode_image(np.zeros((224, 224, 3), dtype=np.uint8))},
        "state": encode_vector(np.zeros(6, dtype=np.float32)),
    }))
    await asyncio.sleep(0.1)
    assert not infer.done(), "inference ran during another service's load"
    release.set()
    await infer
    await other.await_ready()


async def test_waiting_for_another_load_does_not_count_toward_load_timeout(tmp_path):
    _make_checkpoint(tmp_path)

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            time.sleep(0.3)
            super().load(*a, **k)

    first, second = VLAPolicy("first"), VLAPolicy("second")
    first._backend_factory = SlowBackend
    second._backend_factory = FakePolicyBackend
    first.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await asyncio.sleep(0.05)  # first holds the turn
    second.reconfigure(_config({"model_path": str(tmp_path), "load_timeout_s": 0.2}), {})
    await asyncio.gather(first.await_ready(), second.await_ready())


async def test_close_after_ready_is_safe(tmp_path):
    svc = await _ready_service(tmp_path)
    await svc.close()  # must not raise


async def test_close_twice_is_safe(tmp_path):
    svc = await _ready_service(tmp_path)
    await svc.close()
    await svc.close()  # must not raise


async def test_close_before_any_reconfigure_is_safe():
    svc = VLAPolicy("p")
    await svc.close()  # no load task was ever created


# --- close() must actually release: refuse further service, drop the
# backend, and log loudly if a load was still running. Per the coordinator:
# viam-server's Python SDK reconfigures a resource by removing it and
# constructing a brand-new instance (remove-then-add), so close() sits on
# the critical path of *every* reconfigure, not just final shutdown -- an
# orphaned download thread here can wedge the REPLACEMENT resource on a
# filelock it still holds in the HF cache.


@pytest.mark.parametrize("command", ["status", "specs", "reset", "infer"])
async def test_do_command_refuses_after_close(tmp_path, command):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    await svc.close()
    with pytest.raises(Exception, match="closed"):
        await svc.do_command({
            "command": command,
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


async def test_do_command_works_normally_before_close(tmp_path):
    """Sanity check for the parametrized refusal test above: closing must be
    what causes the refusal, not some unrelated regression in do_command."""
    svc = await _ready_service(tmp_path)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "ready"


async def test_close_drops_backend_reference(tmp_path):
    """So a loaded torch model isn't kept alive (holding GPU memory) by a
    resource nothing can reach anymore."""
    svc = await _ready_service(tmp_path)
    assert svc._backend is not None
    await svc.close()
    assert svc._backend is None


async def test_close_logs_warning_when_load_still_running(tmp_path, caplog):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            release.wait(timeout=5)
            super().load(*a, **k)

    svc._backend_factory = SlowBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await asyncio.sleep(0.05)  # let the load genuinely be in flight

    with caplog.at_level(logging.WARNING, logger="vla.policy.service"):
        await svc.close()

    release.set()  # let the orphaned thread finish so it doesn't leak

    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("still be running" in m or "in progress" in m for m in warnings), warnings


async def test_close_does_not_warn_when_load_already_settled(tmp_path, caplog):
    svc = await _ready_service(tmp_path)
    with caplog.at_level(logging.WARNING, logger="vla.policy.service"):
        await svc.close()
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == []


async def test_reconfigure_while_loading_discards_stale_load_result(tmp_path):
    """End-to-end: a slow first load must not win over a faster second reconfigure."""
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()
    started = threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            started.set()
            if not release.wait(timeout=5):
                raise AssertionError("load was never released")
            super().load(*a, **k)

    svc._backend_factory = SlowBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})

    # Wait until the first load's background thread is actually blocked.
    for _ in range(200):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("first load never started")

    stale_backend = svc._backend

    svc._backend_factory = lambda: FakePolicyBackend(action_dim=9, n_action_steps=3)
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()

    specs = await svc.do_command({"command": "specs"})
    assert specs["action_dim"] == 9
    assert svc._backend is not stale_backend

    release.set()
    await asyncio.sleep(0.1)  # give the stale background thread a chance to finish

    status = await svc.do_command({"command": "status"})
    assert status["state"] == "ready"
    specs = await svc.do_command({"command": "specs"})
    assert specs["action_dim"] == 9
    assert svc._backend is not stale_backend


# --- 3. broad Exception path ---


async def test_load_raising_runtime_error_surfaces_as_internal_error(tmp_path):
    _make_checkpoint(tmp_path)

    class BoomBackend(FakePolicyBackend):
        def load(self, *a, **k):
            raise RuntimeError("boom")

    svc = VLAPolicy("p")
    svc._backend_factory = BoomBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready(expect_failure=True)

    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "internal error" in status["error"]
    assert "boom" in status["error"]


# --- 4. inference_delay coercion via as_int ---


async def test_infer_rtc_inference_delay_accepts_int_and_whole_float(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=10)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    for delay in (2, 2.0):
        out = await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(img)},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
            "rtc": {"inference_delay": delay},
        })
        assert out is not None
        assert svc._backend.last_rtc["inference_delay"] == 2


async def test_infer_rtc_inference_delay_rejects_fractional_value(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=10)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    with pytest.raises(Exception, match="inference_delay"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(img)},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
            "rtc": {"inference_delay": 2.5},
        })


# --- 5. concurrent infer calls ---


async def test_concurrent_infer_calls_are_all_well_formed(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=10)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Default warmup_inferences (2) already ran during load and bumped
    # call_count -- measure the delta caused by this test's own calls, not
    # the absolute count.
    baseline = svc._backend.call_count

    async def one():
        return await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(img)},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })

    n = 8
    results = await asyncio.gather(*(one() for _ in range(n)))
    for out in results:
        actions = decode_matrix(out["actions"])
        raw = decode_matrix(out["raw_actions"])
        assert actions.shape == (10, 4)
        assert raw.shape == (10, 4)
    assert svc._backend.call_count - baseline == n


# --- 6. specs/reset before ready must raise ---


async def test_specs_before_ready_errors(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    with pytest.raises(Exception, match="not ready"):
        await svc.do_command({"command": "specs"})


async def test_reset_before_ready_errors(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    with pytest.raises(Exception, match="not ready"):
        await svc.do_command({"command": "reset"})


# --- 7. warmup uses specs.state_dim ---


async def test_warmup_runs_configured_number_of_times(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(action_dim=4, n_action_steps=5, state_dim=7)
    svc.reconfigure(_config({"model_path": str(tmp_path), "warmup_inferences": 3}), {})
    await svc.await_ready()
    assert svc._backend.call_count == 3


async def test_warmup_zero_skips_warmup_entirely(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(action_dim=4, n_action_steps=5, state_dim=7)
    svc.reconfigure(_config({"model_path": str(tmp_path), "warmup_inferences": 0}), {})
    await svc.await_ready()
    assert svc._backend.call_count == 0


async def test_warmup_skips_gracefully_when_no_state_feature(tmp_path):
    _make_checkpoint(tmp_path)

    class NoStateBackend(FakePolicyBackend):
        def load(self, *a, **k):
            super().load(*a, **k)
            # Simulate a checkpoint with no observation.state feature: the
            # real backend would report state_dim == 0 in that case.
            object.__setattr__(self._specs, "state_dim", 0)

    svc = VLAPolicy("p")
    svc._backend_factory = lambda: NoStateBackend(action_dim=4, n_action_steps=5)
    svc.reconfigure(_config({"model_path": str(tmp_path), "warmup_inferences": 2}), {})
    await svc.await_ready()
    # Warmup must not crash trying to build a zero-length (or wrong) state
    # vector; it should skip gracefully, leaving call_count at 0.
    assert svc._backend.call_count == 0


# --- 8. multi-camera infer ---


async def test_infer_with_multiple_cameras_reaches_backend(tmp_path):
    _make_checkpoint(tmp_path)
    camera_keys = (
        "observation.images.top",
        "observation.images.wrist",
        "observation.images.side",
    )
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(
        action_dim=4, n_action_steps=5, camera_keys=camera_keys
    )
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()

    captured = {}
    real_predict = svc._backend.predict_chunk

    def spy(images, state, task, rtc_kwargs):
        captured.update(images)
        return real_predict(images, state, task, rtc_kwargs)

    svc._backend.predict_chunk = spy

    img = np.zeros((224, 224, 3), dtype=np.uint8)
    await svc.do_command({
        "command": "infer",
        "images": {k: encode_image(img) for k in camera_keys},
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
        "task": "t",
    })
    assert set(captured.keys()) == set(camera_keys)


# --- 9. malformed image payload names its camera ---


async def test_infer_malformed_image_names_the_failing_camera(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    good = encode_image(np.zeros((224, 224, 3), dtype=np.uint8))
    bad = {"encoding": "jpeg", "data": "not-valid-base64!!"}
    with pytest.raises(Exception, match="observation.images.bad"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": good, "observation.images.bad": bad},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


# ---------------------------------------------------------------------------
# Round 2: coordinator-requested hardening.
# ---------------------------------------------------------------------------


# --- 1. the to_thread boundary is the module's headline property and must
# be independently testable: mutating either call site to run synchronously
# on the loop must turn these red, not just "10s slower".


async def test_load_does_not_block_the_event_loop(tmp_path):
    """A slow backend.load() must run off the event loop (via to_thread).

    If _load ever called backend.load() directly on the loop, the entire
    process would freeze for the duration of the (real, OS-level) blocking
    call inside it, since asyncio's cooperative scheduling only progresses
    at await points -- starving even a trivial concurrent coroutine.
    """
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()

    class SlowBackend(FakePolicyBackend):
        def load(self, *a, **k):
            release.wait(timeout=1.0)
            super().load(*a, **k)

    svc._backend_factory = SlowBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    await asyncio.sleep(0.2)
    ticker_task.cancel()
    try:
        await ticker_task
    except asyncio.CancelledError:
        pass

    release.set()
    await svc.await_ready()

    assert ticks > 100, (
        f"event loop only ticked {ticks} times in 0.2s while a slow load "
        "was in flight -- backend.load() is likely running on the loop "
        "instead of via asyncio.to_thread"
    )


async def test_infer_does_not_block_the_event_loop(tmp_path):
    """predict_chunk must run off the event loop (via asyncio.to_thread).

    At the real target's ~100ms-per-forward-pass GPU latency and a 10 Hz
    control loop, calling it directly on the loop would stall every other
    DoCommand and health check for the duration of each inference.
    """
    _make_checkpoint(tmp_path)
    release = threading.Event()

    class SlowInferBackend(FakePolicyBackend):
        def predict_chunk(self, *a, **k):
            release.wait(timeout=1.0)
            return super().predict_chunk(*a, **k)

    svc = VLAPolicy("p")
    svc._backend_factory = lambda: SlowInferBackend(action_dim=4, n_action_steps=5)
    svc.reconfigure(_config({"model_path": str(tmp_path), "warmup_inferences": 0}), {})
    await svc.await_ready()

    img = np.zeros((224, 224, 3), dtype=np.uint8)
    infer_task = asyncio.create_task(svc.do_command({
        "command": "infer",
        "images": {"observation.images.top": encode_image(img)},
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
        "task": "t",
    }))

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    await asyncio.sleep(0.2)
    ticker_task.cancel()
    try:
        await ticker_task
    except asyncio.CancelledError:
        pass

    release.set()
    await infer_task

    assert ticks > 100, (
        f"event loop only ticked {ticks} times in 0.2s while a slow infer "
        "was in flight -- predict_chunk is likely running on the loop "
        "instead of via asyncio.to_thread"
    )


async def test_image_decode_does_not_block_the_event_loop(tmp_path, monkeypatch):
    # The policy shares the controller's event loop (one module process), so
    # an inline decode stalls control ticks. A blocking sleep stands in for a
    # JPEG decode; it releases the GIL as PIL does.
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=5)

    def slow_decode(payload):
        time.sleep(0.05)
        return np.zeros((224, 224, 3), dtype=np.uint8)

    monkeypatch.setattr("vla.policy.service.decode_image", slow_decode)

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.001)

    beat = asyncio.create_task(heartbeat())
    await asyncio.sleep(0)
    try:
        await svc.do_command(_infer_cmd())
    finally:
        beat.cancel()
        try:
            await beat
        except asyncio.CancelledError:
            pass

    assert ticks > 20, (
        f"only {ticks} heartbeats ran during a 50ms decode: the policy's image "
        "decode is blocking the event loop it shares with the controller"
    )


# --- 3. non-dict payloads must raise WireError naming the field, not a bare
# AttributeError/TypeError escaping from a builtin (standing requirement 5).


async def test_infer_rejects_non_dict_images_field(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="images"):
        await svc.do_command({
            "command": "infer",
            "images": ["not", "a", "dict"],
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


async def test_infer_rejects_non_dict_image_payload_naming_the_camera(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="observation.images.top"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": "oops"},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


async def test_infer_rejects_non_dict_state_field(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="state"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": [0.0, 0.0, 0.0, 0.0],  # bare list, not {"values": [...]}
            "task": "t",
        })


async def test_infer_rejects_non_dict_truthy_rtc(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="rtc"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
            "rtc": "yes",
        })


# --- 4. warmup must operate on the backend captured at dispatch time, not
# self._backend -- which a concurrent reconfigure can swap out from under a
# still-running worker thread. This races in the thread, not on the loop,
# so neither cancellation nor the generation counter helps.


def test_warmup_once_operates_on_the_given_backend_not_self_backend():
    svc = VLAPolicy("p")
    decoy = FakePolicyBackend(action_dim=4, n_action_steps=5)
    decoy.load("/whatever", device="cpu", dtype="float32", rtc=None)
    svc._backend = decoy  # simulate self._backend already swapped by a newer reconfigure

    target = FakePolicyBackend(action_dim=4, n_action_steps=5)
    target.load("/whatever", device="cpu", dtype="float32", rtc=None)

    svc._warmup_once(target)

    assert target.call_count == 1
    assert decoy.call_count == 0


async def test_load_warmup_uses_backend_captured_at_dispatch(tmp_path):
    """End-to-end: a load's own warmup must never touch a backend swapped
    into self._backend after that load's backend.load() call started."""
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    reached_warmup = threading.Event()
    release = threading.Event()

    class PausesBeforeWarmupBackend(FakePolicyBackend):
        def load(self, *a, **k):
            super().load(*a, **k)
            reached_warmup.set()
            release.wait(timeout=5)

    first_backend_holder = {}

    def factory():
        b = PausesBeforeWarmupBackend(action_dim=4, n_action_steps=5, state_dim=4)
        first_backend_holder["backend"] = b
        return b

    svc._backend_factory = factory
    svc.reconfigure(_config({"model_path": str(tmp_path), "warmup_inferences": 1}), {})

    for _ in range(500):
        if reached_warmup.is_set():
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("first load never reached its post-load pause")

    first_backend = first_backend_holder["backend"]

    # Simulate a concurrent reconfigure swapping self._backend to a new
    # instance while the first load's warmup is about to run in its worker
    # thread -- without going through reconfigure() itself, which would
    # cancel the in-flight task and confuse the scenario being tested.
    second_backend = FakePolicyBackend(action_dim=9, n_action_steps=3, state_dim=9)
    svc._backend = second_backend

    release.set()
    await asyncio.sleep(0.2)  # let the (still generation-1) warmup actually run

    assert first_backend.call_count == 1, "warmup must run against the backend that was loading"
    assert second_backend.call_count == 0, "warmup must not touch a backend swapped in afterward"

    await svc.await_ready()


# --- 5. a bounded overall load timeout is the last remaining route to a
# permanent "loading": every exception path is covered, but a hung download
# just sits there with nothing to distinguish "downloading 40GB" from
# "wedged".


async def test_load_timeout_transitions_to_failed(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    release = threading.Event()

    class HangingBackend(FakePolicyBackend):
        def load(self, *a, **k):
            release.wait(timeout=5)  # far longer than the configured load_timeout_s
            super().load(*a, **k)

    svc._backend_factory = HangingBackend
    svc.reconfigure(_config({"model_path": str(tmp_path), "load_timeout_s": 0.05}), {})
    await svc.await_ready(expect_failure=True)

    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "timed out" in status["error"]
    assert "0.05" in status["error"]

    release.set()  # let the orphaned thread finish so it doesn't leak


async def test_load_completes_within_generous_timeout(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    svc.reconfigure(_config({"model_path": str(tmp_path), "load_timeout_s": 5.0}), {})
    await svc.await_ready()
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "ready"


# --- minors ---


async def test_infer_rtc_inference_delay_rejects_negative(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="inference_delay"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
            "rtc": {"inference_delay": -5},
        })


async def test_infer_rtc_prev_chunk_without_inference_delay_errors(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    prefix = np.ones((3, 4), dtype=np.float32)
    with pytest.raises(Exception, match="inference_delay"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
            "rtc": {"prev_chunk_left_over": encode_matrix(prefix)},
        })


async def test_infer_refuses_an_rtc_prefix_for_a_relative_action_checkpoint(tmp_path):
    """The prefix reaches the policy even with `rtc.enabled` off."""
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5, relative_actions=True)
    request = {
        "command": "infer",
        "images": {"observation.images.top": encode_image(
            np.zeros((224, 224, 3), dtype=np.uint8)
        )},
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
        "task": "t",
    }
    calls = svc._backend.call_count
    prefix = encode_matrix(np.ones((3, 4), dtype=np.float32))
    with pytest.raises(WireError, match="relative-action"):
        await svc.do_command(
            {**request, "rtc": {"inference_delay": 2, "prev_chunk_left_over": prefix}}
        )
    assert svc._backend.call_count == calls
    # Without a prefix there is nothing in the wrong frame.
    await svc.do_command(request)
    await svc.do_command({**request, "rtc": {"inference_delay": 2}})
    # An empty leftover is no prefix at all.
    await svc.do_command(
        {**request, "rtc": {"inference_delay": 2, "prev_chunk_left_over": {"rows": []}}}
    )
    assert svc._backend.call_count == calls + 3


async def test_infer_rejects_state_length_mismatch(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="state_dim"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(7, dtype=np.float32)),  # backend expects 4
            "task": "t",
        })


async def test_infer_rejects_unexpected_image_keys(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="image_feature_keys"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.wrong_key": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


# ---------------------------------------------------------------------------
# unused_image_features: the checkpoint-declares-more-than-it-consumes case
# (PolicyConfig.unused_image_features / the smolvla_base inheritance).
# ---------------------------------------------------------------------------


async def test_specs_reports_reduced_and_declared_image_feature_keys(tmp_path):
    _make_checkpoint(tmp_path)
    camera_keys = (
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    )
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(
        action_dim=4, n_action_steps=5, camera_keys=camera_keys
    )
    svc.reconfigure(
        _config({
            "model_path": str(tmp_path),
            "unused_image_features": ["observation.images.camera3"],
        }),
        {},
    )
    await svc.await_ready()

    specs = await svc.do_command({"command": "specs"})
    assert specs["image_feature_keys"] == [
        "observation.images.camera1",
        "observation.images.camera2",
    ]
    assert specs["declared_image_feature_keys"] == list(camera_keys)


async def test_infer_accepts_reduced_set_and_rejects_declared_set_as_extra(tmp_path):
    _make_checkpoint(tmp_path)
    camera_keys = (
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    )
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(
        action_dim=4, n_action_steps=5, camera_keys=camera_keys
    )
    svc.reconfigure(
        _config({
            "model_path": str(tmp_path),
            "unused_image_features": ["observation.images.camera3"],
        }),
        {},
    )
    await svc.await_ready()

    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Exactly the reduced set (image_feature_keys) is accepted.
    await svc.do_command({
        "command": "infer",
        "images": {
            "observation.images.camera1": encode_image(img),
            "observation.images.camera2": encode_image(img),
        },
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
        "task": "t",
    })

    # The full declared set -- including the checkpoint-only camera3 -- is
    # rejected: camera3 shows up as `extra`, exactly the case
    # unused_image_features exists to make unsatisfiable (there is no
    # harmless value to feed that slot; see the config field's docstring).
    with pytest.raises(Exception, match="extra"):
        await svc.do_command({
            "command": "infer",
            "images": {k: encode_image(img) for k in camera_keys},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": "t",
        })


async def test_unused_image_features_unknown_key_fails_load(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(
        camera_keys=("observation.images.top",)
    )
    svc.reconfigure(
        _config({
            "model_path": str(tmp_path),
            "unused_image_features": ["observation.images.nonexistent"],
        }),
        {},
    )
    await svc.await_ready(expect_failure=True)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "observation.images.nonexistent" in status["error"]


async def test_unused_image_features_listing_every_camera_fails_load(tmp_path):
    _make_checkpoint(tmp_path)
    camera_keys = ("observation.images.camera1", "observation.images.camera2")
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(camera_keys=camera_keys)
    svc.reconfigure(
        _config({
            "model_path": str(tmp_path),
            "unused_image_features": list(camera_keys),
        }),
        {},
    )
    await svc.await_ready(expect_failure=True)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "every image feature" in status["error"]


async def test_infer_rejects_non_string_task(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    with pytest.raises(Exception, match="task"):
        await svc.do_command({
            "command": "infer",
            "images": {"observation.images.top": encode_image(
                np.zeros((224, 224, 3), dtype=np.uint8)
            )},
            "state": encode_vector(np.zeros(4, dtype=np.float32)),
            "task": 12345,
        })


async def test_infer_accepts_missing_task_defaults_to_empty_string(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=4, n_action_steps=5)
    out = await svc.do_command({
        "command": "infer",
        "images": {"observation.images.top": encode_image(
            np.zeros((224, 224, 3), dtype=np.uint8)
        )},
        "state": encode_vector(np.zeros(4, dtype=np.float32)),
    })
    assert out is not None


def _infer_cmd(**extra):
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    return {
        "command": "infer",
        "images": {"observation.images.top": encode_image(img)},
        "state": encode_vector(np.zeros(6, dtype=np.float32)),
        "task": "t",
        **extra,
    }


async def test_infer_reports_compute_and_server_time_and_echoes_seq(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    # t_obs is sent on purpose: the service must tolerate it, not use it.
    out = await svc.do_command(_infer_cmd(seq=7, t_obs=123.0))
    assert out["seq"] == 7
    assert 0 <= out["compute_s"] <= out["server_s"]
    assert "latency_s" not in out


async def test_infer_without_seq_still_answers(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    out = await svc.do_command(_infer_cmd())
    assert "seq" not in out


async def test_concurrent_infers_never_overlap_in_predict_chunk(tmp_path):
    active = 0
    peak = 0
    guard = threading.Lock()

    class OverlapBackend(FakePolicyBackend):
        def predict_chunk(self, *a, **k):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with guard:
                active -= 1
            return super().predict_chunk(*a, **k)

    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: OverlapBackend(action_dim=6, n_action_steps=50)
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()
    await asyncio.gather(*(svc.do_command(_infer_cmd()) for _ in range(3)))
    assert peak == 1


async def test_load_runs_installer_before_backend_load(tmp_path, monkeypatch):
    calls = []

    async def fake_install(checkpoint_dir, **_):
        calls.append(("install", checkpoint_dir))

    class RecordingBackend(FakePolicyBackend):
        def load(self, checkpoint_dir, **kwargs):
            calls.append(("load", checkpoint_dir))
            super().load(checkpoint_dir, **kwargs)

    monkeypatch.setattr("vla.policy.service.ensure_installed_for_checkpoint", fake_install)
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = RecordingBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()
    assert [c[0] for c in calls] == ["install", "load"]
    assert calls[0][1] == calls[1][1]
    assert (await svc.do_command({"command": "status"}))["state"] == "ready"


async def test_install_failure_surfaces_in_status(tmp_path, monkeypatch):
    async def failing(checkpoint_dir, **_):
        raise ins.InstallError("`uv pip install` failed (exit 2):\nno space left")

    monkeypatch.setattr("vla.policy.service.ensure_installed_for_checkpoint", failing)
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready(expect_failure=True)
    status = await svc.do_command({"command": "status"})
    assert status["state"] == "failed"
    assert "no space left" in status["error"]


async def test_close_during_install_cancels_it(tmp_path, monkeypatch):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def slow_install(checkpoint_dir, **_):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr("vla.policy.service.ensure_installed_for_checkpoint", slow_install)
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = FakePolicyBackend
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await asyncio.wait_for(started.wait(), 5)
    await svc.close()
    assert cancelled.is_set()


async def test_each_policy_runs_backend_work_on_its_own_thread(tmp_path):
    """Load, warmup and every predict_chunk run on one thread per service.

    torch keeps per-thread GPU state (cuDNN/cuBLAS handles); the first forward
    pass on a fresh thread costs ~1 s extra. A shared pool hands each call an
    arbitrary thread, so real inferences paid that cost at random.
    """
    _make_checkpoint(tmp_path)

    def make_backend(threads):
        class ThreadRecordingBackend(FakePolicyBackend):
            def load(self, *a, **k):
                threads.append(("load", threading.get_ident()))
                super().load(*a, **k)

            def predict_chunk(self, *a, **k):
                threads.append(("predict", threading.get_ident()))
                return super().predict_chunk(*a, **k)

        return lambda: ThreadRecordingBackend(action_dim=6, n_action_steps=5, camera_keys=cams)

    cams = ("observation.images.top", "observation.images.wrist")
    per_service, svcs = [], []
    for name in ("a", "b"):
        threads: list = []
        svc = VLAPolicy(name)
        svc._backend_factory = make_backend(threads)
        svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
        await svc.await_ready()
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        for _ in range(4):
            await svc.do_command({
                "command": "infer",
                "images": {c: encode_image(img) for c in cams},
                "state": encode_vector(np.zeros(6, dtype=np.float32)),
            })
        svcs.append(svc)
        kinds = [k for k, _ in threads]
        assert kinds[0] == "load" and kinds.count("predict") == 2 + 4  # 2 warmups
        assert len({t for _, t in threads}) == 1, threads
        per_service.append(threads[0][1])

    # Both still open: a closed service's thread exits and its ident can be reused.
    assert per_service[0] != per_service[1]
    for svc in svcs:
        await svc.close()


async def test_an_infer_queued_behind_close_does_not_run_on_the_default_pool(tmp_path):
    svc = await _ready_service(tmp_path, action_dim=6, n_action_steps=50)
    cmd = {
        "command": "infer",
        "images": {"observation.images.top": encode_image(np.zeros((224, 224, 3), dtype=np.uint8))},
        "state": encode_vector(np.zeros(6, dtype=np.float32)),
    }
    async with svc._infer_lock:
        queued = asyncio.create_task(svc.do_command(cmd))
        await asyncio.sleep(0.05)
        await svc.close()
    with pytest.raises(Exception, match="closed"):
        await queued


# ---------------------------------------------------------------------------
# next_subtask: text generation from the same observation `infer` takes.
# ---------------------------------------------------------------------------


def _subtask_cmd(**extra):
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    return {
        "command": "next_subtask",
        "images": {"observation.images.top": encode_image(img)},
        "state": encode_vector(np.arange(6, dtype=np.float32)),
        "goal": "tidy the table",
        **extra,
    }


async def test_next_subtask_returns_the_generated_text(tmp_path):
    svc = await _ready_service(tmp_path, subtasks=["pick up the cup", "place the cup"])
    out = await svc.do_command(_subtask_cmd())
    assert set(out) == {"text", "compute_s", "server_s"}
    assert out["text"] == "pick up the cup"
    assert 0 <= out["compute_s"] <= out["server_s"]
    assert (await svc.do_command(_subtask_cmd()))["text"] == "place the cup"
    assert (await svc.do_command(_subtask_cmd()))["text"] == "place the cup"
    assert svc._backend.last_goal == "tidy the table"
    images, state = svc._backend.last_obs
    assert images["observation.images.top"].shape == (224, 224, 3)
    np.testing.assert_array_equal(state, np.arange(6, dtype=np.float32))


@pytest.mark.parametrize("goal", ["", "   ", 3, None])
async def test_next_subtask_rejects_an_empty_or_non_string_goal(tmp_path, goal):
    svc = await _ready_service(tmp_path, subtasks=["x"])
    with pytest.raises(WireError, match="'goal' must be a non-empty string"):
        await svc.do_command(_subtask_cmd(goal=goal))


async def test_next_subtask_rejects_wrong_camera_keys_like_infer(tmp_path):
    svc = await _ready_service(tmp_path, subtasks=["x"])
    images = {"observation.images.wrist": encode_image(np.zeros((8, 8, 3), dtype=np.uint8))}
    errors = []
    for cmd in (_infer_cmd(images=images), _subtask_cmd(images=images)):
        with pytest.raises(WireError) as exc:
            await svc.do_command(cmd)
        errors.append(str(exc.value))
    assert errors[0] == errors[1]
    assert "image_feature_keys" in errors[0]


async def test_next_subtask_is_refused_by_a_policy_that_cannot_generate(tmp_path):
    svc = await _ready_service(tmp_path)
    assert (await svc.do_command({"command": "specs"}))["supports_subtasks"] is False
    with pytest.raises(RuntimeError, match="cannot generate subtasks"):
        await svc.do_command(_subtask_cmd())


async def test_next_subtask_refuses_blank_generated_text(tmp_path):
    svc = await _ready_service(tmp_path, subtasks=["  \n"])
    with pytest.raises(RuntimeError, match="empty subtask"):
        await svc.do_command(_subtask_cmd())


async def test_next_subtask_before_ready_errors(tmp_path):
    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: FakePolicyBackend(subtasks=["x"])
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    with pytest.raises(RuntimeError, match="not ready"):
        await svc.do_command(_subtask_cmd())
    await svc.await_ready()


async def test_next_subtask_and_infer_never_overlap(tmp_path):
    active = 0
    peak = 0
    guard = threading.Lock()
    threads = set()

    def busy():
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
            threads.add(threading.get_ident())
        time.sleep(0.05)
        with guard:
            active -= 1

    class OverlapBackend(FakePolicyBackend):
        def predict_chunk(self, *a, **k):
            busy()
            return super().predict_chunk(*a, **k)

        def generate_subtask(self, *a, **k):
            busy()
            return super().generate_subtask(*a, **k)

    _make_checkpoint(tmp_path)
    svc = VLAPolicy("p")
    svc._backend_factory = lambda: OverlapBackend(subtasks=["x"])
    svc.reconfigure(_config({"model_path": str(tmp_path)}), {})
    await svc.await_ready()
    await asyncio.gather(
        svc.do_command(_infer_cmd()), svc.do_command(_subtask_cmd()), svc.do_command(_infer_cmd())
    )
    assert peak == 1
    assert len(threads) == 1
