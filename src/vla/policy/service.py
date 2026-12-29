"""viam-labs:vla:policy — pure VLA inference over a LeRobot checkpoint."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
import weakref
from typing import Any, Callable, ClassVar, Mapping, Self, Sequence

import numpy as np
from viam.proto.app.robot import ServiceConfig
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import struct_to_dict

from ..config_util import VLAError, as_int
from ..wire import WireError, decode_image, decode_matrix, decode_vector, encode_matrix
from .config import PolicyConfig
from .installer import ensure_installed_for_checkpoint
from .lerobot_backend import LeRobotBackend
from .resolver import resolve_checkpoint

LOGGER = logging.getLogger(__name__)

# One checkpoint load (+ warmup) or inference at a time per process. transformers'
# from_pretrained(dtype=...) flips torch's process-global default dtype for the
# duration of the load, so anything else running torch meanwhile -- another load
# (ACT next to a bf16 GR00T) or another policy's inference -- builds tensors in the
# wrong dtype. A threading.Lock taken inside the worker thread, not an asyncio.Lock
# around the await: a cancelled load's thread keeps running, and the lock must stay
# held until that thread really finishes.
# ponytail: one lock for loads and inferences; policies on one device rarely gain
# from overlapping, a readers-writer lock if two controllers ever need to.
_LOAD_LOCK = threading.Lock()

# Loads queue here for their turn before their load_timeout_s starts, so waiting
# behind another policy's load never times one out. Per event loop: an
# asyncio.Lock binds to the first loop that waits on it.
_LOAD_QUEUES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _load_queue() -> asyncio.Lock:
    return _LOAD_QUEUES.setdefault(asyncio.get_running_loop(), asyncio.Lock())


def _locked(call: Callable[..., Any], *args: Any) -> Any:
    with _LOAD_LOCK:
        return call(*args)


def _require_dict(value: Any, field_name: str) -> dict[str, Any]:
    """Type-check a DoCommand sub-payload before handing it to wire.py.

    wire.py's decode_* helpers assume a dict and call `.get()` on it
    immediately; a caller (including a hand-written DoCommand) that sends a
    bare list or string instead gets a raw AttributeError that escapes this
    module's own WireError contract. Catching the shape mismatch here keeps
    every error on this boundary a WireError that names the offending field.
    """
    if not isinstance(value, dict):
        raise WireError(f"{field_name} must be an object, got {type(value).__name__}")
    return value


def _check_history_len(items: list, n_obs: int, what: str) -> None:
    if len(items) != n_obs:
        raise WireError(
            f"'{what}' list has {len(items)} observation(s), expected {n_obs} "
            "(specs.n_obs_steps), oldest first"
        )


class VLAPolicy(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "vla"), "policy")

    def __init__(self, name: str):
        super().__init__(name)
        self._cfg: PolicyConfig | None = None
        # `Any`, not `LeRobotBackend`: tests inject a duck-typed fake here.
        self._backend: Any = None
        self._backend_factory: Callable[[], Any] = LeRobotBackend
        self._state = "idle"
        self._error: str | None = None
        self._load_task: asyncio.Task | None = None
        self._closed = False
        # All backend work (load, warmup, predict_chunk) runs on this one
        # thread. torch keeps per-thread GPU state (cuDNN/cuBLAS handles), so
        # the first forward pass on a thread that never ran this model costs
        # ~1 s of extra CPU; the shared default pool would pay that at random
        # on real inferences. Created in reconfigure, shut down in close.
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        # Queues requests on the event loop rather than in the executor, so
        # server_s - compute_s still measures the wait.
        self._infer_lock = asyncio.Lock()

    @classmethod
    def new(cls, config: ServiceConfig, dependencies: Mapping[Any, ResourceBase]) -> Self:
        svc = cls(config.name)
        svc.reconfigure(config, dependencies)
        return svc

    @classmethod
    def validate_config(cls, config: ServiceConfig) -> tuple[Sequence[str], Sequence[str]]:
        PolicyConfig.parse(struct_to_dict(config.attributes))
        return [], []

    def reconfigure(self, config: ServiceConfig, dependencies) -> None:
        """Store config and kick off loading in the background.

        Loading must not block: a multi-GB hub download here would stall the
        module's reconfigure loop and can trip viam-server timeouts.
        """
        self._cfg = PolicyConfig.parse(struct_to_dict(config.attributes))
        self._state = "loading"
        self._error = None
        self._closed = False
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"vla-policy-{self.name}"
            )
        backend = self._backend_factory()
        self._backend = backend
        if self._load_task and not self._load_task.done():
            self._load_task.cancel()
        self._load_task = asyncio.create_task(self._load(backend))

    async def _load(self, backend: Any) -> None:
        """Resolve, load, and warm up `backend` -- captured at dispatch time.

        `backend` is passed explicitly rather than read from `self._backend`
        so that if a later reconfigure() swaps `self._backend` out from
        under this still-running background task, this load keeps operating
        on the instance it was actually given. The task itself is cancelled
        by that reconfigure, so a stale load never writes state.
        """
        cfg = self._cfg
        assert cfg is not None
        try:
            checkpoint = await asyncio.wait_for(self._resolve(cfg), timeout=cfg.load_timeout_s)
            queue = _load_queue()
            if queue.locked():
                LOGGER.info("waiting for another policy's load to finish")
            async with queue:
                # Set once this task stops waiting (cancel, close, load_timeout_s), so a
                # thread still queued on _LOAD_LOCK skips a load nobody will use.
                abandoned = threading.Event()
                try:
                    await asyncio.wait_for(
                        asyncio.get_running_loop().run_in_executor(
                            self._executor, self._load_and_warmup, backend, checkpoint, cfg, abandoned
                        ),
                        timeout=cfg.load_timeout_s,
                    )
                finally:
                    abandoned.set()
            self._state = "ready"
            LOGGER.info("policy ready: %s", backend.specs)
        except asyncio.TimeoutError:
            # The last remaining route to a permanent "loading": every other
            # path below reports failure eventually, but a hung download or
            # deserialize just sits there with nothing to tell an operator
            # "downloading 40GB" from "wedged". This does NOT stop the
            # underlying thread (see close()'s docstring for why it can't);
            # it only stops us from waiting on it forever.
            self._state = "failed"
            self._error = f"load timed out after {cfg.load_timeout_s}s (load_timeout_s)"
            LOGGER.error("policy load timed out after %ss", cfg.load_timeout_s)
        except VLAError as exc:
            # Expected failures: bad config, unresolvable checkpoint, malformed
            # payload. The message is meant for an operator reading `status`.
            self._state = "failed"
            self._error = str(exc)
            LOGGER.error("policy load failed: %s", exc)
        except Exception as exc:  # noqa: BLE001
            # Everything else — torch OOM, a CUDA error, or a genuine bug in
            # this module. It must still land in `status`: this runs in a
            # background task, so letting it propagate would leave state stuck
            # on "loading" forever with the traceback swallowed by asyncio.
            self._state = "failed"
            self._error = f"internal error ({type(exc).__name__}): {exc}"
            LOGGER.exception("policy load failed with an unexpected error")

    async def _resolve(self, cfg: PolicyConfig) -> Any:
        """Download and install: bounded by `cfg.load_timeout_s`, in parallel with other services."""
        checkpoint = await asyncio.to_thread(resolve_checkpoint, cfg)
        # Torch, LeRobot and this checkpoint type's extras, on first load only.
        # Awaited directly, not via to_thread: cancelling this task (reconfigure,
        # close, load_timeout_s) must reach the uv subprocess.
        await ensure_installed_for_checkpoint(checkpoint)
        return checkpoint

    def _load_and_warmup(
        self, backend: Any, checkpoint: Any, cfg: PolicyConfig, abandoned: threading.Event
    ) -> None:
        with _LOAD_LOCK:
            if abandoned.is_set():
                return
            backend.load(
                checkpoint,
                device=cfg.device,
                dtype=cfg.dtype,
                rtc=cfg.rtc if cfg.rtc.enabled else None,
                unused_image_features=frozenset(cfg.unused_image_features),
                num_steps=cfg.num_steps,
            )
            for _ in range(cfg.warmup_inferences):
                if abandoned.is_set():
                    return
                self._warmup_once(backend)

    def _warmup_once(self, backend: Any) -> None:
        """Run one throwaway inference so the first real call is not an outlier.

        Takes `backend` explicitly for the same reason `_load` does -- see
        its docstring.
        """
        specs = backend.specs
        if specs is None:
            return
        images = {}
        for key in specs.image_feature_keys:
            c, h, w = specs.input_features[key]
            images[key] = np.zeros((int(h), int(w), int(c)), dtype=np.uint8)
        # Skip rather than build a bogus zero-length state vector: not every
        # checkpoint declares an observation.state feature, and warmup runs
        # inside _load, so raising here would fail the entire policy.
        if not specs.state_dim:
            LOGGER.warning("no state feature declared; skipping warmup")
            return
        state = np.zeros(int(specs.state_dim), dtype=np.float32)
        if specs.n_obs_steps > 1:
            images = {k: [v] * specs.n_obs_steps for k, v in images.items()}
            state = [state] * specs.n_obs_steps
        backend.predict_chunk(images, state, "warmup", None)

    async def await_ready(self, *, expect_failure: bool = False) -> None:
        """Test helper: wait for the background load to settle."""
        if self._load_task:
            await self._load_task
        if not expect_failure and self._state != "ready":
            raise RuntimeError(f"policy failed to load: {self._error}")

    async def close(self) -> None:
        """Release this resource so a replacement can safely take its place.

        viam-server's Python SDK reconfigures a resource by removing it and
        constructing a brand-new instance (module.py's reconfigure_resource
        is remove-then-add) -- it never calls reconfigure() twice on the
        same live object. That means close() sits on the critical path of
        *every* reconfigure, not just final shutdown: if this leaves an
        orphaned checkpoint download running, the replacement instance
        viam-server constructs immediately afterward can try to download the
        same repo and block on a filelock the orphan still holds in the
        Hugging Face cache -- surfacing as the REPLACEMENT looking
        permanently wedged on "loading" for reasons nothing in its own log
        explains. Separately, asyncio.run's teardown joins the default
        executor's threads, so an orphan can block interpreter exit until
        viam-server's SIGTERM hits.

        We cannot interrupt the worker threads: resolve_checkpoint() runs in
        asyncio.to_thread and backend.load() on this policy's executor (the
        policy install between them is awaited directly and IS cancelled
        here), and neither has a
        cancellation hook once the call has actually started -- cancelling
        the task here only abandons our own await on it. What we CAN do:
        stop serving requests immediately, drop the backend reference so a
        loaded torch model isn't kept alive (holding GPU memory) by a
        resource nothing can reach anymore, and log loudly and specifically
        when a load was still running at close time, so the
        wedged-replacement failure mode above is diagnosable from this
        resource's own log instead of a silent hang.
        """
        self._closed = True
        task = self._load_task
        still_loading = task is not None and not task.done()
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001
                # _load already handles its own exceptions internally; this
                # is defense in depth so close() itself never raises.
                LOGGER.exception("load task raised while closing")
        if still_loading:
            LOGGER.warning(
                "close() called for %r while a load was still in progress; "
                "cancelling only abandons this resource's own await -- a "
                "pending policy install is cancelled, but a checkpoint "
                "download/deserialize thread cannot be interrupted and may still be running to completion in "
                "the background. If viam-server immediately constructs a "
                "replacement resource for this config (its normal "
                "remove-then-add reconfigure), that replacement may block "
                "indefinitely on a filelock the orphaned thread still holds "
                "in the checkpoint cache, appearing wedged on state=loading "
                "for reasons nothing in ITS OWN log will explain.",
                self.name,
            )
        self._backend = None
        if self._executor is not None:
            # wait=False: an abandoned load still running on it must not hang close.
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def do_command(self, command: Mapping[str, Any], *, timeout=None, **kwargs) -> Mapping[str, Any]:
        if self._closed:
            raise RuntimeError(f"policy {self.name!r} is closed")
        name = command.get("command")
        if name == "status":
            return {"state": self._state, "error": self._error or ""}
        if name == "specs":
            self._require_ready()
            return self._backend.specs.to_dict()
        if name == "reset":
            self._require_ready()
            self._backend.reset()
            return {"ok": True}
        if name == "infer":
            return await self._infer(command)
        if name == "next_subtask":
            return await self._next_subtask(command)
        raise ValueError(f"unknown command {name!r}")

    def _require_ready(self) -> None:
        if self._state != "ready":
            raise RuntimeError(f"policy not ready (state={self._state}, error={self._error})")

    async def _decode_observation(self, command: Mapping[str, Any], specs: Any) -> tuple[Any, Any]:
        """`images` and `state` of a command, decoded and checked against `specs`."""
        images_raw = command.get("images")
        if images_raw is None:
            images_raw = {}
        images_raw = _require_dict(images_raw, "images")

        # Wrap per-camera: a bare WireError from decode_image says the payload
        # was malformed but not which feed produced it, and a robot log needs
        # to name the camera. With several bad feeds, the one named is
        # whichever fails first.
        # A value is one image payload, or a list of them (oldest first) for a
        # policy that takes observation history (n_obs_steps > 1).
        n_obs = specs.n_obs_steps if specs is not None else 1
        payloads = {}
        for key, payload in images_raw.items():
            try:
                if isinstance(payload, list):
                    _check_history_len(payload, n_obs, "images")
                    payloads[key] = [_require_dict(p, "image payload") for p in payload]
                else:
                    payloads[key] = _require_dict(payload, "image payload")
            except WireError as exc:
                raise WireError(f"{key}: {exc}") from exc

        # Off the event loop, one thread per camera: this process's loop also
        # drives the controller's ticks, and a JPEG decode is CPU-bound. PIL
        # releases the GIL in its decode path, so the cameras largely decode
        # in parallel.
        async def decode(key: str, payload: Any) -> Any:
            try:
                if isinstance(payload, list):
                    frames = list(
                        await asyncio.gather(
                            *(asyncio.to_thread(decode_image, p) for p in payload)
                        )
                    )
                    shapes = {f.shape for f in frames}
                    if len(shapes) > 1:
                        raise WireError(
                            f"history frames differ in shape: {sorted(shapes)}"
                        )
                    return frames
                return await asyncio.to_thread(decode_image, payload)
            except WireError as exc:
                raise WireError(f"{key}: {exc}") from exc

        decoded = await asyncio.gather(*(decode(k, p) for k, p in payloads.items()))
        images = dict(zip(payloads, decoded))

        if specs is not None:
            expected_keys = set(specs.image_feature_keys)
            provided_keys = set(images.keys())
            if expected_keys != provided_keys:
                missing = sorted(expected_keys - provided_keys)
                extra = sorted(provided_keys - expected_keys)
                raise WireError(
                    "'images' keys do not match the policy's image_feature_keys "
                    f"(missing={missing}, extra={extra})"
                )

        if "state" not in command:
            raise WireError(f"{command['command']} requires a 'state' vector")
        # decode_vector, not a bare asarray: `command.get("state") or []` would
        # silently yield an empty array for a missing or malformed state, and
        # the shape mismatch would surface deep inside the backend instead.
        state_raw = command["state"]
        if isinstance(state_raw, list):
            _check_history_len(state_raw, n_obs, "state")
            state = [decode_vector(_require_dict(p, "state")) for p in state_raw]
            state_vecs = state
        else:
            state = decode_vector(_require_dict(state_raw, "state"))
            state_vecs = [state]
        for vec in state_vecs:
            if specs is not None and vec.shape[0] != specs.state_dim:
                raise WireError(
                    f"'state' vector has length {vec.shape[0]}, expected "
                    f"{specs.state_dim} (specs.state_dim)"
                )
        return images, state

    async def _run_model(self, call: Callable[..., Any], *args: Any) -> tuple[Any, float]:
        """Run a backend call on this policy's thread; return its result and compute_s."""
        async with self._infer_lock:
            # close() drops the executor; a call queued on the lock must not fall back to the default pool.
            if self._executor is None:
                raise RuntimeError("policy closed")
            started = time.perf_counter()
            result = await asyncio.get_running_loop().run_in_executor(
                self._executor, _locked, call, *args
            )
            return result, time.perf_counter() - started

    async def _infer(self, command: Mapping[str, Any]) -> Mapping[str, Any]:
        entered = time.perf_counter()
        self._require_ready()
        # Captured once so this request keeps using the backend that was
        # ready when it started, even if a concurrent reconfigure() swaps
        # self._backend out from under the executor call below.
        backend = self._backend
        specs = backend.specs

        images, state = await self._decode_observation(command, specs)

        task_raw = command.get("task")
        if task_raw is None:
            task = ""
        elif isinstance(task_raw, str):
            task = task_raw
        else:
            raise WireError(f"'task' must be a string, got {type(task_raw).__name__}")

        rtc_kwargs = None
        raw_rtc = command.get("rtc")
        if raw_rtc:
            raw_rtc = _require_dict(raw_rtc, "rtc")
            if "prev_chunk_left_over" in raw_rtc and "inference_delay" not in raw_rtc:
                # Almost certainly a caller bug: a prefix with no delay to
                # align it against is not a meaningful RTC request.
                raise WireError(
                    "rtc.prev_chunk_left_over was provided without "
                    "rtc.inference_delay"
                )
            # Protobuf Struct always delivers numbers as doubles, so a client
            # sending 2.5 here is a bug, not a truncation target -- as_int
            # rejects it instead of an `int()` cast silently flooring it.
            # minimum=0: a negative delay has no physical meaning.
            rtc_kwargs = {
                "inference_delay": as_int(
                    raw_rtc.get("inference_delay", 0), "rtc.inference_delay", minimum=0
                )
            }
            prefix = raw_rtc.get("prev_chunk_left_over")
            prefix = decode_matrix(prefix) if prefix else None
            # Refused even with rtc.enabled off: the prefix still reaches the policy, and
            # GR00T uses one with no RTC config at all. No rows means no prefix.
            if prefix is not None and prefix.size and specs.relative_actions:
                raise WireError(
                    "rtc.prev_chunk_left_over cannot be used with a relative-action checkpoint: "
                    "it holds offsets from an old arm pose and this module does not re-anchor "
                    "them. Send the request without it."
                )
            rtc_kwargs["prev_chunk_left_over"] = prefix

        (actions, raw), compute = await self._run_model(
            backend.predict_chunk, images, state, task, rtc_kwargs
        )

        out: dict[str, Any] = {
            "actions": encode_matrix(actions),
            "raw_actions": encode_matrix(raw),
            # Durations only: the controller may run on another machine, so this
            # service's absolute clock must never be compared with the caller's.
            # server_s deliberately includes lock wait and decode, so
            # server_s - compute_s is queueing plus overhead.
            "compute_s": compute,
        }
        if "seq" in command:
            out["seq"] = command["seq"]
        out["server_s"] = time.perf_counter() - entered
        return out

    async def _next_subtask(self, command: Mapping[str, Any]) -> Mapping[str, Any]:
        entered = time.perf_counter()
        self._require_ready()
        backend = self._backend  # captured once, as in _infer
        specs = backend.specs
        if not specs.supports_subtasks:
            raise RuntimeError(f"policy type {specs.policy_type!r} cannot generate subtasks")
        goal = command.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            raise WireError("'goal' must be a non-empty string")
        images, state = await self._decode_observation(command, specs)
        text, compute = await self._run_model(backend.generate_subtask, images, state, goal)
        text = text.strip()
        if not text:
            # An empty instruction must not reach the arm as if it were one.
            raise RuntimeError("the policy generated an empty subtask")
        return {"text": text, "compute_s": compute, "server_s": time.perf_counter() - entered}
