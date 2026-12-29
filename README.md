# viam-vla-inference-service

A [Viam](https://www.viam.com) module that runs pre-trained
[LeRobot](https://github.com/huggingface/lerobot) Vision-Language-Action (VLA) policies
on a Viam machine. Primary targets are **SmolVLA** and **Evo-1**, both first-class
policies in LeRobot `main`; any other LeRobot-registered policy whose checkpoint is
self-describing (a `config.json` plus `model.safetensors` and processor files) should
load without per-policy code.

The module ships two `rdk:service:generic` resources that communicate over `DoCommand`:

- **`viam-labs:vla:policy`** — pure inference over a LeRobot checkpoint. Owns torch. No
  robot knowledge: one request carries images + joint state + a task string, the
  response carries an entire action chunk.
- **`viam-labs:vla:controller`** — the observation → inference → actuation loop. Owns
  the cameras, the arm, the gripper adapter, the reference buffer, and all safety clamping.
  Pure numpy; never imports torch.

Splitting them this way means the policy can be tested with no robot attached, and the
control loop can be developed and tested against a fake policy with no GPU and no torch
install at all.

## Setting it up

You configure both resources, in this order:

1. **Configure the policy** with a checkpoint — a local path, a Viam registry package, or
   a Hugging Face repo id. See [worked examples](#worked-config-examples).
2. **Wait for it to load** — poll `{"command": "status"}` until `state` is `ready`. A
   multi-GB checkpoint downloads in the background; `reconfigure()` returns immediately.
3. **Ask it what it needs** — `{"command": "specs"}` reports `image_feature_keys`,
   `state_dim`, and `action_dim`. These tell you what the controller's `cameras`,
   `state_joint_indices`, and `gripper` must line up with.
4. **Configure the controller** to match, then `{"command": "start"}`.

The two settings most likely to bite you are `state_units`/`action_units` (see
[Units](#units)) and the `cameras` map. If the arm moves but moves wrongly, check
`status.clamp_counts` first.

## Requirements

- **Python 3.12+.** LeRobot `main` requires it; a 3.11 venv fails to resolve.
- **Install size.** Installing the module (`first_run`) installs only the core: viam-sdk,
  numpy, pillow, scipy, huggingface-hub and uv (about 180 MB on macOS). Torch, LeRobot and
  the policy type's extras are installed by the policy service on its **first load**, while
  `status` reports `loading`; a machine that runs only the controller never downloads them.
  That first load takes several minutes (torch+cu128 with its CUDA libraries is multi-GB on
  Linux), counts toward `load_timeout_s`, needs network access and `git`, and is skipped on
  later loads. On Jetson the sm_87 torch from `JETSON_TORCH_INDEX` is installed directly
  (`JETSON_TORCH_INDEX`, `JETSON_TORCH_VERSION`, `JETSON_TORCHVISION_VERSION` override it).
  On JetPack 6 (glibc < 2.38) those wheels cannot load, so the generic aarch64 torch is
  installed instead and inference runs on CPU. On Jetson, the first load after upgrading from 0.4.0 or
  earlier re-downloads torch; elsewhere it may, if the previously installed versions differ from the lock.
  A machine upgraded from 0.4.0 that only runs the controller keeps its old torch stack; delete `$VIAM_MODULE_DATA/venv` and restart the module to reclaim the space.
  To pre-install on a host that will be offline later, run
  `$VIAM_MODULE_DATA/venv/bin/python -m vla.policy.installer <policy_type> <module_dir>/requirements`
  with the module's own venv python, where `$VIAM_MODULE_DATA` is the module's data directory
  that viam-server assigns and `<module_dir>` is the unpacked module package directory (the one
  containing `run.sh` and `requirements/`).

## Policy

`viam-labs:vla:policy`

### Config

| Field | Type | Default | Notes |
|---|---|---|---|
| `model_path` | string | — | Local checkpoint directory. Also how Viam registry delivery works: viam-server interpolates `${packages.ml_model.<name>}` into a real path before this module ever sees the config. Exactly one of `model_path` / `model_hub_id` is required. |
| `model_hub_id` | string | — | A Hugging Face Hub repo id, e.g. `lerobot/smolvla_base`. Downloaded once and cached under `$VIAM_MODULE_DATA/checkpoints` (falls back to a fresh, non-persistent temp directory with a logged warning if `VIAM_MODULE_DATA` is unset, which is the normal case on a dev workstation). |
| `model_revision` | string | `"main"` | Hub revision/tag/commit SHA. Ignored for `model_path`. |
| `hf_token_env` | string | — | The **name** of an environment variable holding a Hugging Face token — never the token itself. Machine configs are readable by anyone with fleet access. |
| `device` | `auto` \| `cuda` \| `mps` \| `cpu` | `"auto"` | `auto` tries cuda → mps → cpu, first available. Covers all three deployment targets with no per-machine edits. |
| `dtype` | `auto` \| `float32` \| `bfloat16` \| `float16` | `"auto"` | Applied to policies that read a config `dtype` when building the model: `pi05`, `fineart_vla`, `cosmos3_edge`, `cosmos3_nano`, `groot`, `xvla` (float32 or bfloat16 only; `float16` is refused). Ignored with a warning for other policies (act, diffusion, smolvla), which keep the checkpoint's dtype. `auto` never changes it. **bfloat16 is recommended on MPS for pi05 and cosmos3_edge**: pi05 is about 14.5 GB in float32 on a 24 GB Mac. |
| `num_steps` | integer, 1–1000 | — (the checkpoint's own) | Overrides the policy's flow-matching / denoising step count (smolvla ships `10`). Maps to the config's `num_steps`, `num_inference_steps` for diffusion, pi05, fineart_vla and cosmos3_edge, or `num_inference_timesteps` for evo1 and groot (GR00T N1.7 ships `4`), or `num_denoising_steps` for xvla (ships `10`). For diffusion it must not exceed the policy's `num_train_timesteps` (default 100) or diffusers rejects it at warmup; with the default DDPM scheduler, fewer steps means strided DDPM, which degrades quality more than DDIM would. Inference latency scales roughly linearly with it; see [Cutting inference latency](#cutting-inference-latency-num_steps). Refused at load for a policy type that has no such setting. |
| `warmup_inferences` | integer, 0–100 | `2` | Throwaway inferences run on synthetic input at load, before `status` reports `ready`. First-call latency on a cold GPU is often several times steady-state. |
| `load_timeout_s` | number, 0.001–86400 | `1800` | Bounds checkpoint-resolve + install, and then load + warmup once no other policy in the module is loading (waiting for that turn is not counted). A hang (stuck download, wedged deserialize) becomes `state: failed` with a message instead of `loading` forever. |
| `rtc.enabled` | boolean | `false` | Enables the RTC processor on the policy, if the checkpoint supports it (ignored with a logged warning otherwise). |
| `rtc.execution_horizon` | integer, 1–1000 | `10` | Mirrors lerobot's `RTCConfig.execution_horizon`. |
| `rtc.prefix_attention_schedule` | `linear` \| `exp` \| `ones` \| `zeros` | `"linear"` | Mirrors `RTCConfig`. |
| `rtc.max_guidance_weight` | number, >0–1000 | `10.0` | Mirrors `RTCConfig`. |
| `unused_image_features` | array of string | `[]` | Declared image feature keys (from the checkpoint's own `config.json`) to drop before validating/serving `image_feature_keys` — see below. |

`policy_type` is deliberately not configurable — it is read from the checkpoint's own
`config.json`. Making it a config field would only create a way to contradict the
checkpoint.

### `unused_image_features`

**Symptom:** your robot has two cameras, but `specs` reports three
`image_feature_keys` and the controller refuses to start until you map all three.

**Fix:** list the extra key here.

```json
{
  "model_path": "/opt/viam/checkpoints/smolvla-box-bot",
  "unused_image_features": ["observation.images.camera3"]
}
```

`specs.image_feature_keys` now reports the two you actually feed, and the controller
follows automatically. `specs.declared_image_feature_keys` still reports all three, so you
can see what the checkpoint originally claimed. A key the checkpoint never declared fails
at load, naming the real declared keys — so a typo does not quietly drop a camera.

**Why this happens.** A fine-tune of `lerobot/smolvla_base` inherits all three of its base
image features (`observation.images.camera1/2/3`) whatever the dataset actually had:
`lerobot/configs/train.py:285` refuses a `rename_map` unless a pretrained checkpoint is
given, so the base's `input_features` passes through verbatim.

**Why drop it rather than feed it something.** Dropping the key reproduces lerobot's own
behavior exactly — `modeling_smolvla.py:340-346` builds its image batch from whatever keys
are present and only raises if none are — so the policy sees precisely what it saw in
training. Filling the slot does not: measured on a real 2-camera fine-tune, black,
mid-gray, and a duplicate of another camera each shift the predicted 50-step chunk by
**5.7–7.8°** versus omitting it. No value brings that to zero.

> **Measuring this yourself requires a fixed torch seed.** `predict_chunk` does not seed,
> and smolvla's flow-matching sampler draws fresh noise per call, so two calls on
> byte-identical inputs differ by a median of ~15° (up to ~29°) on their own. An unseeded
> before/after comparison measures the sampler, not your change — and the numbers it
> produces look entirely plausible.

Two smaller notes:

- **`input_features` still lists the dropped key**, because it reports what the checkpoint
  declares. `image_feature_keys` is the only field that answers "which cameras do I feed"
  — enumerating from `input_features` reintroduces the problem this field solves.
- **A load-time warning names likely candidates** (a declared feature with no normalizer
  stats and no rename target) but never acts on them: an identity-normalized VISUAL
  feature can legitimately have no stats. Checkpoints with no rename map at all are
  skipped, since that test then flags every camera — including all three of
  `smolvla_base`'s own — and an absent rename map is exactly the case where this
  inheritance cannot have happened.

### DoCommand

Every request names its command in a `"command"` field. `infer`, `next_subtask`, `specs`, and
`reset` return an error unless `status` reports `ready`.

#### `status`

Whether the policy has finished loading. Always safe to call.

```json
{ "command": "status" }
```

```json
{ "state": "ready", "error": "" }
```

`state` is one of `idle`, `loading`, `ready`, `failed`. `error` is non-empty only when
`state` is `failed`.

#### `specs`

What the loaded checkpoint expects and produces. Call this before configuring a
controller — `image_feature_keys`, `state_dim`, and `action_dim` are what the
controller's `cameras`, `state_joint_indices`, and `gripper` have to line up with.

```json
{ "command": "specs" }
```

```json
{
  "policy_type": "smolvla",
  "action_dim": 6,
  "state_dim": 6,
  "n_action_steps": 50,
  "n_obs_steps": 1,
  "input_features": {
    "observation.state": [6],
    "observation.images.camera1": [3, 256, 256],
    "observation.images.camera2": [3, 256, 256]
  },
  "output_features": { "action": [6] },
  "image_feature_keys": [
    "observation.images.camera1",
    "observation.images.camera2"
  ],
  "declared_image_feature_keys": [
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3"
  ],
  "preprocess_image_size": [512, 512],
  "num_steps": 10,
  "supports_rtc": true,
  "rtc_enabled": false,
  "relative_actions": false,
  "device": "cuda",
  "dtype": "bfloat16",
  "supports_subtasks": false
}
```

`n_obs_steps` is how many observations one `infer` call takes (read from the checkpoint's
config, `1` when it has none). Diffusion checkpoints are typically trained with `2`; see
[`infer`](#infer).

`preprocess_image_size` is `(height, width)` — the size the policy's own preprocessing
resizes every frame to before the encoder (`resize_imgs_with_padding`: smolvla stores it as
`(width, height)` and this field transposes it; xvla stores `(height, width)` already). `null` when the policy
does no resize of its own. The controller puts frames on the wire at this size rather than
the declared `input_features` shape; see
[wire resolution](#wire-resolution-what-the-policy-consumes-not-what-it-declares).

When the checkpoint directory contains LeRobot's `meta/info.json` (the training script
ships it), `specs` also reports `fps` and `state_names`. The controller uses
them to infer `cameras` (given as a list of names) and `state_joint_indices` (omitted). It
only warns when `fps` differs from its own, and never overrides it.

`supports_subtasks` says whether [`next_subtask`](#next_subtask) works with this checkpoint:
true for a `fineart_vla` checkpoint whose recipe has a subtask prompt, trained with the text
loss on (`text_loss_weight > 0`) and without `memory_scratchpad`.

#### `infer`

One observation in, one whole action chunk out. `images` must contain exactly the keys in
`specs.image_feature_keys` — no more, no fewer.

```json
{
  "command": "infer",
  "images": {
    "observation.images.camera1": {
      "encoding": "jpeg",
      "data": "<base64>",
      "height": 256,
      "width": 256,
      "channels": 3
    }
  },
  "state": { "values": [-6.8, -11.3, -46.0, 2.6, 53.0, -30.4] },
  "task": "open box flaps"
}
```

```json
{
  "actions": { "rows": [[-7.1, -10.3, -47.9, 1.7, 56.5, -30.3]] },
  "raw_actions": { "rows": [[0.06, 0.09, -0.12, -0.11, 0.03, 0.05]] },
  "compute_s": 0.31,
  "server_s": 0.32
}
```

`actions` has one row per step (`n_action_steps` of them) and is postprocessed, in the
checkpoint's own units, ready for the robot. The model predicts its whole `chunk_size`
horizon; like lerobot's own `select_action`, only the first `n_action_steps` rows are
returned, since the rest are its least reliable predictions. `raw_actions` is the
chunk in policy space at the full `chunk_size` length — only an RTC caller needs it,
to feed back the unexecuted remainder as `prev_chunk_left_over`.
`compute_s` is the time inside `predict_chunk`; `server_s` is the whole request, including
waiting for the policy's lock and decoding the images, so `server_s - compute_s` is queueing
plus overhead. A `seq` in the request is echoed back, so a caller can match replies to
requests.
`encoding` may be `jpeg`, `png`, or `raw`; see `src/vla/wire.py`.

**Observation history (`n_obs_steps > 1`, e.g. diffusion).** Each `images[key]` and `state`
may instead be a list of exactly `specs.n_obs_steps` payloads, oldest first, the last being
the current observation:

```json
{
  "command": "infer",
  "images": { "observation.images.top": [{ "...": "older frame" }, { "...": "current frame" }] },
  "state": [{ "values": [0.0] }, { "values": [0.1] }]
}
```

Frames must be spaced at the training fps (1/fps apart); the policy has no timestamps, so
other spacing silently changes what it sees. A list of the wrong length is an error. A single
(non-list) observation sent to a model with `n_obs_steps > 1` is accepted: it is repeated
`n_obs_steps` times, as LeRobot does on the first step, and a one-time warning is logged.
For `n_obs_steps == 1` the request format is unchanged (a one-element list is also accepted).

`pi05` and `cosmos3_edge` are also supported (the `lerobot` extra includes `pi` and `cosmos3`); set `dtype: "bfloat16"` on MPS.

GR00T N1.7 (`groot`, from the `groot` extra) is supported, with two downloads the checkpoint does
not carry. Loading builds the model from its base, `nvidia/GR00T-N1.7-3B` (about 6 GB, not gated),
before applying the fine-tuned weights. Its processor loads the tokenizer and image processors from
`nvidia/Cosmos-Reason2-2B`, which is gated on Hugging Face: accept its license with the account
whose token the machine uses, and give the module that token as `HF_TOKEN` in its `env`
(`hf_token_env` covers only the checkpoint download).

X-VLA (`xvla`, from the `xvla` extra) is supported. A checkpoint saved by older LeRobot names its
tokenizer (`facebook/bart-large`) rather than carrying it, so the first load downloads it from
the Hub.

Diffusion (`policy_type: "diffusion"`) is supported; the module's `lerobot` extra installs
`diffusers` for it.

FineART-VLA (`fineart_vla`, from the `fineart_vla` extra) is π0.5 with a language head that writes
subtasks (see [`next_subtask`](#next_subtask)). Its checkpoint names the gated
`google/paligemma-3b-pt-224` tokenizer; a `tokenizer/` folder in the checkpoint directory is used
instead, so the machine needs no Hugging Face token. Without that folder LeRobot downloads the
named repo.

The default training recipe conditions FineART-VLA's actions on subtasks only, so a plain
[`start`](#start) sends the full task as an action prompt the model never saw: use
[`self_driven`](#self-driven-runs), or give a trained subtask as `task`.

RTC callers add an optional `rtc` object:

```json
{
  "command": "infer",
  "images": { "...": {} },
  "state": { "values": [] },
  "task": "open box flaps",
  "rtc": {
    "inference_delay": 5,
    "prev_chunk_left_over": { "rows": [[0.06, 0.09, -0.12, -0.11, 0.03, 0.05]] }
  }
}
```

#### `next_subtask`

The next step towards a goal, as text, for a policy whose `specs.supports_subtasks` is true
(others return an error). `images` and `state` are what [`infer`](#infer) takes; `goal` is the
overall task. Send the returned `text` as `infer`'s `task`.

```json
{
  "command": "next_subtask",
  "images": { "...": {} },
  "state": { "values": [] },
  "goal": "tidy the table"
}
```

```json
{ "text": "pick up the cup", "compute_s": 0.8, "server_s": 0.81 }
```

It runs on the same model as `infer`, one call at a time, so an `infer` sent meanwhile waits.
An empty reply from the model is an error. The reply is capped at 32 tokens, and a longer subtask
is cut off there without an error. The first `next_subtask` after loading is slower, because
warm-up only covers `infer`.

#### `reset`

Clears any cached backend state. Useful between episodes.

```json
{ "command": "reset" }
```

```json
{ "ok": true }
```

### Worked config examples

Loading happens in a **background task** — `reconfigure()` validates and returns
immediately, even for a multi-GB hub download. `infer`/`next_subtask`/`specs`/`reset` return an error
until `status` reports `ready`.

**1. Local checkpoint directory:**

```json
{
  "model_path": "/opt/viam/checkpoints/smolvla_base"
}
```

**2. Viam registry package** (`${packages.ml_model.<name>}` is substituted by
viam-server before this module sees the config — from here it's identical to a local
path):

```json
{
  "model_path": "${packages.ml_model.my-smolvla}"
}
```

**3. Hugging Face Hub:**

```json
{
  "model_hub_id": "lerobot/smolvla_base",
  "model_revision": "main",
  "hf_token_env": "HF_TOKEN",
  "device": "auto",
  "warmup_inferences": 3
}
```

## Controller

`viam-labs:vla:controller`

Dependencies: `policy_service`, `arm`, every resource named in `cameras`, plus the
gripper resource named in `gripper` (if any) — all computed by `validate_config` and
returned as required dependencies.

The controller tolerates a cold `policy_service`: `reconfigure()` never fails just
because the policy is still `loading` (the normal case on first boot, while a multi-GB
checkpoint downloads). It resolves lazily after the first `start`, polling `status` with
backoff for up to `policy_ready_timeout_s`.

### Config

| Field | Type | Default | Notes |
|---|---|---|---|
| `action_space` | `joints` \| `delta-ee` \| `ee-pose` | `"joints"` | What the checkpoint speaks. `joints` is absolute joint angles written with `move_to_joint_positions`. `delta-ee` is a per-tick end-effector pose delta composed onto the measured `EndPosition` and written with `move_to_position` — `ee-pose` is absolute end-effector poses for one or more limbs, streamed through the motion service's teleop — see [`action_space`](#action_space). |
| `policy_service` | string | required | Name of the `viam-labs:vla:policy` dependency. |
| `arm` | string | required | Name of the Viam `arm` component to drive. |
| `cameras` | object (feature key → camera name), or array of camera names | required | Must cover every key the policy reports in `specs.image_feature_keys`. An array is matched to the policy's image features by name (`-`/`.` → `_`) at start. |
| `state_joint_indices` | array of integers | optional under `action_space: "joints"` when the checkpoint ships `meta/info.json`; resolved at start | Maps Viam joint order (base → end-effector) onto the state-vector position the checkpoint expects. Indices, not names — Viam joint names are not guaranteed to match LeRobot feature names. Rejected under `delta-ee`, which builds its state from `EndPosition`. |
| `gripper` | object | `{"type": "none"}` | Discriminated union — three variants, see below. |
| `task` | string | `""` | Default task instruction; overridable per `start` call. |
| `fps` | number | `10.0` | Control loop rate. |
| `smooth_rows` | odd integer, or 0 | `7`, `0` under `delta-ee` | Rows in the zero-phase quadratic (Savitzky–Golay) filter applied to each chunk as it lands. Removes tick-to-tick jitter in the policy's output without adding lag. `0` turns it off. See [Execution timing](#execution-timing). |
| `starvation_grace_ticks` | integer | `3` | How many consecutive bad ticks the loop tolerates before halting. Counts consecutive tick *failures* (when `stop_on_error` is `false`) and, under `delta-ee`, consecutive `move_to_position` refusals. Waiting for a chunk is never fatal and never counted here; see `starved_ticks`. |
| `policy_ready_timeout_s` | integer | `600` | How long, in the background, `start` waits for a cold policy before giving up. |
| `inference_timeout_s` | number, > 0 | `30` | How long the loop waits for a chunk (and for the pre-motion warm-up inference) before failing the run. Also bounds each subtask prediction of a [self-driven](#self-driven-runs) run. Raise it for a slow policy. |
| `subtask_interval_s` | number, > 0 | `3` | [Self-driven](#self-driven-runs) runs only: seconds from one subtask prediction finishing to the next starting. A longer interval does not make a slow prediction fit: see [Self-driven runs](#self-driven-runs). |
| `rpc_timeout_s` | number, > 0 | `max(2, 10/fps)`; `max(5, 10/fps)` under `delta-ee` or with a `do_command` gripper | Bound on each per-tick arm and gripper RPC. The higher floor covers `move_to_position`'s motion planning and a gripper `set` that blocks until the jaws stop. A timed-out read (`get_joint_positions`, gripper read, `get_end_position`) skips the tick and counts toward `starvation_grace_ticks`; a timed-out move or write stops the run and the arm. Read timeouts are tolerated up to `starvation_grace_ticks` even with `stop_on_error: true`: a slow read only delays the tick while the arm holds its last target. Raise it for a remote or WebRTC connection with latency spikes. A tick more than `2 × rpc_timeout_s` late stops the run: the process was frozen or starved (no RPC timeout fires while nothing runs), so it errors rather than resuming from a stale chunk. |
| `state_units` | `degrees` \| `radians`, or an object under `delta-ee` | `"degrees"` | Unit of the state vector sent to the policy. `"normalized"` is not yet supported — see [Limitations](#limitations). Under `delta-ee` this is per-segment; see [Units](#units). |
| `action_units` | `degrees` \| `radians`, or an object under `delta-ee` | `"degrees"` | Unit the policy's action is expressed in. Per-segment under `delta-ee`. |
| `image_encoding` | `jpeg` \| `png` \| `raw` | `"jpeg"` | A debugging knob (JPEG artifacts vs. the training distribution), not a tuning one. |
| `jpeg_quality` | integer, 0–100 | `90` | |
| `image_fit` | `pad` \| `stretch_bicubic` | `"pad"`, or `"stretch_bicubic"` under `delta-ee` | How a camera frame is resized onto the wire `(h, w)` — `specs.preprocess_image_size` when the policy reports one, else the checkpoint's declared shape — whenever the frame's shape differs from it. See below. |
| `arm_move_extra` | object | `{"wait": false, "waitAtEnd": false, "interpolate": false}` | The `extra` struct sent with every `move_to_joint_positions`. Replaces the default wholesale; `{}` sends nothing. See [Arm writes do not wait for settle](#arm-writes-do-not-wait-for-settle). |
| `arm_write` | `setpoint` \| `stream` | `"setpoint"` | `joints` only, one arm or `limbs`. `"stream"` feeds the arm's servo mode at `stream_hz` instead of one setpoint per tick — see [Smooth servo streaming](#smooth-servo-streaming-arm_write-stream). |
| `stream_hz` | number | `100.0` | `arm_write: "stream"` only. Must be ≥ `fps` — interpolation needs at least one point per tick. Rounded to a whole number of points per tick, so the actual rate is that count × `fps`, not `stream_hz` itself — `100` at `fps: 30` runs at 90 Hz. |
| `stream_lead_s` | number, 0–1 | `0` | `arm_write: "stream"` only. How far ahead of its stamp each streamed point is sampled, to cover the servo's response time. See [Smooth servo streaming](#smooth-servo-streaming-arm_write-stream). |
| `stream_interp` | `linear` \| `cubic` | `"cubic"` | `arm_write: "stream"` only. How each tick is densified: `"cubic"` keeps velocity continuous across knots; `"linear"` steps velocity at each one. See [Smooth servo streaming](#smooth-servo-streaming-arm_write-stream). |
| `duration_warn_s` | number | `0.1` | Log a warning when observation assembly takes longer than this. |
| `stale_frame_warn_s` | number | `0.5` | Log a warning when a camera frame is older than this. |
| `safety.max_joint_delta_degs` | number | `8.0` | `joints` only. Per-tick clamp against the arm's *measured* position. Derived automatically from `max_vel_degs_per_sec` when that is set instead — see [Safety](#safety). |
| `safety.max_start_delta_degs` | number | `15.0` | `joints` only. `start` refuses outright if the first predicted action is farther than this from the current pose. |
| `safety.max_vel_degs_per_sec` | number | — | `joints` only. Operator-facing velocity knob — see [Safety](#safety). |
| `safety.joint_limits_degs` | array of `[min, max]` | — | `joints` only. One pair per action-vector dimension, **in action-vector order** (not Viam joint order) — see [Safety](#safety). |
| `safety.max_tcp_delta_mm` | number | `40.0` | `delta-ee` only. Per-tick ceiling on `norm(delta[:3])`. Derived from `max_tcp_vel_mms_per_sec` when that is set instead. |
| `safety.max_tcp_rot_delta_rads` | number | `0.12` | `delta-ee` only. Per-tick ceiling on `norm(delta[3:])`. |
| `safety.max_tcp_vel_mms_per_sec` | number | — | `delta-ee` only. Operator-facing tool-speed knob; the per-tick ceiling is `vel / fps`. |
| `safety.max_tcp_rot_vel_rads_per_sec` | number | — | `delta-ee` only. Same, for rotation. |
| `safety.max_start_delta_mm` | number | `50.0` | `ee-pose` only. `start` refuses outright if a limb's first target is farther than this (translation) from its measured pose. |
| `safety.max_lead_mm` | number | `100.0` | `ee-pose` only. Every tick after the first, the run stops with an error if a limb's previous commanded pose is farther than this from its measured pose — a stalled teleop planner. |
| `motion` | string | `"builtin"` | `ee-pose` only. The motion service whose `teleop_*` DoCommands stream the poses. |
| `limbs` | array | required under `ee-pose` | Under `ee-pose`, one object per limb: `name`, `arm`, `frame` (the component whose pose is read and commanded), optional `reference_frame` (the frame that pose is in, default `world`), and a `do_command` `gripper` block. Under `joints` (several arms), `name`, `arm` and the `gripper` block, optional `joint_limits_degs` (one `[min, max]` per arm joint, degrees), no `frame`, and `arm` is not set at top level: see [Several arms under `joints`](#several-arms-under-joints). See also [`action_space: "ee-pose"`](#action_space-ee-pose). |
| `safety.stop_on_error` | boolean | `true` | Whether a failure producing the next action (camera read, observation assembly, the policy call) halts the loop, or is logged and the tick skipped. |

### `action_space`

`"joints"`, the default, is what everything else in this README describes: the policy
observes selected joint angles and emits absolute joint angles.

`"delta-ee"` runs a checkpoint trained on **end-effector pose deltas** — an EVO1
checkpoint from the `viam-labs/viam-sequence-to-lerobot` `action-space-delta-ee`
converter, for instance. The vector layouts are fixed by that dataset contract, not
by config:

| | dims | layout |
|---|---|---|
| `observation.state` | 9 | `x, y, z` in millimetres as `EndPosition` reports them, then the first two **rows** of the tool's 3x3 rotation matrix, row-major |
| `action` | 6 | `dx, dy, dz` in millimetres, then the **body-frame** relative rotation as an axis-angle vector in radians |

Each tick: read `get_end_position()`, build the 9-vector, infer, convert the 6-vector
into millimetres and radians, clamp its magnitude, compose it onto the *measured* pose,
and call `arm.move_to_position`. Everything else — the reference buffer, chunk pacing,
`starvation_grace_ticks`, `status` — behaves as it does for `joints`, except that
chunks switch outright at a seam (rows are deltas, which cannot be blended).

```json
{
  "action_space": "delta-ee",
  "policy_service": "vla-policy",
  "arm": "xarm",
  "cameras": { "observation.images.top": "cam-top" },
  "fps": 10.0,
  "task": "open the box",
  "safety": { "max_tcp_vel_mms_per_sec": 400.0 }
}
```

Three keys are **rejected** rather than ignored under this action space, because each
would be inert and silence is the worst possible signal for a safety limit or a state
layout:

- `state_joint_indices` — the observation comes from `EndPosition`, not from joints.
- `gripper.type` other than `"none"` — the recording captured no gripper component and
  no seventh joint, so the checkpoint has no jaw channel. Drive the gripper out of band.
- every joint-space `safety` key — no enforcement path on `move_to_position`.

The rejection is symmetric: the `safety.max_tcp_*` keys are refused under `"joints"`.

**Unreachable poses do not kill the run.** `move_to_position` goes through the driver's
inverse kinematics, which can decline a kinematically unreachable target or a
singularity while the hardware is fine — and declines before commanding any motion.
What "the driver's IK" means is the driver's choice: `viam:ufactory:xarm` implements
`MoveToPosition` by calling its configured **motion service** (`motion.Move`), so on that
arm the call fails outright unless the arm's `motion` attribute names one, every tick is a
full motion plan, and `arm_move_extra` is ignored. Expect the tick budget to be dominated
by planning there, and check `measured_fps` against `fps` before trusting the replay.
Because the action is relative, the next tick simply recomposes from the measured pose,
so a refusal is logged and the tick skipped. Consecutive refusals are bounded by
`starvation_grace_ticks`, so a genuinely stuck arm still halts.

#### Several arms under `joints`

For a checkpoint trained on several arms at once (the converter's multi-arm `joints` layout, for instance an
ALOHA bimanual ACT), give `limbs` instead of `arm` and `gripper`:

```json
{
  "action_space": "joints",
  "policy_service": "vla-policy",
  "cameras": { "observation.images.top": "cam-top" },
  "limbs": [
    { "name": "left",  "arm": "left-arm",  "gripper": { "name": "left-gripper",  "open_value": 100.0, "closed_value": 0.0 } },
    { "name": "right", "arm": "right-arm", "gripper": { "name": "right-gripper", "open_value": 100.0, "closed_value": 0.0 } }
  ],
  "fps": 50.0
}
```

State and action rows are the limbs in config order, each limb its arm's joints (degrees, Viam order) followed by
its grip (normalized closure, `0` = open): `[left joints..., left grip, right joints..., right grip]`. Two six-joint
arms give 14 columns. The joint count per arm is read from the arm at start. Every arm is checked and clamped
against its own measured joints by one safety layer (`status.clamp_counts` counts across all of them), and all
arms and grippers are written each tick.

Each limb may carry its own `joint_limits_degs`: one `[min, max]` pair (degrees) per joint of that arm, grip excluded
(for example `"joint_limits_degs": [[-170, 170], [-120, 120], ...]` on a limb). Every tick that arm's joints are
clamped into them, counted under `clamp_counts.limit`. Start is refused before any motion if a limb's list is not as
long as its arm's joint count, or if the arm starts outside its limits (the clamp would otherwise jump it back in
one tick, past `max_joint_delta_degs`). The top-level `safety.joint_limits_degs` is refused with `limbs` (it is indexed by one
arm's vector), and `limbs[].joint_limits_degs` is refused under `ee-pose`.

`arm_write: "stream"` streams joints as it does for one arm (grips are written when the tick is commanded, as
under `ee-pose`, not held until the arm reaches that row): each arm gets its own trajectory stream over
`move_through_joint_positions_streamed`, every stream is half-closed before the arms are stopped, and
`status.stream_points_sent` counts across all of them. Use it when a driver's `move_to_joint_positions` waits for
the arm to settle, as Viam drivers do, so writes would otherwise eat the tick.

Start is refused before any motion when:

- an arm or gripper cannot be read;
- the policy's `state_dim` or `action_dim` is not the width the arms give;
- the checkpoint's `state_names` (from `meta/info.json`, as `component.joint_n` / `component.position`) do not
  name the same components, in the same order, as the limbs. A checkpoint without `state_names` skips this check
  (with a warning), so swapped limbs of equal width would drive the wrong arms. Order `limbs` as the arms were passed to training
  (`--arms`), each gripper with its arm.

`smooth_rows` defaults to 0 here and a non-zero value is refused: smoothing would overshoot the interleaved grip
columns. A failure while running, a hung read included, stops every arm (there is no `starvation_grace_ticks` tolerance for reads). `state_joint_indices` and the single-arm `gripper` block do not apply.

### `image_fit`

**Leave this at its default for your action space.** Most Viam cameras stream 16:9 while
checkpoints often declare a square resolution, so a frame nearly always has to be
reshaped — and the right reshape depends on what the *policy* does with it internally.

Under `action_space: "joints"` the default is `"pad"`, which scales by
`ratio = max(cur_w / target_w, cur_h / target_h)` and fills the remainder with black on
the **left and top** — matching lerobot's own `resize_with_pad`
(`lerobot/policies/common/vla_utils.py:219`), which is smolvla's training-time convention,
not the centered variant lerobot also ships for openpi. Aspect ratio and padding side both
end up where the checkpoint saw them in training.

The resampler matches too. `resize_with_pad` uses torch's `F.interpolate(mode="bilinear",
align_corners=False)` with **no antialiasing**; `"pad"` reproduces that formula in numpy
rather than calling PIL, whose bilinear low-pass filters before sampling and differs from
torch by a mean of ~14/255 on a 1080p → 512 downscale. Verified against lerobot's actual
`resize_with_pad`: no pixel differs by more than 1/255 and >99.5% are bit-identical. A frame
already at the target size is passed through untouched.

`"stretch_bicubic"` is the default under `action_space: "delta-ee"`, and it exists because
**EVO1 does not pad.** `_batched_resize_01`
(`lerobot/policies/evo1/internvl3_embedder.py`) resizes straight to
`(image_size, image_size)` — 448 by default — with bicubic interpolation and
antialiasing, explicitly mirroring InternVL3's reference `Image.resize`. So EVO1's
training frames were the *unpadded* dataset frame squashed to a square; padding here
would hand it black bars that then get squashed along with the picture.

The resampler matters here too: against `_batched_resize_01` on random frames, PIL bicubic
differs by 0.13–0.29/255 per pixel where plain bilinear differs by 3.3–13.1/255, an order
of magnitude worse. That parity is pinned in
`tests/controller/test_observation_differential.py`.

Do not use `"stretch_bicubic"` for a smolvla checkpoint: it squashes a 16:9 frame into a
square, distorting every object's proportions in a way that policy never trained on
(measured at ~2.5x the divergence of an aspect-preserving fit).

Note this only bites when the camera's resolution differs from the wire shape (see
below). When they match, the controller does not resample at all and parity is exact.

#### Wire resolution: what the policy consumes, not what it declares

`specs.input_features[key]` is only as trustworthy as the checkpoint's own declaration. A
fine-tune of `lerobot/smolvla_base` inherits the base's `[3, 256, 256]` — the same
inheritance behind [`unused_image_features`](#unused_image_features) — so a checkpoint
recorded from 1080p cameras can still claim 256x256, while its own preprocessing resizes
every frame to `resize_imgs_with_padding: (512, 512)` before the vision encoder. Training
fed native dataset frames into that resize once. Sending 256x256 would resample twice and
throw away three quarters of the pixels the weights were fitted on.

So the controller prefers `specs.preprocess_image_size` — the `(h, w)` the policy's own
preprocessing resizes to, reported by `#policy` from the checkpoint config — and falls back
to the declared shape only when the policy reports none. The substitution is logged once
per image key at start (`feeding 'observation.images.camera1' at 512x512 ... rather than
the 256x256 it declares`). `tools/replay_eval.py` grades through the same size, so its
numbers describe what the robot actually sends.

There is deliberately no config override for either shape. **Train with
`--policy.input_features=null` and no `--rename_map`** and the declaration is right in
the first place: lerobot derives the features from the dataset, so `config.json` records
your cameras' real names and native resolutions. Verified on `viamrobotics/box-opener`, that
yields `observation.images.realsense_cam [3, 720, 1280]` and
`observation.images.camera_transform [3, 1920, 1080]` — two cameras at full resolution
instead of three at 256x256. The controller then sends full-resolution frames with no
extra downsample, and `image_fit` becomes close to a no-op because the aspect already
matches.

Two things to know if you do that:

- **Keep `image_encoding` on `jpeg`** (the default). A raw 1080p frame base64-encodes to
  roughly 8 MB and will hit gRPC message limits; at `jpeg_quality: 90` the same frame is a
  few hundred KB.
- **`fps` budget.** Encoding and shipping a 1080p frame per camera per tick is real work.
  Watch `status.measured_fps` against configured `fps`, and `duration_warn_s` will log
  when observation assembly overruns the tick.

### DoCommand

Every request names its command in a `"command"` field.

#### `start`

Begins the control loop. Returns immediately — it does not wait for the policy to be
ready or for the arm to move, so poll `status` to see what actually happened.

```json
{ "command": "start", "task": "open box flaps" }
```

```json
{ "ok": true }
```

`task` is optional and overrides the configured default for this run.

`self_driven` (boolean, default `false`) makes `task` the goal and has the policy write the
instruction: see [Self-driven runs](#self-driven-runs).

```json
{ "command": "start", "task": "tidy the table", "self_driven": true }
```

#### `set_instruction`

Replaces the task text `infer` is sent, for a person or an outside planner to steer a run.
Valid while a run is `waiting_for_policy` or `running`, self-driven or not; `text` must be a
non-blank string. In a self-driven run it also suspends the policy's own predictions, and one
already in flight is discarded.

```json
{ "command": "set_instruction", "text": "put the cup down" }
```

```json
{ "ok": true }
```

The next `infer` carries the new text. Actions already planned or in flight for the old one
still play out through the usual chunk overlap; the arm is neither held nor flushed.
So an instruction that just misses an `infer` can take about a chunk's playing time
(`n_action_steps / fps`, 2 s for 20 actions at 10 Hz) to affect the arm, and planners must allow
for that.

#### `resume_self_driven`

Hands a run started with `self_driven` back to the policy, which predicts at once from the
original goal. The `set_instruction` text stays in use until that prediction lands.

```json
{ "command": "resume_self_driven" }
```

```json
{ "ok": true }
```

#### Self-driven runs

The policy's [`specs.supports_subtasks`](#specs) must be true. The controller asks it for a
subtask with [`next_subtask`](#next_subtask) before anything moves, sends that text as `infer`'s
task, then asks again every `subtask_interval_s` in the background, so predictions never block a
tick.

- `start` returns before the policy is ready, so an unsupported policy or a failed first
  prediction shows up as `state: "error"` with the reason in `last_error`, not as an error
  reply to `start`. The arm is not moved.
- A later failure (an error, an empty reply, or no answer within `inference_timeout_s`) keeps the
  current instruction, counts in `subtask_failures`, sets `last_error`, and the run goes on. It
  does so however many fail in a row, so watch `instruction_age_s`.
- The policy runs one model call at a time, so an `infer` sent during a prediction waits for it,
  and that wait is part of its latency. What matters is the `infer` and `next_subtask` round trips
  *together* against the chunk's playing time (`n_action_steps / fps`): with 20 actions at 10 Hz,
  the [switch to `sequential`](#execution-timing) comes at about 0.8 s combined. The regime uses
  the worst of the last five latencies, so one collision counts for five inferences. If it shows up
  as `starved_ticks` or a `sequential` `regime`, first make `infer` faster (fewer
  [`num_steps`](#cutting-inference-latency-num_steps)). A longer `subtask_interval_s` makes
  collisions rarer but may not prevent the switch.

#### `stop`

Halts the loop. The arm stays where it is. A `start` sent before `stop` has returned is refused;
send it again once `stop` returns.

```json
{ "command": "stop" }
```

```json
{ "ok": true }
```

#### `status`

The one command to watch while a loop runs.

```json
{ "command": "status" }
```

```json
{
  "state": "running",
  "avg_latency_s": 0.32,
  "expected_latency_s": 0.34,
  "regime": "overlap",
  "rebases": 0,
  "skipped_rows": 0,
  "timing": { "round_trip_s": 0.32, "server_s": 0.3, "compute_s": 0.28, "transport_s": 0.02 },
  "measured_fps": 9.94,
  "clamp_counts": { "delta": 0, "limit": 0, "gripper": 0 },
  "starved_ticks": 0,
  "reanchors": 0,
  "arm_write": "setpoint",
  "stream_interp": "linear",
  "stream_points_sent": 0,
  "last_error": "",
  "goal": "tidy the table",
  "instruction": "pick up the cup",
  "instruction_source": "policy",
  "instruction_age_s": 1.4,
  "self_driven": true,
  "subtask_failures": 0
}
```

What to read it for:

- `state` — `idle`, `waiting_for_policy`, `running`, `stopped`, or `error`.
- `clamp_counts` — **the field to check first.** Counts should stay near zero. A steadily
  climbing `delta` or `limit` almost always means wrong units or wrong joint order, not a
  safety margin doing its job. See [Safety](#safety).
- `measured_fps` — should track configured `fps`. Well below it means the tick itself is
  overrunning (observation assembly, the arm write); see [Performance](#performance).
- `avg_latency_s` — observation-to-landing, recent mean: the number the trigger plans around.
- `expected_latency_s` — what the trigger and the regime switch actually use: the max of the
  last five observation-to-landing intervals, or the chunk duration until the first one.
- `regime` — `overlap` fires on the buffer's remaining time. `sequential` waits for the plan
  to run out and observes at rest, because `2 * expected_latency_s` plus four ticks has
  reached the chunk duration. See [Execution timing](#execution-timing).
- `rebases` — chunks that landed after the plan had run out, so the new plan was pinned to the
  moment the arm resumed rather than blended. Expected at every chunk under `sequential`;
  under `overlap`, a rising value means latency is spiking past what the trigger planned for.
- `skipped_rows` — delta-ee only: due rows skipped because a later row was also due, never
  run late. Always `0` under `joints`.
- `timing` — means over recent inferences, in seconds. `round_trip_s` is the controller's
  whole `infer` call; `server_s` and `compute_s` are the policy's own `server_s` and
  `compute_s` (see [`infer`](#infer)); `transport_s` is `round_trip_s - server_s`. A field is
  `null` when the policy does not report it.
- `starved_ticks` — ticks lost waiting for a chunk to land after the plan ran out, not
  counting the first fill. Cumulative, like `clamp_counts`; waiting is never fatal, so this
  is the only place a quietly stalling loop shows up. Under `sequential` it rises by roughly
  one latency's worth of ticks per chunk; under `overlap` it should stay near zero.
- `reanchors` — cumulative ticks that ran more than a full period late, after which the loop
  resumed its schedule from now instead of replaying the missed ticks. Under
  `arm_write: "stream"`, a tick up to one period late is caught up silently on the fixed grid.
  Other modes start the next tick immediately instead, so arm commands are never packed
  closer than a tick's own work, and an overrun shorter than a period is not counted. A wait
  for a chunk is not counted; see `starved_ticks`.
- `last_error` — non-empty after a failed tick, even when `stop_on_error` is `false` and
  the loop kept going.
- `goal` — the task text given to `start` (or the configured `task`).
- `instruction` — the task `infer` is being sent now.
- `instruction_source` — who set it: `task` (`start`), `policy` (a subtask prediction) or
  `command` (`set_instruction`). Empty, like `goal` and `instruction`, before the first run.
- `instruction_age_s` — seconds since it was last set. A prediction that repeats the current
  text resets it.
- `self_driven` — whether the policy is choosing the instruction: `false` on a plain run,
  from `set_instruction` until `resume_self_driven`, and once the run has ended.
- `subtask_failures` — failed subtask predictions after the first, this run.
- `arm_write` — `"setpoint"` or `"stream"`, echoing the configured value.
- `stream_interp` — `"linear"` or `"cubic"`, echoing the configured value (labels A/B runs).
- `stream_points_sent` — cumulative `TrajectoryPoint`s sent under `arm_write: "stream"`;
  always `0` under `"setpoint"`. The first tick sends the rest point and its motion batch
  together, so this jumps straight from `0` to `1 + n` — a value stuck at `0` while `state`
  is `"running"` means the stream opened but no tick has sent a batch yet — see
  [Smooth servo streaming](#smooth-servo-streaming-arm_write-stream).

#### `trace`

The per-tick record of the last run: `fps`, then parallel arrays `nominal_t`, `sample_t`
(the reference time each target was sampled at), `commanded`, `measured`, `clamped` and
`send_t` (when the target was handed to the arm; under `arm_write: "stream"`, the first
row's `send_t - nominal_t` is how late the driver's clock starts against the stamps).
It answers "was that jerk the policy, the seam, or the clamp?" after the fact. Fetch it
right after a run, before the next `start`, which clears it. `tools/dump_trace.py` turns
it into CSV:

```bash
VIAM_API_KEY=... VIAM_API_KEY_ID=... \
  tools/dump_trace.py --address $FQDN --service vla-controller > run.csv
```

### Gripper variants

A VLA emits one continuous gripper value per tick; Viam offers several ways to
carry it, at different fidelity.

**`arm_joint`** — recommended default. The gripper rides the arm's own joint vector (SO-100-style
drivers commonly expose it as the last joint), so read and write cost no extra round trip.
Value follows `action_units` like every other joint.

```json
{ "type": "arm_joint", "joint_index": 5 }
```

**`do_command`** — proportional control for drivers that expose it through
`DoCommand` rather than the typed API. Requires that the driver implement
`{"get": true}` → `{<read_key>: number}` and `{"set": number}`.
`devrel:so101:gripper` and `viam:ufactory:gripper` both do.

`open_value` and `closed_value` are the driver's own native values at each
extreme and are **required** — there is no safe default, since a percentage
guess would silently saturate a raw-unit driver within the first percent of
its travel. They may run in either direction, which is how this variant
carries a driver whose scale counts *up* toward open.

```json
{ "type": "do_command", "name": "grip",
  "open_value": 95.0, "closed_value": 0.0,
  "write_args": { "wait": false } }
```

> `write_args: {"wait": false}` is worth setting for so-101 and is why
> `write_args` exists. Without it `devrel:so101:gripper` blocks up to ~2s per
> write waiting for the servo to settle — against a 100ms budget at 10 fps. It
> needs `devrel:so101-arm` recent enough to honor the flag (the gripper's
> `set`/`set_position` commands gained it alongside the arm's); an older
> version ignores the key and simply keeps blocking, so setting it is safe
> either way.

```json
{ "type": "do_command", "name": "grip", "read_key": "pos",
  "open_value": 840.0, "closed_value": 2.0 }
```

`name` is required, as for every variant with its own component. `read_key`
defaults to `"position"`. `write_args` must be an object, is merged into the
`set` command, and defaults to `{}`; it may not contain `get` or `set` — those
are the adapter's own protocol keys, and either one silently stops the gripper
tracking the policy.

A reading that normalizes more than 0.25 outside `[0, 1]` is refused rather
than clamped: small excursions are calibration slop (so-101 calls 95 fully
open while the servo reaches 100), but a large one means the configured
endpoints do not describe this driver's scale at all.

> **Gripper writes don't hold up the arm.** The controller sends each `set` from
> a background task, one at a time; a value that comes due while a write is in
> flight replaces any still waiting (latest wins). So a driver that blocks until
> the jaw settles, like the xarm one above (up to 10 seconds, with no way to opt
> out), delays later gripper changes but never the arm's ticks. Each write is
> still bounded by `rpc_timeout_s`, and a failed or timed-out write stops the run
> on the next tick: for the xarm, set `rpc_timeout_s` above its settle time (12).

**`none`** — no gripper channel.

```json
{ "type": "none" }
```

`do_command` hands the controller a normalized `0.0`–`1.0` value
(`0` = fully open), matching how LeRobot datasets typically encode a gripper
channel. `arm_joint` carries degrees, per `action_units`.

> **Not supported: the typed `Gripper` API's `get_current_inputs()`/
> `go_to_inputs()` pair.** It is a *frame-system* interface — one value per
> kinematic DOF, in radians or meters — not an aperture channel, so it only
> carries a usable aperture against a driver whose gripper model is
> **jointed**. `gripper.MakeModel` builds a zero-DOF model, and every driver
> we support (`devrel:so101:gripper` included) is zero-DOF, so the adapters
> that used it could never read an aperture at all. `do_command` is the
> variant that works, and normalizes honestly.

### Arm writes do not wait for settle

Every tick's arm command is sent with `extra=arm_move_extra`, which defaults to

```json
{ "wait": false, "waitAtEnd": false, "interpolate": false }
```

A VLA replaces its setpoint on the next tick, so a driver that blocks until the
arm physically settles would spend the whole tick budget — 100 ms at `fps: 10` —
waiting for a target about to be superseded. Drivers spell "don't wait"
differently and silently ignore keys they do not know, so every spelling ships
together:

| key | driver | why |
|---|---|---|
| `wait` | `devrel:so101:arm` | Defaults to waiting; honours this flag to skip it. |
| `waitAtEnd` | `viam:ufactory:xarm` | Its parsed set is `speed_r`, `speed_d`, `acceleration_r`, `acceleration_d`, `direct`, `waitAtEnd`, `interpolate` — `wait` was dropped and the default `true` polled `GetState` until the arm stopped. Measured at `fps: 10`: every tick overran, 0.26–1.49 s against a 0.100 s budget, so a 10 Hz trajectory replayed at ~2 Hz. |
| `interpolate` | `viam:ufactory:xarm` | `waitAtEnd: false` alone still runs the client-side interpolation loop, one `1/move_hz` sleep per intermediate step, so the cost still scales with the delta. `false` sends the goal as a single servo setpoint. Safe because the [safety layer](#safety) already clamps every per-tick delta to `max_vel_degs_per_sec / fps`. |

`arm_move_extra` **replaces** the default rather than merging into it, so a
driver that needs a key removed (xArm's `direct: true` for point-to-point
instead of servo mode, say) can have it. `{}` sends nothing and restores
whatever blocking behaviour the driver defaults to. Values must be real
booleans — xArm compares `extra["waitAtEnd"] == false`, so `0` or `"false"`
would silently keep the arm blocking.

Note this is the *arm* channel only. The gripper's equivalent is opt-in: set
`write_args: {"wait": false}` on a `do_command` block, as the so-101 example
above does. Under `arm_write: "stream"`, the same `extra` is passed once, when
the stream opens, rather than on every tick.

### Smooth servo streaming (`arm_write: "stream"`)

`arm_write: "setpoint"` (the default) sends one `move_to_joint_positions` per control
tick: one servo setpoint every 33 ms at `fps: 30`. The xArm snaps to each and holds it
until the next lands, a visible buzz; UFactory's guidance for servo mode is 100 Hz or
more. The driver's unary RPC interpolates a single target up to 100 Hz itself, but its
streamed RPC, `move_through_joint_positions_streamed`, sends each `TrajectoryPoint`
verbatim at its stamped time, so under `arm_write: "stream"` the controller densifies.

What gets sent: `round(stream_hz / fps)` interpolated points per tick (100 at
`fps: 30` rounds to 3 per tick, 90 Hz), stamped one tick ahead of the tick's *nominal*
start on the loop's fixed schedule, not of when the tick happened to run, so tick-to-tick
jitter in the control loop never reaches the arm. The lead matters because a point that arrives past its stamp is sent immediately, and a
stream where every point is late collapses back into bursts at `fps`. The mandatory
rest point at `time=0` ships in the *same* batch as tick one's motion points: which
point a driver anchors its clock on is version-dependent, and keeping both together
keeps either anchor within one transport hop of the controller's clock.

Densification: `stream_interp: "linear"` moves at constant velocity within each tick,
so velocity steps at every policy action. `"cubic"` (the default) uses a monotone cubic
Hermite segment per tick: it starts at the previous segment's ending velocity and ends at
this tick's average velocity, so it needs no lookahead and adds no latency. Every point
stays between the tick's two targets, and the segment still ends exactly on the target.
A direction reversal, or chords that alternate between large and small, still step
(unsmoothed policy jitter can be slightly worse than linear; keep `smooth_rows` on), and
the speed between points can briefly exceed the tick's average, by up to ~1.3× on
SO-101 traces. `tools/densify_replay.py` replays a dumped trace through both.

Lifecycle: one stream per run, opened in `start` after every other pre-motion check.
Nothing is sent until the first tick, so a driver without the RPC is refused there,
before the arm has moved. `arm_move_extra` goes once, as the stream's `extra`. `stop`
and any run-ending error half-close the stream, and the driver waits for the arm to
stop before the RPC ends.

Servo response: the driver writes each point at its stamp, and the stamp is the
moment the point is due, so the servo only starts toward it then and arrives late
by its response time. A setpoint has no such gap: it is sent a tick before it is
due. `stream_lead_s` samples each point that many seconds further ahead on the plan;
the stamps do not move. Measured on an SO-101, streamed points arrived 38–56 ms late
on most joints against 16–36 ms for setpoints, with no late points reported by the
driver and the clock anchored within 3 ms; 0.05 is the starting value there.

Requirements and fallback: `viam-sdk` >= 0.82.0, which this module already
depends on, and an xArm module at or after `d83b4d9` (2026-09-15). `"setpoint"` stays
the default and the fallback. The safety clamp enforces the same `max_vel_degs_per_sec`
on both paths: every interpolated point lies between two already-clamped targets, so
streaming changes how often a target is sent, not how far it may move per tick; under
`stream_interp: "cubic"` the speed between points can briefly exceed the tick's average
(see Densification above). The clamp
measures a target against the arm's position now, and a streamed target is sampled
`2/fps + stream_lead_s` ahead rather than `1/fps`, so its per-tick allowance is scaled
by that many ticks (logged at configure time). Unscaled, 120 °/s on an SO-101 clamped
motion at roughly 40–55 °/s.

### Full worked example

```json
{
  "policy_service": "vla-policy",
  "arm": "my-arm",
  "cameras": {
    "observation.images.top": "cam-top",
    "observation.images.wrist": "cam-wrist"
  },
  "task": "pick up the red block",
  "fps": 10.0,
  "state_joint_indices": [0, 1, 2, 3, 4],
  "state_units": "degrees",
  "action_units": "degrees",
  "gripper": { "type": "arm_joint", "joint_index": 5 },
  "safety": {
    "max_start_delta_degs": 15.0,
    "max_vel_degs_per_sec": 60.0,
    "joint_limits_degs": [
      [-110, 110], [-90, 90], [-90, 90], [-90, 90], [-180, 180], [0, 90]
    ],
    "stop_on_error": true
  },
  "image_encoding": "jpeg",
  "jpeg_quality": 90
}
```

Note that `safety.max_joint_delta_degs` is **omitted**, not given some independent
number: it is derived from `max_vel_degs_per_sec / fps` (`60.0 / 10.0 = 6.0` deg/tick
here). If both are given, they must agree, or configuration fails loudly — see [Safety](#safety).

## Units

**This is the section that saves the most debugging time.** Viam arms always report and
accept **degrees** (`JointPositions.values`). A LeRobot checkpoint was trained on
whatever units the recording robot used, which is frequently *not* degrees — SO-100
datasets in particular are commonly recorded in radians, or as normalized joint
positions (this module supports the first two; see [Limitations](#limitations) for `normalized`).

`state_units` and `action_units` tell the controller which unit the checkpoint expects
on each side of inference — the arm's degrees are converted before being sent to the
policy, and the policy's output is converted back to degrees before being sent to the
arm.

**Worked example.** Suppose an SO-100 checkpoint was recorded through a driver that
reports and expects radians, but the Viam SO-100 driver reports and accepts degrees.
Add `state_units`/`action_units` to an otherwise ordinary controller config:

```json
{
  "policy_service": "vla-policy",
  "arm": "my-arm",
  "cameras": { "observation.images.top": "cam-top" },
  "state_joint_indices": [0, 1, 2, 3, 4],
  "state_units": "radians",
  "action_units": "radians"
}
```

The controller reads the arm's joint positions in degrees, converts to radians before
calling `infer`, and converts the returned action back to degrees before commanding the
arm — so a `move_to_joint_positions` call from a policy whose whole world was radians
still lands the arm at the position it actually meant.

Getting this wrong does not usually crash anything — it produces motion that is off by
a factor of ~57 (degrees vs. radians) or wildly rescaled (normalized vs. either), which
the safety layer's delta clamp will silently absorb into constant clamping. That is
exactly why `clamp_counts` exists: see [Safety](#safety) below.

### Per-segment units, under `action_space: "delta-ee"`

A joint vector is one quantity end to end, which is why a single unit string describes
it. A delta-EE vector is not: the 9-dim state is 3 lengths followed by 6 dimensionless
rotation-matrix entries, and the 6-dim action is 3 lengths followed by 3 angles. So
`state_units` and `action_units` become objects there, naming a unit per segment:

```json
{
  "state_units":  { "translation": "millimeters", "rotation": "unitless" },
  "action_units": { "translation": "millimeters", "rotation": "radians" }
}
```

Those are the defaults — what the `viam-sequence-to-lerobot` converter emits — so a
checkpoint built from it needs neither key. Set them only for a checkpoint recorded in
other units, e.g. `{"translation": "meters", "rotation": "degrees"}`.

`translation` accepts `millimeters` or `meters`; the action's `rotation` accepts
`radians` or `degrees`. The state's `rotation` accepts only `unitless`, because those
six numbers are direction cosines under every checkpoint — it is spelled out as a
one-value field rather than hidden so that writing `"radians"` there is reported as an
error instead of quietly ignored.

Passing the plain string form under `delta-ee` is rejected. One unit cannot describe a
vector that mixes millimetres with radians, and applying it to the whole thing is how a
translation gets multiplied by pi/180.

## Safety

Everything in this section describes `action_space: "joints"`; the delta-EE clamps are
below it.

Applied to every action, in this fixed order, before it reaches the arm:

1. **Reject NaN/Inf** in the action vector — fail the whole chunk, never try to clamp it.
2. **Dimension check** against the current measured arm state.
3. **Per-step delta clamp**, against the arm's **currently measured** position (not the
   last commanded one — so a stalled arm cannot accumulate an ever-growing command).
4. **Joint limit clamp**, from the optional `safety.joint_limits_degs`. The list is
   indexed **in action-vector order** — one `[min, max]` pair per action dimension, in
   the same order the policy emits and `state_joint_indices` defines — with a trailing
   gripper pair only when `gripper.type == "arm_joint"`. It is **not** indexed by Viam
   joint order. Config validation enforces
   `len(joint_limits_degs) == len(state_joint_indices) + (1 if gripper.type == "arm_joint" else 0)`.
   When absent, this layer is skipped and a warning is logged once at start, naming the
   arm driver as the sole limit authority.
5. **There is no driver-side kinematic ceiling.** The calls that would carry one —
   `move_through_joint_positions` (via `MoveOptions`) and
   `move_through_joint_positions_streamed` (via each `TrajectoryPoint`'s
   `KinematicConstraints`) — are reachable on the `viam-sdk` >= 0.82.0 this module
   requires, but this module sets no constraint on them, so the velocity bound is
   still enforced entirely by layer 3:

   ```
   max_joint_delta_degs = max_vel_degs_per_sec / fps
   ```

   `max_vel_degs_per_sec` is the operator-facing knob (reasoning in degrees/second is
   what a human actually does); the controller derives and logs the per-tick budget this
   implies at `reconfigure()` time. If both `max_vel_degs_per_sec` and
   `max_joint_delta_degs` are configured, they must agree (within floating-point
   tolerance) or configuration fails — silently preferring one over a contradictory
   other would hide an operator mistake instead of surfacing it. `safety.max_start_delta_degs`
   covers the large-initial-jump case a driver-side kinematic ceiling would otherwise soften.
6. **Every clamp is logged and counted**, split by layer, in `status.clamp_counts`
   (`delta` / `limit` / `gripper`). **Persistent clamping is the single most likely
   sign of wrong units or wrong joint order** — it is deliberately loud rather than
   silently "handled."

The trailing gripper channel (`do_command`) is exempt
from the degree-shaped delta and limit clamps — it gets its own `[0, 1]` clamp instead,
counted separately as `clamp_counts["gripper"]`.

**First-move guard.** The first action of the first chunk can be arbitrarily far from
the arm's actual current pose — a policy handed an unfamiliar initial pose can output
anything. `start` refuses outright if that first action exceeds
`safety.max_start_delta_degs`. Refusing beats slowly moving the arm somewhere nobody
asked for.

### `action_space: "ee-pose"`

`"ee-pose"` runs a checkpoint that observes and emits **absolute end-effector poses** for
one or more limbs, each in its `reference_frame` (default `world`). State and action rows have the same layout, with `L`
limbs in config order:

| | dims | layout |
|---|---|---|
| pose, per limb | 9 | `x, y, z` in millimetres, then the first two **rows** of the 3x3 rotation matrix, row-major (the `delta-ee` state layout) |
| grip, per limb | 1 | normalized closure, `0` = open; all grips come after all poses |

So the policy's state and action are both `10 * L` dimensions; a policy that declares anything
else is refused before any motion. Poses are read with the motion service's
`get_pose(frame, reference_frame)`; poses are streamed with its `teleop_start` / `teleop_move` /
`teleop_stop` DoCommands (RDK 1.17+), so one pipeline plans all limbs jointly. Each limb's
gripper is a `do_command` gripper, written alongside the pose.

A lerobot-training `ee` checkpoint is in each arm's base frame, so set
`reference_frame: "<arm>_origin"` on each limb (for example `"left-arm_origin"`); the limb's `frame`
must sit at zero offset from the arm's end, so its pose there equals the arm's `EndPosition`.

```json
{
  "action_space": "ee-pose",
  "policy_service": "praxis",
  "motion": "builtin",
  "limbs": [
    {"name": "left", "arm": "left-arm", "frame": "left-gripper",
     "gripper": {"name": "left-gripper", "open_value": 100, "closed_value": 0}},
    {"name": "right", "arm": "right-arm", "frame": "right-gripper",
     "gripper": {"name": "right-gripper", "open_value": 100, "closed_value": 0}}
  ],
  "cameras": { "top": "top" },
  "fps": 15,
  "safety": { "max_tcp_vel_mms_per_sec": 600, "max_tcp_rot_vel_rads_per_sec": 3.0, "max_start_delta_mm": 50 }
}
```

**Safety.** The per-tick Cartesian clamps (`max_tcp_*`) apply per limb against the pose last
*commanded*, not the measured one: teleop trails the stream by a tick or two, and clamping
against a lagging measurement would throttle every tick. Two checks bound what that allows:

- `safety.max_start_delta_mm` — the first target is checked against the measured pose and
  refused outright past this distance. It bounds translation only; rotation is clamped per tick.
- `safety.max_lead_mm` — RDK's teleop planner swallows its own failures (unreachable pose, IK,
  collision) and `teleop_move` still succeeds, so the commanded pose could walk away from the
  arm and then be played in one unlimited jump. Every later tick compares the previous commanded
  pose with the measured one and stops the run with an error past this distance.

The clamped pose that was actually sent, not the raw policy row, is what the `trace` records.
Every way out of a run (error, `stop`, reconfigure) sends `teleop_stop` and stops each arm.

**Rejected under `ee-pose`:** top-level `arm`, `state_joint_indices`, `gripper`, `state_units`,
`action_units`, `arm_write: "stream"`, and the joint-space `safety` keys. Defaults differ:
`smooth_rows` is `0`, `blend_s` is `2/fps`, and `rpc_timeout_s` uses the slow floor.

**Collisions are not checked by teleop today.** RDK's teleop currently ignores
`MoveRequest.constraints`, so collisions are allowed; the frame system's own geometry must
not self-collide.

### `action_space: "delta-ee"` — Cartesian clamps

`move_to_position` carries no notion of "this delta represents one 100 ms tick". It takes
a pose and drives to it at whatever speed the driver chooses. So a policy emitting an
out-of-distribution delta would have it executed at full driver speed, and bounding the
delta is the only thing standing between a bad chunk and a fast, large tool motion —
exactly the role `max_joint_delta_degs` plays above.

Two per-tick ceilings, on the magnitude of each half of the action:

| | config key | default | per-tick statistics of the reference training data |
|---|---|---|---|
| translation, `norm(delta[:3])` | `safety.max_tcp_delta_mm` | 40 mm | median 9.31 mm, p99 28.40 mm, max 96.83 mm |
| rotation, `norm(delta[3:])` | `safety.max_tcp_rot_delta_rads` | 0.12 rad | median 0.0142, p99 0.0807, max 0.3246 |

Each default sits about 1.4x above the p99, so in-distribution motion never clamps and
`clamp_counts` stays a real signal — and below the largest single tick in the recording,
which at 10 fps would be 968 mm/s of tool travel. That second half is deliberate: those
extremes are a handful of frames out of 34,670, and a policy emitting one every tick is
out of distribution rather than in a hurry.

As on the joints path, the operator-facing knob is a **velocity**
(`safety.max_tcp_vel_mms_per_sec`, `safety.max_tcp_rot_vel_rads_per_sec`) and the
per-tick ceiling is derived as `vel / fps`. Setting both is allowed only if they agree.
`reconfigure()` logs the ceiling and the tool speed it implies, because
`move_to_position` accepts no speed argument and there is nowhere else to read it off.

Both clamps **scale** the 3-vector by a single factor rather than clipping it
component-wise, so the commanded direction is preserved and only the step length
shortens. Component-wise clipping would turn a `(100, 10, 0)` mm step into `(40, 10, 0)`
— a different heading than the policy asked for. Counted as `clamp_counts["translation"]`
and `clamp_counts["rotation"]`, reported by `status` exactly like the joints counters.

There is no start-delta clamp here. A delta-EE action is already a delta, so the first
tick's magnitude is the same quantity every later tick's clamp measures.

**Joint limits are the arm driver's job on this path.** `safety.joint_limits_degs` has no
Cartesian analogue and is rejected under this action space rather than accepted and
ignored; out-of-range and unreachable targets are refused by the driver's own inverse
kinematics when `move_to_position` is called. Whether that call plans around obstacles
depends on the driver: `viam:ufactory:xarm` delegates it to the arm's configured motion
service (see [`action_space`](#action_space)); a driver that implements it directly does
no obstacle avoidance at all.

## Performance

Measured on Apple Silicon (MPS), `lerobot/smolvla_base`:

| | |
|---|---|
| `predict_chunk` latency | **~5.3 s** |
| `n_action_steps` | 50 |
| Motion a chunk buys at `fps: 10` | 5.0 s |

**Inference is slower than the motion it produces on Apple Silicon.** At ~5.3 s against a
5.0 s chunk the controller runs in the `sequential` regime (below): the arm moves roughly
half the wall-clock time, in 5-second freezes. RTC cannot do this job instead — RTC needs
`delay < chunk_length` to function at all, and here `delay` (~53 steps) exceeds
`chunk_length` (50 steps). Levers that move you toward the `overlap` regime: lower `fps`
(a chunk buys more wall-clock time per inference), a smaller/faster checkpoint, or fewer
denoising steps. **For anything resembling a live demo, the x86+CUDA target remains the
practical answer** — the numbers above are Mac-specific.

The controller and the policy share one process and one event loop. Camera decode and
encode on the controller, and image decode on the policy, run in threads (one per
camera), so image work no longer stalls control ticks. Before this, an Orin Nano ran at
2.67 of a configured 10 fps.

### Observation history (`n_obs_steps > 1`)

The controller reads `n_obs_steps` from the policy's `specs`. With `1` (most policies)
requests are unchanged. With `n > 1` (diffusion is typically trained with `2`) each
inference captures a burst of `n` observations, `1/fps` apart, and sends `images[key]` and
`state` as lists of `n`, oldest first, as the policy's [`infer`](#infer) expects; the last is
the current observation and sets `t_obs`. The burst adds about `(n - 1) / fps` before the request leaves. The controller measures
that capture time per inference (the max of the last five, like the latency; `(n - 1) / fps`
until the first is measured) and adds it to `expected_latency`, so the overlap/sequential
choice and the inference trigger include it. The `status` latency (`avg_latency_s`) is
observation-to-landing and excludes the burst time.

Each capture starts at least `1/fps` after the previous one started, so no gap is shorter than
the training spacing; a slow read lengthens its gap instead. `status.obs_gaps_s` shows the last
burst's actual gaps, and a warning is logged (at most once per 10 s) when any gap is outside
0.75-1.5 x `1/fps`. A failed read in any frame fails the observation. A policy reporting
`n_obs_steps < 1` fails at `start`. There is no config key; it follows the policy.

In the `sequential` regime the burst sees the arm at rest, so its frames carry no motion:
inherent to observing at rest. History matters in the `overlap` regime.

### Execution timing

Every chunk is placed on a time axis. Row i of a chunk inferred from an
observation at `t_obs` means "be here at `t_obs + (i+1)/fps`", and each tick
commands the reference at the instant its target is due at the arm (two ticks
ahead under `arm_write: "stream"`, one under `"setpoint"`). Rows whose moment
has passed are never executed, so there is nothing stale to drop or to tune.

- When a chunk lands while the previous plan still has rows ahead, the new
  plan crossfades in over two ticks (smoothstep). Under `delta-ee` it switches
  outright.
- Inference fires when the plan has less than `expected_latency` plus four
  ticks left (two for the crossfade, two of margin). `expected_latency` is
  measured: the max of the last five observation-to-landing intervals, and the
  chunk duration until the first one exists.
- A wait for a chunk longer than 30 s fails the tick (and the run, under the
  default `stop_on_error`).
- `smooth_rows` (default 7; `0` under `delta-ee`): each landing chunk's joint
  columns are smoothed once with a quadratic least-squares fit over that many
  rows. The whole chunk is known in advance, so the filter looks both ways and
  adds no lag; at the chunk's ends the window shifts inward instead of padding.
  Measured on an SO-101 with `smolvla-so101-mug`, the raw commands reversed
  direction on 45–71% of moving ticks, against 0–4% in the teleop recordings
  the model was trained on; 7 rows brings that to 2–6% and moves the path by
  under 0.7° RMS. The gripper column is held, not interpolated, and is left alone.

`start` first runs one full round trip (observation, request, reply) and
discards the chunk. The policy's `warmup_inferences` feed synthetic input
straight to the model, so the first real request still pays the cameras' first
frames, image encoding and resizing, and the real task's tokenization. Measured,
that outlier would be the first latency sample, and it alone picks the regime
below. A failed or timed-out warm-up is logged and the run starts anyway.

With one inference in flight, chunks land at most one per latency, and each
is observed only when the previous one lands. So once
`2 * expected_latency` plus four ticks reaches the chunk duration,
overlapping would starve between landings, or observe mid-chunk and land rows
the arm has already passed. The controller then switches to the `sequential`
regime: it waits for the plan to run out, observes at rest, and runs the whole
next chunk. `status.regime` says which is active.

`mode`, `merge`, `blend_ticks`, `queue_threshold` and `actions_per_chunk` were
removed; a config that still sets one fails validation with its replacement.
The crossfade, the trigger margin and the timeout are fixed: tuning them never
changed a result on the robot.

### Cutting inference latency: `num_steps`

Latency decides the regime: `overlap` needs `2 * expected_latency` plus four ticks to
stay under the chunk duration, and the shorter the latency the fresher every executed row.
smolvla's `num_steps` (10 by default) is the flow-matching step count and the dominant
tunable term in that latency. Measured on the Jetson Orin with `smolvla-box-bot-subtasks`:
1.07 s at 10 steps, 0.66 s at 5, 0.58 s at 4, roughly 0.25 s fixed plus 0.08 s per step.
At 30 fps the 50-step chunk is 1.67 s and four ticks are 0.13 s, so overlap needs latency under about 0.77 s: 4 or 5 steps fit, 10 runs `sequential`.
Set `num_steps` on the `#policy` service to trade some action quality for speed, and
measure both: `avg_latency_s` and `regime` in the controller's `status` for the speed,
`tools/replay_eval.py` for the quality. The `#policy` `specs` report the value in force.

## Limitations

- **The controller does not run RTC.** The `#policy` service accepts an `rtc` block on
  `infer` and returns `raw_actions` for a caller that runs real-time chunking itself, but
  the controller has no RTC scheduler. Deferred
  until CUDA latency is measured: RTC needs `delay < chunk_length` to function at all,
  and on the measured Apple Silicon numbers `delay > chunk_length`. The reference buffer
  (see [Execution timing](#execution-timing)) is the
  shipped answer to slow inference; it crossfades each seam on the time axis but does not
  condition the new chunk on the old one the way RTC would.
- **`state_units`/`action_units: "normalized"` is unsupported.** It needs a source of
  per-joint min/max (dataset stats vs. explicit config) that is an open design question.
  Only `degrees` and `radians` are accepted under `action_space: "joints"`.
- **`action_space: "delta-ee"` has no gripper channel.** The reference recording captured
  the arm's `EndPosition` and six joint values only — no gripper component, no seventh
  joint — so the checkpoint cannot command jaw aperture and a non-`none` `gripper` block
  is rejected. Drive the gripper out of band.
- **Joint limits are not enforced by this service under `action_space: "delta-ee"`.**
  `safety.joint_limits_degs` has no Cartesian analogue on the `move_to_position` path;
  the arm driver's own inverse kinematics refuses out-of-range and unreachable targets.
  Obstacle avoidance on that path depends entirely on how the driver implements
  `move_to_position` (see [`action_space`](#action_space)).
- **Relative-action checkpoints are refused under RTC**, not silently mishandled: with
  `rtc.enabled` on a policy that supports RTC the load fails, and an `infer` carrying
  rows in `rtc.prev_chunk_left_over` is an error even with it off. RTC's
  prefix would need re-anchoring against the cached raw state that this module does not
  yet implement, and applying guidance in the wrong coordinate frame would produce
  plausible-looking but wrong motion. The controller, which does not run RTC, is unaffected.
- **No driver-side velocity/acceleration ceilings.** The calls that would carry one —
  `move_through_joint_positions` (via `MoveOptions`) and `move_through_joint_positions_streamed`
  (via each `TrajectoryPoint`'s `KinematicConstraints`) — are reachable on `viam-sdk`
  >= 0.82.0, but this module sets no constraint on them, so the velocity bound still
  lives entirely in the safety layer's per-tick clamp (see [Safety](#safety)).
- **`dtype` only applies to pi05, fineart_vla, cosmos3 and xvla.** Casting weights after load with
  `policy.to(dtype=...)` breaks inference (the deserialized `DeviceProcessorStep` has
  `float_dtype=None` and keeps emitting float32), so `dtype` is instead set on the config before
  `from_pretrained`, which only those policies honor. Other policies log a warning and keep
  the checkpoint's dtype. pi0 and evo1 also read `config.dtype` but are left out on purpose until
  they have been tested, so the module ignores `dtype` for them with a warning.

## Development

```bash
mise run test        # fast suite: no torch, no network, seconds
mise run test-all     # everything, including integration/differential (needs the lerobot extra)
uv sync --extra lerobot  # required once before test-all, or before running integration/differential directly
```

### Validating a checkpoint — `tools/replay_eval.py`

Open-loop action-error replay: feeds a training episode's own observations through
the deployed `policy` service and diffs the predicted chunk against the actions the
dataset recorded. This is the only check here with a ground-truth answer, and it is
what separates a bad observation pipeline (units, joint order, camera assignment,
image geometry, task string) from a weak policy — on a robot the two look identical.

```bash
uv pip install 'lerobot[dataset]'   # once; deliberately not in the `lerobot` extra
export VIAM_API_KEY=... VIAM_API_KEY_ID=...

# is the MODEL faithful?
mise run replay-eval -- --address $FQDN --repo-id you/box-flaps --episode 0

# is the PIPELINE faithful? same frames, your camera geometry + controller resize
mise run replay-eval -- --address $FQDN --repo-id you/box-flaps --episode 0 \
    --camera-resolution 640x480 --image-fit pad
```

If the dataset's image keys differ from the policy's slots — normal for a fine-tuned
checkpoint, whose `camera1`/`camera2` slot names are what lerobot's
`RenameObservationsProcessorStep` rewrote the dataset's own key names onto — map them
explicitly:

```bash
mise run replay-eval -- --address $FQDN --repo-id you/box-flaps \
    --key-map observation.images.realsense_cam=observation.images.camera1 \
    --key-map observation.images.wrist=observation.images.camera2
```

The tool will not guess this, even when the counts match. Slot names carry no trace of
which physical camera each one held, and a policy fed swapped views still produces
confident, plausible motion — the hardest failure to spot on a robot. Run both
orderings instead: the one with dramatically lower action error is correct, and it is
also the ground truth for the controller's own `cameras` mapping.

Read the two runs against each other, not either one's absolute value: clean model
run + dirty pipeline run means the fault is entirely in observation wiring. Within a
run, error at horizon offset `k=0` that is already large points at units or joint
order; error that starts small and grows with `k` is ordinary open-loop drift.
Low error here is **necessary but not sufficient** — it cannot detect compounding
closed-loop error, only rule out the config faults.

`--self-check` runs the metric and geometry paths offline, with no network or dataset.

- `mise run test` runs `pytest -m 'not integration and not differential'` — this is the
  suite that must stay green (and torch-free) in a base `uv sync`, with no `lerobot`
  extra installed at all: everything except `lerobot_backend.py` and the integration
  tests never imports torch.
- `mise run test-all` runs the full suite, including `@pytest.mark.integration` (a real
  `lerobot/smolvla_base` checkpoint against a fake robot — no hardware) and
  `@pytest.mark.differential` (the controller's image resampling checked against
  lerobot's own preprocessing, on both the pinned SHA and `main`). Both need
  `uv sync --extra lerobot` first.
- **Releasing:** publish a GitHub release whose tag is the module version (for example `v0.2.0`).
  `.github/workflows/deploy.yml` then pushes `meta.json` to the registry and runs
  `viamrobotics/build-action`, which executes the `build` block of `meta.json` on Viam's cloud
  builders for `linux/arm64` and `linux/amd64` and uploads the result under that tag. It needs the
  `viam_key_id` and `viam_key_value` repository secrets. The wheel's own version in `pyproject.toml`
  stays static; the registry version is the tag, and `setup.sh` reinstalls the wheel on every reload.
- `mise run build` / `mise run package` build the wheel and the deployable
  `module.tar.gz` (`meta.json` + `run.sh` + `setup.sh` + the wheel + `requirements/` exported from `uv.lock` — no `docs/`, so
  internal specs and plans never leak to the module registry).
- `tools/export_requirements.py` writes `requirements/core.txt`, `base.txt` and one file per
  policy-type extra from `uv.lock`; `mise run package` runs it. After changing dependencies,
  run `uv lock` and the per-type extras in `pyproject.toml` stay in sync with
  `TYPE_FILES` in `src/vla/policy/installer.py`.
