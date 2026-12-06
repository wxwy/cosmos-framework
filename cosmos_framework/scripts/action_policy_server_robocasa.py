# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""HTTP inference server for RoboCasa action policies using OmniMoTModel.

Mirrors ``action_policy_server_libero`` (same endpoints, same request format) with the
additions the RoboCasa recipe needs: an optional ``"state"`` field carrying the current
end-effector pose, which is prepended to the action sequence as the clean conditioning
frame at index 0 for checkpoints trained with ``use_state=True``.

The server exposes two endpoints:

- POST /predict: run policy inference.
  - Input: {"image": "<base64_png>", "prompt": "<task>", "domain_name": "<name>", "image_size": <int>}
  - Output: {"action": [[a0, a1, ...], ...], "video": ["<base64_png>", ...]}
- GET /info: model / runtime info (run_name, checkpoint, sampling params, ...).

The server can load either a training-time DCP checkpoint or a consolidated
Hugging Face/safetensors checkpoint directory. To match the standard OSS
inference flow, export DCP checkpoints as a separate step first:

  PYTHONPATH=. python -m cosmos_framework.scripts.export_model \
    --checkpoint-path /path/to/job/checkpoints/iter_000020000 \
    --config-file /path/to/train-output/config.yaml \
    -o /path/to/train-output/model

Example:

  PYTHONPATH=. python -m cosmos_framework.scripts.action_policy_server_robocasa \
    --checkpoint-path /path/to/train-output/model \
    --port 8000

Direct DCP loading also works when given the matching training config:

  PYTHONPATH=. python -m cosmos_framework.scripts.action_policy_server_robocasa \
    --checkpoint-path /path/to/job/checkpoints/iter_000020000 \
    --config-file /path/to/train-output/config.yaml \
    --port 8000
"""

from cosmos_framework.inference.common.init import (  # noqa: F401  (is_rank0 may be useful for logging)
    init_script,
    is_rank0,
)

init_script()

import base64
import binascii
import datetime
import hashlib
import io
import json
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pydantic
import torch
import tyro
from omegaconf import DictConfig
from PIL import Image

# Action-specific helpers live in the in-tree project tree. Imports stay as
# `projects.cosmos3.vfm.*` and are auto-rewritten to `cosmos3._src.vfm.*` by the
# cosmos-framework release script.
from cosmos_framework.data.generator.action.utils.action_processing import (
    ActionProcessingRecord,
    make_batched_action_processing_fields,
)
from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.utils.json_formatter import ActionPromptJsonFormatter
from cosmos_framework.data.generator.action.utils.transforms import (
    build_sequence_plan_from_mode,
    remove_reflection_padding,
)
from cosmos_framework.inference.args import OmniSetupArgs, OmniSetupOverrides
from cosmos_framework.inference.common.args import CheckpointOverrides, ConfigFileType, tyro_cli
from cosmos_framework.inference.common.config import deserialize_config_dict
from cosmos_framework.inference.common.init import init_output_dir
from cosmos_framework.inference.g2_cache_budget import DEFAULT_CACHE_BUDGET, CacheBudget
from cosmos_framework.inference.inference import OmniInference
from cosmos_framework.inference.robocasa_batch_transactions import (
    BatchedSessionTransactions,
    BatchOutput,
    MediaCandidate,
)
from cosmos_framework.inference.robocasa_composite_visual import prepare_robocasa_composite_frame
from cosmos_framework.inference.robocasa_local_memory_policy import RoboCasaLocalMemoryPolicyAdapter
from cosmos_framework.inference.robocasa_m3_prediction import (
    GOALS,
    INITIAL_GOAL_LANGUAGE_VERSION,
    PREDICTIONS,
    VerifiedGoalText,
    matches_initial_goal_origin,
    model_context,
)
from cosmos_framework.inference.robocasa_session_transactions import (
    MAX_BODY,
    Reply,
    SessionTransactions,
    digest,
    identifier,
    json_bytes,
    monotonic_clock_domain,
    strict_json,
    transaction_capacity,
)
from cosmos_framework.scripts.action_policy_server_utils import (
    DEFAULT_FALLBACK_OUTPUT_DIR,
    disable_runtime_ema_for_frozen_config,
    get_local_ip,
    maybe_init_distributed,
)
from cosmos_framework.utils import log
from cosmos_framework.utils.lazy_config import instantiate

_DEFAULT_ACTION_CHUNK_SIZE = 32  # RoboCasa recipe chunk_length; only a fallback when the config omits it
ActionNormalization = Literal["auto", "meanstd", "minmax", "quantile", "quantile_rot"]
ResolvedActionNormalization = Literal["meanstd", "minmax", "quantile", "quantile_rot"]

_DURATION_FPS_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
_RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."

# Viewpoint tag for the concat_view (third-person + wrist) composite the client sends;
# matches the dataset's _VIEWPOINT_BY_CAMERA["concat_view"]. Used only when the experiment
# trains with JSON-structured prompts (format_prompt_as_json=True).
_JSON_VIEWPOINT = "concat_view"


# ---------------------------------------------------------------------------
# Pre/post processing helpers (copied verbatim from the previous server, with
# minor adjustments so config-introspection helpers also accept plain dicts).
# ---------------------------------------------------------------------------


def _augment_prompt_with_metadata(
    prompt: str,
    *,
    t_frames: int,
    fps: int,
    height: int,
    width: int,
    append_duration_fps: bool = True,
    append_resolution_info: bool = True,
) -> str:
    """Append duration/FPS and resolution metadata to match training-time augmentation.

    Mirrors ``DurationFPSTextTimeStamps`` and ``ResolutionTextInfo`` augmentors
    from the Action training transform pipeline.  Only appends each piece when the
    corresponding flag is ``True`` (matching the training config).
    """
    if append_duration_fps:
        duration = t_frames / fps
        sep = " " if prompt.rstrip().endswith(".") else ". "
        prompt = prompt + sep + _DURATION_FPS_TEMPLATE.format(duration=duration, fps=fps)
    if append_resolution_info:
        sep = " " if prompt.rstrip().endswith(".") else ". "
        prompt = prompt + sep + _RESOLUTION_TEMPLATE.format(height=height, width=width)
    return prompt


def _extract_bool_from_config(config: Any, key: str, default: bool) -> bool:
    """Recursively search dataloader_train config for a boolean flag."""

    def _search(obj: Any) -> bool | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj:
                val = obj[key]
                if isinstance(val, bool):
                    return val
            iterable = obj.values()
            for v in iterable:
                result = _search(v)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            result = _search(dl_train)
            if result is not None:
                return result
    except Exception:
        pass
    return default


def _extract_str_from_config(config: Any, key: str) -> str | None:
    """Recursively search dataloader_train config for a string field."""

    def _search(obj: Any) -> str | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj:
                val = obj[key]
                if isinstance(val, str):
                    return val
            iterable = obj.values()
            for v in iterable:
                result = _search(v)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _extract_chunk_length_from_config(config: Any) -> int | None:
    """Try to extract chunk_length from the experiment's dataloader config.

    Recursively searches ``config.dataloader_train`` for ``chunk_length`` or
    ``num_action_per_chunk`` to determine the action chunk size the model was
    trained with.  Returns ``None`` when neither key is found.
    """

    def _search(obj: Any, keys: tuple[str, ...] = ("chunk_length", "num_action_per_chunk")) -> int | None:
        if isinstance(obj, (DictConfig, dict)):
            for key in keys:
                if key in obj:
                    val = obj[key]
                    if isinstance(val, int):
                        return val
            for v in obj.values():
                result = _search(v, keys)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _extract_raw_action_dim_from_config(config: Any) -> int | None:
    """Derive the RoboCasa action width from the experiment's dataset settings.

    The width is a function of the dataset contract, not a free parameter:
    ``use_base_action=False`` is the 10-D arm-only contract, and with the base
    channels it is 15-D for ``base_encoding="raw"`` or 20-D for ``"ego"``.  This
    mirrors ``RoboCasaLeRobotDataset.action_dim``.  Returns ``None`` when the
    config carries no RoboCasa dataset node to read.
    """
    use_base_action = _extract_bool_from_config(config, "use_base_action", default=False)
    if not use_base_action:
        # Absent as well as explicitly False. Only claim the 10-D contract when the
        # config really is a RoboCasa one; otherwise leave the width unresolved.
        if _extract_str_from_config(config, "base_encoding") is None:
            return None
        return 10
    base_encoding = _extract_str_from_config(config, "base_encoding")
    if base_encoding == "raw":
        return 15
    if base_encoding == "ego":
        return 20
    return None


def _strip_data_url_prefix(b64: str) -> str:
    # Accept "data:image/png;base64,...." as well as raw base64.
    if "," in b64 and b64[:64].lower().startswith("data:"):
        return b64.split(",", 1)[1].strip()
    return b64.strip()


def _b64decode_loose(b64: str) -> bytes:
    """
    Decode base64 permissively.

    The simulator/client may include whitespace/newlines, omit padding, or use urlsafe base64.
    """
    s = _strip_data_url_prefix(b64)
    s = "".join(s.split())  # remove whitespace/newlines
    pad = (-len(s)) % 4
    if pad:
        s = s + ("=" * pad)
    try:
        return base64.b64decode(s, validate=False)
    except binascii.Error:
        return base64.urlsafe_b64decode(s)


def _decode_base64_png_to_rgb_uint8(image_b64: str) -> torch.Tensor:
    """
    Returns a tensor with shape (3, H, W), dtype uint8, RGB.
    """
    try:
        raw = _b64decode_loose(image_b64)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"Invalid base64 image: {e}") from e

    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGB")
        # Pillow can expose a read-only view; make it writable to avoid PyTorch warnings/UB.
        arr = np.asarray(img, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape {arr.shape}")
    chw = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3,H,W]
    return chw


def _video_tensor_to_pil_images(video_c_t_h_w: torch.Tensor) -> list[Image.Image]:
    """
    Convert (C, T, H, W) float tensor in [-1,1] or [0,1] to a list of PIL RGB frames.
    """
    if video_c_t_h_w.dim() != 4:
        raise ValueError(f"Expected (C,T,H,W), got {tuple(video_c_t_h_w.shape)}")
    if int(video_c_t_h_w.shape[0]) != 3:
        raise ValueError(f"Expected C=3 RGB, got C={int(video_c_t_h_w.shape[0])}")

    images: list[Image.Image] = []
    t = int(video_c_t_h_w.shape[1])
    for ti in range(t):
        frame = video_c_t_h_w[:, ti].detach().cpu().float()
        if frame.min().item() < 0.0:
            frame = (frame + 1.0) / 2.0
        frame = frame.clamp(0.0, 1.0)
        frame_uint8 = (frame * 255.0).round().to(torch.uint8)  # [3,H,W]
        hwc = frame_uint8.permute(1, 2, 0).numpy()  # [H,W,3]
        images.append(Image.fromarray(hwc))
    return images


def _save_gif(frames: list[Image.Image], path: Path, fps: int) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / float(fps))))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )

    print(f"Saved gif to {path}")


def _save_policy_request_dump(
    *,
    dump_root: Path,
    request_id: int,
    request_json: dict[str, Any],
    obs_chw_uint8: torch.Tensor,
    pred_action: list[list[float]],
    pred_video_c_t_h_w: torch.Tensor | None,
    fps: int,
) -> None:
    """
    Dump input observation, predicted actions, and rollout video for offline debugging.
    Creates:
      - request.json
      - observation.png
      - action_output.json
      - rollout.gif (if pred_video provided)
      - rollout_frames/frame_XXX.png (if pred_video provided)
    """
    ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    out_dir = dump_root / f"{ts}_req{request_id:06d}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Save request JSON (without the base64 image to save space, image is saved separately)
    request_json_copy = {k: v for k, v in request_json.items() if k != "image"}
    request_json_copy["image"] = "<saved as observation.png>"
    (out_dir / "request.json").write_text(json.dumps(request_json_copy, indent=2), encoding="utf-8")

    # Save observation image
    obs_hwc = obs_chw_uint8.permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    obs_img = Image.fromarray(obs_hwc)
    obs_img.save(out_dir / "observation.png")

    # Save predicted actions
    action_output = {"action": pred_action}
    (out_dir / "action_output.json").write_text(json.dumps(action_output, indent=2), encoding="utf-8")

    if pred_video_c_t_h_w is None:
        return

    # Save rollout video
    frames = _video_tensor_to_pil_images(pred_video_c_t_h_w)
    _save_gif(frames, out_dir / "rollout.gif", fps=fps)

    # Save individual frames
    frames_dir = out_dir / "rollout_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(frames_dir / f"frame_{i:03d}.png")


def _save_failed_request_dump(
    *,
    dump_root: Path,
    request_id: int,
    request_json: dict[str, Any],
    error: str,
) -> None:
    """
    Dump request + error even if inference fails.
    Best-effort: will try to decode and save observation image if present.
    """
    ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    out_dir = dump_root / f"{ts}_req{request_id:06d}_ERROR"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Save request JSON (without base64 image)
    request_json_copy = {k: v for k, v in request_json.items() if k != "image"}
    if "image" in request_json:
        request_json_copy["image"] = "<attempted to save as observation.png>"
    (out_dir / "request.json").write_text(json.dumps(request_json_copy, indent=2), encoding="utf-8")
    (out_dir / "error.txt").write_text(error, encoding="utf-8")

    try:
        image_b64 = request_json.get("image")
        if isinstance(image_b64, str):
            img_chw_uint8 = _decode_base64_png_to_rgb_uint8(image_b64)
            obs_hwc = img_chw_uint8.permute(1, 2, 0).cpu().numpy()  # [H,W,3]
            Image.fromarray(obs_hwc).save(out_dir / "observation.png")
    except Exception:
        # Ignore any dump failures.
        return


def _ts() -> str:
    return datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _load_introspection_config_dict(setup_args: OmniSetupArgs) -> dict:
    """Load the full experiment config as a plain dict for prompt-augmentation
    introspection.

    For ``MODULE`` (``.py``) configs, ``OmniInference.create`` saves the
    structured config to ``setup_args.output_dir / 'config.yaml'`` via
    ``cosmos_framework.inference.common.config.save_config`` immediately after model load. For
    ``YAML`` / ``JSON`` configs we just deserialize the source file directly.
    """
    if setup_args.config_file_type == ConfigFileType.MODULE:
        saved = Path(setup_args.output_dir) / "config.yaml"
        if saved.exists():
            return deserialize_config_dict(saved)
        # Fallback: re-parse the .py module without instantiating anything.
        import importlib

        from cosmos_framework.inference.common.config import unstructure_config
        from cosmos_framework.utils import config_helper

        config_module = importlib.import_module(config_helper.get_config_module(setup_args.config_file))
        config = config_module.make_config()
        config = config_helper.override(
            config, ["--", f"experiment={setup_args.experiment}", *setup_args.experiment_overrides]
        )
        return unstructure_config(config, invalid="ignore")

    return deserialize_config_dict(Path(setup_args.config_file))


# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------


class ActionServerArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    # We deliberately do NOT expose the full ``OmniSetupOverrides`` (i.e. no
    # ``setup: SetupOverrides`` field). That would surface every
    # ``setup.sample_overrides.*`` knob (``--guidance``, ``--seed``,
    # ``--num-steps``, ...) which collides with our own server-level defaults.
    # Instead we reuse the shared checkpoint/config args and build
    # ``OmniSetupOverrides`` programmatically in ``build_setup_overrides``.

    checkpoint: tyro.conf.OmitArgPrefixes[CheckpointOverrides] = CheckpointOverrides.model_construct()
    """Checkpoint and config loading configuration. ``use_ema_weights`` lives here and
    defaults True at inference (suppressed from CLI) -> evals load net_ema by default."""

    output_dir: Path | None = None
    """Output directory for ``OmniInference`` (saved config.yaml, benchmarks).
    Defaults to ``--dump-dir`` if set, else ``/tmp/cosmos3_action_server``."""

    guardrails: bool = True
    """是否初始化 common inference 的生成内容 guardrails。"""

    # ----- single-rank parallelism / sampler ----------------------------------
    sampler: Literal["unipc", "edm"] = "unipc"
    """Diffusion sampler used by ``OmniInference``."""

    # ----- sampling defaults (per-request, used when client doesn't override) --
    seed: int = 0
    """Random seed for ``model.generate_samples_from_batch``."""
    guidance: float = 1.0
    """Guidance scale for denoising."""
    num_steps: int = 30
    """Number of denoising steps."""
    fps: int = 20
    """Frames per second used for both prompt augmentation and rollout encoding."""

    # ----- action policy parameters -------------------------------------------
    action_chunk_size: int | None = None
    """Number of action steps to predict. Defaults to ``chunk_length`` /
    ``num_action_per_chunk`` from the experiment config (or 32)."""
    max_action_dim: int | None = None
    """Maximum action dimension. Defaults to ``model.config.max_action_dim``
    from the experiment config (or 64)."""
    raw_action_dim: int | None = None
    """Unpadded action dimension used for action-channel masking, and the width
    the ``state`` token in a /predict request must have. Optional override:
    when omitted it is taken from the action stats, else derived from the
    experiment config's ``use_base_action`` / ``base_encoding`` (10 arm-only,
    15 ``raw``, 20 ``ego``). Startup fails if none of the three resolves."""

    # ----- action denormalization ---------------------------------------------
    action_stats_path: Path | None = None
    """Path to action stats JSON for denormalizing predicted actions."""
    action_normalization: ActionNormalization = "auto"
    """Action normalization to invert. ``auto`` reads ``action_normalization``
    from the experiment config (default ``minmax`` if unspecified)."""

    # ----- online Local-TTT ---------------------------------------------------
    local_memory_mode: Literal["off", "required"] = "off"
    """Online V3 Local-TTT mode. Formal Local-TTT evaluation must use ``required``."""
    local_memory_max_sessions: int = 64
    """Maximum concurrent online Local-TTT episode sessions."""
    transaction_profile: Literal["legacy", "b1", "batch"] = "legacy"
    """Opt-in Phase B transaction/B1 API. Does not enable multi-Sim or B>1."""
    transaction_owner_token_file: Path | None = None
    m3_owner_bootstrap_fd: pydantic.StrictInt | None = None
    """Private deployment's inherited descriptor for the authenticated M3 owner bridge."""
    history_source: Literal["server_vae", "sim_shared_vae"] = "server_vae"
    local_ttt_history_k: pydantic.StrictInt | None = None
    single_latency_arm: Literal["A", "B", "C"] | None = None
    """Stage3A explicit B1 signed-history path; defaults preserve native A/B."""
    transaction_run_lease: str | None = None
    transaction_manifest_digest: str | None = None
    transaction_slot_id: str | None = None
    transaction_timeout_s: float = 600.0
    transaction_slot_ids: str | None = None
    transaction_max_batch_size: int = 1
    transaction_capacity_profile: Literal["legacy8", "streaming32"] = "legacy8"
    transaction_batch_wait_ms: float = 20.0
    # New condition fields are enabled only by an explicit G2 profile.
    g2_profile: Literal["legacy", "g2_r1", "g2_r2"] = "legacy"
    g2_hooks_factory: str | None = None
    """Trusted extension factory for explicit non-native profiles."""
    g2_run_recipe: Path | None = None
    """Materialized formal G2 recipe for the native DCP model."""
    g2_checkpoint_metadata_sha256: str | None = None
    """Expected SHA256 for the formal checkpoint's published model/.metadata."""
    g2_runtime_asset_manifest: Path | None = None
    """Project-owned configs/ contract for strictly approved G2 model asset relocation."""
    g2_provider_factory: str | None = None
    """module:function creating a current-rollout spatial provider; no expert replay fallback."""
    g2_spatial_root: Path | None = None
    g2_view_vae_recipe: Path | None = None
    g2_view_vae_weights: Path | None = None
    g2_cache_enabled: bool = True
    g2_cache_max_sessions: int = DEFAULT_CACHE_BUDGET.max_sessions
    g2_cache_max_entries: int = DEFAULT_CACHE_BUDGET.max_entries
    g2_cache_cpu_bytes: int = DEFAULT_CACHE_BUDGET.cpu_bytes
    g2_cache_gpu_bytes: int = DEFAULT_CACHE_BUDGET.gpu_bytes
    g2_cache_handles: int = DEFAULT_CACHE_BUDGET.handles
    media_spool_max_jobs: int = 4
    media_spool_max_bytes: int = 512 * 1024**2
    media_drain_timeout_s: float = 300.0

    # ----- prompt format ------------------------------------------------------
    format_prompt_as_json: bool | None = None
    """Serve prompts as structured JSON (matching training ``format_prompt_as_json``).
    ``None`` reads the flag from the experiment config; set explicitly to override when
    the eval experiment differs from the checkpoint's training prompt format."""

    # ----- debug dumps --------------------------------------------------------
    dump_dir: Path | None = None
    """If set, dump observations, predicted actions, and rollout videos under
    this directory for offline debugging."""
    dump_every: int = 1
    """Dump every N-th request (only used when ``--dump-dir`` is set)."""

    # ----- HTTP server --------------------------------------------------------
    host: str = "0.0.0.0"
    """HTTP host to bind."""
    port: int = 8000
    """HTTP port to bind."""
    http_400_on_error: bool = False
    """If set, return HTTP 400 on inference errors. Default is HTTP 200 with an
    empty action list, matching the legacy simulator client expectations."""

    # ----- developer utilities ------------------------------------------------
    run_validation: bool = False
    """If set, run a one-shot validation/training batch through the model on
    startup (developer debugging only)."""

    def build_setup_overrides(self) -> OmniSetupOverrides:
        """Build an ``OmniSetupOverrides`` from checkpoint and server fields.

        Required fields (``checkpoint_path``) must be present; optional fields
        keep their ``OmniSetupOverrides`` defaults when not specified by the
        user.
        """
        if not getattr(self.checkpoint, "checkpoint_path", ""):
            raise ValueError("--checkpoint-path is required")

        output_dir = self.output_dir or self.dump_dir or DEFAULT_FALLBACK_OUTPUT_DIR

        base = OmniSetupOverrides.model_validate(self.checkpoint.model_dump())
        base.output_dir = output_dir
        base.sampler = self.sampler
        base.guardrails = self.guardrails
        return base


# ---------------------------------------------------------------------------
# Service implementation (predict path is a verbatim port from the previous
# evaluation/action/http_inference_server.py).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionServerConfig:
    """Internal snapshot of the resolved CLI args, threaded through the service.

    Kept as a plain dataclass (vs. carrying ``ActionServerArgs`` directly) so
    request-time code can ``replace(...)`` individual fields after model load.
    """

    seed: int
    guidance: float
    num_steps: int
    fps: int
    action_chunk_size: int
    max_action_dim: int
    raw_action_dim: int | None
    dump_dir: Path | None
    dump_every: int
    http_400_on_error: bool
    action_stats_path: Path | None
    action_normalization: ActionNormalization
    experiment_name: str
    checkpoint_dir: str


def _transaction_options(args):
    from cosmos_framework.evaluation.robocasa_v2.contract import ACTION_CHUNK_SIZE
    from cosmos_framework.inference.robocasa_vae_protocol import validate_history_k

    horizon = getattr(args, "action_chunk_size", None)
    horizon = ACTION_CHUNK_SIZE if horizon is None else horizon
    history_k = validate_history_k(getattr(args, "local_ttt_history_k", None), horizon)
    batch = args.transaction_profile == "batch"
    feature_mode = getattr(args, "history_source", "server_vae") == "sim_shared_vae"
    if history_k != horizon and not feature_mode:
        raise ValueError("sparse history requires the shared VAE feature path")
    arm = getattr(args, "single_latency_arm", None)
    if arm is not None and (
        arm not in ("A", "B", "C")
        or not batch
        or getattr(args, "transaction_max_batch_size", 1) != 1
        or args.local_memory_mode != ("off" if arm == "A" else "required")
        or feature_mode != (arm == "C")
    ):
        raise ValueError("explicit single A/B/C arm differs from native mode/history/B1")
    if feature_mode and (
        not batch
        or args.local_memory_mode != "required"
        or type(getattr(args, "transaction_max_batch_size", 1)) is not int
        or not 1 <= getattr(args, "transaction_max_batch_size", 1) <= 8
        or (arm == "C" and getattr(args, "transaction_batch_wait_ms", 20) != 0)
    ):
        raise ValueError("shared VAE requires Local-TTT and native Policy batch1..8; single C keeps wait0")
    capacity_profile = getattr(args, "transaction_capacity_profile", "legacy8")
    capacity = transaction_capacity(capacity_profile)
    if not batch and capacity_profile != "legacy8":
        raise ValueError("streaming capacity requires explicit batch profile")
    slot_text = getattr(args, "transaction_slot_ids", None)
    fields = (
        args.transaction_owner_token_file,
        args.transaction_run_lease,
        args.transaction_manifest_digest,
        slot_text if batch else args.transaction_slot_id,
    )
    if args.transaction_profile == "legacy":
        if (
            any(value is not None for value in fields)
            or slot_text is not None
            or getattr(args, "transaction_max_batch_size", 1) != 1
            or getattr(args, "transaction_batch_wait_ms", 20) != 20
        ):
            raise ValueError("transaction identity options require explicit transaction_profile=b1/batch")
        return None
    if batch:
        if args.transaction_slot_id is not None or not isinstance(slot_text, str):
            raise ValueError("batch profile requires exact physical Slot list")
        slots = tuple(slot_text.split(","))
    else:
        if (
            slot_text is not None
            or getattr(args, "transaction_max_batch_size", 1) != 1
            or getattr(args, "transaction_batch_wait_ms", 20) != 20
        ):
            raise ValueError("multi-Slot/batch options require explicit batch profile")
        slots = (args.transaction_slot_id,)
    if (
        args.local_memory_mode not in ("off", "required")
        or args.local_memory_max_sessions != len(slots)
        or not 1 <= len(slots) <= capacity
        or len(set(slots)) != len(slots)
        or args.action_chunk_size != 16
        or any(v is None for v in fields)
    ):
        raise ValueError("transaction profile requires explicit mode, exact Slots, explicit H16 and complete identity")
    token_path = Path(args.transaction_owner_token_file)
    if token_path.stat().st_mode & 0o077 or token_path.stat().st_size > 256:
        raise ValueError("transaction owner capability file must be private and bounded")
    if getattr(args, "run_validation", False):
        raise ValueError("transaction profile cannot execute training/developer validation")
    if (
        not isinstance(args.transaction_manifest_digest, str)
        or len(args.transaction_manifest_digest) != 64
        or any(c not in "0123456789abcdef" for c in args.transaction_manifest_digest)
    ):
        raise ValueError("transaction manifest SHA256 required before model initialization")
    timeout = getattr(args, "transaction_timeout_s", 600.0)
    if not 0 < timeout <= 6000:
        raise ValueError("finite bounded transaction timeout required")
    monotonic_clock_domain()
    options = dict(
        owner_token=identifier(token_path.read_text().strip(), limit=256),
        run_lease=identifier(args.transaction_run_lease),
        manifest_digest=args.transaction_manifest_digest,
        slot_ids=tuple(identifier(slot, limit=64) for slot in slots),
        timeout_s=timeout,
        capacity_profile=capacity_profile,
    )
    if batch:
        cap = getattr(args, "transaction_max_batch_size", 1)
        wait = getattr(args, "transaction_batch_wait_ms", 20.0)
        if (
            type(cap) is not int
            or not 1 <= cap <= capacity
            or type(wait) not in (int, float)
            or not (0 <= wait <= 1000 if feature_mode else 1 <= wait <= 1000)
        ):
            raise ValueError("bounded native batch/wait required")
        jobs, size, drain = (
            getattr(args, "media_spool_max_jobs", 4),
            getattr(args, "media_spool_max_bytes", 512 * 1024**2),
            getattr(args, "media_drain_timeout_s", 300.0),
        )
        if (
            type(jobs) is not int
            or not 1 <= jobs <= 64
            or type(size) is not int
            or not 1 <= size <= 2**31
            or type(drain) not in (int, float)
            or not 0 < drain <= 3600
        ):
            raise ValueError("bounded positive media spool/drain settings required")
        options.update(
            max_batch_size=cap,
            batch_wait_ms=wait,
            media_spool_max_jobs=jobs,
            media_spool_max_bytes=size,
            media_drain_timeout_s=drain,
            **({"single_latency_arm": arm} if arm is not None else {}),
        )
    return options


def feature_owner_dispatch(service, path, record, headers):
    """Root-only controls; no Sim credential can enroll, issue or complete work."""
    import base64
    import struct

    owner = getattr(service, "feature_evidence_owner", None)
    actor = service.transactions
    if owner is None:
        return Reply(404, json_bytes({"error": "signed feature path is not enabled"}))
    token = headers.get("X-Cosmos-Owner", "")
    owner._auth(token)
    fields = {
        "enroll": {"worker_id", "worker_epoch", "key_id", "key_hex", "identity", "clock_domain", "bmax", "wait_ms"},
        "register": {"lease", "worker_id", "actor_id", "actor_epoch", "episode_deadline_ns"},
        "issue": {"lease", "request_key", "payload_sha256"},
        "complete": {
            "lease",
            "chunk_id",
            "request_key",
            "source_step",
            "source_rgb_sha256",
            "raw15_f32le_b64",
            "step_completed_ns",
            "actor_id",
            "actor_epoch",
        },
        "boundary": {"lease", "source_step"},
        "end": {"lease"},
        "revoke": {"worker_id", "worker_epoch"},
    }
    op = path.removeprefix("/v2/feature/")
    if op not in fields or not isinstance(record, dict) or set(record) != fields[op]:
        raise ValueError("exact Owner feature operation required")
    if op == "enroll":
        encoded = record["key_hex"]
        if type(encoded) is not str or len(encoded) != 64 or any(c not in "0123456789abcdef" for c in encoded):
            raise ValueError("private enrolled key requires exact 32 bytes")
        args = {k: v for k, v in record.items() if k != "key_hex"}
        result = owner.enroll_worker(token, key=bytes.fromhex(encoded), **args)
    elif op == "revoke":
        result = owner.revoke_worker(token, **record)
    else:
        with actor._lock:
            lease = actor._lease(record["lease"], closed=op == "end")
            public = lease.identity()
            if op == "register":
                args = {k: v for k, v in record.items() if k not in ("lease", "episode_deadline_ns")}
                result = owner.register_session(
                    token, public, episode_deadline_ns=int(record["episode_deadline_ns"]), **args
                )
            elif op == "boundary":
                result = owner.boundary_record(token, public, record["source_step"])
            elif op == "issue":
                response = actor._result(lease, record["request_key"], record["payload_sha256"])
                if response.status != 200:
                    raise ValueError("only an already committed native Action response can issue a chunk")
                body = response.json()
                boundary = owner.boundary_record(token, public, body["frontier"])["header"]
                from cosmos_framework.simulation.robocasa.eval_utils import canonicalize_raw15_for_env

                actions = b"".join(
                    struct.pack("<15f", *canonicalize_raw15_for_env(row, False)[1]) for row in body["action"]
                )
                result = owner.commit_action_chunk(
                    token,
                    public,
                    chunk_id=body["request_key"],
                    request_key=body["request_key"],
                    source_start=body["frontier"],
                    actions_f32le=actions,
                    deadline_ns=int(boundary["deadline_ns"]),
                )
            elif op == "complete":
                raw = base64.b64decode(record["raw15_f32le_b64"], validate=True)
                if len(raw) != 60 or base64.b64encode(raw).decode("ascii") != record["raw15_f32le_b64"]:
                    raise ValueError("canonical raw15 little-endian bytes required")
                args = {k: v for k, v in record.items() if k not in ("lease", "raw15_f32le_b64", "step_completed_ns")}
                result = owner.complete_post_step(
                    token, public, raw15=raw, step_completed_ns=int(record["step_completed_ns"]), **args
                )
            else:
                result = owner.end_session(token, public)
    return Reply(200, json_bytes({} if result is None else result))


def transaction_dispatch(service, method, path, record=None, headers=None) -> Reply:
    actor = getattr(service, "transactions", None)
    if actor is None:
        return Reply(404, json_bytes({"error": "transaction profile not enabled"}))
    record, headers = ({} if record is None else record), ({} if headers is None else headers)
    if method == "POST" and path.startswith("/v2/feature/"):
        return feature_owner_dispatch(service, path, record, headers)
    if method == "POST" and path == "/v2/session/register":
        return actor.register(record, headers.get("X-Cosmos-Owner", ""))
    if method == "POST" and path == "/v2/inference" and set(record) == {"lease", "payload", "budget"}:
        return actor.submit(record["lease"], record["payload"], budget=record["budget"])
    if method == "POST" and path == "/v2/inference/ack" and set(record) == {"lease", "request_key", "payload_sha256"}:
        return actor.acknowledge(record["lease"], record["request_key"], record["payload_sha256"])
    if (
        method == "POST"
        and path == "/v2/media/reserve"
        and set(record) - {"m3_prediction"} == {"lease", "request_key", "payload_sha256", "replan", "frontier"}
        and ("m3_prediction" not in record or isinstance(record["m3_prediction"], dict))
        and hasattr(actor, "reserve_media")
    ):
        return actor.reserve_media(
            record["lease"], record["request_key"], record["payload_sha256"], record["replan"], record["frontier"],
            **({"m3_prediction": record["m3_prediction"]} if "m3_prediction" in record else {}),
        )
    if (
        method == "POST"
        and path == "/v2/media/ack"
        and set(record)
        in ({"lease", "request_key", "payload_sha256"}, {"lease", "request_key", "payload_sha256", "receipt"})
        and hasattr(actor, "media_ack")
    ):
        if "receipt" in record:
            return actor.media_ack(record["lease"], record["request_key"], record["payload_sha256"], record["receipt"])
        return actor.media_ack(record["lease"], record["request_key"], record["payload_sha256"])
    if method == "POST" and path == "/v2/session/end" and set(record) == {"lease"}:
        return actor.end(record["lease"])
    if method == "GET" and (path.startswith("/v2/inference/") or path.startswith("/v2/media/")):
        key = path.rsplit("/", 1)[-1]
        assignment = headers.get("X-Cosmos-Assignment", "")
        sha = headers.get("X-Cosmos-Payload-SHA256", "")
        if len(assignment) > 4096 or any(
            len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in (key, sha)
        ):
            raise ValueError("bounded assignment and exact inference digests required")
        if path.startswith("/v2/media/"):
            if not hasattr(actor, "media_result"):
                raise ValueError("media unsupported by this profile")
            return actor.media_result(strict_json(assignment.encode()), key, sha)
        return actor.result(strict_json(assignment.encode()), key, sha)
    raise ValueError("unsupported transaction operation/schema")


class ActionModelService:
    def __init__(self, args: ActionServerArgs) -> None:
        transaction_options = _transaction_options(args)
        g2_profile = getattr(args, "g2_profile", "legacy")
        self.g2_conditions = None
        self.g2_native_authority = None
        g2_run_recipe = getattr(args, "g2_run_recipe", None)
        g2_metadata_sha = getattr(args, "g2_checkpoint_metadata_sha256", None)
        g2_runtime_assets = getattr(args, "g2_runtime_asset_manifest", None)
        native_g2 = any(value is not None for value in (g2_run_recipe, g2_metadata_sha, g2_runtime_assets))
        r2_sources = tuple(
            getattr(args, field, None) for field in ("g2_spatial_root", "g2_view_vae_recipe", "g2_view_vae_weights")
        )
        if native_g2 and (
            g2_profile not in ("g2_r1", "g2_r2")
            or not g2_run_recipe
            or not g2_metadata_sha
            or getattr(args, "g2_hooks_factory", None)
            or getattr(args, "g2_provider_factory", None)
        ):
            raise ValueError("native G2 requires both recipe/metadata options with an explicit profile")
        if native_g2 and g2_profile == "g2_r2":
            if not all(r2_sources):
                raise ValueError("native R2 requires the live spatial root and pinned View VAE recipe and weights")
        elif any(value is not None for value in r2_sources):
            raise ValueError("live spatial root and View VAE settings require native R2")
        if g2_profile != "legacy":
            if g2_profile not in ("g2_r1", "g2_r2") or transaction_options is None or args.guidance != 1.0:
                raise ValueError("G2 requires existing owned Session transactions, explicit R1/R2 and guidance=1")
            if not native_g2 and not getattr(args, "g2_hooks_factory", None):
                raise ValueError("G2 requires B's shared model hooks factory; no substitute UND/Reader forward")
            if g2_profile == "g2_r2" and not native_g2 and not getattr(args, "g2_provider_factory", None):
                raise ValueError("R2 requires an actual current-rollout provider; expert map playback is unsupported")
            cache_budget = CacheBudget.from_options(vars(args))
            cache_budget.validate_placement(slots=len(transaction_options["slot_ids"]), servers=1)
        self.transactions = None
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for OmniMoTModel inference in this repo.")
        if transaction_options is not None and torch.cuda.device_count() != 1:
            raise ValueError("B1 transaction increment requires exactly one visible model GPU")

        # OmniInference internally calls into FSDP / DTensor parallelize utilities
        # that expect a process group; create a single-rank PG when not under
        # torchrun (init_script() only inits the PG when WORLD_SIZE>1).
        maybe_init_distributed()
        if transaction_options is not None and torch.distributed.get_world_size() != 1:
            raise ValueError("B1 transaction increment requires a single-rank model owner")

        setup_overrides = args.build_setup_overrides()
        if native_g2 and setup_overrides.experiment_overrides:
            raise ValueError("native G2 does not allow experiment config overrides")
        setup_args = setup_overrides.build_setup()
        if native_g2:
            from cosmos_framework.inference.g2_native_policy import NativeG2Authority

            if (
                setup_args.checkpoint_type != "dcp"
                or setup_args.config_file_type != "yaml"
                or args.max_action_dim is not None
                or args.action_stats_path is not None
                or args.local_memory_mode != "required"
                or args.fps != 20
            ):
                raise ValueError("native G2 requires frozen DCP/YAML, raw actions, Local Memory and 20 Hz")
            self.g2_native_authority = NativeG2Authority.open(
                run_recipe=g2_run_recipe,
                model_path=Path(setup_args.checkpoint_path),
                config_path=Path(setup_args.config_file),
                metadata_sha256=g2_metadata_sha,
                profile=g2_profile,
                runtime_asset_manifest=g2_runtime_assets,
            )
        init_output_dir(setup_args.output_dir)
        setup_args = disable_runtime_ema_for_frozen_config(setup_args)

        # Surface the resolved max_action_dim into the experiment config when
        # the user explicitly overrode it on the CLI; matches the previous
        # ``experiment_opts=[f"model.config.max_action_dim={...}"]`` plumbing.
        if args.max_action_dim is not None:
            setup_args.experiment_overrides = [
                *setup_args.experiment_overrides,
                f"model.config.max_action_dim={int(args.max_action_dim)}",
            ]

        log.info(
            f"[action-server] loading model: config_file='{setup_args.config_file}' "
            f"({setup_args.config_file_type}) experiment='{setup_args.experiment}' "
            f"checkpoint_path='{setup_args.checkpoint_path}'"
        )

        # OmniInference dispatches between MODULE (.py) and YAML/JSON loaders.
        pipe = OmniInference.create(setup_args)
        self.pipe: OmniInference = pipe
        self.model = pipe.model
        self.model.eval()
        # OmniInference always uses OmniSetupArgs at runtime, but the base class
        # types the attribute as the more general SetupArgs.
        assert isinstance(pipe.setup_args, OmniSetupArgs)
        self.setup_args: OmniSetupArgs = pipe.setup_args
        self.experiment_config: dict = _load_introspection_config_dict(self.setup_args)
        if transaction_options is not None:
            from cosmos_framework.inference.robocasa_transaction_mode import validate_model_mode

            validate_model_mode(
                self.model,
                self.experiment_config,
                self.setup_args.checkpoint_path,
                args.local_memory_mode,
                use_ema_weights=(
                    self.setup_args.config_file_type == ConfigFileType.MODULE and self.setup_args.use_ema_weights
                ),
            )

        # Resolve action_chunk_size: CLI arg > experiment config > default.
        if args.action_chunk_size is not None:
            resolved_chunk_size = int(args.action_chunk_size)
        else:
            config_chunk = _extract_chunk_length_from_config(self.experiment_config)
            if config_chunk is not None:
                resolved_chunk_size = config_chunk
                log.info(
                    f"[action-server] --action-chunk-size not specified, "
                    f"using chunk_length={resolved_chunk_size} from experiment config"
                )
            else:
                resolved_chunk_size = _DEFAULT_ACTION_CHUNK_SIZE
                log.info(
                    f"[action-server] --action-chunk-size not specified and not found in experiment config, "
                    f"using default={resolved_chunk_size}"
                )

        # Resolve max_action_dim: CLI > model config > default (64).
        if args.max_action_dim is not None:
            resolved_max_action_dim = int(args.max_action_dim)
        else:
            model_max_action_dim = getattr(self.model.config, "max_action_dim", None)
            if isinstance(model_max_action_dim, int):
                resolved_max_action_dim = model_max_action_dim
                log.info(
                    f"[action-server] --max-action-dim not specified, "
                    f"using max_action_dim={resolved_max_action_dim} from model config"
                )
            else:
                resolved_max_action_dim = 64
                log.info(
                    f"[action-server] --max-action-dim not specified and not found in model config, "
                    f"using default={resolved_max_action_dim}"
                )

        self.cfg = ActionServerConfig(
            seed=int(args.seed),
            guidance=float(args.guidance),
            num_steps=int(args.num_steps),
            fps=int(args.fps),
            action_chunk_size=resolved_chunk_size,
            max_action_dim=resolved_max_action_dim,
            raw_action_dim=int(args.raw_action_dim) if args.raw_action_dim is not None else None,
            dump_dir=args.dump_dir,
            dump_every=int(args.dump_every),
            http_400_on_error=bool(args.http_400_on_error),
            action_stats_path=args.action_stats_path,
            action_normalization=args.action_normalization,
            experiment_name=setup_args.experiment or "",
            checkpoint_dir=setup_args.checkpoint_path,
        )

        self._lock = threading.Lock()
        self._req_id_lock = threading.Lock()
        self._req_id = 0

        # Whether the checkpoint was trained with proprioception prepended as a clean
        # conditioning action frame. A request must then carry "state": serving such a model
        # without it does not raise anywhere downstream, it just drops a conditioning signal
        # the policy depends on, so the mismatch is rejected explicitly in _prep_policy_item.
        self.requires_state = _extract_bool_from_config(self.experiment_config, "use_state", default=False)
        if self.requires_state:
            log.info("[action-server] checkpoint trained with use_state=True; requests must carry 'state'")

        self.append_duration_fps = _extract_bool_from_config(
            self.experiment_config, "append_duration_fps", default=True
        )
        self.append_resolution_info = _extract_bool_from_config(
            self.experiment_config, "append_resolution_info", default=True
        )
        # When the experiment trains with format_prompt_as_json=True, the caption is a
        # structured JSON dict (ActionPromptJsonFormatter) and the legacy string appenders
        # are skipped. Mirror that at serve time so the prompt format matches training. The
        # CLI flag overrides the config when the eval experiment differs from the checkpoint.
        if args.format_prompt_as_json is not None:
            self.format_prompt_as_json = bool(args.format_prompt_as_json)
        else:
            self.format_prompt_as_json = _extract_bool_from_config(
                self.experiment_config, "format_prompt_as_json", default=False
            )
        self._prompt_json_formatter = (
            ActionPromptJsonFormatter(caption_key="ai_caption") if self.format_prompt_as_json else None
        )
        log.info(
            f"[action-server] prompt augmentation: "
            f"append_duration_fps={self.append_duration_fps}, append_resolution_info={self.append_resolution_info}, "
            f"format_prompt_as_json={self.format_prompt_as_json}"
        )

        # Action denormalization stats.
        self.action_min: torch.Tensor | None = None
        self.action_range: torch.Tensor | None = None
        self.action_mean: torch.Tensor | None = None
        self.action_std: torch.Tensor | None = None
        self.action_normalization: ResolvedActionNormalization = "minmax"
        # Effective action width: --raw-action-dim > action stats > experiment config.
        # There is no default: guessing a width silently produces a server whose
        # /predict rejects every request from a correctly configured evaluator, and the
        # error surfaces far from its cause.
        self.raw_action_dim: int | None = self.cfg.raw_action_dim
        self.raw_action_dim_source = "--raw-action-dim" if self.raw_action_dim is not None else ""
        self._load_action_normalization_stats()
        if self.raw_action_dim is not None and not self.raw_action_dim_source:
            self.raw_action_dim_source = "action stats"
        if self.raw_action_dim is None:
            self.raw_action_dim = _extract_raw_action_dim_from_config(self.experiment_config)
            self.raw_action_dim_source = "experiment config"
        if self.raw_action_dim is None:
            raise ValueError(
                "could not determine the action width: the experiment config carries no RoboCasa "
                "dataset node to read use_base_action/base_encoding from, and no action stats were "
                "given. Pass --raw-action-dim explicitly (15 for the default recipe: "
                "use_base_action=True, base_encoding='raw')."
            )
        log.info(f"[action-server] effective raw_action_dim={self.raw_action_dim} (from {self.raw_action_dim_source})")
        if native_g2 and _extract_str_from_config(self.experiment_config, "action_normalization") is not None:
            raise ValueError("native R1 requires unnormalized Raw15 training actions")
        if args.local_memory_mode == "required":
            if self.raw_action_dim != 15:
                raise ValueError("required V3 RoboCasa Local-TTT needs raw_action_dim=15")
            if not self.requires_state:
                raise ValueError("required V3 RoboCasa Local-TTT formal checkpoint must use_state=True")
        self.feature_evidence_owner = None
        self.local_feature_info = None
        if getattr(args, "history_source", "server_vae") == "sim_shared_vae":
            from cosmos_framework.inference.robocasa_feature_evidence import FeatureEvidenceOwner
            from cosmos_framework.inference.robocasa_session_transactions import monotonic_clock_domain
            from cosmos_framework.inference.robocasa_vae_daemon import loaded_vae_identity, worker_constructor_config

            tokenizer_config = self.model.config.tokenizer
            if tokenizer_config.get("bucket_name", "") or not tokenizer_config.get("vae_path"):
                raise ValueError("C requires an explicitly frozen local VAE weights file")
            constructor = worker_constructor_config(
                self.model.tokenizer_vision_gen, vae_path=str(tokenizer_config["vae_path"])
            )
            identity = loaded_vae_identity(self.model.tokenizer_vision_gen, constructor)
            self.feature_evidence_owner = FeatureEvidenceOwner(
                transaction_options["owner_token"],
                max_sessions=int(args.local_memory_max_sessions),
                policy_identity=identity,
                history_k=getattr(args, "local_ttt_history_k", None),
                action_horizon=self.cfg.action_chunk_size,
            )
            self.local_feature_info = {
                "identity": identity,
                "worker_constructor_config": worker_constructor_config(self.model.tokenizer_vision_gen),
                "clock_domain": monotonic_clock_domain(),
                "history_source": "sim_shared_vae",
                "policy_bmax": transaction_options.get("max_batch_size", 1),
                "policy_wait_ms": transaction_options.get("batch_wait_ms", 0),
                **(
                    {"local_ttt_history_k": self.feature_evidence_owner.history_k}
                    if self.feature_evidence_owner.history_k != self.cfg.action_chunk_size
                    else {}
                ),
            }
        self.local_memory_adapter = RoboCasaLocalMemoryPolicyAdapter(
            self,
            mode=args.local_memory_mode,
            decode_image=lambda value: _decode_base64_png_to_rgb_uint8(value),
            max_sessions=int(args.local_memory_max_sessions),
            feature_evidence_owner=self.feature_evidence_owner,
        )
        log.info(f"[action-server] local_memory={self.local_memory_adapter.info()}")
        if g2_profile != "legacy":
            self._configure_g2_conditions(args, budget=cache_budget)
        if transaction_options is not None:
            if self.g2_conditions is not None:
                transaction_options = dict(transaction_options, conditions=self.g2_conditions)
            if (
                self.cfg.action_chunk_size != 16
                or self.raw_action_dim != 15
                or not self.requires_state
                or (
                    args.local_memory_mode == "required"
                    and (
                        self.local_memory_adapter.info()["k_local"] != 4
                        or self.local_memory_adapter.info()["local_dim"] != 32
                    )
                )
            ):
                raise ValueError("B1 transaction profile requires resolved raw15/state15/H16/K4/local32")
            if args.transaction_profile == "batch":
                self.transactions = BatchedSessionTransactions(
                    self.local_memory_adapter,
                    self._transaction_batch,
                    self._transaction_quiesce,
                    decode_media=self._transaction_decode_media,
                    model_lock=self._lock,
                    **transaction_options,
                )
            else:
                self.transactions = SessionTransactions(
                    self.local_memory_adapter,
                    self._transaction_action,
                    self._transaction_quiesce,
                    model_lock=self._lock,
                    **transaction_options,
                )

        if args.run_validation:
            self._run_developer_validation()

    # ------------------------------------------------------------------
    # Action denormalization
    # ------------------------------------------------------------------

    def _load_action_normalization_stats(self) -> None:
        """Load action denormalization tensors from ``cfg.action_stats_path``.

        Populates ``self.action_normalization``, the relevant tensor attributes
        (``action_mean`` / ``action_std`` for meanstd; ``action_min`` /
        ``action_range`` for minmax / quantile / quantile_rot), and infers
        ``self.raw_action_dim`` when not explicitly set.
        """
        if self.cfg.action_stats_path is None:
            return

        self.action_normalization = self._resolve_action_normalization(self.cfg.action_normalization)
        stats_path = Path(self.cfg.action_stats_path)
        if not stats_path.is_absolute():
            stats_path = Path.cwd() / stats_path
        with open(stats_path) as f:
            raw_stats = json.load(f)
        if not isinstance(raw_stats, dict):
            raise ValueError(f"Action stats file must contain a dict: {stats_path}")
        stats_key = "global_raw" if self.action_normalization == "quantile_rot" else "global"
        stats = raw_stats.get(stats_key, raw_stats)
        if not isinstance(stats, dict):
            raise ValueError(f"Action stats file must contain a dict or {stats_key} stats dict: {stats_path}")
        if self.action_normalization == "meanstd":
            if "mean" not in stats or "std" not in stats:
                raise ValueError(f"Mean/std action normalization requires 'mean' and 'std' in {stats_path}")
            self.action_mean = torch.tensor(stats["mean"], dtype=torch.float32)  # [D]
            action_std = torch.tensor(stats["std"], dtype=torch.float32)  # [D]
            self.action_std = torch.clamp(action_std, min=1e-8)  # [D]
            stats_dim = int(self.action_mean.shape[0])
            stats_summary = f"mean={self.action_mean.tolist()}, std={self.action_std.tolist()}"
        elif self.action_normalization in ("quantile", "quantile_rot"):
            if "q01" not in stats or "q99" not in stats:
                raise ValueError(f"Quantile action normalization requires 'q01' and 'q99' in {stats_path}")
            self.action_min = torch.tensor(stats["q01"], dtype=torch.float32)  # [D]
            action_max = torch.tensor(stats["q99"], dtype=torch.float32)  # [D]
            action_range = action_max - self.action_min  # [D]
            self.action_range = torch.clamp(action_range, min=1e-6)  # [D]
            stats_dim = int(self.action_min.shape[0])
            stats_summary = f"q01={self.action_min.tolist()}, q99={action_max.tolist()}"
        else:
            if "min" not in stats or "max" not in stats:
                raise ValueError(f"Min/max action normalization requires 'min' and 'max' in {stats_path}")
            self.action_min = torch.tensor(stats["min"], dtype=torch.float32)  # [D]
            action_max = torch.tensor(stats["max"], dtype=torch.float32)  # [D]
            action_range = action_max - self.action_min  # [D]
            self.action_range = torch.clamp(action_range, min=1e-6)  # [D]
            stats_dim = int(self.action_min.shape[0])
            stats_summary = f"min={self.action_min.tolist()}, max={action_max.tolist()}"
        if self.raw_action_dim is None:
            self.raw_action_dim = stats_dim
        if stats_dim != self.raw_action_dim:
            raise ValueError(f"Action stats dimension {stats_dim} does not match raw_action_dim={self.raw_action_dim}")
        log.info(
            f"[action-server] Loaded action stats for denormalization from {stats_path}: "
            f"normalization={self.action_normalization}, {stats_summary}"
        )

    def _resolve_action_normalization(
        self, requested_normalization: ActionNormalization
    ) -> ResolvedActionNormalization:
        """Resolve auto action normalization from the loaded experiment config."""
        if requested_normalization != "auto":
            return requested_normalization

        configured_normalization = _extract_str_from_config(self.experiment_config, "action_normalization")
        if configured_normalization is None:
            return "minmax"
        if configured_normalization in ("meanstd", "minmax", "quantile", "quantile_rot"):
            return configured_normalization  # type: ignore[return-value]
        raise ValueError(
            "action_policy_server_robocasa.py can denormalize action_normalization='minmax', 'meanstd', "
            "'quantile', or 'quantile_rot'; "
            f"loaded experiment config requested {configured_normalization!r}. "
            "Pass --action-normalization explicitly if this checkpoint should use a supported method."
        )

    def _denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Invert the configured action normalization."""
        if self.action_normalization == "meanstd":
            if self.action_mean is None or self.action_std is None:
                return action
            action_dim = self.action_mean.shape[0]
            normalized = action[..., :action_dim]  # [...,D]
            action_mean = self.action_mean.to(action.device)  # [D]
            action_std = self.action_std.to(action.device)  # [D]
            return normalized * action_std + action_mean  # [...,D]

        if self.action_min is None or self.action_range is None:
            return action
        action_dim = self.action_min.shape[0]
        normalized = action[..., :action_dim]  # [...,D]
        action_min = self.action_min.to(action.device)  # [D]
        action_range = self.action_range.to(action.device)  # [D]
        return (normalized + 1.0) / 2.0 * action_range + action_min  # [...,D]

    # ------------------------------------------------------------------
    # HTTP plumbing
    # ------------------------------------------------------------------

    def _should_dump(self, request_id: int) -> bool:
        """Decide whether to dump this request.

        We always dump the first request (request_id == 1) as a quick sanity
        check that dumping is wired up, then dump every N-th request controlled
        by ``dump_every``.
        """
        if self.cfg.dump_dir is None:
            return False
        n = int(self.cfg.dump_every)
        if n <= 0:
            return False
        return request_id == 1 or (request_id % n == 0)

    def enable_m3(self, supported=(GOALS, PREDICTIONS)):
        """Private deployment entry before registering the negotiated native Episode."""
        if self.transactions is None or self.g2_native_authority is None:
            raise ValueError("M3 requires the frozen native G2 Policy")
        return self.transactions.enable_m3(supported)

    def install_m3(self, authority, lease):
        """Install the Root-owned readback after the actual Session registration."""
        if self.transactions is None:
            raise ValueError("M3 requires native transactions")
        self.transactions.install_m3(authority, lease, verify_text=self._verify_m3_goal_text)

    def install_deployment_m3(self, authority, identity, selected):
        self.transactions.install_deployment_m3(authority, identity, selected, verify_text=self._verify_m3_goal_text)

    def get_info(self) -> dict[str, Any]:
        """Return model / server info for the /info endpoint.

        Includes all runtime-relevant config so clients can record reproducible
        params.json without needing to know CLI flags.
        """
        actor = getattr(self, "transactions", None)
        agreed = getattr(actor, "m3_capabilities", ())
        return {
            **({"capabilities": sorted(agreed)} if agreed else {}),
            **(
                {"local_feature": self.local_feature_info}
                if getattr(self, "local_feature_info", None) is not None
                else {}
            ),
            "session_transactions": (
                self.transactions.info()
                if getattr(self, "transactions", None) is not None
                else {"enabled": False, "profile": "legacy"}
            ),
            "run_name": self.cfg.experiment_name,
            "checkpoint": self.cfg.checkpoint_dir,
            "config_file": str(self.setup_args.config_file),
            "config_file_type": str(self.setup_args.config_file_type),
            "guidance": self.cfg.guidance,
            "num_steps": self.cfg.num_steps,
            "fps": self.cfg.fps,
            "seed": self.cfg.seed,
            "action_chunk_size": self.cfg.action_chunk_size,
            "max_action_dim": self.cfg.max_action_dim,
            # The effective width actually enforced by /predict, not the CLI flag.
            "raw_action_dim": self.raw_action_dim,
            "raw_action_dim_source": self.raw_action_dim_source,
            "requires_state": self.requires_state,
            "action_stats_path": str(self.cfg.action_stats_path) if self.cfg.action_stats_path else None,
            "local_memory": self.local_memory_adapter.info(),
            **({"g2_conditions": self._g2_info()} if getattr(self, "g2_conditions", None) is not None else {}),
        }

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _input_video_key(self) -> str:
        input_video_key = getattr(self.model, "input_video_key", None)
        if input_video_key is None:
            input_video_key = getattr(self.model, "config", None).input_video_key  # type: ignore[union-attr]
        return input_video_key

    def _g2_info(self):
        info = self.g2_conditions.info()
        authority = getattr(self, "g2_native_authority", None)
        if authority is not None:
            info["authority"] = dict(authority.versions)
        return info

    def _configure_g2_conditions(self, args, *, budget=None):
        # Factories are trusted startup configuration, never names from a request.
        # Imports remain lazy: legacy/R1 never import a spatial provider/Reader here.
        import importlib

        from cosmos_framework.inference.g2_policy_conditions import G2ConditionRuntime

        if budget is None:
            budget = CacheBudget.from_options(vars(args))

        def create(path):
            module, separator, name = path.partition(":")
            if not separator or not module or not name.isidentifier():
                raise ValueError("G2 startup factory must be an explicit module:function")
            return getattr(importlib.import_module(module), name)(self)

        authority = getattr(self, "g2_native_authority", None)
        hooks = authority.hooks(self.model) if authority is not None else create(args.g2_hooks_factory)
        provider = None
        if args.g2_profile == "g2_r2":
            if authority is None:
                provider = create(args.g2_provider_factory)
            else:
                from g2.online.spatial_provider import create_live_provider

                provider = create_live_provider(
                    scratch_root=args.g2_spatial_root,
                    recipe_path=args.g2_view_vae_recipe,
                    recipe_id=authority.versions["view_recipe_id"],
                    weights=args.g2_view_vae_weights,
                    timeout_s=args.transaction_timeout_s,
                    max_views=budget.max_entries,
                )
        self.g2_conditions = G2ConditionRuntime(
            hooks,
            profile=args.g2_profile,
            provider=provider,
            cache_enabled=args.g2_cache_enabled,
            budget=budget,
        )

    @contextmanager
    def _g2_generation_context(self, requests, preps):
        runtime = getattr(self, "g2_conditions", None)
        if runtime is None:
            yield {}
            return
        if self.model.training or self.cfg.guidance != 1.0:
            raise ValueError("G2 conditions require fixed-weight eval and guidance=1")
        with runtime.prepare_many(
            requests,
            [p["augmented_prompt"] for p in preps],
            recipe_ids=[p["g2_text_recipe_id"] for p in preps],
            effective_texts=[p["g2_effective_text"] for p in preps],
        ) as kwargs:
            yield kwargs

    def _verify_m3_goal_text(self, verified, owner, identity, *, text_input=None):
        native = self.g2_native_authority
        if native is None:
            raise ValueError("verified goal requires the frozen native text recipe")
        stable = verified["stable_goal_binding"]
        if text_input is None:
            activation = owner.receipts.get("GoalContextActivationV1", verified["activation_ref"])
            effective = owner.receipts.get("EffectiveGoalText", stable["effective_text_ref"])
            goal_recipe = owner.receipts.get("GoalTextRecipe", stable["text_recipe_ref"])
            activation_S = activation["available_publication"]["S"]
        else:
            effective, goal_recipe, activation_S = text_input
        if (
            type(goal_recipe) is not dict
            or effective["schema"] != "g2_goal_language_record_v1"
            or effective["augmented_instruction"] != verified["effective_instruction"]
            or hashlib.sha256(effective["original_instruction"].encode()).hexdigest()
            != stable["original_instruction_sha256"]
            or effective["recipe"] != goal_recipe
            or type(activation_S) is not int
            or not 0 <= activation_S <= verified["available_publication"]["S"]
            or effective["spatial_frame"] != activation_S
            or digest(effective) != stable["effective_text_ref"]["sha256"]
            or digest(goal_recipe) != stable["text_recipe_ref"]["sha256"]
        ):
            raise ValueError("verified goal text, original source frame or recipe has changed")
        base = goal_recipe.get("base_recipe")
        version = goal_recipe.get("version")
        if (
            goal_recipe.keys() != {"version", "base_recipe", "recipe_id"}
            or version not in ("g2_goal_spatial_context_v1", INITIAL_GOAL_LANGUAGE_VERSION)
            or type(base) is not dict
            or base.get("version") != "g2_initial_spatial_context_review_v1"
            or base.get("recipe_id") != digest({key: value for key, value in base.items() if key != "recipe_id"})
            or goal_recipe["recipe_id"] != digest({"version": version, "base_recipe": base})
            or native.initial_language_recipe_id not in (base["recipe_id"], goal_recipe["recipe_id"])
        ):
            raise ValueError("verified managed goal recipe does not derive from the frozen training recipe")
        # The GoalTextRecipe continues to identify the activation-S language.
        # The training template remains owned by the checkpoint authority.
        training_template = native.initial_language_recipe_id
        context_scope = "goal_spatial_context"
        if version == INITIAL_GOAL_LANGUAGE_VERSION:
            if (
                text_input is None
                or training_template != base["recipe_id"]
                or (
                    verified["scope"]["episode_id"], verified["scope"]["subtask_id"]
                ) != (identity.episode_id, identity.subtask_id)
                or not matches_initial_goal_origin(effective, verified, identity.scene_id)
            ):
                raise ValueError("initial goal text requires the private original F0 witness")
            context_scope = "initial_spatial_context"
        native.validate_sample(
            identity, template_identity=training_template, frames=self.cfg.action_chunk_size + 1,
            fps=self.cfg.fps, height=native.text_recipe.height, width=native.text_recipe.width,
        )
        return VerifiedGoalText(
            effective["augmented_instruction"], context_scope,
            stable["effective_text_ref"]["sha256"], goal_recipe["recipe_id"], training_template,
        )

    def _build_g2_prompt(self, req, *, height, width):
        from cosmos_framework.data.generator.action.utils.static_task_text import (
            StaticTaskText,
            StaticTaskTextRecipe,
            effective_text_batch,
            prepare_static_task_text,
        )

        runtime = self.g2_conditions
        managed = model_context(req)
        verified = None if managed is None else managed.verified
        identity = runtime.validate_request(req, verified_context=verified)
        started = time.perf_counter_ns()
        authority = getattr(self, "g2_native_authority", None)
        task = StaticTaskText(**req["g2"]["static_text"]) if managed is None else managed.task_text
        if authority is not None:
            recipe = authority.text_recipe
            authority.validate_sample(
                identity,
                template_identity=task.template_identity if managed is None else task.training_template_identity,
                frames=self.cfg.action_chunk_size + 1,
                fps=self.cfg.fps,
                height=height,
                width=width,
            )
            processor = self.model.vlm_processor
        else:
            recipe = StaticTaskTextRecipe(
                planned_video_frames=self.cfg.action_chunk_size + 1,
                fps=self.cfg.fps,
                height=height,
                width=width,
                tokenizer_identity=runtime.hooks.tokenizer_identity,
            )
            processor = self.model
        prepared = prepare_static_task_text(task, recipe, processor, dropout_applied=False)
        use_float_positions = runtime.hooks.use_float_positions
        if type(use_float_positions) is not bool:
            raise ValueError("model hooks must declare the actual native mRoPE position mode")
        text = effective_text_batch(
            (prepared,),
            recipe,
            special_tokens=self.model.llm_special_tokens,
            use_float_positions=use_float_positions,
        )
        runtime.record_text_preparation(time.perf_counter_ns() - started)
        return prepared["ai_caption"], recipe.identity, text

    def _build_json_prompt(self, prompt: str, *, video: torch.Tensor, image_size: torch.Tensor) -> str:
        """Reproduce the training-time JSON prompt for format_prompt_as_json=True runs.

        Runs the same ``ActionPromptJsonFormatter`` the training pipeline uses (after
        spatial resize/pad), then ``json.dumps`` the dict exactly as
        ``TextTokenizerTransform`` does before tokenization. ``idle_frames=0`` matches the
        modal active-manipulation chunk (the policy should keep moving); ``viewpoint`` and
        the zero ``action`` (total-frame count) mirror the RoboCasa concat_view dataset."""
        data_dict: dict[str, Any] = {
            "ai_caption": prompt,
            "viewpoint": _JSON_VIEWPOINT,
            "video": video,  # post-pad [C,T,H,W]; formatter reads T for duration
            "image_size": image_size,  # post-pad [H,W]; formatter reads resolution
            "conditioning_fps": torch.tensor(self.cfg.fps, dtype=torch.long),
            "mode": "wam",
            # Zero action chunk: only its frame count (chunk length) is read, for "<idle> out of <N>".
            "action": torch.zeros((self.cfg.action_chunk_size, self.cfg.max_action_dim), dtype=torch.float32),
            "idle_frames": torch.tensor(0, dtype=torch.long),
        }
        formatted = self._prompt_json_formatter(data_dict)["ai_caption"]
        return json.dumps(formatted) if isinstance(formatted, dict) else str(formatted)

    def _prep_policy_item(self, req: dict[str, Any]) -> dict[str, Any]:
        """Validate one request and build the per-sample model inputs (video pad,
        prompt augmentation, sequence_plan). Shared by predict_policy (batch=1) and
        predict_policy_batch (batch=N) so the two paths stay byte-identical per item."""
        image_b64 = req.get("image")
        if not isinstance(image_b64, str):
            raise ValueError("'image' must be a base64 string")
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("'prompt' must be a string")
        domain_name = req.get("domain_name")
        if not isinstance(domain_name, str):
            raise ValueError("'domain_name' must be a string")
        image_size = req.get("image_size")
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("'image_size' must be a positive integer")

        # Optional proprioception: a raw ``raw_action_dim``-wide state token (the current eef
        # pose) prepended as the clean conditioning action frame at index 0, matching the
        # ``use_state`` dataset path.
        state_token: torch.Tensor | None = None
        raw_state = req.get("state")
        authority = getattr(self, "g2_native_authority", None)
        if authority is not None:
            authority.validate_state(raw_state)
        if raw_state is None and self.requires_state:
            raise ValueError(
                "this checkpoint was trained with use_state=True, so 'state' is required: send the "
                f"current eef pose as a {self.raw_action_dim}-wide list. Omitting it does not fail "
                "downstream, it just drops the conditioning frame the policy was trained on."
            )
        if raw_state is not None:
            state_token = torch.as_tensor(raw_state, dtype=torch.float32).reshape(-1)
            if self.raw_action_dim is not None and state_token.shape[0] != self.raw_action_dim:
                raise ValueError(f"'state' has width {state_token.shape[0]} but raw_action_dim={self.raw_action_dim}")

        prepared = prepare_robocasa_composite_frame(_decode_base64_png_to_rgb_uint8(image_b64), image_size)
        img_chw_uint8 = prepared.source_uint8
        t_frames = self.cfg.action_chunk_size + 1
        _, final_h, final_w = img_chw_uint8.shape
        video_padded = prepared.padded_single_frame.repeat(1, t_frames, 1, 1)
        action_length = self.cfg.action_chunk_size + (1 if state_token is not None else 0)
        sequence_plan = build_sequence_plan_from_mode(
            mode="wam",
            video_length=self.cfg.action_chunk_size + 1,
            action_length=action_length,
            has_text=True,
        )
        g2_recipe_id = None
        g2_effective_text = None
        if getattr(self, "g2_conditions", None) is not None:
            augmented_prompt, g2_recipe_id, g2_effective_text = self._build_g2_prompt(
                req, height=video_padded.shape[-2], width=video_padded.shape[-1]
            )
        elif self._prompt_json_formatter is not None:
            augmented_prompt = self._build_json_prompt(
                prompt, video=video_padded, image_size=prepared.padded_image_size
            )
        else:
            augmented_prompt = _augment_prompt_with_metadata(
                prompt,
                t_frames=t_frames,
                fps=self.cfg.fps,
                height=final_h,
                width=final_w,
                append_duration_fps=self.append_duration_fps,
                append_resolution_info=self.append_resolution_info,
            )
        result = {
            "img_chw_uint8": img_chw_uint8,
            "video_padded": video_padded,
            "padded_image_size": prepared.padded_image_size,
            "augmented_prompt": augmented_prompt,
            "sequence_plan": sequence_plan,
            "domain_name": domain_name,
            "image_size": image_size,
            "state_token": state_token,
        }
        if g2_recipe_id is not None:
            result["g2_text_recipe_id"] = g2_recipe_id
            result["g2_effective_text"] = g2_effective_text
        return result

    def _build_action_input(self, state_token: "torch.Tensor | None") -> "torch.Tensor":
        """Zeros placeholder [T, max_action_dim] for the diffusion start. A state token becomes
        row 0, the clean conditioning frame, so T = chunk+1. It is written raw (unnormalized) to
        match ``action_normalization=None``; a normalized-state run would need the forward
        normalizer applied here too."""
        t = self.cfg.action_chunk_size + (1 if state_token is not None else 0)
        action_t_d = torch.zeros((t, self.cfg.max_action_dim), dtype=torch.float32)
        if state_token is not None:
            action_t_d[0, : state_token.shape[0]] = state_token
        return action_t_d

    def _single_policy_batch(self, prep):
        return {
            self._input_video_key(): [[prep["video_padded"]]],
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None), batch_size=1
            ),
            "action": [[self._build_action_input(prep["state_token"])]],
            "mode": ["wam"],
            "ai_caption": [prep["augmented_prompt"]],
            "prompt": [prep["augmented_prompt"]],
            "conditioning_fps": [torch.tensor(self.cfg.fps, dtype=torch.long)],
            "image_size": prep["padded_image_size"].unsqueeze(0).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(prep["domain_name"]), dtype=torch.long)],
            "sequence_plan": [prep["sequence_plan"]],
        }

    @staticmethod
    def _record_m3_model_publication(req, update):
        managed = model_context(req)
        if managed is None:
            return
        verified, condition = managed.verified, managed.condition
        ticket = verified["ticket"]
        before, F = managed.local_before, ticket["F"]
        steps = list(range(before, F))
        if (
            condition is None
            or update is None
            or (update.memory.previous.consumer_step if update.memory.previous is not None else 0) != before
            or update.memory.replacement.consumer_step != F
            or update.memory.replay
            or update.encoded_steps != len(steps)
            or update.memory.telemetry["adapted_steps"] != len(steps)
            or (steps and list(update.visual_replacement.last_source_steps) != steps)
        ):
            raise ValueError("actual Policy Local update differs from the authorized contiguous history")
        managed.publication = {
            "origin_ref": verified["origin_ref"],
            "request_key": ticket["request_key"],
            "payload_sha256": ticket["payload_sha256"],
            "F": F,
            "L_before": before,
            "L_after": update.memory.replacement.consumer_step,
            "history_source_steps": steps,
            "encoded_steps": update.encoded_steps,
            "reset": False,
            "request_context_ref": verified["prediction_context_ref"],
            "stable_goal_key": verified["stable_goal_key"],
            "verified_context_ref": condition["verified_context_ref"],
            "provider_selection_ref": condition["provider_selection_ref"],
        }

    def _transaction_action(self, req, update):
        prep = self._prep_policy_item(req)
        local_kwargs = self._transaction_prefixes([update], batch=False)
        with self._g2_generation_context([req], [prep]) as g2_kwargs, torch.inference_mode():
            samples = self.model.generate_samples_from_batch(
                self._single_policy_batch(prep),
                guidance=self.cfg.guidance,
                seed=[self.cfg.seed],
                num_steps=self.cfg.num_steps,
                has_negative_prompt=False,
                **local_kwargs,
                **g2_kwargs,
            )
        if len(samples["action"]) != 1:
            raise ValueError("B1 native output cardinality mismatch")
        action = self._denormalize_action(samples["action"][0].float().squeeze(0))
        if prep["state_token"] is not None:
            action = action[1:]
        result = action.detach().cpu().tolist()
        self._record_m3_model_publication(req, update)
        return result

    def _transaction_batch(self, reqs, updates):
        preps = [self._prep_policy_item(r) for r in reqs]
        n = len(preps)
        if n != len(updates) or not n:
            raise ValueError("native batch request/prefix cardinality mismatch")
        video_key = self._input_video_key()
        batch = {
            video_key: [[p["video_padded"]] for p in preps],
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None), batch_size=n
            ),
            "action": [[self._build_action_input(p["state_token"])] for p in preps],
            "mode": ["wam"] * n,
            "ai_caption": [p["augmented_prompt"] for p in preps],
            "prompt": [p["augmented_prompt"] for p in preps],
            "conditioning_fps": [torch.tensor(self.cfg.fps, dtype=torch.long) for _ in preps],
            "image_size": torch.stack([p["padded_image_size"] for p in preps]).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(p["domain_name"]), dtype=torch.long) for p in preps],
            "sequence_plan": [p["sequence_plan"] for p in preps],
        }
        from contextlib import nullcontext

        capture = nullcontext()
        feature_mode = getattr(self, "feature_evidence_owner", None) is not None
        if feature_mode:
            from cosmos_framework.inference.robocasa_boundary_capture import (
                capture_policy_boundaries,
                capture_policy_boundary,
            )

            contexts = [
                dict(
                    self.local_memory_adapter.boundary_context(update),
                    source_rgb=prep["img_chw_uint8"].permute(1, 2, 0).contiguous().cpu().numpy().tobytes(),
                    image_size=req["image_size"],
                )
                for update, prep, req in zip(updates, preps, reqs, strict=True)
            ]
            capture = (
                capture_policy_boundary(self.model, **contexts[0])
                if n == 1
                else capture_policy_boundaries(self.model, contexts)
            )
        from cosmos_framework.inference.robocasa_feature_trace import get_trace, span

        trace = get_trace()
        recorded = None
        witness = getattr(getattr(self, "transactions", None), "recording_source", None)
        if witness is not None:
            from cosmos_framework.inference.w7_policy_source import CapturedInputs

            recorded = CapturedInputs(native_inputs=getattr(witness, "native_inputs", False))
        with (
            capture,
            recorded if recorded is not None else nullcontext(),
            self._g2_generation_context(reqs, preps) as g2_kwargs,
            torch.inference_mode(),
            span("policy_native_generate", producer="policy"),
            trace.cuda_span("policy_native_generate", producer="policy") if trace else nullcontext(),
        ):
            if recorded is not None and recorded.native_inputs:
                try:
                    recorded.snapshot_batch(reqs, batch, video_key)
                except Exception:
                    recorded = None
            samples = self.model.generate_samples_from_batch(
                batch,
                guidance=self.cfg.guidance,
                seed=[self.cfg.seed] * n,
                num_steps=self.cfg.num_steps,
                has_negative_prompt=False,
                **self._transaction_prefixes(updates, batch=True),
                **g2_kwargs,
            )
            if recorded is not None and not recorded.native_inputs:
                recorded.bind(reqs, preps, getattr(self, "g2_conditions", None), self.cfg.seed)
        if recorded is not None and recorded.native_inputs:
            # The G2 context publishes the actual condition when it exits.
            try:
                recorded.bind(reqs, preps, getattr(self, "g2_conditions", None), self.cfg.seed)
            except Exception:
                recorded = None
        if feature_mode:
            boundaries = (capture.boundary,) if n == 1 else capture.boundaries
            for update, boundary in zip(updates, boundaries, strict=True):
                self.local_memory_adapter.stage_boundary(update, boundary)
        if len(samples["action"]) != n:
            raise ValueError("native batch action cardinality mismatch")
        actions = []
        for prep, value in zip(preps, samples["action"], strict=True):
            value = self._denormalize_action(value.float().squeeze(0))
            if prep["state_token"] is not None:
                value = value[1:]
            actions.append(value.detach().cpu().tolist())
        for req, update in zip(reqs, updates, strict=True):
            self._record_m3_model_publication(req, update)
        room, byte_room = self.transactions.media_room()
        media = []
        for i, (req, prep) in enumerate(zip(reqs, preps, strict=True)):
            candidate = None
            required = req.get("media", {}).get("required", False)
            budget = self.transactions.media_capture_budget(req) if required else byte_room
            if req.get("media") and ((required and budget > 0) or (not required and room)):
                try:
                    latent = samples["vision"][i]
                    size = (
                        latent.numel() * latent.element_size()
                        + prep["padded_image_size"].numel() * prep["padded_image_size"].element_size()
                    )
                    if 0 < size <= budget:
                        candidate = MediaCandidate(
                            (latent.detach().cpu().clone(), prep["padded_image_size"].detach().cpu().clone()), size
                        )
                        if not required:
                            room -= 1
                            byte_room -= size
                except Exception as error:
                    log.warning("Optional media spool dropped: %s", type(error).__name__)
            media.append(candidate)
        return BatchOutput(actions, tuple(media), recorded_inputs=recorded)

    def _transaction_prefixes(self, updates, *, batch):
        if self.local_memory_adapter.mode == "off":
            if any(update is not None for update in updates):
                raise ValueError("No-TTT cannot carry Local updates")
            return {}  # Do not call prefixes or inject even an empty Local kwarg.
        from cosmos_framework.inference.robocasa_feature_trace import span

        with span("prefix_prepare_inject", producer="policy"):
            prefixes = tuple(self.local_memory_adapter.prefixes(u)[0] for u in updates)
        return {"_local_memory_prefixes": prefixes}

    def _transaction_decode_media(self, value):
        latent, padded = value
        with torch.inference_mode():
            video = self.model.decode(latent.to(device="cuda")).squeeze(0)
            video = remove_reflection_padding(video, padded)
        if video.ndim != 4 or video.shape[1] > 65 or video.shape[-1] * video.shape[-2] > 2 * 1024**2:
            raise ValueError("bounded optional video dimensions required")
        encoded = []
        total = 0
        for frame in _video_tensor_to_pil_images(video):
            buf = io.BytesIO()
            frame.save(buf, format="PNG")
            item = base64.b64encode(buf.getvalue()).decode("ascii")
            total += len(item)
            if total > 32 * 1024**2:
                raise ValueError("bounded optional video payload exceeded")
            encoded.append(item)
        if not encoded:
            raise ValueError("empty optional generated video")
        return encoded

    def _transaction_quiesce(self):
        # This service is constructed only with one GPU. Device loss must raise,
        # not silently turn an unproven drain into positive Session cleanup.
        torch.cuda.synchronize()

    def predict_policy_batch(self, reqs: list[dict[str, Any]]) -> dict[str, Any]:
        """Batched policy inference: N requests -> ONE diffusion forward (batch_size=N).

        The first V3 online Local-TTT gate deliberately supports only serial /predict so
        every session has an unambiguous transactional completed-evidence frontier.
        """
        if getattr(self, "g2_conditions", None) is not None:
            raise ValueError("G2 uses the existing owned /v2 Session API")
        if self.local_memory_adapter.mode == "required":
            raise ValueError("required Local-TTT currently supports serial /predict only")
        t0 = time.monotonic()
        if not isinstance(reqs, list) or not reqs:
            raise ValueError("'items' must be a non-empty list of policy requests")
        preps = [self._prep_policy_item(r) for r in reqs]
        n = len(preps)
        input_video_key = self._input_video_key()
        batch: dict[str, Any] = {
            input_video_key: [[p["video_padded"]] for p in preps],
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None),
                batch_size=n,
            ),
            "action": [[self._build_action_input(p["state_token"])] for p in preps],
            "mode": ["wam"] * n,
            "ai_caption": [p["augmented_prompt"] for p in preps],
            "prompt": [p["augmented_prompt"] for p in preps],
            "conditioning_fps": [torch.tensor(self.cfg.fps, dtype=torch.long) for _ in preps],
            "image_size": torch.stack([p["padded_image_size"] for p in preps]).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(p["domain_name"]), dtype=torch.long) for p in preps],
            "sequence_plan": [p["sequence_plan"] for p in preps],
        }
        t_inf0 = time.monotonic()
        with self._lock:
            with torch.inference_mode():
                samples = self.model.generate_samples_from_batch(
                    batch,
                    guidance=self.cfg.guidance,
                    seed=[self.cfg.seed] * n,
                    num_steps=self.cfg.num_steps,
                    has_negative_prompt=False,
                )
        t_inf1 = time.monotonic()
        actions: list[list[list[float]]] = []
        for i in range(n):
            pred = samples["action"][i].float().squeeze(0)  # [T,D]
            pred = self._denormalize_action(pred)
            if preps[i]["state_token"] is not None:
                pred = pred[1:]  # drop the prepended clean state-conditioning frame
            actions.append(pred.detach().cpu().numpy().tolist())
        log.info(
            f"[action-server] predict_batch n={n} steps={self.cfg.num_steps} "
            f"ms_total={(time.monotonic() - t0) * 1000.0:.1f} ms_infer={(t_inf1 - t_inf0) * 1000.0:.1f}"
        )
        return {"actions": actions}

    def predict_policy(self, req: dict[str, Any]) -> dict[str, Any]:
        """
        Run policy inference: given an observation image and prompt, predict actions.

        Input request format:
        {
            "image": "<base64_encoded_png>",
            "prompt": "<task_description>",
            "domain_name": "<domain_name>",
            "image_size": <int>
        }

        Output format:
        {
            "action": [[a0_0, a0_1, ...], ..., [aN_0, aN_1, ...]],
            "video": ["<base64_png>", ...]  # List of T base64-encoded PNG frames
        }

        All action dimensions are returned. Video is the decoded predicted rollout as base64 PNGs.
        """
        if getattr(self, "transactions", None) is not None:
            raise ValueError("use the owned /v2 Session API; legacy /predict cannot bypass transaction ownership")
        t0 = time.monotonic()
        command = req.get("_local_memory_command")
        if command is not None:
            if command != "reset":
                raise ValueError("unsupported _local_memory_command")
            session_id = req.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("Local-TTT reset requires session_id")
            self.local_memory_adapter.reset(session_id)
            return {
                "action": [],
                "video": [],
                "local_memory": {"status": "reset", "session_id": session_id},
            }

        # Get or assign request ID
        injected_id = req.get("request_id", None)
        if isinstance(injected_id, int) and injected_id > 0:
            request_id = int(injected_id)
        else:
            with self._req_id_lock:
                self._req_id += 1
                request_id = int(self._req_id)

        # Per-item preprocessing (validation, decode/resize/pad, prompt, sequence_plan).
        t_decode0 = time.monotonic()
        prep = self._prep_policy_item(req)
        t_decode1 = time.monotonic()
        img_chw_uint8 = prep["img_chw_uint8"]
        video_padded = prep["video_padded"]
        padded_image_size = prep["padded_image_size"]
        augmented_prompt = prep["augmented_prompt"]
        sequence_plan = prep["sequence_plan"]
        domain_name = prep["domain_name"]
        image_size = prep["image_size"]

        # Action: zeros noise start; row 0 holds the clean state-conditioning token when
        # proprioception was supplied.
        action_t_d = self._build_action_input(prep["state_token"])  # [T,action_dim]

        input_video_key = self._input_video_key()

        batch: dict[str, Any] = {
            input_video_key: [[video_padded]],
            # Provide BOTH raw_action_dim and the action_processing_record the model
            # needs to externalize (invert) the generated action; building the batch
            # by hand previously omitted the record -> "cannot be externalized".
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None),
                batch_size=1,
            ),
            "action": [[action_t_d]],
            "mode": ["wam"],
            "ai_caption": [augmented_prompt],
            "prompt": [augmented_prompt],
            "conditioning_fps": [torch.tensor(self.cfg.fps, dtype=torch.long)],
            "image_size": padded_image_size.unsqueeze(0).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(domain_name), dtype=torch.long)],
            "sequence_plan": [sequence_plan],
        }

        if getattr(self.model, "training", False):
            log.warning(f"[action-server] request_id={request_id} WARNING: model.training=True")

        log.info(
            f"[action-server] request_id={request_id} mode=policy "
            f"prompt={augmented_prompt!r} domain_name={domain_name!r} image_size={image_size} "
            f"img={tuple(img_chw_uint8.shape)} steps={self.cfg.num_steps} guidance={self.cfg.guidance}"
        )

        local_update = None
        try:
            # Serialize model-owned Local scan and diffusion generation for the session transaction.
            t_inf0 = time.monotonic()
            with self._lock:
                local_update = self.local_memory_adapter.prepare(req)
                with torch.inference_mode():
                    samples = self.model.generate_samples_from_batch(
                        batch,
                        guidance=self.cfg.guidance,
                        seed=[self.cfg.seed],
                        num_steps=self.cfg.num_steps,
                        has_negative_prompt=False,
                        _local_memory_prefixes=self.local_memory_adapter.prefixes(local_update),
                    )
                    pred_action = samples["action"][0]  # [T,D] or [1,T,D]

                    # Decode vision for rollout video (samples["vision"] is a list; take first sample)
                    pred_video_c_t_h_w = self.model.decode(samples["vision"][0]).squeeze(0)  # [C,T,H,W]

                    # Remove reflection padding so the reported video matches the original resolution
                    pred_video_c_t_h_w = remove_reflection_padding(pred_video_c_t_h_w, padded_image_size)
            t_inf1 = time.monotonic()

            # Extract actions: return all dimensions — (T, D) or (1, T, D)
            pred_action = pred_action.float().squeeze(0)  # [T,D]
            pred_action = self._denormalize_action(pred_action)
            if prep["state_token"] is not None:
                pred_action = pred_action[1:]  # drop the prepended clean state-conditioning frame
            if not torch.isfinite(pred_action).all():
                raise FloatingPointError("policy produced non-finite actions; Local-TTT state not committed")
            pred_action_np = pred_action.detach().cpu().numpy()  # [T,D]
            pred_action_list = pred_action_np.tolist()  # List of [a0, a1, ..., aD]

            # Convert video to base64-encoded PNG frames
            pred_video_frames = _video_tensor_to_pil_images(pred_video_c_t_h_w)
            pred_video_b64: list[str] = []
            for frame in pred_video_frames:
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                pred_video_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

            # Optional offline debug dump
            if self._should_dump(request_id):
                dump_dir = self.cfg.dump_dir
                assert dump_dir is not None
                dump_root = Path(dump_dir)
                dump_root.mkdir(parents=True, exist_ok=True)
                try:
                    log.info(f"[action-server] request_id={request_id} dumping to {str(dump_root)}")
                    _save_policy_request_dump(
                        dump_root=dump_root,
                        request_id=request_id,
                        request_json=req,
                        obs_chw_uint8=img_chw_uint8,
                        pred_action=pred_action_list,
                        pred_video_c_t_h_w=pred_video_c_t_h_w,
                        fps=int(self.cfg.fps),
                    )
                except Exception as e:
                    # Never fail serving a request due to dump failures
                    log.error(f"[action-server] dump failed for request_id={request_id}: {e}")

            status = self.local_memory_adapter.status(local_update)
            response = {"action": pred_action_list, "video": pred_video_b64}
            if status is not None:
                response["local_memory"] = status
            self.local_memory_adapter.commit(local_update)

            dt_total_ms = (time.monotonic() - t0) * 1000.0
            dt_decode_ms = (t_decode1 - t_decode0) * 1000.0
            dt_inf_ms = (t_inf1 - t_inf0) * 1000.0
            log.info(
                f"[action-server] request_id={request_id} done action_steps={len(pred_action_list)} "
                f"video_frames={len(pred_video_b64)} "
                f"local_memory={status} "
                f"ms_total={dt_total_ms:.1f} ms_decode={dt_decode_ms:.1f} ms_infer={dt_inf_ms:.1f}"
            )
            return response
        except Exception:
            self.local_memory_adapter.abort(local_update)
            raise

    # ------------------------------------------------------------------
    # Developer validation (optional, --run-validation)
    # ------------------------------------------------------------------

    def _run_developer_validation(self) -> None:
        """Run a single validation/training batch through the model on startup."""
        # Re-instantiate config so we can spin up dataloaders without the
        # inference-time freezes applied to the model config.
        if self.setup_args.config_file_type != ConfigFileType.MODULE:
            log.warning(
                "[action-server] --run-validation requires a .py config-file (got "
                f"{self.setup_args.config_file_type}); skipping."
            )
            return

        try:
            config = self.setup_args.load_config()
        except Exception as e:
            log.warning(f"[action-server] --run-validation could not load config: {e}; skipping.")
            return

        try:
            val_dataset = instantiate(config.dataloader_val)
            train_dataset = instantiate(config.dataloader_train)
        except Exception as e:
            log.warning(f"[action-server] --run-validation could not instantiate datasets: {e}; skipping.")
            return

        val_batch = next(iter(val_dataset))  # pyrefly: ignore[no-matching-overload]
        train_batch = next(iter(train_dataset))  # pyrefly: ignore[no-matching-overload]

        with torch.inference_mode():
            self.model.training_step(val_batch, 0)
            sample_num = 1
            val_result = self.model.generate_samples_from_batch(
                val_batch,
                guidance=1.0,
                seed=[0 for _ in range(sample_num)],
                num_steps=8,
                n_sample=sample_num,
            )
            video_mse_list = []
            action_mse_list = []
            for i in range(sample_num):
                val_video = self.model.decode(val_result["vision"][i]).detach().cpu()
                val_video_mse = torch.nn.functional.mse_loss(val_video, val_batch["video"][i].cpu())
                val_action = val_result["action"][i].detach().cpu()
                val_action_mse = torch.nn.functional.mse_loss(val_action[:, :6], val_batch["action"][i][0][:, :6].cpu())
                video_mse_list.append(val_video_mse.item())
                action_mse_list.append(val_action_mse.item())
            log.info(f"Val video MSE: {np.mean(video_mse_list)}")
            log.info(f"Val action MSE: {np.mean(action_mse_list)}")

            self.model.training_step(train_batch, 0)
            train_result = self.model.generate_samples_from_batch(
                train_batch,
                guidance=1.0,
                seed=list(range(20)),
                num_steps=8,
                n_sample=20,
            )
            train_video = self.model.decode(train_result["vision"][0])
            train_action = train_result["action"][0]
            train_action_mse = torch.nn.functional.mse_loss(train_action[:, :6], train_batch["action"][0][:, :6])
            train_video_mse = torch.nn.functional.mse_loss(train_video, train_batch["video"][0])
            log.info(f"Train action MSE: {train_action_mse}; Train video MSE: {train_video_mse}")


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class _ActionHandler(BaseHTTPRequestHandler):
    """
    ThreadingHTTPServer handler.

    The service instance is injected via ``server.service``.
    """

    server: ThreadingHTTPServer  # type: ignore[assignment]

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        self._send_bytes(status_code, json.dumps(payload).encode("utf-8"))

    def _send_bytes(self, status_code: int, body: bytes) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        # Avoid caches/proxies returning stale results.
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Client closed the connection (often due to request timeout).
            # Avoid noisy tracebacks; nothing to do server-side.
            return

    def _transaction(self, method):
        service = getattr(self.server, "service")
        if getattr(service, "transactions", None) is None:
            self._send_json(404, {"error": "transaction profile not enabled"})
            return
        if not service.transactions.http_slots.acquire(blocking=False):
            self._send_json(503, {"error": "bounded transaction HTTP capacity exhausted"})
            return
        try:
            self._transaction_owned(method, service)
        finally:
            service.transactions.http_slots.release()

    def _transaction_owned(self, method, service):
        try:
            record = None
            if method == "POST":
                if (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() != "application/json":
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return
                length = int(self.headers.get("Content-Length") or "0")
                if not 0 < length <= MAX_BODY + 8192:
                    self._send_json(413, {"error": "bounded transaction body required"})
                    return
                self.connection.settimeout(min(30.0, service.transactions.timeout_s))
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("truncated transaction body")
                record = strict_json(raw)
            reply = transaction_dispatch(service, method, self.path, record, self.headers)
        except (ValueError, TypeError, KeyError) as error:
            self._send_json(400, {"error": str(error)})
            return
        except TimeoutError as error:
            self._send_json(408, {"error": str(error)})
            return
        except PermissionError:
            self._send_json(403, {"error": "Owner authorization required"})
            return
        except RuntimeError as error:
            self._send_json(409, {"error": str(error)})
            return
        except Exception:
            log.exception("transaction HTTP operation failed")
            self._send_json(500, {"error": "transaction HTTP operation failed"})
            return
        self._send_bytes(reply.status, reply.body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v2/"):
            self._transaction("GET")
        elif self.path == "/info":
            service: ActionModelService = getattr(self.server, "service")  # type: ignore[attr-defined]
            self._send_json(200, service.get_info())
        elif self.path == "/":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/v2/"):
            self._transaction("POST")
            return
        if self.path not in ("/", "/predict", "/predict_batch"):
            self._send_json(404, {"error": "Not found"})
            return

        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json"})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        body = self.rfile.read(max(0, length))
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        if not isinstance(req, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        service: ActionModelService = getattr(self.server, "service")  # type: ignore[attr-defined]

        # Generate a per-request id at the HTTP layer to correlate logs and dumps.
        req_id_lock: threading.Lock | None = getattr(self.server, "_req_id_lock", None)  # type: ignore[attr-defined]
        if req_id_lock is None:
            req_id_lock = threading.Lock()
            setattr(self.server, "_req_id_lock", req_id_lock)  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", 0)  # type: ignore[attr-defined]
        with req_id_lock:
            next_id = int(getattr(self.server, "_req_id")) + 1  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", next_id)  # type: ignore[attr-defined]
        req["request_id"] = next_id

        log.info(
            f"[action-server] HTTP request_id={next_id} from={self.client_address[0]}:{self.client_address[1]} "
            f"path={self.path} bytes={length}"
        )

        is_batch = self.path == "/predict_batch"
        try:
            if is_batch:
                out = service.predict_policy_batch(req.get("items", []))
            else:
                out = service.predict_policy(req)
        except Exception as e:
            err = str(e)
            traceback.print_exc()

            payload = (
                {"actions": [], "error": err}
                if is_batch
                else {"action": [], "error": err, "request_id": req.get("request_id")}
            )
            log.error(f"[action-server] request_id={req.get('request_id')} ERROR: {err}")

            # Dump failed request for offline debugging if enabled.
            if service.cfg.dump_dir is not None:
                try:
                    dump_root = Path(service.cfg.dump_dir)
                    dump_root.mkdir(parents=True, exist_ok=True)
                    _save_failed_request_dump(
                        dump_root=dump_root,
                        request_id=int(req.get("request_id") or 0),
                        request_json=req,
                        error=err,
                    )
                except Exception:
                    pass

            status = 400 if service.cfg.http_400_on_error else 200
            self._send_json(status, payload)
            return

        self._send_json(200, out)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Silence default request logging (the simulator can be chatty).
        return


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def serve(args: ActionServerArgs, *, configure_owner=None) -> None:
    owner_fd = getattr(args, "m3_owner_bootstrap_fd", None)
    endpoint = None
    if owner_fd is not None:
        if configure_owner is not None:
            raise ValueError("one authoritative Policy owner startup path required")
        from cosmos_framework.inference.robocasa_m3_deployment import bind_policy_owner, open_policy_owner_endpoint

        endpoint = open_policy_owner_endpoint(owner_fd)

    service, binding = None, None
    try:
        if args.dump_dir is not None:
            dump_root = Path(args.dump_dir).resolve()
            dump_root.mkdir(parents=True, exist_ok=True)
            log.info(f"[action-server] dump_root={str(dump_root)} dump_every={args.dump_every}")
        service = ActionModelService(args)
        if endpoint is not None:
            binding = bind_policy_owner(service, endpoint)
        elif configure_owner is not None:
            binding = configure_owner(service)
        _serve_http(args, service)
    finally:
        try:
            if binding is not None:
                binding.close()
            elif endpoint is not None:
                endpoint.close()
        finally:
            if service is not None and service.transactions is not None:
                if not service.transactions.close():
                    log.error("Session actor cleanup unproven; owned-process decommission is required")
                conditions = service.g2_conditions
                close = getattr(conditions.provider, "close", None) if conditions is not None else None
                if close is not None:
                    close()


def _serve_http(args, service):
    import signal
    from threading import current_thread, main_thread

    local_ip = get_local_ip()
    log.info(
        f"[action-server] starting host={args.host} port={int(args.port)} "
        f"experiment_name={service.cfg.experiment_name!r} "
        f"steps={service.cfg.num_steps} guidance={service.cfg.guidance} fps={service.cfg.fps} "
        f"action_chunk_size={service.cfg.action_chunk_size} max_action_dim={service.cfg.max_action_dim} "
        f"raw_action_dim={service.raw_action_dim} "
        f"dump_dir={service.cfg.dump_dir} dump_every={service.cfg.dump_every} "
        f"http_400_on_error={service.cfg.http_400_on_error}"
    )
    log.info(f"[action-server] Server accessible at: http://{local_ip}:{int(args.port)}/")
    log.info("[action-server] Endpoints:")
    log.info("  - GET  /       : Health check")
    log.info("  - GET  /info   : Model info (run_name, checkpoint, sampling params)")
    log.info("  - POST /predict: Policy inference (image + prompt + domain_name + image_size -> action)")

    httpd: ThreadingHTTPServer = ThreadingHTTPServer((args.host, int(args.port)), _ActionHandler)
    setattr(httpd, "service", service)
    witness = getattr(getattr(service, "transactions", None), "recording_source", None)
    drain_on_term = getattr(witness, "native_inputs", False) and current_thread() is main_thread()
    previous_term = None
    if drain_on_term:
        previous_term = signal.getsignal(signal.SIGTERM)

        def drain_then_terminate(signum, _frame):
            signal.signal(signum, previous_term)
            try:
                witness.close()
            finally:
                signal.raise_signal(signum)

        signal.signal(signal.SIGTERM, drain_then_terminate)
    try:
        httpd.serve_forever()
    finally:
        try:
            httpd.server_close()
        finally:
            if drain_on_term:
                signal.signal(signal.SIGTERM, previous_term)


def main() -> None:
    args = tyro_cli(
        ActionServerArgs,
        description=__doc__,
        config=(
            tyro.conf.OmitArgPrefixes,
            tyro.conf.CascadeSubcommandArgs,
            tyro.conf.OmitSubcommandPrefixes,
        ),
    )
    serve(args)


if __name__ == "__main__":
    main()
