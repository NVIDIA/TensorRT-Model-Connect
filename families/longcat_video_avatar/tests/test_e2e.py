# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI, C/C++ SDK, and PyTorch reference E2E for longcat_video_avatar."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from families.longcat_video_avatar.checkpoint import (
    AVATAR_BF16_ALLOW_PATTERNS,
    resolve_base_video_dir,
    resolve_hf_snapshot,
)
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

FAMILY = "longcat_video_avatar"
TASKS = frozenset({"audio_image_text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TEST_ROOT.parents[2]
MANIFEST_ROOT = TEST_ROOT / "manifests"
_BUNDLE_CACHE: dict[str, Path] = {}


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result: dict[str, tuple[Path, dict, dict]] = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()
OWN_NAMES = frozenset({FAMILY, *CASES, *(m["name"] for _, m, _ in CASES.values())})


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters: set[str] = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters: set[str] = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        tc_match = not testcase_filters or name in testcase_filters
        if model_match and tc_match:
            selected.append(name)
    if not selected and model_filters and model_filters.issubset(OWN_NAMES):
        raise pytest.UsageError(
            f"the {FAMILY} E2E selection matches no testcase: "
            f"--e2e-model {sorted(model_filters)}, --e2e-testcase {sorted(testcase_filters)}"
        )
    return sorted(selected), True


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    cases, _ = _selected_cases(metafunc.config)
    metafunc.parametrize("case_name", cases)


def _find_plugin_root(candidates: list[Path], fallback: Path) -> Path:
    dso_name = "libtrtmc_model_longcat_video_avatar.so"
    for cand in candidates:
        if (cand / dso_name).is_file() or (cand / "lib" / dso_name).is_file():
            return cand
    return fallback


def _runtime() -> tuple[Path, Path, Path]:
    binary_env = os.environ.get("TRTMC_BINARY", "").strip()
    runtime_env = os.environ.get("TRTMC_RUNTIME_ROOT", "").strip()
    native_env = os.environ.get("TRTMC_NATIVE_BUILD_DIR", "").strip()
    build_dir_env = os.environ.get("TRTMC_BUILD_DIR", "").strip()
    candidates = [Path(native_env).resolve()] if native_env else []
    if build_dir_env:
        candidates.append(Path(build_dir_env).resolve())
    candidates.extend([(REPO_ROOT / "build").resolve(), (REPO_ROOT / "build-release").resolve()])

    if binary_env:
        # Preserve bare command-name PATH lookup (e.g. TRTMC_BINARY=trtmc), while resolving any
        # explicit path containing a directory separator (including "./trtmc") before execution.
        has_sep = os.sep in binary_env or (os.altsep is not None and os.altsep in binary_env)
        binary = Path(binary_env).resolve() if has_sep else Path(binary_env)
        fallback_root = binary.parent if has_sep else candidates[0]
        runtime_root = (
            Path(runtime_env).resolve()
            if runtime_env
            else _find_plugin_root(candidates, fallback=fallback_root).resolve()
        )
        native_build = Path(native_env).resolve() if native_env else runtime_root
        return binary, runtime_root, native_build
    for cand in candidates:
        binary = (cand / "trtmc").resolve()
        if binary.is_file():
            runtime_root = (
                Path(runtime_env).resolve()
                if runtime_env
                else _find_plugin_root(candidates, fallback=cand).resolve()
            )
            native_build = Path(native_env).resolve() if native_env else runtime_root
            return binary, runtime_root, native_build
    raise FileNotFoundError(f"Could not find trtmc binary in {[str(c) for c in candidates]}")


_CHILD_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CACHE_HOME",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "CUDA_CACHE_PATH",
    "TORCH_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "DIFFUSERS_OFFLINE",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "TRTMC_BINARY",
    "TRTMC_RUNTIME_ROOT",
    "TRTMC_NATIVE_BUILD_DIR",
)


def _environment(runtime_root: Path | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _CHILD_ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("DIFFUSERS_OFFLINE", "1")
    if runtime_root is not None:
        ld_paths = [str(runtime_root)]
        if env.get("LD_LIBRARY_PATH"):
            ld_paths.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    return env


def _resolve_checkpoint(manifest: dict) -> tuple[Path, Path, dict[str, str]]:
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    avatar_dir = resolve_hf_snapshot(
        manifest["hf_id"],
        manifest["hf_revision"],
        allow_patterns=AVATAR_BF16_ALLOW_PATTERNS,
        local_files_only=offline or None,
    )

    deps = manifest.get("hf_dependencies") or []
    if not deps:
        raise ValueError("Manifest must declare companion checkpoint in hf_dependencies")
    dep = deps[0]
    base_dir = resolve_base_video_dir(
        avatar_dir,
        repo_id=str(dep["repo_id"]),
        revision=str(dep["revision"]),
        local_files_only=offline or None,
        allow_local_fallback=False,
    )
    assert int(manifest["tensor_parallel_size"]) == 1
    return (
        avatar_dir,
        base_dir,
        {
            "hf_id": str(manifest["hf_id"]),
            "hf_revision": str(manifest["hf_revision"]),
            "base_hf_id": str(dep["repo_id"]),
            "base_hf_revision": str(dep["revision"]),
        },
    )


def _read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32), sr


def _write_video_preview(
    frames_u8: np.ndarray,
    fps: float,
    out_dir: Path,
    stem: str,
    audio_wav: Path | None = None,
) -> Path:
    import shutil

    t, h, w, c = frames_u8.shape
    assert t > 0 and c == 3
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        out_path = out_dir / f"{stem}.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps}",
            "-i",
            "-",
        ]
        if audio_wav is not None and audio_wav.is_file():
            cmd.extend(["-i", str(audio_wav), "-shortest"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"])
        if audio_wav is not None and audio_wav.is_file():
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])
        cmd.append(str(out_path))
        proc = subprocess.run(
            cmd, input=frames_u8.tobytes(), env=_environment(), capture_output=True
        )
        if proc.returncode == 0 and out_path.is_file():
            return out_path
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        print(
            f"Warning: ffmpeg preview encoding failed (rc={proc.returncode}); "
            f"falling back to animated WebP: {err_msg}",
            file=sys.stderr,
        )
        out_path.unlink(missing_ok=True)

    # Pure Pillow animated WebP preview (no bundled GPL FFmpeg wheels required).
    from PIL import Image

    out_path = out_dir / f"{stem}.webp"
    images = [Image.fromarray(frame, mode="RGB") for frame in frames_u8]
    duration_ms = max(1, round(1000.0 / float(fps)))
    images[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        quality=75,
        method=4,
    )
    return out_path


def _video_metrics(actual_u8: np.ndarray, expected_u8: np.ndarray) -> tuple[float, float, float]:
    a = actual_u8.astype(np.float64) / 255.0
    e = expected_u8.astype(np.float64) / 255.0
    diff = a - e
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    psnr = 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    denom = float(np.linalg.norm(a.ravel()) * np.linalg.norm(e.ravel()))
    cosine = 1.0 if denom == 0.0 else float(np.dot(a.ravel(), e.ravel()) / denom)
    return psnr, rmse, cosine


def _video_motion_metrics(
    actual_u8: np.ndarray, expected_u8: np.ndarray
) -> tuple[float, float, float]:
    """Background-invariant motion direction & magnitude metrics for audio-driven lip/head motion."""
    if actual_u8.shape != expected_u8.shape or actual_u8.ndim != 4 or actual_u8.shape[0] < 2:
        raise ValueError(
            f"Expected matching [T>=2, H, W, 3] video arrays, got {actual_u8.shape} vs {expected_u8.shape}"
        )
    a = actual_u8.astype(np.float64) / 255.0
    e = expected_u8.astype(np.float64) / 255.0

    def _cosine(u: np.ndarray, v: np.ndarray) -> float:
        uf = u.ravel()
        vf = v.ravel()
        un = float(np.linalg.norm(uf))
        vn = float(np.linalg.norm(vf))
        if un <= 1e-12 or vn <= 1e-12:
            return 0.0
        return float(np.dot(uf, vf) / (un * vn))

    # Motion residual relative to initial conditioning frame (cancels static background).
    a_motion = a[1:] - a[:1]
    e_motion = e[1:] - e[:1]
    motion_cos = _cosine(a_motion, e_motion)
    # Frame-to-frame temporal delta (sensitive to audio-driven lip/head timing).
    temporal_delta_cos = _cosine(a[1:] - a[:-1], e[1:] - e[:-1])
    # Scale-sensitive normalized L2 error on motion-from-frame0 (detects attenuated/muted motion).
    e_norm = float(np.linalg.norm(e_motion.ravel()))
    motion_rel_l2 = (
        float("inf")
        if e_norm <= 1e-12
        else float(np.linalg.norm((a_motion - e_motion).ravel()) / e_norm)
    )
    return motion_cos, temporal_delta_cos, motion_rel_l2


def _build_video_reference_checks(
    native_frames: np.ndarray, ref_frames: np.ndarray, case: dict
) -> list[dict]:
    psnr, rmse, cosine = _video_metrics(native_frames, ref_frames)
    motion_cos, temporal_delta_cos, motion_rel_l2 = _video_motion_metrics(native_frames, ref_frames)
    psnr_min = float(case["video_psnr_min_db"])
    rmse_max = float(case["video_rmse_max"])
    cos_min = float(case["video_cosine_min"])
    motion_cos_min = float(case["video_motion_cosine_min"])
    temporal_delta_cos_min = float(case["video_temporal_delta_cosine_min"])
    motion_rel_l2_max = float(case["video_motion_relative_l2_max"])
    return [
        {
            "name": "video_psnr_db",
            "label": "Video PSNR (dB)",
            "scope": "independent_reference",
            "actual": psnr,
            "operator": ">=",
            "expected": psnr_min,
            "passed": psnr >= psnr_min,
        },
        {
            "name": "video_rmse",
            "label": "Video RMSE",
            "scope": "independent_reference",
            "actual": rmse,
            "operator": "<=",
            "expected": rmse_max,
            "passed": rmse <= rmse_max,
        },
        {
            "name": "video_cosine_similarity",
            "label": "Video cosine similarity",
            "scope": "independent_reference",
            "actual": cosine,
            "operator": ">=",
            "expected": cos_min,
            "passed": cosine >= cos_min,
        },
        {
            "name": "video_motion_cosine_similarity",
            "label": "Motion-from-frame0 cosine similarity",
            "scope": "independent_reference",
            "actual": motion_cos,
            "operator": ">=",
            "expected": motion_cos_min,
            "passed": motion_cos >= motion_cos_min,
        },
        {
            "name": "video_temporal_delta_cosine_similarity",
            "label": "Frame-to-frame temporal delta cosine similarity",
            "scope": "independent_reference",
            "actual": temporal_delta_cos,
            "operator": ">=",
            "expected": temporal_delta_cos_min,
            "passed": temporal_delta_cos >= temporal_delta_cos_min,
        },
        {
            "name": "video_motion_relative_l2",
            "label": "Motion-from-frame0 relative L2 error",
            "scope": "independent_reference",
            "actual": motion_rel_l2,
            "operator": "<=",
            "expected": motion_rel_l2_max,
            "passed": motion_rel_l2 <= motion_rel_l2_max,
        },
    ]


def _enforce_video_reference_checks(checks: list[dict]) -> None:
    for chk in checks:
        if not chk["passed"]:
            raise AssertionError(
                f"{chk['label']} {chk['actual']:.6f} failed {chk['operator']} {chk['expected']:.6f}"
            )


_REFERENCE_SCRIPT = r"""
import gc, json, math, sys, wave
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, UMT5EncoderModel, WhisperFeatureExtractor, WhisperModel
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler

avatar_dir = Path(sys.argv[1])
base_dir = Path(sys.argv[2])
manifest = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
case = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
test_root = Path(sys.argv[5])
out_raw = Path(sys.argv[6])

device = torch.device("cuda")
bf16 = torch.bfloat16

height = int(manifest["image_height"])
width = int(manifest["image_width"])
num_frames = int(manifest["video_num_frames"])
max_seq_len = int(manifest["max_sequence_length"])
num_steps = int(case["num_steps"])
seed = int(case["seed"])
fps = float(case["fps"])
prompt = str(case["prompt"])

# 1. Text encoder (UMT5-XXL BF16)
tokenizer = AutoTokenizer.from_pretrained(
    str(base_dir / "tokenizer"), local_files_only=True, trust_remote_code=False
)
text_encoder = UMT5EncoderModel.from_pretrained(
    str(base_dir / "text_encoder"),
    torch_dtype=bf16,
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True,
).to(device).eval().requires_grad_(False)
clean_prompt = " ".join(prompt.strip().split())
tok_out = tokenizer(
    [clean_prompt], padding="max_length", max_length=max_seq_len,
    truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt"
)
with torch.inference_mode():
    prompt_embeds = text_encoder(tok_out.input_ids.to(device), tok_out.attention_mask.to(device)).last_hidden_state.to(bf16)
prompt_mask = tok_out.attention_mask.to(device=device, dtype=torch.float32)
del text_encoder
gc.collect()
torch.cuda.empty_cache()

# 2. Audio encoder (Whisper-large-v3 FP16)
with wave.open(str(test_root / case["audio"]), "rb") as wf:
    sr = wf.getframerate()
    raw = wf.readframes(wf.getnframes())
speech = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
audio_dur = num_frames / fps + 1.0
max_samp = int(math.floor(audio_dur * sr))
if len(speech) > max_samp:
    speech = speech[:max_samp]
added = math.ceil((audio_dur - len(speech) / sr) * sr)
if added > 0:
    speech = np.concatenate([speech, np.zeros(added, dtype=np.float32)])

fe = WhisperFeatureExtractor.from_pretrained(
    str(avatar_dir / "whisper-large-v3"), local_files_only=True, trust_remote_code=False
)
wh = WhisperModel.from_pretrained(
    str(avatar_dir / "whisper-large-v3"),
    torch_dtype=torch.float16,
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True,
).to(device).eval().requires_grad_(False)
mel_chunk = 750 * 640
mel_parts = [
    fe(speech[i : i + mel_chunk], sampling_rate=sr, return_tensors="pt").input_features
    for i in range(0, len(speech), mel_chunk)
]
mel_all = torch.cat(mel_parts, dim=-1).to(device=device, dtype=torch.float16)
enc_parts = []
with torch.inference_mode():
    for i in range(0, mel_all.shape[-1], 3000):
        hs = wh.encoder(mel_all[:, :, i : i + 3000], output_hidden_states=True).hidden_states
        enc_parts.append(torch.stack(hs, dim=2).float())
audio_prompts = torch.cat(enc_parts, dim=1)
video_len = int((len(speech) / sr) * fps)
audio_prompts = audio_prompts[:, : video_len * 2]

def _interp(feat):
    return F.interpolate(feat.transpose(1, 2), size=video_len, align_corners=True, mode="linear").transpose(1, 2)

full_audio_emb = torch.stack([
    _interp(audio_prompts[:, :, 0:8].mean(dim=2)),
    _interp(audio_prompts[:, :, 8:16].mean(dim=2)),
    _interp(audio_prompts[:, :, 16:24].mean(dim=2)),
    _interp(audio_prompts[:, :, 24:32].mean(dim=2)),
    _interp(audio_prompts[:, :, 32]),
], dim=2)[0]  # [video_len, 5, 1280]
del wh
gc.collect()
torch.cuda.empty_cache()

offsets = torch.arange(5, device=device) - 2
cidx = torch.clamp(torch.arange(num_frames, device=device)[:, None] + offsets[None, :], 0, full_audio_emb.shape[0] - 1)
audio_emb = full_audio_emb[cidx].unsqueeze(0).to(bf16)  # [1, num_frames, 5, 5, 1280]

# 3. VAE encode first conditioning frame
vae = AutoencoderKLWan.from_pretrained(
    str(base_dir / "vae"),
    torch_dtype=bf16,
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True,
).to(device).eval().requires_grad_(False)
pil = Image.open(test_root / case["image"]).convert("RGB")
if pil.size != (width, height):
    src_w, src_h = pil.size
    if width / height > src_w / src_h:
        nw, nh = width, max(height, round(src_h * width / src_w))
    else:
        nh, nw = height, max(width, round(src_w * height / src_h))
    pil = pil.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - width) // 2, (nh - height) // 2
    pil = pil.crop((left, top, left + width, top + height))
img_np = np.asarray(pil, dtype=np.float32) / 127.5 - 1.0
img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=bf16)
lat_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
lat_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
with torch.inference_mode():
    cond_latent = (vae.encode(img_t).latent_dist.mode().float() - lat_mean) / lat_std
vae.to("cpu")
torch.cuda.empty_cache()

# 4. Pure PyTorch LongCatVideoAvatarTransformer3DModel (checked-in reference on pinned weights + LoRA A/B)
def _load_sharded(d: Path):
    base_resolved = d.resolve()
    idx_files = sorted(d.glob("*.safetensors.index.json"))
    if idx_files:
        raw_map = json.loads(idx_files[0].read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError(f"Invalid safetensors index weight_map in {idx_files[0]}")
        shards = sorted(set(raw_map.values()))
    else:
        shards = [p.name for p in sorted(d.glob("*.safetensors"))]
    sd = {}
    for s in shards:
        if not isinstance(s, str) or not s or "\\" in s:
            raise ValueError(f"Invalid shard filename {s!r} in {d}")
        rel = Path(s)
        if rel.is_absolute() or len(rel.parts) != 1 or rel.parts[0] in (".", "..") or rel.suffix != ".safetensors":
            raise ValueError(f"Unsafe shard path {s!r} in {d}")
        shard_path = d / rel
        if shard_path.parent.resolve() != base_resolved or not shard_path.is_file():
            raise ValueError(f"Shard path escapes or is missing from {d}: {s!r}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
    return sd

dit_cfg = json.loads((avatar_dir / "base_model" / "config.json").read_text())
dit_sd = _load_sharded(avatar_dir / "base_model")
lora_a_sd = _load_sharded(avatar_dir / "loraA")
lora_b_sd = _load_sharded(avatar_dir / "loraB")

def _prepare_lora_gpu(lora_sd):
    adapters = {}
    for k in list(lora_sd.keys()):
        if not k.endswith(".lora_down.weight"):
            continue
        pref = k[:-len(".lora_down.weight")]
        mod_name = pref.replace("lora___lorahyphen___", "").replace("___lorahyphen___", ".")
        down = lora_sd[k].to(device=device, dtype=bf16)
        alpha = float(lora_sd[f"{pref}.alpha_scale"].float().item()) if f"{pref}.alpha_scale" in lora_sd else 1.0
        if f"{pref}.lora_up.weight" in lora_sd:
            ups = [lora_sd[f"{pref}.lora_up.weight"].to(device=device, dtype=bf16)]
        else:
            ups = []
            j = 0
            while f"{pref}.lora_up.blocks.{j}.weight" in lora_sd:
                ups.append(lora_sd[f"{pref}.lora_up.blocks.{j}.weight"].to(device=device, dtype=bf16))
                j += 1
        adapters[mod_name] = (down, ups, alpha)
    return adapters

def _lora_linear(x, sd_gpu, adapters, mod_name, has_bias=True):
    b = sd_gpu[f"{mod_name}.bias"] if has_bias else None
    out = F.linear(x, sd_gpu[f"{mod_name}.weight"], b)
    entry = adapters.get(mod_name)
    if entry is None:
        return out
    down, ups, alpha = entry
    h = F.linear(x, down)
    if len(ups) == 1:
        delta = F.linear(h, ups[0])
    else:
        chunks = torch.chunk(h, len(ups), dim=-1)
        delta = torch.cat([F.linear(c, u) for c, u in zip(chunks, ups)], dim=-1)
    return (out.float() + alpha * delta.float()).to(out.dtype)

H_lat, W_lat = height // 8, width // 8
N_t = 1 + (num_frames - 1) // 4
N_h, N_w = H_lat // 2, W_lat // 2
S_hw = N_h * N_w
N_tok = N_t * S_hw
C_hid = int(dit_cfg["hidden_size"])
n_heads = int(dit_cfg["num_heads"])
head_dim = C_hid // n_heads
depth = int(dit_cfg["depth"])

# Precompute 3D RoPE
dim_h = 2 * (head_dim // 6)
dim_w = 2 * (head_dim // 6)
dim_t = head_dim - dim_h - dim_w
def _f1d(d, n):
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    ang = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    return ang.repeat_interleave(2, dim=-1)
ft, fh, fw = _f1d(dim_t, N_t), _f1d(dim_h, N_h), _f1d(dim_w, N_w)
ang3d = torch.cat([
    ft[:, None, None, :].expand(N_t, N_h, N_w, dim_t),
    fh[None, :, None, :].expand(N_t, N_h, N_w, dim_h),
    fw[None, None, :, :].expand(N_t, N_h, N_w, dim_w),
], dim=-1).reshape(1, 1, N_tok, head_dim).to(device)
rope_cos, rope_sin = ang3d.cos(), ang3d.sin()

def _rope(x):
    xf = x.float()
    pairs = xf.reshape(*xf.shape[:-1], head_dim // 2, 2)
    rot = torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1).reshape_as(xf)
    return (xf * rope_cos + rot * rope_sin).to(x.dtype)

def _rms(x, w):
    xf = x.float()
    out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    return out * w

def _mod(x, shift, scale):
    n = F.layer_norm(x.float(), (C_hid,), None, None, 1e-6)
    return (n * (scale + 1.0) + shift).to(x.dtype)

def _forward_dit(sd_gpu, adapters, lat_bf16, t_vec_f32):
    x = F.conv3d(lat_bf16, sd_gpu["x_embedder.proj.weight"], sd_gpu["x_embedder.proj.bias"], stride=(1, 2, 2))
    x = x.flatten(2).transpose(1, 2)
    # t_embedder
    half = int(dit_cfg["frequency_embedding_size"]) // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
    args = t_vec_f32.reshape(-1, 1) * freqs[None, :]
    tf = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    te = F.linear(F.silu(F.linear(tf, sd_gpu["t_embedder.mlp.0.weight"].float(), sd_gpu["t_embedder.mlp.0.bias"].float())),
                  sd_gpu["t_embedder.mlp.2.weight"].float(), sd_gpu["t_embedder.mlp.2.bias"].float()).reshape(1, N_t, -1)
    # y_embedder
    y = F.linear(F.gelu(F.linear(prompt_embeds, sd_gpu["y_embedder.y_proj.0.weight"], sd_gpu["y_embedder.y_proj.0.bias"]), approximate="tanh"),
                 sd_gpu["y_embedder.y_proj.2.weight"], sd_gpu["y_embedder.y_proj.2.bias"])
    y = y * prompt_mask.to(bf16)[..., None]
    # audio_proj
    af = audio_emb[:, :1].reshape(1, -1)
    al = audio_emb[:, 1:].reshape(1, N_t - 1, 4, 5, 5, 1280)
    al_cat = torch.cat([al[:, :, :1, :3].reshape(1, N_t - 1, 3, 5, 1280),
                        al[:, :, 1:3, 2:3].reshape(1, N_t - 1, 2, 5, 1280),
                        al[:, :, -1:, 2:].reshape(1, N_t - 1, 3, 5, 1280)], dim=2).reshape(N_t - 1, -1)
    h1 = F.relu(F.linear(af, sd_gpu["audio_proj.proj1.weight"], sd_gpu["audio_proj.proj1.bias"]))
    h1v = F.relu(F.linear(al_cat, sd_gpu["audio_proj.proj1_vf.weight"], sd_gpu["audio_proj.proj1_vf.bias"]))
    hc = F.relu(F.linear(torch.cat([h1, h1v], dim=0), sd_gpu["audio_proj.proj2.weight"], sd_gpu["audio_proj.proj2.bias"]))
    ah = F.linear(hc, sd_gpu["audio_proj.proj3.weight"], sd_gpu["audio_proj.proj3.bias"]).reshape(N_t, 32, 768)
    ah = F.layer_norm(ah.float(), (768,), sd_gpu["audio_proj.norm.weight"].float(), sd_gpu["audio_proj.norm.bias"].float(), 1e-5).to(bf16)
    ah_noise = ah[1:]

    te_noise = te[:, 1:, :]
    for b in range(depth):
        p = f"blocks.{b}"
        m6 = F.linear(F.silu(te), sd_gpu[f"{p}.adaLN_modulation.1.weight"].float(), sd_gpu[f"{p}.adaLN_modulation.1.bias"].float()).unsqueeze(2)
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = m6.chunk(6, dim=-1)

        xm = _mod(x.view(1, N_t, S_hw, C_hid), s_msa, sc_msa).view(1, N_tok, C_hid)
        qkv = _lora_linear(xm, sd_gpu, adapters, f"{p}.attn.qkv")
        q, k, v = qkv.chunk(3, dim=-1)
        q = _rms(q.view(1, N_tok, n_heads, head_dim), sd_gpu[f"{p}.attn.q_norm.weight"]).transpose(1, 2)
        k = _rms(k.view(1, N_tok, n_heads, head_dim), sd_gpu[f"{p}.attn.k_norm.weight"]).transpose(1, 2)
        v = v.view(1, N_tok, n_heads, head_dim).transpose(1, 2)
        q, k = _rope(q), _rope(k)
        oc = F.scaled_dot_product_attention(q[:, :, :S_hw], k[:, :, :S_hw], v[:, :, :S_hw])
        on = F.scaled_dot_product_attention(q[:, :, S_hw:], k, v)
        ao = torch.cat([oc, on], dim=2).transpose(1, 2).reshape(1, N_tok, C_hid)
        ao = _lora_linear(ao, sd_gpu, adapters, f"{p}.attn.proj")
        x = (x.view(1, N_t, S_hw, C_hid).float() + g_msa * ao.view(1, N_t, S_hw, C_hid).float()).to(bf16).view(1, N_tok, C_hid)

        xc, xn = x[:, :S_hw], x[:, S_hw:]
        xnc = F.layer_norm(xn.float(), (C_hid,), sd_gpu[f"{p}.pre_crs_attn_norm.weight"].float(), sd_gpu[f"{p}.pre_crs_attn_norm.bias"].float(), 1e-6).to(bf16)
        cq = _rms(_lora_linear(xnc, sd_gpu, adapters, f"{p}.cross_attn.q_linear").view(1, -1, n_heads, head_dim), sd_gpu[f"{p}.cross_attn.q_norm.weight"]).transpose(1, 2)
        ck, cv = _lora_linear(y, sd_gpu, adapters, f"{p}.cross_attn.kv_linear").chunk(2, dim=-1)
        ck = _rms(ck.view(1, max_seq_len, n_heads, head_dim), sd_gpu[f"{p}.cross_attn.k_norm.weight"]).transpose(1, 2)
        co = F.scaled_dot_product_attention(
            cq,
            ck,
            cv.view(1, max_seq_len, n_heads, head_dim).transpose(1, 2),
        ).transpose(1, 2).reshape(1, -1, C_hid)
        co = _lora_linear(co, sd_gpu, adapters, f"{p}.cross_attn.proj")
        xn = (xn.float() + co.float()).to(bf16)

        am = F.linear(F.silu(te_noise), sd_gpu[f"{p}.audio_adaLN_modulation.1.weight"].float(), sd_gpu[f"{p}.audio_adaLN_modulation.1.bias"].float()).unsqueeze(2)
        as_, asc, ag = am.chunk(3, dim=-1)
        xnv = F.layer_norm(xn.float(), (C_hid,), sd_gpu[f"{p}.pre_video_crs_attn_norm.weight"].float(), sd_gpu[f"{p}.pre_video_crs_attn_norm.bias"].float(), 1e-6).to(bf16).view(N_t - 1, S_hw, C_hid)
        aq = _rms(_lora_linear(xnv, sd_gpu, adapters, f"{p}.audio_cross_attn.q_linear").view(N_t - 1, S_hw, n_heads, head_dim), sd_gpu[f"{p}.audio_cross_attn.q_norm.weight"]).transpose(1, 2)
        ak, av = _lora_linear(ah_noise, sd_gpu, adapters, f"{p}.audio_cross_attn.kv_linear").chunk(2, dim=-1)
        ak = _rms(ak.view(N_t - 1, 32, n_heads, head_dim), sd_gpu[f"{p}.audio_cross_attn.k_norm.weight"]).transpose(1, 2)
        au = F.scaled_dot_product_attention(
            aq,
            ak,
            av.view(N_t - 1, 32, n_heads, head_dim).transpose(1, 2),
        ).transpose(1, 2).reshape(N_t - 1, S_hw, C_hid)
        au = _lora_linear(au, sd_gpu, adapters, f"{p}.audio_cross_attn.proj").view(1, N_t - 1, S_hw, C_hid)
        au_m = ag * _mod(au, as_, asc).float()
        xn = (xn.float() + au_m.view(1, -1, C_hid)).to(bf16)
        x = torch.cat([xc, xn], dim=1)

        xfm = _mod(x.view(1, N_t, S_hw, C_hid), s_mlp, sc_mlp).view(1, N_tok, C_hid)
        ff = _lora_linear(F.silu(_lora_linear(xfm, sd_gpu, adapters, f"{p}.ffn.w1", has_bias=False)) * _lora_linear(xfm, sd_gpu, adapters, f"{p}.ffn.w3", has_bias=False), sd_gpu, adapters, f"{p}.ffn.w2", has_bias=False)
        x = (x.view(1, N_t, S_hw, C_hid).float() + g_mlp * ff.view(1, N_t, S_hw, C_hid).float()).to(bf16).view(1, N_tok, C_hid)

    fm = F.linear(F.silu(te), sd_gpu["final_layer.adaLN_modulation.1.weight"].float(), sd_gpu["final_layer.adaLN_modulation.1.bias"].float()).unsqueeze(2)
    fs, fsc = fm.chunk(2, dim=-1)
    xf = _mod(x.float().view(1, N_t, S_hw, C_hid), fs, fsc).view(1, N_tok, C_hid)
    out = F.linear(xf, sd_gpu["final_layer.linear.weight"].float(), sd_gpu["final_layer.linear.bias"].float())
    out = out.view(1, N_t, N_h, N_w, 1, 2, 2, 16).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(1, 16, N_t, H_lat, W_lat)
    return out.float()

# Official 8-step distilled schedule + CPU generator matching native MT19937
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
    str(avatar_dir / "scheduler"), local_files_only=True, trust_remote_code=False
)
if num_steps == 8:
    d_idx = 1000 - (torch.arange(1, 9, dtype=torch.float32) * 125).round().long()
    raw_sig = torch.flip(torch.flip(torch.linspace(0, 1, 1000), [0])[d_idx], [0]).float()
else:
    raw_sig = torch.linspace(1.0, 1.0 / 1000.0, num_steps, dtype=torch.float32)
sched.set_timesteps(num_steps, sigmas=raw_sig.tolist(), device=device)

gen = torch.Generator(device="cpu").manual_seed(seed)
latents = torch.randn((1, 16, N_t, H_lat, W_lat), generator=gen, dtype=torch.float32).to(device)
latents[:, :, :1] = cond_latent

with torch.inference_mode():
    sd_gpu = {k: v.to(device, non_blocking=True) for k, v in dit_sd.items()}
    del dit_sd
    active_lora = _prepare_lora_gpu(lora_a_sd)
    del lora_a_sd
    for step_idx, t in enumerate(sched.timesteps):
        if step_idx == 4:
            del active_lora
            gc.collect()
            torch.cuda.empty_cache()
            active_lora = _prepare_lora_gpu(lora_b_sd)
            del lora_b_sd
        tv = t.to(bf16).float().expand(1, N_t).clone()
        tv[:, :1] = 0.0
        pred = _forward_dit(sd_gpu, active_lora, latents.to(bf16), tv)
        latents[:, :, 1:] = sched.step(-pred[:, :, 1:], t, latents[:, :, 1:], return_dict=False)[0]
    del sd_gpu, active_lora
    gc.collect()
    torch.cuda.empty_cache()

    vae.to(device)
    z = (latents * lat_std + lat_mean).to(bf16)
    dec_raw = vae.decode(z, return_dict=False)[0].float()
    if not torch.isfinite(dec_raw).all():
        raise RuntimeError("Reference VAE decoder produced non-finite pixel values")
    dec = dec_raw.clamp(-1.0, 1.0)
    vid = ((dec[0].permute(1, 2, 3, 0) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

out_raw.write_bytes(np.ascontiguousarray(vid).tobytes())
print(json.dumps({"shape": list(vid.shape)}))
"""


def _stage_combined_model_dir(avatar_dir: Path, base_dir: Path, tmp_path_factory) -> Path:
    staged = tmp_path_factory.mktemp("staged_longcat_avatar")
    for name in ("base_model", "whisper-large-v3", "scheduler", "loraA", "loraB"):
        (staged / name).symlink_to((avatar_dir / name).resolve())
    for opt in ("config.json", "model_index.json"):
        src = avatar_dir / opt
        if src.exists():
            (staged / opt).symlink_to(src.resolve())
    for comp in ("tokenizer", "text_encoder", "vae"):
        (staged / comp).symlink_to((base_dir / comp).resolve())
    return staged


def _get_or_build_bundle(
    avatar_dir: Path, base_dir: Path, manifest: dict, tmp_path_factory
) -> Path:
    key = f"{manifest['name']}::{avatar_dir.resolve()}::{base_dir.resolve()}"
    if key in _BUNDLE_CACHE and _BUNDLE_CACHE[key].is_file():
        return _BUNDLE_CACHE[key]
    staged_dir = _stage_combined_model_dir(avatar_dir, base_dir, tmp_path_factory)
    bundle_dir = tmp_path_factory.mktemp(f"bundle_{manifest['name']}")
    bundle_path = bundle_dir / manifest["bundle"]
    req = BuildRequest(
        model_dir=staged_dir,
        output_path=bundle_path,
        family=FAMILY,
        task=manifest["task"],
        precision=manifest["precision"],
        quantization=manifest.get("quantization"),
        image_height=int(manifest["image_height"]),
        image_width=int(manifest["image_width"]),
        video_num_frames=int(manifest["video_num_frames"]),
        max_sequence_length=int(manifest["max_sequence_length"]),
    )
    build(req)
    _BUNDLE_CACHE[key] = bundle_path
    return bundle_path


def _verify_result_metadata(
    meta: dict,
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: float,
    expect_prefix: bool,
) -> None:
    assert int(meta["width"]) == width
    assert int(meta["height"]) == height
    if "num_frames" in meta:
        assert int(meta["num_frames"]) == num_frames
    if "frames" in meta:
        assert len(meta["frames"]) == num_frames
    if "channels" in meta:
        assert int(meta["channels"]) == 3
    timestamps = meta.get("timestamps_seconds")
    assert isinstance(timestamps, list) and len(timestamps) == num_frames
    expected_ts = [f / fps for f in range(num_frames)]
    np.testing.assert_allclose(timestamps, expected_ts, rtol=0.0, atol=1e-6)
    if expect_prefix:
        assert int(meta["conditioned_prefix_frames"]) == 1


@pytest.mark.gpu
@pytest.mark.trt
def test_longcat_video_avatar_e2e(case_name: str, tmp_path: Path, tmp_path_factory) -> None:
    _, manifest, case = CASES[case_name]
    img_path = TEST_ROOT / case["image"]
    aud_path = TEST_ROOT / case["audio"]
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    num_frames = int(manifest["video_num_frames"])
    fps = float(case["fps"])
    guidance_scale = float(case["guidance_scale"])
    assert guidance_scale == 1.0, (
        f"Distilled LongCat-Video-Avatar 1.6 only supports guidance_scale == 1.0, got {guidance_scale}"
    )

    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "image": img_path,
            "audio": aud_path,
            "seed": int(case["seed"]),
            "num_steps": int(case["num_steps"]),
            "guidance_scale": guidance_scale,
            "fps": fps,
            "height": height,
            "width": width,
            "num_frames": num_frames,
        },
    )

    with evidence_stage("checkpoint"):
        avatar_dir, base_dir, resolved_meta = _resolve_checkpoint(manifest)
    record_evidence(
        "checkpoint",
        {
            **resolved_meta,
            "precision": manifest["precision"],
        },
    )

    # 1. Build native TensorRT bundle
    with evidence_stage("build"):
        bundle_path = _get_or_build_bundle(avatar_dir, base_dir, manifest, tmp_path_factory)
    record_evidence("bundle", {"name": bundle_path.name, "size_bytes": bundle_path.stat().st_size})

    binary, runtime_root, native_build = _runtime()
    env = _environment(runtime_root)

    # 2. Run native CLI `trtmc generate-video --image ... --audio ...`
    cli_out_dir = tmp_path / "native_cli_frames"
    cli_out_dir.mkdir(parents=True, exist_ok=True)
    with evidence_stage("runtime_cli"):
        cli_proc = subprocess.run(
            [
                str(binary),
                "generate-video",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--image",
                str(img_path),
                "--audio",
                str(aud_path),
                "--prompt",
                case["prompt"],
                "--num-steps",
                str(case["num_steps"]),
                "--seed",
                str(case["seed"]),
                "--set",
                f"fps={fps}",
                "--output",
                str(cli_out_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=int(case["runtime_timeout_s"]),
        )
        assert cli_proc.returncode == 0, cli_proc.stderr + cli_proc.stdout
        cli_meta = json.loads(cli_proc.stdout.strip().splitlines()[-1])
        _verify_result_metadata(
            cli_meta,
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            expect_prefix=True,
        )
        cli_pngs = sorted(cli_out_dir.glob("*.png"))
        assert len(cli_pngs) == num_frames

    # 3. Run C and C++ public SDK consumers and verify exact raw frame output & metadata
    from PIL import Image

    pil_img = Image.open(img_path).convert("RGB")
    img_raw_path = tmp_path / "input_image.rgb"
    img_raw_path.write_bytes(np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8)).tobytes())
    aud_f32, aud_sr = _read_wav_mono_f32(aud_path)
    aud_raw_path = tmp_path / "input_audio.f32"
    aud_raw_path.write_bytes(aud_f32.tobytes())

    sdk_frames: dict[str, np.ndarray] = {}
    sdk_meta: dict[str, dict] = {}
    with evidence_stage("runtime_sdk"):
        for lang in ("c", "cpp"):
            consumer = (native_build / f"test_longcat_video_avatar_sdk_{lang}").resolve()
            if not consumer.is_file():
                pytest.fail(f"Missing SDK consumer binary: {consumer}")
            out_rgb = tmp_path / f"native_sdk_{lang}.rgb"
            proc = subprocess.run(
                [
                    str(consumer),
                    str(bundle_path),
                    str(img_raw_path),
                    str(pil_img.width),
                    str(pil_img.height),
                    str(aud_raw_path),
                    str(aud_sr),
                    case["prompt"],
                    str(case["num_steps"]),
                    str(case["seed"]),
                    str(fps),
                    str(out_rgb),
                    str(runtime_root),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=int(case["runtime_timeout_s"]),
            )
            assert proc.returncode == 0, proc.stderr + proc.stdout
            sdk_meta[lang] = json.loads(proc.stdout.strip().splitlines()[-1])
            _verify_result_metadata(
                sdk_meta[lang],
                width=width,
                height=height,
                num_frames=num_frames,
                fps=fps,
                expect_prefix=True,
            )
            sdk_frames[lang] = np.frombuffer(out_rgb.read_bytes(), dtype=np.uint8).reshape(
                num_frames, height, width, 3
            )

    mark_loaded()

    # 4. Run checked-in PyTorch reference in isolated child process
    ref_raw = tmp_path / "reference_video.rgb"
    m_json = tmp_path / "manifest.json"
    c_json = tmp_path / "case.json"
    m_json.write_text(json.dumps(manifest), encoding="utf-8")
    c_json.write_text(json.dumps(case), encoding="utf-8")
    with evidence_stage("reference"):
        ref_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _REFERENCE_SCRIPT,
                str(avatar_dir),
                str(base_dir),
                str(m_json),
                str(c_json),
                str(TEST_ROOT),
                str(ref_raw),
            ],
            env=_environment(),
            capture_output=True,
            text=True,
            timeout=int(case["runtime_timeout_s"]),
        )
        assert ref_proc.returncode == 0, ref_proc.stderr + ref_proc.stdout
        ref_meta = json.loads(ref_proc.stdout.strip().splitlines()[-1])
        assert list(ref_meta["shape"]) == [num_frames, height, width, 3], (
            f"Reference video shape mismatch: {ref_meta['shape']} != "
            f"{[num_frames, height, width, 3]}"
        )
    ref_frames = np.frombuffer(ref_raw.read_bytes(), dtype=np.uint8).reshape(
        num_frames, height, width, 3
    )

    np.testing.assert_allclose(
        sdk_meta["c"]["timestamps_seconds"],
        sdk_meta["cpp"]["timestamps_seconds"],
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        cli_meta["timestamps_seconds"],
        sdk_meta["cpp"]["timestamps_seconds"],
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_array_equal(sdk_frames["c"], sdk_frames["cpp"])
    native_frames = sdk_frames["cpp"]
    cli_frames = np.stack(
        [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in cli_pngs], axis=0
    )
    np.testing.assert_array_equal(cli_frames, native_frames)

    native_preview = _write_video_preview(
        native_frames, fps, tmp_path, "native", audio_wav=aud_path
    )
    ref_preview = _write_video_preview(ref_frames, fps, tmp_path, "reference", audio_wav=aud_path)

    record_evidence(
        "native",
        {
            "task": manifest["task"],
            "video": native_preview,
            "cli_frame_count": len(cli_pngs),
            "video_shape": list(native_frames.shape),
            "fps": fps,
        },
    )
    record_evidence(
        "reference",
        {
            "mode": "pytorch_reference",
            "video": ref_preview,
            "video_shape": list(ref_frames.shape),
            "fps": fps,
        },
    )

    checks = _build_video_reference_checks(native_frames, ref_frames, case)
    record_evidence(
        "reference_comparison",
        {
            "label": f"{case['name']} full_video",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_preview,
            "reference": ref_preview,
            "checks": checks,
        },
    )
    _enforce_video_reference_checks(checks)
