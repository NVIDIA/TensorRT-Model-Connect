# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subprocess official Diffusers Kandinsky6TI2VAPipeline oracle for E2E parity."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

import numpy as np


def build_local_qwen_processor(directory: Path) -> Any:
    """Construct `Qwen2_5_VLProcessor` explicitly from validated `tokenizer.json` without `from_pretrained`."""
    from transformers import (
        Qwen2_5_VLProcessor,
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen2VLVideoProcessor,
    )

    from families.kandinsky6.checkpoint import read_strict_json

    tok_dir = directory / "tokenizer"
    for jf in sorted(tok_dir.glob("*.json")):
        jdoc = read_strict_json(jf)
        if "auto_map" in jdoc and jdoc["auto_map"] is not None:
            raise ValueError(f"Unsupported dynamic auto_map in {jf.name}")
        if "audio_tokenizer" in jdoc and jdoc["audio_tokenizer"] is not None:
            raise ValueError(f"Unsupported audio_tokenizer in {jf.name}")
    if (directory / "audio_tokenizer").exists() or (tok_dir / "audio_tokenizer").exists():
        raise ValueError("Unsupported audio_tokenizer sidecar directory in checkpoint")
    q_tok = Qwen2TokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )
    return Qwen2_5_VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=q_tok,
        video_processor=Qwen2VLVideoProcessor(),
    )


def _build_validated_qwen_vl_config(q_raw: dict[str, Any], ckpt_qwen: Any) -> Any:
    from transformers import Qwen2_5_VLConfig

    vc_raw = q_raw.get("vision_config") if isinstance(q_raw.get("vision_config"), dict) else {}
    allowed_vc_keys = (
        "depth",
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "in_chans",
        "in_channels",
        "out_hidden_size",
        "patch_size",
        "spatial_merge_size",
        "spatial_patch_size",
        "window_size",
        "fullatt_block_indexes",
        "tokens_per_second",
        "temporal_patch_size",
    )
    q_rs_raw = q_raw["rope_scaling"]
    nested_theta = q_rs_raw.get("rope_theta")
    q_theta_raw = nested_theta if nested_theta is not None else q_raw.get("rope_theta", 1000000.0)
    nested_rtype = q_rs_raw.get("rope_type")
    eff_rtype = str(nested_rtype if nested_rtype is not None else q_rs_raw.get("type", "mrope"))
    qwen_cfg = Qwen2_5_VLConfig(
        vocab_size=int(q_raw["vocab_size"]),
        hidden_size=int(q_raw["hidden_size"]),
        intermediate_size=int(q_raw["intermediate_size"]),
        num_hidden_layers=int(q_raw["num_hidden_layers"]),
        num_attention_heads=int(q_raw["num_attention_heads"]),
        num_key_value_heads=int(q_raw.get("num_key_value_heads", 8)),
        rms_norm_eps=float(q_raw.get("rms_norm_eps", 1e-5)),
        rope_theta=float(q_theta_raw),
        rope_scaling={
            "type": eff_rtype,
            "mrope_section": [int(v) for v in q_rs_raw["mrope_section"]],
        },
        hidden_act=str(q_raw.get("hidden_act", "silu")),
        use_sliding_window=bool(q_raw.get("use_sliding_window", False)),
        tie_word_embeddings=bool(q_raw.get("tie_word_embeddings", False)),
        eos_token_id=int(q_raw.get("eos_token_id", 151645)),
        vision_config={k: vc_raw[k] for k in allowed_vc_keys if k in vc_raw},
        attn_implementation="sdpa",
    )
    q_tc = qwen_cfg.text_config
    q_rp = getattr(q_tc, "rope_parameters", None) or getattr(q_tc, "rope_scaling", {})
    if (
        ckpt_qwen.vocab_size != q_tc.vocab_size
        or ckpt_qwen.hidden_size != q_tc.hidden_size
        or ckpt_qwen.intermediate_size != q_tc.intermediate_size
        or ckpt_qwen.num_hidden_layers != q_tc.num_hidden_layers
        or ckpt_qwen.num_attention_heads != q_tc.num_attention_heads
        or ckpt_qwen.num_key_value_heads != q_tc.num_key_value_heads
        or ckpt_qwen.rms_norm_eps != q_tc.rms_norm_eps
        or ckpt_qwen.rope_theta != float(q_rp["rope_theta"])
        or list(ckpt_qwen.mrope_section) != list(q_rp["mrope_section"])
        or ckpt_qwen.tie_word_embeddings != qwen_cfg.tie_word_embeddings
        or ckpt_qwen.eos_token_id != q_tc.eos_token_id
    ):
        raise ValueError("Production QwenTextConfig disagrees with raw text_encoder/config.json")
    return qwen_cfg


def build_local_diffusers_pipeline(directory: Path) -> tuple[Any, Any]:
    """Construct `Kandinsky6TI2VAPipeline` offline from validated configs and safetensors shards."""
    from diffusers import (
        AutoencoderKLHunyuanVideo,
        Kandinsky6TI2VAPipeline,
        Kandinsky6Transformer3DModel,
        MMAudioVAE,
        MMAudioVocoder,
        PiflowScheduler,
    )
    from safetensors.torch import load_file
    import torch
    from transformers import (
        CLIPTextConfig,
        CLIPTextModel,
        CLIPTokenizer,
        Qwen2_5_VLForConditionalGeneration,
    )

    from families.kandinsky6.checkpoint import load_and_validate_checkpoint, read_strict_json

    ckpt, stores, _, _ = load_and_validate_checkpoint(directory)
    q_raw = read_strict_json(directory / "text_encoder" / "config.json")
    c_raw = read_strict_json(directory / "text_encoder_2" / "config.json")
    qwen_cfg = _build_validated_qwen_vl_config(q_raw, ckpt.qwen)
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(directory / "text_encoder"),
        config=qwen_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=True,
    ).eval()
    tokenizer = build_local_qwen_processor(directory)

    clip_cfg = CLIPTextConfig(
        vocab_size=int(c_raw.get("vocab_size", 49408)),
        hidden_size=int(c_raw.get("hidden_size", 512)),
        intermediate_size=int(c_raw.get("intermediate_size", 2048)),
        num_hidden_layers=int(c_raw.get("num_hidden_layers", 12)),
        num_attention_heads=int(c_raw.get("num_attention_heads", 8)),
        max_position_embeddings=int(c_raw.get("max_position_embeddings", 77)),
        layer_norm_eps=float(c_raw.get("layer_norm_eps", 1e-5)),
        hidden_act=str(c_raw.get("hidden_act", "quick_gelu")),
        bos_token_id=int(c_raw.get("bos_token_id", 0)),
        eos_token_id=int(c_raw.get("eos_token_id", 2)),
        pad_token_id=int(c_raw.get("pad_token_id", 1)),
        attn_implementation="sdpa",
    )
    if (
        ckpt.clip.vocab_size != clip_cfg.vocab_size
        or ckpt.clip.hidden_size != clip_cfg.hidden_size
        or ckpt.clip.intermediate_size != clip_cfg.intermediate_size
        or ckpt.clip.num_hidden_layers != clip_cfg.num_hidden_layers
        or ckpt.clip.num_attention_heads != clip_cfg.num_attention_heads
        or ckpt.clip.max_position_embeddings != clip_cfg.max_position_embeddings
        or ckpt.clip.layer_norm_eps != clip_cfg.layer_norm_eps
        or ckpt.clip.bos_token_id != clip_cfg.bos_token_id
        or ckpt.clip.eos_token_id != clip_cfg.eos_token_id
        or ckpt.clip.pad_token_id != clip_cfg.pad_token_id
    ):
        raise ValueError("Production ClipTextConfig disagrees with raw text_encoder_2/config.json")
    text_encoder_2 = CLIPTextModel(clip_cfg)
    te2_sd: dict[str, Any] = {}
    for shard_path in stores["text_encoder_2"].shard_paths:
        te2_sd.update(load_file(str(shard_path)))
    if "embeddings.token_embedding.weight" in te2_sd:
        text_encoder_2.text_model.load_state_dict(te2_sd, strict=True)
    else:
        text_encoder_2.load_state_dict(te2_sd, strict=True)
    text_encoder_2.to(dtype=torch.bfloat16).eval()
    tokenizer_2 = CLIPTokenizer.from_pretrained(
        str(directory / "tokenizer_2"), trust_remote_code=False, local_files_only=True
    )

    transformer = Kandinsky6Transformer3DModel.from_pretrained(
        str(directory / "transformer"),
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        str(directory / "vae"),
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    audio_vae = MMAudioVAE.from_pretrained(
        str(directory / "audio_vae"),
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    vocoder = MMAudioVocoder.from_pretrained(
        str(directory / "vocoder"),
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    scheduler = PiflowScheduler.from_pretrained(str(directory / "scheduler"), local_files_only=True)

    pipe = Kandinsky6TI2VAPipeline(
        transformer=transformer,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        text_encoder_2=text_encoder_2,
        tokenizer_2=tokenizer_2,
        scheduler=scheduler,
        audio_vae=audio_vae,
        vocoder=vocoder,
    )
    return pipe, ckpt


def _write_inherited_regular_fd(fd: int, payload: bytes) -> None:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"Inherited descriptor {fd} is not a regular file")
    view = memoryview(payload)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise RuntimeError(f"Failed writing descriptor {fd}")
        written += n


def _run_case(model_dir: Path, manifest: dict, case: dict, test_root: Path) -> None:
    import diffusers
    from PIL import Image
    import torch
    import transformers

    pipe, _ = build_local_diffusers_pipeline(model_dir)
    # Heuristic placement threshold: keep components resident on CUDA when >= 38 GiB is free;
    # otherwise use Diffusers model CPU offload (`enable_model_cpu_offload()`).
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes >= 38 * (1 << 30):
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()

    image = None
    if case.get("task_mode") == "initial_image_text_to_audio_video":
        img_path = test_root / case["image"]
        with Image.open(img_path, formats=["PNG"]) as opened_img:
            image = opened_img.convert("RGB")

    with torch.no_grad():
        result = pipe(
            prompt=case["prompt"],
            image=image,
            height=int(manifest["image_height"]),
            width=int(manifest["image_width"]),
            num_frames=int(manifest["video_num_frames"]),
            max_sequence_length=int(manifest["max_sequence_length"]),
            frame_rate=float(case["fps"]),
            num_inference_steps=int(case["num_steps"]),
            guidance_scale=float(case["guidance_scale"]),
            generator=torch.Generator("cpu").manual_seed(int(case["seed"])),
            output_type="np",
        )

    raw_video_batch = np.asarray(result.frames)
    raw_audio_batch = np.asarray(result.audio)
    assert raw_video_batch.shape == (
        1,
        int(manifest["video_num_frames"]),
        int(manifest["image_height"]),
        int(manifest["image_width"]),
        3,
    )
    raw_frames = raw_video_batch[0]
    assert raw_audio_batch.ndim in (2, 3) and raw_audio_batch.shape[0] == 1
    raw_audio_0 = raw_audio_batch[0]
    if raw_audio_0.ndim == 2:
        assert 1 in raw_audio_0.shape, f"Expected mono reference audio, got {raw_audio_0.shape}"
    video = np.asarray(raw_frames, dtype=np.float32)
    audio = np.asarray(raw_audio_0, dtype=np.float32).reshape(-1)
    assert np.isfinite(video).all() and np.isfinite(audio).all()
    assert float(video.min()) >= 0.0 and float(video.max()) <= 1.0
    assert float(audio.min()) >= -1.0 and float(audio.max()) <= 1.0
    assert video.std() > 0.02 and audio.std() > 1e-5
    vid_fd = int(sys.argv[4])
    aud_fd = int(sys.argv[5])
    _write_inherited_regular_fd(vid_fd, video.astype("<f4").tobytes())
    _write_inherited_regular_fd(aud_fd, audio.astype("<f4").tobytes())
    print(
        json.dumps(
            {
                "python": sys.executable,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "diffusers": diffusers.__version__,
                "video_shape": list(video.shape),
                "audio_samples": int(audio.shape[0]),
                "audio_sample_rate": int(pipe.audio_sample_rate),
            }
        ),
        flush=True,
    )
    del pipe, result, video, audio
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    import torch

    model_dir, spec_json, test_root = map(Path, sys.argv[1:4])
    manifest, case = json.loads(spec_json.read_text(encoding="utf-8"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _run_case(model_dir, manifest, case, test_root)


if __name__ == "__main__":
    main()
