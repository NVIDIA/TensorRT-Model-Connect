# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference adapter for MGP-STR scene-text recognition."""

from pathlib import Path
from typing import Any, Mapping

from families.mgp_str import config as config_module
from families.mgp_str import model as model_module
from families.mgp_str.model import BPE_REPOSITORY, BPE_REVISION, WP_REPOSITORY, WP_REVISION

CHECKPOINT_ALLOW_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "vocab.json",
    "model.safetensors",
)


def _resolve_model_dir(model_source: str | Path, **pretrained_kwargs: Any) -> Path:
    candidate = Path(model_source)
    if candidate.is_dir():
        return candidate
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=str(model_source),
            revision=pretrained_kwargs.get("revision"),
            allow_patterns=list(CHECKPOINT_ALLOW_PATTERNS),
            local_files_only=bool(pretrained_kwargs.get("local_files_only", False)),
        )
    )


def load_reference_model(model_source: str | Path, **pretrained_kwargs: Any):
    """Instantiate MgpstrForSceneTextRecognition from allowlisted config fields and safetensors."""
    import torch
    from transformers import MgpstrConfig, MgpstrForSceneTextRecognition

    model_dir = _resolve_model_dir(model_source, **pretrained_kwargs)
    cfg = config_module.resolve_config(model_dir)
    weights = model_module._load_weights(model_dir, cfg)
    hf_cfg = MgpstrConfig(
        image_size=[cfg.image_height, cfg.image_width],
        patch_size=cfg.patch_height,
        num_channels=cfg.num_channels,
        max_token_length=cfg.max_token_length,
        num_character_labels=cfg.num_character_labels,
        num_bpe_labels=cfg.num_bpe_labels,
        num_wordpiece_labels=cfg.num_wordpiece_labels,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        mlp_ratio=cfg.mlp_ratio,
        qkv_bias=cfg.qkv_bias,
        layer_norm_eps=cfg.layer_norm_eps,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        output_a3_attentions=False,
        attn_implementation="eager",
    )
    if cfg.patch_width != cfg.patch_height:
        hf_cfg.patch_size = [cfg.patch_height, cfg.patch_width]
    model = MgpstrForSceneTextRecognition(hf_cfg)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()}, strict=True)
    return model.eval()


def _load_pinned_processor(model_source: str, **pretrained_kwargs: Any):
    import shutil
    import tempfile

    from huggingface_hub import snapshot_download
    from transformers import (
        BertTokenizerFast,
        GPT2TokenizerFast,
        MgpstrProcessor,
        MgpstrTokenizer,
        ProcessorMixin,
        ViTImageProcessor,
    )

    local_only = bool(pretrained_kwargs.get("local_files_only", False))
    model_dir = _resolve_model_dir(model_source, **pretrained_kwargs)
    bpe_files = (
        "config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    wp_files = ("config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json")
    gpt2_dir = Path(
        snapshot_download(
            repo_id=BPE_REPOSITORY,
            revision=BPE_REVISION,
            allow_patterns=list(bpe_files),
            local_files_only=local_only,
        )
    )
    bert_dir = Path(
        snapshot_download(
            repo_id=WP_REPOSITORY,
            revision=WP_REVISION,
            allow_patterns=list(wp_files),
            local_files_only=local_only,
        )
    )
    stage_root = Path(tempfile.mkdtemp(prefix="mgp_str_ref_proc_"))
    try:
        ckpt_iso = stage_root / "ckpt"
        bpe_iso = stage_root / "gpt2"
        wp_iso = stage_root / "bert"
        ckpt_iso.mkdir()
        bpe_iso.mkdir()
        wp_iso.mkdir()
        for fn in ("config.json", "preprocessor_config.json", "vocab.json"):
            (ckpt_iso / fn).write_bytes(
                config_module._read_bounded_bytes(
                    model_dir / fn, config_module.MAX_VOCAB_FILE_BYTES, fn
                )
            )
        for fn in bpe_files:
            (bpe_iso / fn).write_bytes(
                config_module._read_bounded_bytes(
                    gpt2_dir / fn, config_module.MAX_VOCAB_FILE_BYTES, f"gpt2/{fn}"
                )
            )
        for fn in wp_files:
            (wp_iso / fn).write_bytes(
                config_module._read_bounded_bytes(
                    bert_dir / fn, config_module.MAX_VOCAB_FILE_BYTES, f"bert/{fn}"
                )
            )
        image_processor = ViTImageProcessor.from_pretrained(str(ckpt_iso), local_files_only=True)
        char_tokenizer = MgpstrTokenizer.from_pretrained(str(ckpt_iso), local_files_only=True)
        bpe_tokenizer = GPT2TokenizerFast.from_pretrained(str(bpe_iso), local_files_only=True)
        wp_tokenizer = BertTokenizerFast.from_pretrained(str(wp_iso), local_files_only=True)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    processor = MgpstrProcessor.__new__(MgpstrProcessor)
    processor.char_tokenizer = char_tokenizer
    processor.bpe_tokenizer = bpe_tokenizer
    processor.wp_tokenizer = wp_tokenizer
    ProcessorMixin.__init__(processor, image_processor, char_tokenizer)
    return processor


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        self.spec, self.host = spec, host
        self.processor = _load_pinned_processor(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            load_reference_model(spec.model, **spec.pretrained_kwargs())
            .to(spec.device, self.dtype_or_fp32())
            .eval(),
            spec,
        )

    def dtype_or_fp32(self) -> Any:
        return self.spec.dtype

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if request.get("prompt"):
            raise self.host.Error("mgp_str takes no text prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.spec.device, self.spec.dtype
        )

        def forward() -> Any:
            with torch.inference_mode():
                return self.model(pixels).logits

        logits, model_ms = self.host.timed(forward)
        fp32_logits = tuple(tensor.float().cpu() for tensor in logits)
        if not all(bool(torch.isfinite(t).all()) for t in fp32_logits):
            raise self.host.Error("mgp_str reference produced non-finite logits")
        text = self.processor.batch_decode(fp32_logits)["generated_text"][0]
        return self.host.invocation({"text": text, "token_ids": [], "output_tokens": 0}, model_ms)
