# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers RoCBertForPreTraining reference for ``token_scores`` (Chinese MLM)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from huggingface_hub import constants, snapshot_download
        from transformers import RoCBertConfig, RoCBertForPreTraining, RoCBertTokenizer

        self.spec, self.host = spec, host
        root = Path(
            snapshot_download(
                spec.model, revision=spec.revision, local_files_only=constants.HF_HUB_OFFLINE
            )
        )
        raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        tok_cfg_path = root / "tokenizer_config.json"
        raw_tok = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}
        smap_path = root / "special_tokens_map.json"
        raw_smap = json.loads(smap_path.read_text(encoding="utf-8")) if smap_path.is_file() else {}

        def _special(role: str, default: str) -> str:
            val = raw_smap.get(role, raw_tok.get(role, default))
            return val["content"] if isinstance(val, dict) else str(val)

        self.tokenizer = RoCBertTokenizer(
            vocab_file=str(root / "vocab.txt"),
            word_shape_file=str(root / "word_shape.json"),
            word_pronunciation_file=str(root / "word_pronunciation.json"),
            do_lower_case=bool(raw_tok.get("do_lower_case", True)),
            do_basic_tokenize=bool(raw_tok.get("do_basic_tokenize", True)),
            never_split=raw_tok.get("never_split"),
            unk_token=_special("unk_token", "[UNK]"),
            sep_token=_special("sep_token", "[SEP]"),
            pad_token=_special("pad_token", "[PAD]"),
            cls_token=_special("cls_token", "[CLS]"),
            mask_token=_special("mask_token", "[MASK]"),
            tokenize_chinese_chars=bool(raw_tok.get("tokenize_chinese_chars", True)),
            strip_accents=raw_tok.get("strip_accents"),
        )
        hf_cfg = RoCBertConfig(
            vocab_size=int(raw_cfg.get("vocab_size", 30522)),
            hidden_size=int(raw_cfg.get("hidden_size", 768)),
            num_hidden_layers=int(raw_cfg.get("num_hidden_layers", 12)),
            num_attention_heads=int(raw_cfg.get("num_attention_heads", 12)),
            intermediate_size=int(raw_cfg.get("intermediate_size", 3072)),
            hidden_act=str(raw_cfg.get("hidden_act", "gelu")),
            max_position_embeddings=int(raw_cfg.get("max_position_embeddings", 512)),
            type_vocab_size=int(raw_cfg.get("type_vocab_size", 2)),
            layer_norm_eps=float(raw_cfg.get("layer_norm_eps", 1e-12)),
            pad_token_id=int(raw_cfg.get("pad_token_id", 0)),
            enable_pronunciation=bool(raw_cfg.get("enable_pronunciation", True)),
            enable_shape=bool(raw_cfg.get("enable_shape", True)),
            pronunciation_embed_dim=int(raw_cfg.get("pronunciation_embed_dim", 768)),
            pronunciation_vocab_size=int(raw_cfg.get("pronunciation_vocab_size", 910)),
            shape_embed_dim=int(raw_cfg.get("shape_embed_dim", 512)),
            shape_vocab_size=int(raw_cfg.get("shape_vocab_size", 24858)),
            concat_input=bool(raw_cfg.get("concat_input", True)),
            tie_word_embeddings=bool(raw_cfg.get("tie_word_embeddings", True)),
        )
        hf_cfg._attn_implementation = "eager"
        model = RoCBertForPreTraining(hf_cfg).to(dtype=spec.dtype)
        raw_sd = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
        filtered = {
            k: v.to(dtype=spec.dtype)
            for k, v in raw_sd.items()
            if k not in ("roc_bert.embeddings.position_ids", "roc_bert.embeddings.token_type_ids")
        }
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if unexpected or not (set(missing) <= {"roc_bert.embeddings.position_ids"}):
            raise RuntimeError(f"unexpected RoCBert weights state: missing={missing}, unexpected={unexpected}")
        self.model = host.maybe_compile(model.to(spec.device).eval(), spec)
        self.window = int(spec.options.get("max_sequence_length") or 512)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        mask_id = int(self.tokenizer.mask_token_id)

        def run():
            encoded = self.tokenizer(prompt, return_tensors="pt")
            ids = encoded["input_ids"][0].tolist()
            if not (1 <= len(ids) <= self.window):
                raise self.host.Error(f"RoCBert requires 1..{self.window} tokens, got {len(ids)}")
            masked = [i for i, tok in enumerate(ids) if int(tok) == mask_id]
            selected = masked or list(range(len(ids)))
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    batch = {k: v.to(self.spec.device) for k, v in encoded.items()}
                    out = self.model(**batch).logits[0, selected].float()
                    return out.cpu().numpy()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        logits, model_ms = self.host.timed(run)
        obs = self.host.deferred_values(
            {"scored_sequences": 1, "logits_shape": list(logits.shape)},
            {"logits": logits},
        )
        return self.host.invocation(obs, model_ms)
