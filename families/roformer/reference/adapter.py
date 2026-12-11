# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers RoFormerForMaskedLM + SmilesPE reference for PeptideCLM ``token_scores``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

from families.roformer import checkpoint as ckpt_mod
from families.roformer.tests.reference_tokenizer import SMILES_SPE_Tokenizer

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import RoFormerConfig, RoFormerForMaskedLM

        self.spec, self.host = spec, host
        root = Path(spec.model)
        if not root.is_dir():
            raise RuntimeError(f"RoFormer reference requires staged directory, got {spec.model!r}")
        vocab_file = root / "tokenizer" / "new_vocab.txt"
        splits_file = root / "tokenizer" / "new_splits.txt"
        self.tokenizer = SMILES_SPE_Tokenizer(vocab_file, splits_file)
        validated_cfg = ckpt_mod.load_config(root)
        validated_state = ckpt_mod._open_torch_checkpoint(root, validated_cfg)
        hf_cfg = RoFormerConfig(
            vocab_size=validated_cfg.vocab_size,
            embedding_size=validated_cfg.embedding_size,
            hidden_size=validated_cfg.hidden_size,
            num_hidden_layers=validated_cfg.num_hidden_layers,
            num_attention_heads=validated_cfg.num_attention_heads,
            intermediate_size=validated_cfg.intermediate_size,
            hidden_act="gelu",
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            max_position_embeddings=validated_cfg.max_position_embeddings,
            type_vocab_size=validated_cfg.type_vocab_size,
            layer_norm_eps=validated_cfg.layer_norm_eps,
            pad_token_id=validated_cfg.pad_token_id,
            rotary_value=validated_cfg.rotary_value,
            tie_word_embeddings=validated_cfg.tie_word_embeddings,
            attn_implementation="eager",
        )
        model = RoFormerForMaskedLM.from_pretrained(
            None, config=hf_cfg, state_dict=validated_state, dtype=spec.dtype
        )
        self.model = host.maybe_compile(model.to(spec.device).eval(), spec)
        self.window = int(spec.options.get("max_sequence_length") or 128)
        self.pad_id = int(validated_cfg.pad_token_id)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = request.get("token_ids")
        prompt = None if raw_ids is not None else str(self.host.required(request, "prompt"))
        mask_id = int(self.tokenizer.mask_token_id)

        def run():
            ids = list(raw_ids) if raw_ids is not None else list(self.tokenizer.encode(prompt))
            if not (1 <= len(ids) <= self.window):
                raise self.host.Error(f"RoFormer requires 1..{self.window} tokens, got {len(ids)}")
            active = [i for i, tok in enumerate(ids) if int(tok) != self.pad_id]
            masked = [i for i in active if int(ids[i]) == mask_id]
            selected = masked or active
            if not selected:
                raise self.host.Error("RoFormer input contains only padding tokens")
            padded_ids = list(ids) + [self.pad_id] * (self.window - len(ids))
            attn_mask = [0 if int(tok) == self.pad_id else 1 for tok in padded_ids]
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    tokens = torch.tensor([padded_ids], dtype=torch.long, device=self.spec.device)
                    mask = torch.tensor([attn_mask], dtype=torch.long, device=self.spec.device)
                    out = self.model(input_ids=tokens, attention_mask=mask).logits[0, selected].float()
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
