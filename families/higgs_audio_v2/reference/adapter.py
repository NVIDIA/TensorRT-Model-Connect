# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Higgs TTS 2 official Transformers reference adapter with pinned audio tokenizer,
matching families/higgs_audio_v2/tests/test_e2e.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
TOKENIZER_REPO_ID = "bosonai/higgs-audio-v2-tokenizer"
TOKENIZER_REVISION = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import (
            AutoTokenizer,
            DacFeatureExtractor,
            HiggsAudioV2ForConditionalGeneration,
            HiggsAudioV2Processor,
            HiggsAudioV2TokenizerModel,
        )

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        codec_dir = (
            root / "audio_tokenizer"
            if (root / "audio_tokenizer").is_dir()
            else resolve_model(TOKENIZER_REPO_ID, TOKENIZER_REVISION)
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = (
            HiggsAudioV2ForConditionalGeneration.from_pretrained(
                root,
                dtype=spec.dtype,
                use_text_head=True,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .to(spec.device)
            .eval()
        )
        codec = (
            HiggsAudioV2TokenizerModel.from_pretrained(
                codec_dir,
                dtype=torch.float32,
                trust_remote_code=False,
            )
            .to(spec.device)
            .eval()
        )
        pc = json.loads((root / "processor_config.json").read_text(encoding="utf-8"))
        self.processor = HiggsAudioV2Processor(
            DacFeatureExtractor.from_dict(pc["feature_extractor"]),
            AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False),
            codec,
            chat_template=(root / "chat_template.jinja").read_text(encoding="utf-8"),
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        prompt = str(self.host.required(request, "prompt"))
        raw_tokens = request.get("max_new_tokens", 128)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 512)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 512], got {raw_tokens!r}"
            )
        conversation = [
            {"role": "system", "content": "Generate audio following instruction."},
            {"role": "user", "content": prompt},
        ]
        rendered = self.processor.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=rendered, add_special_tokens=False, return_tensors="pt").to(
            self.spec.device
        )

        def run() -> np.ndarray:
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=raw_tokens,
                    do_sample=False,
                    use_cache=True,
                    ras_win_len=None,
                    ras_win_max_num_repeat=None,
                    return_dict_in_generate=True,
                )
                wave = self.processor.batch_decode(output.audio_sequences)[0]
                return np.asarray(wave.float().cpu().numpy(), dtype=np.float32).reshape(-1)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
