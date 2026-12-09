# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path

from families.ace_step.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family

MODEL_INDEX = {
    "_class_name": "AceStepPipeline",
    "condition_encoder": ["ace_step", "AceStepConditionEncoder"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3Model"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "transformer": ["diffusers", "AceStepTransformer1DModel"],
    "vae": ["diffusers", "AutoencoderOobleck"],
}
FILES = (
    "condition_encoder/config.json",
    "condition_encoder/diffusion_pytorch_model.safetensors",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/tokenizer.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


class SupportTest(unittest.TestCase):
    def test_offline_snapshot_resolves_to_caption_to_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in FILES:
                file = root / name
                file.parent.mkdir(exist_ok=True)
                file.touch()
            (root / "model_index.json").write_text(json.dumps(MODEL_INDEX), encoding="utf-8")
            family, support = resolve_family(load_model_metadata(root))
        self.assertEqual(family, "ace_step")
        self.assertEqual(support.tasks, ("text_to_audio",))
        self.assertEqual(support.default_task, "text_to_audio")
        self.assertEqual(support.default_precision, "bf16")

    def test_pipeline_name_without_required_components_is_not_supported(self):
        self.assertIsNone(describe(ModelMetadata({}, {"_class_name": "AceStepPipeline"}, FILES)))

    def test_missing_checkpoint_shard_is_not_supported(self):
        files = tuple(name for name in FILES if "-00002-of-" not in name)
        self.assertIsNone(describe(ModelMetadata({}, MODEL_INDEX, files)))

    def test_known_component_namespace_alias(self):
        model_index = dict(MODEL_INDEX, condition_encoder=["diffusers", "AceStepConditionEncoder"])
        self.assertIsNotNone(describe(ModelMetadata({}, model_index, FILES)))
