# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint validation at the SkyReels V2 family boundary."""

import json
from pathlib import Path
import tempfile
import unittest

from tensorrt_model_connect.model_support import ModelMetadata

from families.skyreels_v2.checkpoint import TRANSFORMER_CONTRACT, read_json, validate_fields
from families.skyreels_v2.support import describe


class TestCheckpoint(unittest.TestCase):
    def test_only_standard_skyreels_pipeline_binds_text_to_video(self):
        match = describe(ModelMetadata({}, {"_class_name": "SkyReelsV2Pipeline"}))
        self.assertEqual(match.tasks, ("text_to_video",))
        self.assertEqual(match.default_precision, "bf16")
        for cls in (
            "SkyReelsV2ImageToVideoPipeline",
            "SkyReelsV2DiffusionForcingPipeline",
            "WanPipeline",
        ):
            self.assertIsNone(describe(ModelMetadata({}, {"_class_name": cls})))

    def test_transformer_contract_rejects_other_heads_and_coercions(self):
        validate_fields(TRANSFORMER_CONTRACT, TRANSFORMER_CONTRACT, "transformer")
        for key, value in (
            ("num_frame_per_block", 2),
            ("num_attention_heads", 40.0),
            ("inject_sample_info", 0),
            ("image_dim", 1280),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_fields(
                    {**TRANSFORMER_CONTRACT, key: value}, TRANSFORMER_CONTRACT, "transformer"
                )

    def test_json_rejects_duplicate_keys_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "config.json"
            for raw in (
                '{"num_layers":40,"num_layers":1}',
                '{"eps":NaN}',
                '{"eps":1e1000}',
                "null",
            ):
                file.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    read_json(file)
            file.write_text('{"num_layers":40,"eps":0.000001}', encoding="utf-8")
            self.assertEqual(read_json(file), json.loads(file.read_text()))


def test_rejects_an_explicitly_different_scheduler_or_vae_layout():
    import pytest

    from families.skyreels_v2.checkpoint import (
        SCHEDULER_CONTRACT,
        VAE_CONTRACT,
        validate_scheduler,
        validate_vae,
    )

    validate_scheduler(SCHEDULER_CONTRACT)
    validate_scheduler({**SCHEDULER_CONTRACT, "use_dynamic_shifting": False})
    for key in ("use_dynamic_shifting", "use_karras_sigmas", "use_beta_sigmas"):
        with pytest.raises(ValueError, match=key):
            validate_scheduler({**SCHEDULER_CONTRACT, key: True})
    config = {**VAE_CONTRACT, "latents_mean": [0.0] * 16, "latents_std": [1.0] * 16}
    validate_vae(config)
    validate_vae({**config, "is_residual": False})
    with pytest.raises(ValueError, match="is_residual"):
        validate_vae({**config, "is_residual": True})


def test_rejects_misconfigured_tokenizer_before_engine_build():
    import pytest

    from families.skyreels_v2.checkpoint import validate_tokenizer

    with pytest.raises(ValueError, match="tokenizer"):
        validate_tokenizer({"model": {"type": "Unigram", "unk_id": 0, "vocab": []}})
