# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support identity tests for Irodori-TTS."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.irodori_tts.support import REQUIRED_SNAPSHOT_FILES, describe


def test_describe_matches_explicit_identity_and_v5_snapshot_layout() -> None:
    explicit = ModelMetadata(
        config={"model_type": "irodori_tts", "architectures": ["TextToLatentRFDiT"]},
        model_index={},
        files=frozenset(),
    )
    matched = describe(explicit)
    assert matched is not None
    assert matched.tasks == ("text_to_speech",)
    assert matched.default_task == "text_to_speech"
    assert matched.default_precision == "fp32"

    snapshot = ModelMetadata(
        config={},
        model_index={},
        files=frozenset(REQUIRED_SNAPSHOT_FILES),
    )
    assert describe(snapshot) == matched

    v4_snapshot = ModelMetadata(
        config={},
        model_index={},
        files=frozenset(
            {
                "model.safetensors",
                "EMOJI_ANNOTATIONS.md",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
            }
        ),
    )
    assert describe(v4_snapshot) is None

    v4_with_svg = ModelMetadata(
        config={},
        model_index={},
        files=frozenset((*REQUIRED_SNAPSHOT_FILES, "EMOJI_ANNOTATIONS.md")),
    )
    assert describe(v4_with_svg) is None

    unrelated = ModelMetadata(
        config={"model_type": "bert"},
        model_index={},
        files=frozenset({"config.json"}),
    )
    assert describe(unrelated) is None
