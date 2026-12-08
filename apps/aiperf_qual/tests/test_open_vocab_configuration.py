# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family configuration and parity coverage tests."""

from pathlib import Path

from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_open_vocabulary_detector_configs_are_executable_in_matrix():
    from trtmc_aiperf_qual import matrix, models

    env = Environment({"repo": str(REPOSITORY)})
    for profile, adapter in (
        ("owlvit-base-patch32", "families/owlvit/reference/adapter.py"),
        ("mm-grounding-dino-large-all", "families/mm_grounding_dino/reference/adapter.py"),
        ("omdet-turbo-swin-tiny-hf", "families/omdet_turbo/reference/adapter.py"),
    ):
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter
        resolved = models.resolve_model(profile, env)
        req = resolved["absolute"][0]["suite_definition"]["request"]
        if profile == "owlvit-base-patch32":
            phrases = [p.strip() for p in req["prompt"].split(".") if p.strip()]
            assert len(phrases) == 64
            assert req["score_threshold"] == 0.1
        elif profile == "mm-grounding-dino-large-all":
            assert resolved["reference"]["options"]["image_size"] == [800, 800]
            assert req["box_threshold"] == 0.1 and req["text_threshold"] == 0.25
            assert "score_threshold" not in req
        else:
            classes = [c.strip() for c in req["prompt"].split(",") if c.strip()]
            assert len(classes) == 80
            assert req["score_threshold"] == 0.1 and req["nms_threshold"] == 0.5
