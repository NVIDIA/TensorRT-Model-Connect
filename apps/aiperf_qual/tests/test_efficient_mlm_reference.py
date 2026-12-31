# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification contracts for the efficient-mlm-m040-fp32 profile."""

import gzip
import json
from pathlib import Path

from trtmc_aiperf_qual import suites
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]
ADAPTER = "families/roberta_prelayernorm/reference/adapter.py"


def test_profile_uses_200_masked_stsb_requests_and_unchanged_gate(monkeypatch, tmp_path):
    model = resolve_model("efficient-mlm-m040-fp32", Environment({"repo": str(REPO)}))
    assert model["reference"]["backend"] == "reference"
    assert model["reference"]["adapter"] == ADAPTER
    assert model["reference"]["requirements"] == "families/roberta_prelayernorm/requirements.txt"
    assert model["reference"]["precision"] == "fp32"
    assert model["reference"]["mode"] == "compile"
    assert model["candidate"]["max_sequence_length"] == 64
    benchmark = model["absolute"][0]
    assert benchmark["metric"] == "vector_parity"
    assert benchmark["gate"] == {"field": "logits", "min_cosine": 0.999, "max_relative_l2": 0.02}
    assert benchmark["truncate_tokens"] is None
    suite = benchmark["suite_definition"]
    assert suite["source"] == {
        "kind": "hf_file",
        "repo": "mteb/stsbenchmark-sts",
        "revision": "96943a16ea6a35129e253c659081cb59daf81b30",
        "filename": "test.jsonl.gz",
        "explode": ["sentence1", "sentence2"],
        "ascii_field": "text",
        "mask_field": "text",
        "mask_token": "<mask>",
        "mask_counts": [1, 2],
        "max_chars_field": "text",
        "max_chars": 60,
    }
    assert suite["version"] == 2
    assert suite["selection"] == {"method": "first", "count": 200}
    assert suite["smoke_samples"] == 8
    assert suite["fields"] == {"text": "prompt"}
    assert model["performance"]["suite"]["source"] == suite["source"]

    records = [
        {
            "sentence1": f"The reader chooses a book near shelf {index}.",
            "sentence2": f"A musician plays a guitar near room {index}.",
        }
        for index in range(100)
    ]
    path = tmp_path / "test.jsonl.gz"
    path.write_bytes(gzip.compress("\n".join(json.dumps(record) for record in records).encode()))
    monkeypatch.setattr(suites, "_hf_file", lambda source: path)
    environment = Environment({"repo": str(REPO)})
    built = suites.build_suite(suite, environment)
    assert len(built.samples) == 200
    assert built == suites.build_suite(suite, environment)
    assert [sample["sample_id"] for sample in built.samples] == [
        f"{index}:{field}" for index in range(100) for field in ("sentence1", "sentence2")
    ]
    prompts = [sample["request"]["prompt"] for sample in built.samples]
    assert [prompt.count("<mask>") for prompt in prompts] == [1, 2] * 100
    assert all(prompt.isascii() and len(prompt) <= 60 for prompt in prompts)
    assert all(set(sample["request"]) == {"prompt"} for sample in built.samples)
    assert prompts[:2] == [
        "The reader chooses <mask> book near shelf 0.",
        "A musician <mask> a <mask> near room 0.",
    ]
    smoke = suites.build_suite(suite, Environment({"repo": str(REPO), "smoke": True}))
    assert smoke.samples == built.samples[:8]
