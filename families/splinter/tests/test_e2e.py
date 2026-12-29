# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

The fp32 case matches the Transformers features element by element. The fp16 case bounds
the largest feature error and the smallest per-token cosine against the same fp32
reference.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "splinter"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Bounds against the Transformers fp32 features per request, per variant (precision, or
# quantization when quantized): largest absolute feature error, smallest and mean per-token
# cosine, and relative error ``|native - reference| / |reference|`` over all features. fp32 is
# checked element by element instead.
_BOUNDS = {
    # fp16 tactics change from build to build; the worst request seen reaches 0.36 / 0.9972 /
    # 0.99967 / 0.025 (B300).
    "fp16": {"max_abs": 1.0, "min_cosine": 0.99, "mean_cosine": 0.999, "relative": 0.05},
    # FP8 on the synthetic IDs reaches 4.9 / 0.70 / 0.87 / 0.50 (B200, B300); activation scales
    # x0.3 or x0.1 give a mean cosine of 0.70 or less and a relative error of 0.78 or more.
    "fp8": {"max_abs": 8.0, "min_cosine": 0.6, "mean_cosine": 0.8, "relative": 0.7},
}
# A question and passage in the checkpoint's cased WordPiece vocabulary, so the quantized
# variants also see in-distribution text besides the synthetic IDs.
_TEXT = (
    "Which river flows through Paris?",
    "The Seine is a 777-kilometre-long river in northern France. It flows through Paris "
    "into the English Channel at Le Havre.",
)


def _variant(manifest):
    quantization = manifest.get("quantization")
    return manifest["precision"] if quantization in (None, "none") else quantization


def _selected(config, case_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(item.strip() for item in value.split(",") if item.strip())
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(item.strip() for item in value.split(",") if item.strip())
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, case_name, CASES[case_name][0]["name"]}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", sorted(CASES))
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select splinter with an explicit E2E selector")
    import torch
    from transformers import SplinterModel

    manifest, _ = CASES[case_name]
    variant = _variant(manifest)
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_SPLINTER_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_splinter.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            Path(model_dir),
            bundle,
            FAMILY,
            manifest["task"],
            manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
            quantization=manifest.get("quantization"),
        )
    )
    torch.set_num_threads(4)
    reference = SplinterModel.from_pretrained(model_dir).eval()

    def invocation(arguments):
        return [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            manifest["task"],
            *arguments,
        ]

    from transformers import BertTokenizer

    requests = []
    for length in (1, 5, 13, 32, 64, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 0  # All supplied IDs are valid; zero is not implicitly masked.
        requests.append(ids)
    requests.append(BertTokenizer.from_pretrained(model_dir, do_lower_case=False).encode(*_TEXT))
    for ids in requests:
        length = len(ids)
        record_evidence("inputs", {"token_ids": ids})
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(completed.stdout)
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs)
            ).last_hidden_state.numpy()[0]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(native).all()
        if variant == "fp32":
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        else:
            cosines = (native * expected).sum(-1) / (
                np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
            )
            metrics = {
                "max_abs": float(np.abs(native - expected).max()),
                "min_cosine": float(cosines.min()),
                "mean_cosine": float(cosines.mean()),
                "relative": float(np.linalg.norm(native - expected) / np.linalg.norm(expected)),
            }
            record_evidence("parity", {"length": length, **metrics})
            print(
                f"{case_name} length {length}: "
                + ", ".join(f"{k} {v:.6f}" for k, v in metrics.items())
            )
            bounds = _BOUNDS[variant]
            assert metrics["max_abs"] <= bounds["max_abs"], metrics
            assert metrics["min_cosine"] >= bounds["min_cosine"], metrics
            assert metrics["mean_cosine"] >= bounds["mean_cosine"], metrics
            assert metrics["relative"] <= bounds["relative"], metrics
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", "[28996]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
