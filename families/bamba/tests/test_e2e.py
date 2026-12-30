# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

The FP32 case must match the FP64 Transformers features within ``atol=0.001``.
The FP8 case encodes a short English passage and must stay within
``thresholds/<case>.json``: the mean per-token cosine to the FP64 features and
the mean KL of the next-token distributions that the checkpoint's language-model
head gives for both feature sets.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build

FAMILY = "bamba"
TASKS = frozenset({"text_to_token_features"})
TESTS = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((TESTS / "manifests").glob("*.json"))]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest.get("quantization") in (None, "none"))
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Each CLI process reads and deserializes the full 9B FP32 engine before inference.
CLI_TIMEOUT_SECONDS = 300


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


def _checkpoint_evidence(model_dir: Path) -> dict[str, object]:
    override = os.environ.get("TRTMC_BAMBA_MODEL_DIR")
    staged_value = os.environ.get("TRTMC_GPU_STAGED_CHECKPOINTS")
    staged_revision = None
    if staged_value:
        for entry in json.loads(staged_value):
            if (
                entry.get("family") == FAMILY
                and entry.get("repo_id") == MANIFEST["hf_id"]
                and Path(entry.get("path", "")).resolve() == model_dir.resolve()
            ):
                staged_revision = entry.get("resolved_revision")
                break
    if override:
        source = "local_override"
        checkpoint_id = None
        revision = None
    elif staged_value:
        source = (
            "community_staged_hub_snapshot" if staged_revision else "unresolved_staged_snapshot"
        )
        checkpoint_id = MANIFEST["hf_id"] if staged_revision else None
        revision = staged_revision
    else:
        source = "manifest_local_snapshot"
        checkpoint_id = MANIFEST["hf_id"]
        revision = MANIFEST["hf_revision"]
    return {
        "requested_checkpoint_id": MANIFEST["hf_id"],
        "requested_revision": MANIFEST["hf_revision"],
        "effective_source": source,
        "effective_checkpoint_id": checkpoint_id,
        "effective_revision": revision,
        "revision_verified": revision == MANIFEST["hf_revision"] and not override,
    }


def test_checkpoint_evidence_marks_local_override_unverified(monkeypatch, tmp_path):
    monkeypatch.setenv("TRTMC_BAMBA_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("TRTMC_GPU_STAGED_CHECKPOINTS", raising=False)

    evidence = _checkpoint_evidence(Path(tmp_path))

    assert evidence == {
        "requested_checkpoint_id": MANIFEST["hf_id"],
        "requested_revision": MANIFEST["hf_revision"],
        "effective_source": "local_override",
        "effective_checkpoint_id": None,
        "effective_revision": None,
        "revision_verified": False,
    }


def test_checkpoint_evidence_uses_matching_staged_revision(monkeypatch, tmp_path):
    monkeypatch.delenv("TRTMC_BAMBA_MODEL_DIR", raising=False)
    monkeypatch.setenv(
        "TRTMC_GPU_STAGED_CHECKPOINTS",
        json.dumps(
            [
                {
                    "family": FAMILY,
                    "repo_id": MANIFEST["hf_id"],
                    "resolved_revision": MANIFEST["hf_revision"],
                    "path": str(tmp_path),
                }
            ]
        ),
    )

    evidence = _checkpoint_evidence(Path(tmp_path))

    assert evidence["effective_source"] == "community_staged_hub_snapshot"
    assert evidence["effective_checkpoint_id"] == MANIFEST["hf_id"]
    assert evidence["effective_revision"] == MANIFEST["hf_revision"]
    assert evidence["revision_verified"] is True


def _next_token_kl(model_dir, native, expected):
    """Mean KL(FP64 || engine) of the language-model head's next-token distributions."""
    import torch
    from safetensors import safe_open

    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(Path(model_dir) / index["lm_head.weight"]), framework="pt") as stream:
        head = stream.get_tensor("lm_head.weight").double()
    reference = torch.log_softmax(torch.from_numpy(expected).double() @ head.T, -1)
    actual = torch.log_softmax(torch.from_numpy(native).double() @ head.T, -1)
    return float((reference.exp() * (reference - actual)).sum(-1).mean())


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select bamba with an explicit E2E selector")
    from tools.e2e_evidence import evidence_stage, record_evidence

    import torch
    from transformers import BambaModel

    model_dir = os.environ.get("TRTMC_BAMBA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    manifest, case = CASES[case_name]
    quantization = manifest.get("quantization") or "none"
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_bamba.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    record_evidence("inputs", {"case_name": case_name, "task": manifest["task"]})
    record_evidence("checkpoint", _checkpoint_evidence(Path(model_dir)))
    with evidence_stage("build"):
        build(
            BuildRequest(
                Path(model_dir),
                bundle,
                FAMILY,
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                quantization=quantization,
            )
        )
    torch.set_num_threads(4)
    # Large terms in adjacent residual blocks cancel. Use higher-precision
    # reference projections so FP32 GEMM rounding does not dominate the comparison.
    requests = []
    with evidence_stage("reference"):
        reference, loading = BambaModel.from_pretrained(
            model_dir, dtype=torch.float64, attn_implementation="eager", output_loading_info=True
        )
        assert not loading["missing_keys"]
        assert not loading["mismatched_keys"]
        reference.eval()

        vocab_size = reference.config.vocab_size
        if quantization == "none":
            token_lists = []
            for length in (1, 5, 13, 32, 64, 5):
                ids = [(index * 71 + 2) % vocab_size for index in range(length)]
                if length > 1:
                    ids[1] = 0  # All supplied IDs are valid; zero is not implicitly masked.
                token_lists.append(ids)
        else:
            from transformers import AutoTokenizer

            passage = AutoTokenizer.from_pretrained(model_dir).encode(case["text"])
            assert len(passage) >= manifest["max_sequence_length"]
            passage = passage[: manifest["max_sequence_length"]]
            token_lists = [passage, passage[:13]]
        with torch.inference_mode():
            for ids in token_lists:
                length = len(ids)
                inputs = torch.tensor([ids])
                expected = reference(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
                ).last_hidden_state.numpy()[0]
                record_evidence(
                    "reference",
                    {
                        "case_name": case_name,
                        "sequence_length": length,
                        "shape": list(expected.shape),
                        "prefix": expected[:1, :8].tolist(),
                    },
                )
                requests.append((ids, expected))
    record_evidence(
        "inputs",
        {"token_ids": [ids for ids, _ in requests], "task": manifest["task"]},
    )
    # Release the FP64 weights before the CLI loads the full engine.
    del reference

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

    for ids, expected in requests:
        length = len(ids)
        with evidence_stage("native"):
            completed = subprocess.run(
                invocation(["--token-ids", json.dumps(ids)]),
                check=True,
                capture_output=True,
                text=True,
                timeout=CLI_TIMEOUT_SECONDS,
            )
        actual = json.loads(completed.stdout)
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(native).all()
        record_evidence(
            "native",
            {
                "case_name": case_name,
                "sequence_length": length,
                "shape": list(native.shape),
                "prefix": native[:1, :8].tolist(),
            },
        )
        with evidence_stage("compare"):
            if quantization == "none":
                np.testing.assert_allclose(
                    native,
                    expected,
                    atol=0.001,
                    rtol=0.0001,
                    err_msg=f"Bamba sequence length {length}",
                )
            else:
                thresholds = json.loads(
                    (TESTS / "thresholds" / f"{case_name}.json").read_text()
                )["threshold_overrides"]
                cosine = float(
                    np.mean(
                        np.sum(native * expected, -1)
                        / (np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1))
                    )
                )
                kl = _next_token_kl(model_dir, native, expected)
                record_evidence(
                    "compare",
                    {"sequence_length": length, "feature_cosine_mean": cosine, "next_token_kl_mean": kl},
                )
                assert cosine >= thresholds["feature_cosine_mean"], (length, cosine)
                assert kl <= thresholds["next_token_kl_mean"], (length, kl)
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    token_count_error = "bamba token count is outside the built sequence profile"
    token_id_error = "bamba token ID is outside the checkpoint vocabulary"
    for arguments, diagnostic in (
        (["--token-ids", "[]"], token_count_error),
        (["--token-ids", "[-1]"], token_id_error),
        (["--token-ids", json.dumps([vocab_size])], token_id_error),
        (["--token-ids", json.dumps([2] * 65)], token_count_error),
        (["--text", "no tokenizer assets"], "bamba checkpoint has no tokenizer; provide token IDs"),
    ):
        rejected = subprocess.run(
            invocation(arguments), capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS
        )
        assert rejected.returncode != 0
        assert diagnostic in rejected.stderr
