# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "kandinsky_s2v"
TASKS = frozenset({"text_to_token_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/kandinsky-s2v.json").read_text())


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
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select kandinsky_s2v with an explicit E2E selector")
    import torch
    from transformers import CLIPTextConfig, CLIPTextModel
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    with evidence_stage("setup"):
        record_evidence(
            "checkpoint",
            {
                "hf_id": MANIFEST["hf_id"],
                "hf_revision": MANIFEST["hf_revision"],
                "component": "text_encoder_2",
            },
        )
        model_dir = os.environ.get("TRTMC_KANDINSKY_S2V_MODEL_DIR")
        if not model_dir:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(
                MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                allow_patterns=[
                    "modular_model_index.json",
                    "text_encoder_2/*",
                    "tokenizer_2/tokenizer.json",
                ],
                local_files_only=True,
            )
        binary = Path(os.environ["TRTMC_BINARY"])
        runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        assert (runtime / "libtrtmc_model_kandinsky_s2v.so").is_file()
        bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                Path(model_dir),
                bundle,
                FAMILY,
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
            )
        )
    with evidence_stage("reference_setup"):
        torch.set_num_threads(4)
        component = Path(model_dir) / "text_encoder_2"
        cfg = CLIPTextConfig.from_pretrained(component)
        cfg._attn_implementation = "eager"
        reference = CLIPTextModel(cfg)
        state = load_file(str(component / "model.safetensors"), device="cpu")
        # This published snapshot saves the CLIPTextTransformer without its wrapper prefix.
        getattr(reference, "text_model", reference).load_state_dict(
            {k.removeprefix("text_model."): v for k, v in state.items()}, strict=True
        )
        del state
        reference.eval()

    def invocation(arguments):
        return [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            MANIFEST["task"],
            *arguments,
        ]

    requests = []
    for length in (1, 5, 32, 77, 5):
        ids = [(index * 71 + 2) % reference.config.vocab_size for index in range(length)]
        if length > 1:
            ids[1] = 1  # All supplied IDs are valid; padding IDs are not implicitly masked.
        requests.append(ids)
    with evidence_stage("tokenize"):
        tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer_2/tokenizer.json"))
        prompts = [
            "A street musician plays violin at dusk.",
            "A close-up of ocean waves breaking against black rocks.",
        ]
        prompt_inputs = [
            {"prompt": prompt, "token_ids": tokenizer.encode(prompt).ids} for prompt in prompts
        ]
        record_evidence("inputs", [{"token_ids": ids} for ids in requests] + prompt_inputs)
        requests.extend(request["token_ids"] for request in prompt_inputs)

    with evidence_stage("native"):
        results = []
        for ids in requests:
            argv = invocation(["--token-ids", json.dumps(ids)])
            record_evidence("command", argv)
            completed = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60)
            results.append(json.loads(completed.stdout))

    with evidence_stage("reference"):
        expected_outputs = []
        for ids in requests:
            inputs = torch.tensor([ids])
            with torch.inference_mode():
                expected_outputs.append(
                    reference(
                        input_ids=inputs, attention_mask=torch.ones_like(inputs)
                    ).last_hidden_state.numpy()[0]
                )
        record_evidence("reference", expected_outputs)

    with evidence_stage("compare"):
        atol, rtol = 0.001, 0.0001
        record_evidence("thresholds", {"atol": atol, "rtol": rtol})
        measures = []
        for ids, actual, expected in zip(requests, results, expected_outputs, strict=True):
            assert actual["shape"] == list(expected.shape)
            native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
            record_evidence("native", {"features": native, "tokens": actual["tokens"]})
            assert np.isfinite(native).all()
            error = np.abs(native - expected)
            measure = {
                "length": len(ids),
                "max_absolute_error": float(error.max()),
                "max_tolerance_ratio": float((error / (atol + rtol * np.abs(expected))).max()),
            }
            measures.append(measure)
            record_evidence("comparison", measure)
            np.testing.assert_allclose(native, expected, atol=atol, rtol=rtol)
            assert [token["token_id"] for token in actual["tokens"]] == ids
            assert [token["token_index"] for token in actual["tokens"]] == list(range(len(ids)))
            assert all(
                token["input_index"] == 0 and token["byte_offsets"] is None
                for token in actual["tokens"]
            )
        assert results[1] == results[4], "Repeated short input produced a different result"
        record_evidence("compare", {"requests": measures, "repeat_identical": True})

    with evidence_stage("invalid_inputs"):
        for arguments in (
            ["--token-ids", "[]"],
            ["--token-ids", "[-1]"],
            ["--token-ids", json.dumps([reference.config.vocab_size])],
            ["--token-ids", json.dumps([2] * 78)],
            ["--text", "no tokenizer assets"],
        ):
            rejected = subprocess.run(
                invocation(arguments), capture_output=True, text=True, timeout=60
            )
            assert rejected.returncode != 0
