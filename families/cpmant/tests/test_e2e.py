# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the native CPM-Ant TextContinuation task against a pinned Transformers model.

Unquantized manifests must reproduce the FP32 Transformers greedy tokens exactly. A
manifest with ``thresholds`` instead bounds (1) the FP32 model's logit gap between its own
best token and each native token, teacher-forced along the native tokens
(``max_logit_margin``), and (2) the mean KL from FP32 Transformers to the bundle's engine,
teacher-forced along the reference tokens (``max_engine_kl``).
"""

import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "cpmant"
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint; every manifest uses the same one.
MANIFEST = MANIFESTS["openbmb-cpm-ant-10b"]
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}


def _selectors(config, option):
    return {
        item.strip()
        for value in config.getoption(option, default=[]) or []
        for item in value.split(",")
        if item.strip()
    }


def _require_selected(config, case_name, manifest):
    cases = _selectors(config, "--e2e-testcase")
    models = _selectors(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if (
        (not cases and not models and os.environ.get("TRTMC_E2E") != "1")
        or (cases and case_name not in cases)
        or (models and not models.intersection({FAMILY, manifest["name"], case_name}))
    ):
        pytest.skip("CPM-Ant E2E case was not selected")


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    assert all(
        (manifest["hf_id"], manifest["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
        for manifest in MANIFESTS.values()
    )
    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="session")
def bundles(checkpoint, tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            path = tmp_path_factory.mktemp("cpmant-bundle") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=path,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return get


def _load_reference(checkpoint):
    import torch
    from transformers import CpmAntModel

    model, loading = CpmAntModel.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        use_safetensors=False,
        local_files_only=True,
        output_loading_info=True,
    )
    assert not loading["missing_keys"]
    assert set(loading["unexpected_keys"]) <= {"lm_head.weight"}
    assert not loading["mismatched_keys"]
    # The 5.2.0 causal wrapper ties the full prompt-extended embedding
    # to the output. Use the official base model and the released head.
    index = json.loads((checkpoint / "pytorch_model.bin.index.json").read_text(encoding="utf-8"))
    shard = index["weight_map"]["input_embedding.weight"]
    state = torch.load(checkpoint / shard, map_location="cpu", weights_only=True, mmap=True)
    head = state["lm_head.weight"]
    assert head.shape == (model.config.vocab_size, model.config.hidden_size)
    return model.eval(), head


@pytest.fixture(scope="session")
def reference_model(checkpoint):
    import torch

    assert torch.cuda.is_available(), "selected E2E requires CUDA"
    return _load_reference(checkpoint)


def _generate_reference(model, head, prefix, limit):
    import torch

    tokens = list(prefix)
    cache = None
    generated = []
    default = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            for _ in range(limit):
                # Transformers expects all tokens and slices the cache prefix internally.
                result = model(
                    torch.tensor([tokens], device=model.device),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = result.past_key_values
                logits = torch.nn.functional.linear(result.last_hidden_state[0, -1], head[1:])
                assert torch.isfinite(logits).all()
                token = logits.argmax().item() + 1
                generated.append(token)
                if token == model.config.eos_token_id:
                    break
                tokens.append(token)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = default
    return generated


def _forced_logits(model, head, prefix, tokens):
    """FP32 Transformers logits (padding ID excluded) that predict each of ``tokens``."""
    import torch

    sequence = list(prefix)
    cache = None
    rows = []
    default = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            for token in tokens:
                result = model(
                    torch.tensor([sequence], device=model.device),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = result.past_key_values
                rows.append(
                    torch.nn.functional.linear(result.last_hidden_state[0, -1], head[1:]).float()
                )
                sequence.append(token)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = default
    return torch.stack(rows)


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, prefix, tokens):
    """The bundle engine's logits (padding ID excluded) that predict each of ``tokens``."""
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    stream = torch.cuda.Stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    capacity = config["max_cache_length"]
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[config["precision"]]
    shape = (1, config["num_attention_heads"], capacity, config["head_dim"])
    buffers = {"logits": torch.empty((1, config["vocab_size"]), device="cuda")}
    for layer in range(config["num_hidden_layers"]):
        for kind in "kv":
            cache = torch.zeros(shape, dtype=dtype, device="cuda")
            buffers[f"cache_{kind}_{layer}"] = buffers[f"present_{kind}_{layer}"] = cache
    for context in contexts:
        for name, tensor in buffers.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
    key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    trained = config["vocab_size"] + 2 * config["prompt_length"]
    steps = [[trained + offset for offset in range(config["prompt_length"])] + list(prefix)]
    steps += [[token] for token in tokens[:-1]]
    length = 0
    rows = []
    for index, step in enumerate(steps):
        context = contexts[0 if index == 0 else 1]
        inputs = {
            "token_id": torch.tensor(step, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(
                length, length + len(step), dtype=torch.int32, device="cuda"
            ),
            "cache_write_indices": torch.tensor([length], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor(
                [length + len(step)], dtype=torch.int32, device="cuda"
            ),
        }
        for name, tensor in inputs.items():
            assert context.set_input_shape(name, tuple(tensor.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())
        rows_read = min((length + len(step) + 31) // 32 * 32, capacity)
        assert context.set_input_shape("key_positions", (rows_read,))
        assert context.set_tensor_address("key_positions", key_positions.data_ptr())
        torch.cuda.synchronize()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(buffers["logits"][0, 1:].clone())
        length += len(step)
    return torch.stack(rows)


@pytest.mark.parametrize("case_name", CASES)
def test_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _require_selected(request.config, case_name, manifest)
    from transformers import CpmAntTokenizer

    checkpoint = request.getfixturevalue("checkpoint")
    tokenizer = CpmAntTokenizer(str(checkpoint / "vocab.txt"))
    input_path = tmp_path / "token-ids.json"
    input_path.write_text(json.dumps(tokenizer.encode(case["prompt"])), encoding="utf-8")
    input_argument = input_path.read_text(encoding="utf-8")
    prefix = json.loads(input_argument)
    prompt = tokenizer.decode(prefix)
    assert prompt == case["prompt"]
    limit = case["max_new_tokens"]
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "token_ids": prefix,
            "input_file": input_path,
            "max_new_tokens": limit,
        },
    )

    with evidence_stage("build"):
        bundle_path = request.getfixturevalue("bundles")(manifest)
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and (runtime / "libtrtmc_model_cpmant.so").is_file()
    with evidence_stage("native"):
        completed = subprocess.run(
            [
                str(binary),
                "run",
                str(bundle_path),
                "--runtime-root",
                str(runtime),
                "--token-ids",
                input_argument,
                "--max-new-tokens",
                str(limit),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        native = json.loads(completed.stdout)
        native_ids, native_text = native["token_ids"], native["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})

    with evidence_stage("reference"):
        model, head = request.getfixturevalue("reference_model")
        model.to("cuda")
        try:
            reference_ids = _generate_reference(model, head.to(model.device), prefix, limit)
        finally:
            model.to("cpu")
            import torch

            torch.cuda.empty_cache()
        reference_text = tokenizer.decode(reference_ids)
        record_evidence(
            "reference",
            {
                "reference_ids": reference_ids,
                "reference_text": reference_text,
            },
        )
    thresholds = manifest.get("thresholds")
    if thresholds is None:
        assert native_ids == reference_ids
        assert native_text == reference_text
        return
    # A quantized build may pick another token where the FP32 model is nearly tied; bound
    # how far each native token is from the FP32 model's best one, and the engine's KL.
    with evidence_stage("compare"):
        import torch

        model.to("cuda")
        try:
            head = head.to(model.device)
            logits = _forced_logits(model, head, prefix, native_ids)
            chosen = torch.tensor(native_ids, device=logits.device) - 1
            gaps = logits.max(-1).values - logits.gather(1, chosen[:, None])[:, 0]
            expected = torch.log_softmax(_forced_logits(model, head, prefix, reference_ids), -1)
            actual = _engine_logits(bundle_path, prefix, reference_ids)
            assert torch.isfinite(actual).all()
            actual = torch.log_softmax(actual.float(), -1)
            divergence = float((expected.exp() * (expected - actual)).sum(-1).mean())
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()
        largest_gap = float(gaps.max())
        record_evidence("compare", {"max_logit_gap": largest_gap, "engine_kl": divergence})
        print(f"CPM-Ant {case_name}: largest logit gap {largest_gap:.4g}, KL {divergence:.4g}")
    assert largest_gap <= thresholds["max_logit_margin"], gaps.tolist()
    assert divergence <= thresholds["max_engine_kl"], divergence
