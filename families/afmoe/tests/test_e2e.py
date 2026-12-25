# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Trinity-Mini and compare native text continuation with Transformers.

An unquantized bundle must reproduce the Transformers BF16 greedy tokens and
text exactly. A quantized bundle (``quantization`` in its manifest) must give the
expected answer; Transformers BF16 of the original checkpoint, forced through
the native tokens, must rank each of them within ``near_tie_logit_tolerance`` of
its top logit; and the bundle's engine, teacher-forced along a Transformers BF16
greedy continuation of ``teacher_forced_prompt``, must stay within
``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

from __future__ import annotations

import gc
import json
import os
import re
import struct
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from tools.e2e_evidence import evidence_stage, record_evidence

from families.afmoe.tests.tokenizer_reference import PROMPTS, assert_native_tokenizer

_TEST_DIR = Path(__file__).resolve().parent
_MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((_TEST_DIR / "manifests").glob("*.json"))
]
_CASES = {
    case["name"]: (manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]
}
assert len(_CASES) == sum(len(manifest["testcases"]) for manifest in _MANIFESTS)


def _selection(config, key: str) -> set[str]:
    return {
        item.strip()
        for values in config.getoption(key, default=[]) or []
        for item in str(values).split(",")
        if item.strip()
    }


def _require_selected(case_name: str, request) -> None:
    models = _selection(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text().splitlines()
            if (name := line.split("#", 1)[0].strip())
        )
    testcases = _selection(request.config, "--e2e-testcase")
    if not models and not testcases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select an AFMoE E2E case")
    manifest = _CASES[case_name][0]
    if manifest["family"] in models:
        model_cases = set(_CASES)
    else:
        model_cases = {name for name, (owner, _) in _CASES.items() if owner["name"] in models} | (
            set(_CASES) & models
        )
    if models and not model_cases:
        pytest.skip("another family was selected")
    if testcases:
        collected = {
            getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
            for item in request.session.items
            if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if (models and not model_cases & testcases) or (not models and not testcases & collected):
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no selected case")
        if case_name not in testcases:
            pytest.skip("another case was selected")
    if models and case_name not in model_cases:
        pytest.skip("another case was selected")


@pytest.fixture(scope="session")
def bundles(tmp_path_factory):
    return tmp_path_factory.mktemp("afmoe-bundles")


def _checkpoint(hf_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(hf_id, revision=revision, local_files_only=True))


def _bundle(path: Path, manifest: dict, checkpoint: Path) -> Path:
    output = path / manifest["bundle"]
    if not output.is_file():
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=output,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    assert output.is_file() and output.stat().st_size > 0
    return output


def _verify_bundle_license(bundle: Path, checkpoint: Path) -> None:
    source = (checkpoint / "LICENSE").read_bytes()
    with bundle.open("rb") as stream:
        assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (header_length,) = struct.unpack("<Q", stream.read(8))
        assert 0 < header_length <= 100 << 20
        header = json.loads(stream.read(header_length))
        data_start = stream.tell()
        section = header["sections"]["checkpoint-LICENSE.txt"]
        assert section["length"] == len(source)
        stream.seek(data_start + section["offset"])
        assert stream.read(len(source)) == source


def _reference(
    checkpoint: Path, prompt: str, max_tokens: int, precision: str
) -> tuple[list[int], str, list[int]]:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, GenerationConfig

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    prompt_ids = tokenizer.encode(prompt).ids
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    eos = tokenizer.token_to_id(config["eos_token"])
    pad = tokenizer.token_to_id(config["pad_token"])
    assert eos is not None and pad is not None
    generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    stop_ids = generation.get("eos_token_id", eos)
    record_evidence("stop_token_ids", stop_ids if isinstance(stop_ids, list) else [stop_ids])
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            dtype={"bf16": torch.bfloat16}[precision],
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    try:
        ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            result = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                generation_config=GenerationConfig(
                    do_sample=False,
                    max_new_tokens=max_tokens,
                    eos_token_id=stop_ids,
                    pad_token_id=pad,
                    suppress_tokens=list(
                        range(tokenizer.get_vocab_size(), model.config.vocab_size)
                    ),
                ),
            )
        output_ids = result[0, len(prompt_ids) :].tolist()
        return output_ids, tokenizer.decode(output_ids), prompt_ids
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _exact_check(name: str, label: str, passed: bool) -> dict:
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": int(passed),
        "operator": "==",
        "expected": 1,
        "passed": passed,
    }


def _answer(text: str) -> str:
    return text.strip().removesuffix(".").casefold()


def _record_comparison(
    tmp_path: Path,
    native_ids,
    native_text,
    reference_ids,
    reference_text,
    expected_answer,
) -> None:
    native_file = tmp_path / "native.txt"
    reference_file = tmp_path / "reference.txt"
    native_file.write_text(native_text, encoding="utf-8")
    reference_file.write_text(reference_text, encoding="utf-8")
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                _exact_check("token_ids", "Generated token IDs", native_ids == reference_ids),
                _exact_check("decoded_text", "Decoded text", native_text == reference_text),
                _exact_check(
                    "answer",
                    "Expected answer",
                    _answer(native_text) == _answer(reference_text) == _answer(expected_answer),
                ),
            ],
        },
    )


def _quantized_reference(checkpoint: Path, prompt_ids, native_ids, forced_prompt, forced_tokens):
    """Transformers BF16 logit gaps of the native tokens, and a teacher-forced continuation.

    A gap is the top logit minus the logit of the native token, the model forced
    through the preceding native tokens. The continuation is the greedy answer of
    ``forced_tokens`` tokens to ``forced_prompt`` with its log-probabilities.
    """
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )

    def forced_logits(prefix: list[int], tokens: list[int]):
        sequence = torch.tensor([prefix + tokens], device="cuda")
        return model(input_ids=sequence).logits[0, len(prefix) - 1 : len(prefix) - 1 + len(tokens)]

    try:
        with torch.inference_mode():
            logits = forced_logits(prompt_ids, native_ids).float()
            chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
            gaps = (logits.max(-1).values - chosen).tolist()
            ids = torch.tensor([tokenizer.encode(forced_prompt).ids], device="cuda")
            output = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=forced_tokens,
                min_new_tokens=forced_tokens,
            )
            tokens = output[0, ids.shape[1] :].tolist()
            log_probs = torch.log_softmax(forced_logits(ids[0].tolist(), tokens).float(), -1)
    finally:
        model = None
        gc.collect()
        torch.cuda.empty_cache()
    return gaps, {"prompt_ids": ids[0].tolist(), "tokens": tokens, "log_probs": log_probs.cpu()}


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as stream:
        assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (header_length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_length))
        section = header["sections"][name]
        stream.seek(len(BUNDLE_MAGIC) + 8 + header_length + section["offset"])
        return stream.read(section["length"])


def _engine_kl(bundle: Path, reference: dict) -> float:
    """Mean KL(Transformers BF16 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: profile 0 prefills the
    prompt in chunks, profile 1 decodes one row; the new K/V rows are copied
    behind the cache.
    """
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
    capacity, layers = config["max_cache_length"], config["num_hidden_layers"]
    width, chunk = config["num_key_value_heads"] * config["head_dim"], config["prefill_chunk_rows"]
    caches = {
        f"cache_{kind}_{layer}": torch.zeros(capacity, width, dtype=torch.bfloat16, device="cuda")
        for layer in range(layers)
        for kind in ("k", "v")
    }
    position = 0

    def step(ids: list[int]):
        nonlocal position
        rows = len(ids)
        context = contexts[0 if rows > 1 else 1]
        mask = torch.full((rows, capacity + rows), -1e4, device="cuda")
        mask[:, :position] = 0
        mask[:, capacity:] = torch.triu(torch.full((rows, rows), -1e4, device="cuda"), 1)
        tensors = {
            "token_id": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(
                position, position + rows, dtype=torch.int32, device="cuda"
            ),
            "attention_mask": mask,
            **caches,
        }
        for name, tensor in tensors.items():
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if name == "logits" else torch.bfloat16
                shape = tuple(context.get_tensor_shape(name))
                outputs[name] = torch.empty(shape, dtype=dtype, device="cuda")
                context.set_tensor_address(name, outputs[name].data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        for layer in range(layers):
            for kind in ("k", "v"):
                cache = caches[f"cache_{kind}_{layer}"]
                cache[position : position + rows] = outputs[f"present_{kind}_{layer}"]
        position += rows
        return torch.log_softmax(outputs["logits"].reshape(-1), -1)

    prompt, tokens = reference["prompt_ids"], reference["tokens"]
    for start in range(0, len(prompt), chunk):
        log_probs = [step(prompt[start : start + chunk])]
    for token in tokens[:-1]:
        log_probs.append(step([token]))
    actual = torch.stack(log_probs)
    expected = reference["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _check_quantized(case_name, case, checkpoint, bundle, prompt, native_ids, native_text):
    """Answer, near-tie gaps of the native tokens and teacher-forced KL of a quantized bundle.

    The reference is Transformers BF16 of the same original checkpoint.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    prompt_ids = tokenizer.encode(prompt).ids
    gaps, teacher_forced = _quantized_reference(
        checkpoint,
        prompt_ids,
        native_ids,
        case["teacher_forced_prompt"],
        case["teacher_forced_tokens"],
    )
    kl = _engine_kl(bundle, teacher_forced)
    record_evidence("teacher_forced", {"kl_mean": kl, "largest_gap": max(gaps), "gaps": gaps})
    thresholds = json.loads((_TEST_DIR / "thresholds" / f"{case_name}.json").read_text())
    thresholds = thresholds["threshold_overrides"]
    assert len(native_ids) >= 2, "the case must exercise decoding beyond prefill"
    assert len(prompt_ids) >= case.get("min_prompt_tokens", 1)
    assert _answer(case["expected_answer"]) in _answer(native_text), native_text
    assert max(gaps) <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
    assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_afmoe_e2e(case_name, request, bundles, tmp_path):
    _require_selected(case_name, request)
    manifest, case = _CASES[case_name]
    binary = Path(os.environ["TRTMC_BINARY"]).resolve()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    assert binary.is_file()
    assert (runtime / "libtrtmc_model_afmoe.so").is_file()
    checkpoint = _checkpoint(manifest["hf_id"], manifest["hf_revision"])
    _verify_tokenizer(checkpoint, Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve())
    prompt = case["prompt"]
    max_tokens = case["max_new_tokens"]
    record_evidence("inputs", {"prompt": prompt, "max_new_tokens": max_tokens})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )

    with evidence_stage("build"):
        bundle = _bundle(bundles, manifest, checkpoint)
        _verify_bundle_license(bundle, checkpoint)
    with evidence_stage("native"):
        native = subprocess.run(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--temperature",
                "0",
                "--max-new-tokens",
                str(max_tokens),
            ],
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=1800,
        )
        assert native.returncode == 0, native.stderr[-4000:]
        output = json.loads(native.stdout)
        native_ids, native_text = output["token_ids"], output["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})
    if manifest.get("quantization") not in (None, "none"):
        with evidence_stage("compare"):
            _check_quantized(case_name, case, checkpoint, bundle, prompt, native_ids, native_text)
        return
    with evidence_stage("reference"):
        reference_ids, reference_text, prompt_ids = _reference(
            checkpoint, prompt, max_tokens, manifest["reference_precision"]
        )
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
    with evidence_stage("compare"):
        expected_answer = case["expected_answer"]
        _record_comparison(
            tmp_path, native_ids, native_text, reference_ids, reference_text, expected_answer
        )
        assert native_ids and len(native_ids) <= max_tokens
        assert len(prompt_ids) >= case.get("min_prompt_tokens", 1)
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert _answer(native_text) == _answer(reference_text) == _answer(expected_answer)


def verify_pinned_tokenizer(probe: Path, checkpoint: Path) -> None:
    prompts = PROMPTS + [case["prompt"] for _, case in _CASES.values()]
    assert_native_tokenizer(probe, checkpoint / "tokenizer.json", prompts)


@cache
def _verify_tokenizer(checkpoint: Path, build_dir: Path) -> None:
    probe = build_dir / "test_afmoe_tokenizer"
    subprocess.run(
        ["cmake", "--build", build_dir, "--target", "test_afmoe_tokenizer"],
        check=True,
        timeout=300,
    )
    verify_pinned_tokenizer(probe, checkpoint)
