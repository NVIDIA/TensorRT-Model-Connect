# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Nanbeige4.3-3B text continuation E2E through the C/C++ SDKs and native CLI."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/nanbeige4.3-3b.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]


def _manifest_aliases(item_path: Path, case: str) -> set[str]:
    aliases: set[str] = set()
    manifests_dir = item_path.parent / "manifests"
    if not manifests_dir.is_dir():
        return aliases
    for manifest_path in sorted(manifests_dir.glob("*.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        testcases = data.get("testcases")
        if not isinstance(testcases, list):
            continue
        if any(isinstance(tc, dict) and tc.get("name") == case for tc in testcases):
            for key in ("family", "name"):
                val = data.get(key)
                if isinstance(val, str) and val:
                    aliases.add(val)
    return aliases


def _selected_e2e_cases(items, model_filters: set[str], testcase_filters: set[str]) -> set[str]:
    matched: set[str] = set()
    for item in items:
        if not (getattr(item, "originalname", "") or "").endswith("e2e"):
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        if "case_name" not in params:
            continue
        case = str(params["case_name"])
        if testcase_filters and case not in testcase_filters:
            continue
        if model_filters:
            item_path = Path(str(getattr(item, "path", "")))
            names = {case}
            parts = item_path.parts
            if "families" in parts:
                idx = parts.index("families")
                if idx + 1 < len(parts):
                    names.add(parts[idx + 1])
            names.update(_manifest_aliases(item_path, case))
            if case == CASE["name"]:
                names.update({MANIFEST["family"], MANIFEST["name"]})
            if not (model_filters & names):
                continue
        matched.add(case)
    return matched


def _require_selected(case_name: str, request) -> None:
    config = request.config
    testcase_filters = {
        item.strip()
        for value in config.getoption("--e2e-testcase") or ()
        for item in value.split(",")
        if item.strip()
    }
    model_filters = {
        item.strip()
        for value in config.getoption("--e2e-model") or ()
        for item in value.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_filters and not testcase_filters and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Nanbeige E2E has no explicit selection")
    own_ids = {MANIFEST["family"], MANIFEST["name"], case_name}
    if model_filters and not model_filters & own_ids:
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters and case_name not in testcase_filters:
        if not _selected_e2e_cases(request.session.items, model_filters, testcase_filters):
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        pytest.skip(f"{case_name} was not selected")


def _is_complete_snapshot(candidate: Path) -> bool:
    from families.nanbeige.weights import SHARD_NAME

    if not ((candidate / "config.json").is_file() and (candidate / "tokenizer.json").is_file()):
        return False
    single = candidate / "model.safetensors"
    index = candidate / "model.safetensors.index.json"
    if single.is_file() and not index.exists():
        return True
    if not index.is_file():
        return False
    try:
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return False
    if not isinstance(mapping, dict) or not mapping:
        return False
    shard_names: set[str] = set()
    for name in mapping.values():
        if not isinstance(name, str) or SHARD_NAME.fullmatch(name) is None:
            return False
        shard_names.add(name)
    return all((candidate / name).is_file() for name in shard_names)


def _resolve_checkpoint() -> Path:
    repo_dir = "models--" + MANIFEST["hf_id"].replace("/", "--")
    cache_roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        cache_roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        cache_roots.append(Path(os.environ["HF_HOME"]) / "hub")
    cache_roots.append(Path.home() / ".cache/huggingface/hub")
    for root in cache_roots:
        candidate = root / repo_dir / "snapshots" / MANIFEST["hf_revision"]
        if _is_complete_snapshot(candidate):
            return candidate

    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )
    if not _is_complete_snapshot(downloaded):
        raise FileNotFoundError(f"Incomplete Nanbeige snapshot: {downloaded}")
    return downloaded


def _cli_binary(build_dir: Path) -> Path:
    raw = os.environ.get("TRTMC_BINARY")
    return Path(raw).resolve() if raw else (build_dir / "trtmc").resolve()


def _native_dir() -> Path:
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    assert raw, "selected Nanbeige E2E requires TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT"
    build_dir = Path(raw).resolve()
    assert build_dir.is_dir(), build_dir
    return build_dir


def _run_json(command: list[str]) -> dict:
    run = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
        check=False,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    return json.loads(run.stdout.strip().split("\n")[-1])


def _normalize_short_answer(text: str) -> str:
    return " ".join(text.split()).casefold()


def _mask_padding_logits(scores, tokenizer_vocab_size: int):
    if scores.shape[-1] > tokenizer_vocab_size:
        scores[..., tokenizer_vocab_size:] = float("-inf")
    return scores


def _answer_before_eos(raw_tok, token_ids: list[int], eos_id: int) -> str | None:
    if not token_ids or token_ids[-1] != eos_id:
        return None
    before_eos = token_ids[:-1]
    if eos_id in before_eos:
        return None
    return _normalize_short_answer(raw_tok.decode(before_eos, skip_special_tokens=False))


def _reference(
    directory: Path, prompts: list[str], count: int
) -> tuple[list[tuple[list[int], str, list[int]]], int]:
    """Independent BF16 eager PyTorch reference using upstream Transformers Llama layers.

    Loads only checkpoint data (config.json, tokenizer.json, and safetensors weight shards)
    without executing checkpoint-supplied Python (trust_remote_code=False).
    """
    import gc

    import torch
    from safetensors.torch import load_file as load_safetensors
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaForCausalLM

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    state_dict = None
    try:
        raw_cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        num_loops = int(raw_cfg.get("num_loops", 1))
        skip_loop_final_norm = bool(raw_cfg.get("skip_loop_final_norm", False))
        eos_id = int(raw_cfg["eos_token_id"])
        llama_cfg = LlamaConfig(
            vocab_size=int(raw_cfg["vocab_size"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
            head_dim=int(raw_cfg["head_dim"]),
            hidden_act=raw_cfg["hidden_act"],
            max_position_embeddings=int(raw_cfg["max_position_embeddings"]),
            rms_norm_eps=float(raw_cfg["rms_norm_eps"]),
            rope_parameters={"rope_type": "default", "rope_theta": float(raw_cfg["rope_theta"])},
            tie_word_embeddings=bool(raw_cfg.get("tie_word_embeddings", False)),
            attention_bias=bool(raw_cfg.get("attention_bias", False)),
            mlp_bias=bool(raw_cfg.get("mlp_bias", False)),
            bos_token_id=int(raw_cfg["bos_token_id"]),
            eos_token_id=eos_id,
            pad_token_id=raw_cfg.get("pad_token_id"),
        )
        llama_cfg._attn_implementation = "eager"

        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        raw_tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tok_vocab = raw_tok.get_vocab_size()

        index_path = directory / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(weight_map.values()))
        else:
            shard_names = ["model.safetensors"]
        state_dict = {}
        for shard_name in shard_names:
            shard_path = directory / shard_name
            assert shard_path.parent == directory and shard_path.is_file(), shard_name
            state_dict.update(load_safetensors(str(shard_path), device="cpu"))

        model = LlamaForCausalLM(llama_cfg).to(dtype=torch.bfloat16)
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        state_dict = None
        model = model.to("cuda").eval()

        results: list[tuple[list[int], str, list[int]]] = []
        with torch.inference_mode():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                prompt_ids = inputs.input_ids[0].tolist()
                assert prompt_ids == raw_tok.encode(prompt, add_special_tokens=True).ids

                caches = [DynamicCache(config=llama_cfg) for _ in range(num_loops)]
                cur_ids = inputs.input_ids
                ids: list[int] = []
                for _ in range(count):
                    hidden = model.model.embed_tokens(cur_ids)
                    past_seen = caches[0].get_seq_length()
                    cache_position = torch.arange(hidden.shape[1], device=hidden.device) + past_seen
                    position_ids = cache_position.unsqueeze(0)
                    causal_mask = create_causal_mask(
                        config=llama_cfg,
                        inputs_embeds=hidden,
                        attention_mask=None,
                        cache_position=cache_position,
                        past_key_values=caches[0],
                        position_ids=position_ids,
                    )
                    position_embeddings = model.model.rotary_emb(hidden, position_ids=position_ids)
                    for loop_idx in range(num_loops):
                        for layer in model.model.layers:
                            hidden = layer(
                                hidden,
                                attention_mask=causal_mask,
                                position_embeddings=position_embeddings,
                                position_ids=position_ids,
                                past_key_values=caches[loop_idx],
                                use_cache=True,
                                cache_position=cache_position,
                            )
                        if not skip_loop_final_norm:
                            hidden = model.model.norm(hidden)
                    if skip_loop_final_norm:
                        hidden = model.model.norm(hidden)
                    logits = _mask_padding_logits(model.lm_head(hidden[:, -1, :]), tok_vocab)
                    next_id = int(torch.argmax(logits, dim=-1).item())
                    ids.append(next_id)
                    if next_id == eos_id:
                        break
                    cur_ids = torch.tensor([[next_id]], dtype=torch.long, device=hidden.device)

                text = tokenizer.decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                assert text == raw_tok.decode(ids, skip_special_tokens=True)
                results.append((ids, text, prompt_ids))
        return results, eos_id
    finally:
        del state_dict, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _check_real_tokenizer_parity(
    build_dir: Path,
    directory: Path,
    prompt: str,
    prompt_ids: list[int],
    long_prompt: str,
    long_prompt_ids: list[int],
    tmp_path: Path,
) -> None:
    from tokenizers import Tokenizer

    tok_bin = build_dir / "test_nanbeige_tokenizer"
    assert tok_bin.is_file(), f"Missing native test_nanbeige_tokenizer binary: {tok_bin}"
    cfg_raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    raw_tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok_vocab = raw_tok.get_vocab_size()
    model_vocab = int(cfg_raw["vocab_size"])
    bos_id = int(cfg_raw["bos_token_id"])
    padding_probes = [[tok_vocab], [model_vocab - 1]] if model_vocab > tok_vocab else []
    cases = {
        "vocab_size": model_vocab,
        "bos_token_id": bos_id,
        "encode": [
            prompt,
            long_prompt,
            "Café and 中文 🚀",
            "foo<think>bar</think>baz",
            "a<|im_end|>b",
        ],
        "decode": [[i] for i in range(tok_vocab)] + padding_probes,
    }
    cases_file = tmp_path / "real_tok_cases.json"
    cases_file.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    res = _run_json([str(tok_bin), "--bridge", str(directory / "tokenizer.json"), str(cases_file)])
    assert res["encode"][0]["with_special"] == prompt_ids
    assert res["encode"][1]["with_special"] == long_prompt_ids
    for text, got in zip(cases["encode"], res["encode"], strict=True):
        assert got["with_special"] == raw_tok.encode(text, add_special_tokens=True).ids
        assert got["without_special"] == raw_tok.encode(text, add_special_tokens=False).ids
    expected_skip = raw_tok.decode_batch(cases["decode"], skip_special_tokens=True)
    expected_keep = raw_tok.decode_batch(cases["decode"], skip_special_tokens=False)
    for got, exp_skip, exp_keep in zip(res["decode"], expected_skip, expected_keep, strict=True):
        assert got["skip"] == exp_skip
        assert got["keep"] == exp_keep


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    case = CASE

    import numpy as np
    import torch

    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Nanbeige E2E requires CUDA"

    build_dir = _native_dir()
    runtime_raw = os.environ.get("TRTMC_RUNTIME_ROOT")
    assert runtime_raw, "selected Nanbeige E2E requires TRTMC_RUNTIME_ROOT"
    runtime = Path(runtime_raw).resolve()
    assert runtime.is_dir()
    assert (runtime / "libtrtmc_model_nanbeige.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer_cpp = (build_dir / "test_nanbeige_sdk_cpp").resolve()
    consumer_c = (build_dir / "test_nanbeige_sdk_c").resolve()
    cli_binary = _cli_binary(build_dir)
    assert consumer_cpp.is_file(), f"Build test_nanbeige_sdk_cpp target: {consumer_cpp}"
    assert consumer_c.is_file(), f"Build test_nanbeige_sdk_c target: {consumer_c}"
    assert cli_binary.is_file(), f"Build trtmc CLI target: {cli_binary}"

    with evidence_stage("checkpoint"):
        directory = _resolve_checkpoint()
    assert resolve_family(load_model_metadata(directory))[0] == "nanbeige"
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})

    from families.nanbeige.config import PREFILL_CHUNK

    prompt_path = ROOT / "data" / case["input_fixture"]
    fixture = json.loads(prompt_path.read_text(encoding="utf-8"))
    prompt = fixture["prompt"]
    long_prompt = fixture["long_prompt"]
    expected_answer = fixture["expected_answer"]

    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )

    with evidence_stage("reference"):
        (
            (
                (reference_ids, reference_text, prompt_ids),
                (long_ref_ids, long_ref_text, long_prompt_ids),
            ),
            eos_id,
        ) = _reference(directory, [prompt, long_prompt], case["max_new_tokens"])
        assert len(long_prompt_ids) > PREFILL_CHUNK, (
            f"long_prompt must exceed PREFILL_CHUNK ({PREFILL_CHUNK}), got {len(long_prompt_ids)}"
        )
        _check_real_tokenizer_parity(
            build_dir, directory, prompt, prompt_ids, long_prompt, long_prompt_ids, tmp_path
        )

    token_file = tmp_path / "prompt_ids.bin"
    np.asarray(prompt_ids, dtype=np.int32).tofile(token_file)
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": prompt_path,
            "prompt_token_ids": prompt_ids,
            "long_prompt": long_prompt,
            "long_prompt_token_ids": long_prompt_ids,
            "long_prompt_token_count": len(long_prompt_ids),
        },
    )

    max_new = str(case["max_new_tokens"])
    with evidence_stage("runtime"):
        cpp_cmd = [
            str(consumer_cpp),
            str(bundle),
            str(runtime),
            "text",
            prompt,
            f"max_new_tokens={max_new}",
        ]
        native_cpp = _run_json(cpp_cmd)
        record_evidence("commands", {"argv": cpp_cmd})

        c_cmd = [
            str(consumer_c),
            str(bundle),
            str(runtime),
            "text",
            prompt,
            f"max_new_tokens={max_new}",
        ]
        native_c = _run_json(c_cmd)
        record_evidence("commands", {"argv": c_cmd})

        c_tok_cmd = [
            str(consumer_c),
            str(bundle),
            str(runtime),
            "tokens",
            str(token_file),
            f"max_new_tokens={max_new}",
        ]
        native_c_tokens = _run_json(c_tok_cmd)
        record_evidence("commands", {"argv": c_tok_cmd})

        cpp_long_cmd = [
            str(consumer_cpp),
            str(bundle),
            str(runtime),
            "text",
            long_prompt,
            f"max_new_tokens={max_new}",
        ]
        native_cpp_long = _run_json(cpp_long_cmd)
        record_evidence("commands", {"argv": cpp_long_cmd})

        cli_cmd = [
            str(cli_binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            prompt,
            "--max-new-tokens",
            max_new,
        ]
        native_cli = _run_json(cli_cmd)
        record_evidence("commands", {"argv": cli_cmd})

        cpp_lim1_cmd = [
            str(consumer_cpp),
            str(bundle),
            str(runtime),
            "text",
            prompt,
            "max_new_tokens=1",
        ]
        native_cpp_lim1 = _run_json(cpp_lim1_cmd)
        record_evidence("commands", {"argv": cpp_lim1_cmd})

        c_lim1_cmd = [
            str(consumer_c),
            str(bundle),
            str(runtime),
            "text",
            prompt,
            "max_new_tokens=1",
        ]
        native_c_lim1 = _run_json(c_lim1_cmd)
        record_evidence("commands", {"argv": c_lim1_cmd})

        c_tok_lim1_cmd = [
            str(consumer_c),
            str(bundle),
            str(runtime),
            "tokens",
            str(token_file),
            "max_new_tokens=1",
        ]
        native_c_tokens_lim1 = _run_json(c_tok_lim1_cmd)
        record_evidence("commands", {"argv": c_tok_lim1_cmd})

        cli_lim1_cmd = [
            str(cli_binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            prompt,
            "--max-new-tokens",
            "1",
        ]
        native_cli_lim1 = _run_json(cli_lim1_cmd)
        record_evidence("commands", {"argv": cli_lim1_cmd})

    native_ids = native_cpp["token_ids"]
    native_text = native_cpp["text"]
    record_evidence("native", native_cpp)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "text": reference_text,
            "token_ids": reference_ids,
        },
    )
    record_evidence(
        "thresholds",
        {"token_ids": "exact", "text": "exact", "expected_answer": expected_answer},
    )

    native_cpp_path = tmp_path / "native_cpp.json"
    native_c_path = tmp_path / "native_c_text.json"
    native_c_tok_path = tmp_path / "native_c_tokens.json"
    native_cpp_long_path = tmp_path / "native_cpp_long.json"
    native_cli_path = tmp_path / "native_cli.json"
    reference_path = tmp_path / "reference.json"
    reference_long_path = tmp_path / "reference_long.json"
    native_cpp_path.write_text(json.dumps(native_cpp, ensure_ascii=False), encoding="utf-8")
    native_c_path.write_text(json.dumps(native_c, ensure_ascii=False), encoding="utf-8")
    native_c_tok_path.write_text(json.dumps(native_c_tokens, ensure_ascii=False), encoding="utf-8")
    native_cli_path.write_text(json.dumps(native_cli, ensure_ascii=False), encoding="utf-8")
    native_cpp_long_path.write_text(
        json.dumps(
            {
                **native_cpp_long,
                "prompt": long_prompt,
                "prompt_token_ids": long_prompt_ids,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    reference_long_path.write_text(
        json.dumps(
            {
                "prompt": long_prompt,
                "prompt_token_ids": long_prompt_ids,
                "token_ids": long_ref_ids,
                "text": long_ref_text,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    from tokenizers import Tokenizer as HfTokenizer

    raw_tok = HfTokenizer.from_file(str(directory / "tokenizer.json"))
    ref_first_ids = reference_ids[:1]
    ref_first_text = raw_tok.decode(ref_first_ids, skip_special_tokens=True)
    lim1_path = tmp_path / "native_limit1.json"
    ref_lim1_path = tmp_path / "reference_limit1.json"
    lim1_path.write_text(
        json.dumps(
            {
                "cpp_sdk": native_cpp_lim1,
                "c_sdk_text": native_c_lim1,
                "c_sdk_tokens": native_c_tokens_lim1,
                "cli": native_cli_lim1,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ref_lim1_path.write_text(
        json.dumps({"token_ids": ref_first_ids, "text": ref_first_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    norm_ref = _answer_before_eos(raw_tok, reference_ids, eos_id)
    norm_native = _answer_before_eos(raw_tok, native_ids, eos_id)
    norm_long_ref = _answer_before_eos(raw_tok, long_ref_ids, eos_id)
    norm_long_native = _answer_before_eos(raw_tok, native_cpp_long["token_ids"], eos_id)
    answer_matches = norm_ref == expected_answer and norm_native == expected_answer
    long_answer_matches = norm_long_ref == expected_answer and norm_long_native == expected_answer

    record_evidence(
        "reference_comparison",
        {
            "label": "C++ SDK greedy continuation (Nanbeige4.3-3B BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_cpp_path,
            "reference": reference_path,
            "checks": [
                {
                    "label": "Completion equals expected single-word answer",
                    "name": "answers_paris_exact",
                    "scope": "independent_reference",
                    "actual": int(answer_matches),
                    "operator": "==",
                    "expected": 1,
                    "passed": answer_matches,
                },
                {
                    "label": "Exact generated token IDs (C++ SDK)",
                    "name": "token_ids",
                    "scope": "independent_reference",
                    "actual": int(native_ids == reference_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_ids == reference_ids,
                },
                {
                    "label": "Exact decoded text (C++ SDK)",
                    "name": "text",
                    "scope": "independent_reference",
                    "actual": int(native_text == reference_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_text == reference_text,
                },
            ],
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "C SDK text-prefix greedy continuation (Nanbeige4.3-3B BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_c_path,
            "reference": reference_path,
            "checks": [
                {
                    "label": "C SDK matches reference token IDs",
                    "name": "c_sdk_token_ids",
                    "scope": "independent_reference",
                    "actual": int(native_c["token_ids"] == reference_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_c["token_ids"] == reference_ids,
                },
                {
                    "label": "C SDK matches reference decoded text",
                    "name": "c_sdk_text",
                    "scope": "independent_reference",
                    "actual": int(native_c["text"] == reference_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_c["text"] == reference_text,
                },
            ],
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "C SDK token-ID-prefix greedy continuation (Nanbeige4.3-3B BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_c_tok_path,
            "reference": reference_path,
            "checks": [
                {
                    "label": "C SDK token-ID prefix matches reference token IDs",
                    "name": "c_sdk_token_prefix_ids",
                    "scope": "independent_reference",
                    "actual": int(native_c_tokens["token_ids"] == reference_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_c_tokens["token_ids"] == reference_ids,
                },
                {
                    "label": "C SDK token-ID prefix matches reference decoded text",
                    "name": "c_sdk_token_prefix_text",
                    "scope": "independent_reference",
                    "actual": int(native_c_tokens["text"] == reference_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_c_tokens["text"] == reference_text,
                },
            ],
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Multi-chunk prefill (>64 tokens) greedy continuation (Nanbeige4.3-3B BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_cpp_long_path,
            "reference": reference_long_path,
            "checks": [
                {
                    "label": "Multi-chunk completion equals expected single-word answer",
                    "name": "long_answers_paris_exact",
                    "scope": "independent_reference",
                    "actual": int(long_answer_matches),
                    "operator": "==",
                    "expected": 1,
                    "passed": long_answer_matches,
                },
                {
                    "label": "Multi-chunk prefill matches reference token IDs",
                    "name": "long_token_ids",
                    "scope": "independent_reference",
                    "actual": int(native_cpp_long["token_ids"] == long_ref_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_cpp_long["token_ids"] == long_ref_ids,
                },
                {
                    "label": "Multi-chunk prefill matches reference decoded text",
                    "name": "long_text",
                    "scope": "independent_reference",
                    "actual": int(native_cpp_long["text"] == long_ref_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_cpp_long["text"] == long_ref_text,
                },
            ],
        },
    )

    record_evidence(
        "reference_comparison",
        {
            "label": "Native trtmc CLI greedy continuation (Nanbeige4.3-3B BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_cli_path,
            "reference": reference_path,
            "checks": [
                {
                    "label": "Native CLI matches reference token IDs",
                    "name": "cli_token_ids",
                    "scope": "independent_reference",
                    "actual": int(native_cli["token_ids"] == reference_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_cli["token_ids"] == reference_ids,
                },
                {
                    "label": "Native CLI matches reference decoded text",
                    "name": "cli_text",
                    "scope": "independent_reference",
                    "actual": int(native_cli["text"] == reference_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_cli["text"] == reference_text,
                },
            ],
        },
    )

    record_evidence(
        "reference_comparison",
        {
            "label": "Pre-EOS generation limit (max_new_tokens=1) across SDKs and CLI",
            "scope": "independent_reference",
            "enforced": True,
            "native": lim1_path,
            "reference": ref_lim1_path,
            "checks": [
                {
                    "label": "C++ SDK stops at max_new_tokens=1 before EOS",
                    "name": "cpp_sdk_limit1",
                    "scope": "independent_reference",
                    "actual": int(
                        native_cpp_lim1["token_ids"] == ref_first_ids
                        and native_cpp_lim1["text"] == ref_first_text
                    ),
                    "operator": "==",
                    "expected": 1,
                    "passed": (
                        native_cpp_lim1["token_ids"] == ref_first_ids
                        and native_cpp_lim1["text"] == ref_first_text
                    ),
                },
                {
                    "label": "C SDK text prefix stops at max_new_tokens=1 before EOS",
                    "name": "c_sdk_text_limit1",
                    "scope": "independent_reference",
                    "actual": int(
                        native_c_lim1["token_ids"] == ref_first_ids
                        and native_c_lim1["text"] == ref_first_text
                    ),
                    "operator": "==",
                    "expected": 1,
                    "passed": (
                        native_c_lim1["token_ids"] == ref_first_ids
                        and native_c_lim1["text"] == ref_first_text
                    ),
                },
                {
                    "label": "C SDK token-ID prefix stops at max_new_tokens=1 before EOS",
                    "name": "c_sdk_tokens_limit1",
                    "scope": "independent_reference",
                    "actual": int(
                        native_c_tokens_lim1["token_ids"] == ref_first_ids
                        and native_c_tokens_lim1["text"] == ref_first_text
                    ),
                    "operator": "==",
                    "expected": 1,
                    "passed": (
                        native_c_tokens_lim1["token_ids"] == ref_first_ids
                        and native_c_tokens_lim1["text"] == ref_first_text
                    ),
                },
                {
                    "label": "Native CLI stops at max_new_tokens=1 before EOS",
                    "name": "cli_limit1",
                    "scope": "independent_reference",
                    "actual": int(
                        native_cli_lim1["token_ids"] == ref_first_ids
                        and native_cli_lim1["text"] == ref_first_text
                    ),
                    "operator": "==",
                    "expected": 1,
                    "passed": (
                        native_cli_lim1["token_ids"] == ref_first_ids
                        and native_cli_lim1["text"] == ref_first_text
                    ),
                },
            ],
        },
    )

    with evidence_stage("comparison"):
        assert len(reference_ids) >= 2, (
            f"Expected at least 2 reference tokens so max_new_tokens=1 stops before EOS: {reference_ids}"
        )
        assert norm_ref == expected_answer, f"Unexpected reference answer: {reference_text!r}"
        assert norm_native == expected_answer, f"Unexpected native answer: {native_text!r}"
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert native_c["token_ids"] == reference_ids
        assert native_c["text"] == reference_text
        assert native_c_tokens["token_ids"] == reference_ids
        assert native_c_tokens["text"] == reference_text
        assert native_cli["token_ids"] == reference_ids
        assert native_cli["text"] == reference_text
        assert native_cpp_lim1["token_ids"] == ref_first_ids
        assert native_cpp_lim1["text"] == ref_first_text
        assert native_c_lim1["token_ids"] == ref_first_ids
        assert native_c_lim1["text"] == ref_first_text
        assert native_c_tokens_lim1["token_ids"] == ref_first_ids
        assert native_c_tokens_lim1["text"] == ref_first_text
        assert native_cli_lim1["token_ids"] == ref_first_ids
        assert native_cli_lim1["text"] == ref_first_text
        assert norm_long_ref == expected_answer, f"Unexpected long reference: {long_ref_text!r}"
        assert norm_long_native == expected_answer, (
            f"Unexpected long native: {native_cpp_long['text']!r}"
        )
        assert native_cpp_long["token_ids"] == long_ref_ids
        assert native_cpp_long["text"] == long_ref_text
