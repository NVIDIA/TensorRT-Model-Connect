# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint through the native text-to-image Task and MOSSImagePipeline."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from families.moss_image.chat_template import QWEN3_5_CHAT_TEMPLATE
from families.moss_image.checkpoint import (
    TEXT_CHUNK_SIZE,
    TEXT_FULL_LAYERS,
    TEXT_GDN_CONV_DIM,
    TEXT_GDN_CONV_KERNEL,
    TEXT_GDN_HEAD_DIM,
    TEXT_GDN_VALUE_HEADS,
    TEXT_HEAD_DIM,
    TEXT_LINEAR_LAYERS,
    TEXT_NUM_KV_HEADS,
    TEXT_ROPE_PARAMETERS,
    TEXT_ROTARY_DIM,
    TEXT_WIDTH,
    validate_snapshot,
)
from families.moss_image.tests.reference import LATENT_SHAPE, generate
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "moss_image"
TEST_ROOT = Path(__file__).parent
ELSEWHERE = "moss-image-other-family"
# BF16 diffusion floor separating faithful native trajectories from broken guidance/VAE runs;
# a quantized case sets its own ``min_psnr_db``.
DEFAULT_MIN_PSNR = 22.0


def _case_index() -> dict[str, dict]:
    result = {}
    for path in sorted((TEST_ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY and len(manifest["testcases"]) == 1
        assert manifest["testcases"][0]["name"] == manifest["name"] == path.stem
        result[manifest["name"]] = manifest
    return result


CASES = _case_index()


def _names(values):
    return {item.strip() for raw in values for item in raw.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config.getoption("--e2e-model") or [])
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        lines = Path(model_file).read_text(encoding="utf-8").splitlines()
        models.update(
            line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _names(config.getoption("--e2e-testcase") or [])
    if not models and not cases:
        params = [
            pytest.param(name, marks=pytest.mark.skip(reason="select the MOSS-Image E2E case"))
            for name in CASES
        ]
    elif models and not models.intersection({FAMILY, *CASES}):
        params = []
    else:
        params = [
            name
            for name in CASES
            if (not cases or name in cases) and (not models or FAMILY in models or name in models)
        ]
        if not params:
            if models:
                raise pytest.UsageError("MOSS-Image selectors matched no case")
            params = [ELSEWHERE]
    metafunc.parametrize("case_name", params)


def _require_known_case(case_name, request):
    requested = _names(request.config.getoption("--e2e-testcase") or [])
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and re.fullmatch(r"test_.*e2e", item.originalname or "")
        } - {ELSEWHERE}
        missing = requested - collected
        if missing:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _check_tokenizer(binary: Path, tokenizer_dir: Path, tmp_path: Path, prompt: str) -> None:
    from transformers import AutoTokenizer

    ref_tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir, local_files_only=True, trust_remote_code=False
    )
    prompts = (
        "",
        prompt,
        "red\nblue",
        "first line\nsecond line\nthird line",
        "café, naïve! 東京",
        "multiple  spaces and\ttabs",
        "Don't can't WE'RE it'll",
        "1234567890 !@#$%^&*()",
        "  leading and trailing spaces  ",
        "word " * 600,
        "e\u0301 combined NFC",
    )
    captured_native = []
    captured_reference = []
    for limit in (16, 64, 512):
        completed = subprocess.run(
            [str(binary), str(tokenizer_dir / "tokenizer.json"), str(limit)],
            input=json.dumps(list(prompts)),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        actual_ids = json.loads(completed.stdout)
        assert isinstance(actual_ids, list) and len(actual_ids) == len(prompts)
        reference_ids = []
        for text in prompts:
            formatted = ref_tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                chat_template=QWEN3_5_CHAT_TEMPLATE,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            encoded = ref_tokenizer(
                formatted,
                truncation=True,
                max_length=limit,
                add_special_tokens=False,
            ).input_ids
            reference_ids.append(encoded)
        captured_native.append(dict(limit=limit, prompts=prompts, ids=actual_ids))
        captured_reference.append(dict(limit=limit, prompts=prompts, ids=reference_ids))

    actual_path = tmp_path / "native-tokenizer.json"
    reference_path = tmp_path / "reference-tokenizer.json"
    actual_path.write_text(json.dumps(captured_native), encoding="utf-8")
    reference_path.write_text(json.dumps(captured_reference), encoding="utf-8")
    matched = sum(a == b for a, b in zip(captured_native, captured_reference, strict=True))
    record_evidence(
        "reference_comparison",
        {
            "label": "Qwen3.5 chat prompt tokenizer",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_ids",
                    "label": "Prompt batches with identical token IDs",
                    "scope": "independent_reference",
                    "actual": matched,
                    "operator": "==",
                    "expected": len(captured_reference),
                    "passed": matched == len(captured_reference),
                },
            ],
        },
    )
    assert captured_native == captured_reference


def _read_bundle_section(bundle_path: Path, name: str) -> bytes:
    with bundle_path.open("rb") as handle:
        magic = handle.read(len(BUNDLE_MAGIC))
        assert magic == BUNDLE_MAGIC
        (header_size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_size).decode("utf-8"))
        entry = header["sections"][name]
        handle.seek(len(BUNDLE_MAGIC) + 8 + header_size + entry["offset"])
        return handle.read(entry["length"])


def _run_chunked_text_encoder_plan(plan_bytes: bytes, token_ids: list[int]) -> np.ndarray:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    context = engine.create_execution_context()
    stream = torch.cuda.current_stream()

    kv_width = TEXT_NUM_KV_HEADS * TEXT_HEAD_DIM
    inv_freq = 1.0 / (
        float(TEXT_ROPE_PARAMETERS["rope_theta"])
        ** (np.arange(0, TEXT_ROTARY_DIM, 2, dtype=np.float64) / float(TEXT_ROTARY_DIM))
    )

    conv_state = [
        np.zeros((TEXT_GDN_CONV_DIM, TEXT_GDN_CONV_KERNEL), dtype=np.float32)
        for _ in range(TEXT_LINEAR_LAYERS)
    ]
    ssm_state = [
        np.zeros((TEXT_GDN_VALUE_HEADS, TEXT_GDN_HEAD_DIM, TEXT_GDN_HEAD_DIM), dtype=np.float32)
        for _ in range(TEXT_LINEAR_LAYERS)
    ]
    cache_k = [np.zeros((0, kv_width), dtype=np.float32) for _ in range(TEXT_FULL_LAYERS)]
    cache_v = [np.zeros((0, kv_width), dtype=np.float32) for _ in range(TEXT_FULL_LAYERS)]
    dummy_kv = np.zeros((1, kv_width), dtype=np.float32)
    chunks = []

    for offset in range(0, len(token_ids), TEXT_CHUNK_SIZE):
        chunk_ids = np.asarray(token_ids[offset : offset + TEXT_CHUNK_SIZE], dtype=np.int32)
        chunk = len(chunk_ids)
        past_is_dummy = offset == 0
        past_len = 1 if past_is_dummy else offset
        kv_total = past_len + chunk

        pos = np.arange(offset, offset + chunk, dtype=np.float64)[:, None] * inv_freq[None, :]
        cos_half = np.cos(pos).astype(np.float32)
        sin_half = np.sin(pos).astype(np.float32)
        mask = np.zeros((chunk, kv_total), dtype=np.float32)
        if past_is_dummy:
            mask[:, 0] = -1.0e9
        for r in range(chunk):
            mask[r, past_len + r + 1 :] = -1.0e9

        feeds = {
            "input_ids": chunk_ids,
            "cos_half": cos_half,
            "sin_half": sin_half,
            "attention_mask": mask,
        }
        for j in range(TEXT_LINEAR_LAYERS):
            feeds[f"conv_state_{j}"] = conv_state[j]
            feeds[f"ssm_state_{j}"] = ssm_state[j]
        for k in range(TEXT_FULL_LAYERS):
            feeds[f"cache_k_{k}"] = dummy_kv if past_is_dummy else cache_k[k]
            feeds[f"cache_v_{k}"] = dummy_kv if past_is_dummy else cache_v[k]

        device_bufs = {}
        for name, arr in feeds.items():
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
            device_bufs[name] = tensor
            if -1 in tuple(engine.get_tensor_shape(name)):
                assert context.set_input_shape(name, tuple(arr.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())

        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(context.get_tensor_shape(name))
                assert all(dim >= 0 for dim in shape), f"unresolved output shape {name}: {shape}"
                buf = torch.empty(shape, dtype=torch.float32, device="cuda")
                device_bufs[name] = buf
                assert context.set_tensor_address(name, buf.data_ptr())
                outputs[name] = buf

        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        chunks.append(outputs["hidden_states"].cpu().numpy())
        for j in range(TEXT_LINEAR_LAYERS):
            conv_state[j] = outputs[f"present_conv_{j}"].cpu().numpy()
            ssm_state[j] = outputs[f"present_ssm_{j}"].cpu().numpy()
        for k in range(TEXT_FULL_LAYERS):
            pk = outputs[f"present_k_{k}"].cpu().numpy()
            pv = outputs[f"present_v_{k}"].cpu().numpy()
            cache_k[k] = pk if past_is_dummy else np.concatenate((cache_k[k], pk), axis=0)
            cache_v[k] = pv if past_is_dummy else np.concatenate((cache_v[k], pv), axis=0)

    return np.concatenate(chunks, axis=0)


def _check_text_encoder_chunks(
    bundle_path: Path,
    encoder_token_batches: dict[int, list[int]],
    encoder_refs: dict[int, np.ndarray],
    tmp_path: Path,
) -> None:
    plan_bytes = _read_bundle_section(bundle_path, "text_encoder.plan")
    native_summary = {}
    ref_summary = {}
    actuals: dict[int, np.ndarray] = {}
    min_pre_cos = 1.0
    boundary_cos = 1.0
    long_post_min_cos = 1.0
    long_post_global_cos = 1.0
    for seq_len, token_ids in encoder_token_batches.items():
        actual = _run_chunked_text_encoder_plan(plan_bytes, token_ids)
        actuals[seq_len] = actual
        expected = encoder_refs[seq_len]
        assert actual.shape == expected.shape == (seq_len, TEXT_WIDTH)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        a64 = actual.astype(np.float64)
        e64 = expected.astype(np.float64)
        dot = np.sum(a64 * e64, axis=-1)
        denom = np.linalg.norm(a64, axis=-1) * np.linalg.norm(e64, axis=-1)
        row_cos = dot / np.maximum(denom, 1e-12)
        pre_cos = float(row_cos[: min(seq_len, TEXT_CHUNK_SIZE)].min())
        min_pre_cos = min(min_pre_cos, pre_cos)
        entry: dict[str, object] = {"shape": list(actual.shape), "pre_boundary_min_cos": pre_cos}
        if seq_len > TEXT_CHUNK_SIZE:
            post_rows = row_cos[TEXT_CHUNK_SIZE:]
            post_a = a64[TEXT_CHUNK_SIZE:]
            post_e = e64[TEXT_CHUNK_SIZE:]
            post_global = float(
                np.sum(post_a * post_e)
                / max(float(np.linalg.norm(post_a) * np.linalg.norm(post_e)), 1e-12)
            )
            post_min = float(post_rows.min())
            entry["post_boundary_first_cos"] = float(post_rows[0])
            entry["post_boundary_min_cos"] = post_min
            entry["post_boundary_global_cos"] = post_global
            boundary_cos = min(boundary_cos, float(post_rows[0]))
            long_post_min_cos = min(long_post_min_cos, post_min)
            long_post_global_cos = min(long_post_global_cos, post_global)
        native_summary[str(seq_len)] = entry
        ref_summary[str(seq_len)] = {"shape": list(expected.shape)}

    prefix_exact = np.array_equal(actuals[64], actuals[65][:64]) and np.array_equal(
        actuals[64], actuals[512][:64]
    )
    native_path = tmp_path / "native-text-encoder-chunks.json"
    ref_path = tmp_path / "reference-text-encoder-chunks.json"
    native_path.write_text(json.dumps(native_summary, indent=2), encoding="utf-8")
    ref_path.write_text(json.dumps(ref_summary, indent=2), encoding="utf-8")
    min_cos_bound = 0.99
    record_evidence(
        "reference_comparison",
        {
            "label": "Qwen3.5 text encoder chunked parity (64, 65, 512 tokens)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": ref_path,
            "checks": [
                {
                    "name": "pre_boundary_min_cos",
                    "label": "Min row cosine similarity before 64-token boundary",
                    "scope": "independent_reference",
                    "actual": min_pre_cos,
                    "operator": ">=",
                    "expected": min_cos_bound,
                    "passed": min_pre_cos >= min_cos_bound,
                },
                {
                    "name": "boundary_handoff_cos",
                    "label": "Row cosine similarity at 64->65 chunk handoff token",
                    "scope": "independent_reference",
                    "actual": boundary_cos,
                    "operator": ">=",
                    "expected": min_cos_bound,
                    "passed": boundary_cos >= min_cos_bound,
                },
                {
                    "name": "post_boundary_min_cos",
                    "label": "Min row cosine similarity after 64-token handoff (65 & 512)",
                    "scope": "independent_reference",
                    "actual": long_post_min_cos,
                    "operator": ">=",
                    "expected": min_cos_bound,
                    "passed": long_post_min_cos >= min_cos_bound,
                },
                {
                    "name": "post_boundary_global_cos",
                    "label": "Global matrix cosine similarity after 64-token handoff (65 & 512)",
                    "scope": "independent_reference",
                    "actual": long_post_global_cos,
                    "operator": ">=",
                    "expected": min_cos_bound,
                    "passed": long_post_global_cos >= min_cos_bound,
                },
                {
                    "name": "prefix_causality_exact",
                    "label": "Chunk-0 output bit-identical across 64, 65, and 512 token runs",
                    "scope": "contract",
                    "actual": int(prefix_exact),
                    "operator": "==",
                    "expected": 1,
                    "passed": prefix_exact,
                },
            ],
        },
    )
    assert prefix_exact
    assert min_pre_cos >= min_cos_bound
    assert boundary_cos >= min_cos_bound
    assert long_post_min_cos >= min_cos_bound
    assert long_post_global_cos >= min_cos_bound


def _bytecode_state(root: Path) -> dict[Path, tuple[int, int]]:
    state: dict[Path, tuple[int, int]] = {}
    for entry in root.rglob("*"):
        if entry.name == "__pycache__" or entry.suffix == ".pyc":
            stat = entry.stat()
            state[entry] = (stat.st_mtime_ns, stat.st_size)
    return state


def _loaded_modules_under(root: Path) -> list[str]:
    unresolved_root = root.absolute()
    resolved_root = root.resolve()
    loaded: list[str] = []
    for name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        mod_path = Path(mod_file)
        try:
            if mod_path.absolute().is_relative_to(
                unresolved_root
            ) or mod_path.resolve().is_relative_to(resolved_root):
                loaded.append(name)
        except OSError:
            continue
    return loaded


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="bf16")
@covers_variant(precision="bf16", quantization="fp8")
def test_e2e(case_name, tmp_path, request):
    _require_known_case(case_name, request)

    from huggingface_hub import snapshot_download

    manifest = CASES[case_name]
    case = manifest["testcases"][0]
    model_dir = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    initial_bytecode = _bytecode_state(model_dir)
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    validate_snapshot(model_dir)
    _check_tokenizer(
        native_dir / "test_moss_image_tokenizer", model_dir / "tokenizer", tmp_path, case["prompt"]
    )

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )

    initial_path = tmp_path / "initial_latents.f32"
    np.random.default_rng(case["seed"]).standard_normal(LATENT_SHAPE, dtype=np.float32).astype(
        "<f4"
    ).tofile(initial_path)
    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "seed": case["seed"],
            "num_steps": case["num_inference_steps"],
            "guidance_scale": case["guidance_scale"],
            "initial_latents": initial_path,
        },
    )
    native = tmp_path / "native.png"
    command = [
        str(binary),
        "generate-image",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        case["prompt"],
        "--num-steps",
        str(case["num_inference_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
        "--seed",
        str(case["seed"]),
        "--initial-latents-raw",
        str(initial_path),
        "--output",
        str(native),
    ]
    if case["negative_prompt"]:
        command.extend(("--negative-prompt", case["negative_prompt"]))
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    record_evidence(
        "native", {"image": native, "argv": command, "stderr": completed.stderr[-4000:]}
    )
    assert completed.returncode == 0, completed.stderr[-4000:]

    reference = tmp_path / "reference.png"
    initial = np.fromfile(initial_path, dtype="<f4").reshape(LATENT_SHAPE)
    long_prompt = (
        "An architectural twilight photograph looking down a terraced cliffside village along "
        "the Amalfi coast after a brief Mediterranean shower. In the immediate foreground, "
        "rain-slicked basalt flagstones reflect the warm amber spill from a wrought-iron bakery "
        "sign while terracotta planters overflow with rosemary, dwarf lemon trees, and trailing "
        "bougainvillea. A weathered wooden workbench sits beneath a striped linen awning, "
        "holding ceramic bowls of green olives, a brass balance scale, folded newspaper bundles, "
        "and two stoneware pitchers glazed in cobalt and ochre. Beyond the low limestone "
        "parapet, narrow staircases wind past stucco facades painted in faded apricot, chalk "
        "white, and dusty rose, their shuttered casements framed by carved travertine lintels "
        "and laundry lines swaying gently in the sea breeze. Halfway down the slope, a baroque "
        "bell tower tiled in yellow and emerald majolica rises beside an octagonal fountain "
        "where bronze dolphins spout thin arcs of water into a mossy basin. Small wooden "
        "fishing skiffs painted crimson and turquoise rest along a curved pebble cove, flanked "
        "by stacked lobster traps, coiled hemp hawsers, and salt-bleached boathouse doors "
        "opening onto shadowed interiors. Out over the Tyrrhenian Sea, a solitary lateen-rigged "
        "sailboat crosses a band of silver swell while distant ferry lights blink near a "
        "volcanic headland half-veiled in sea mist. Above the jagged limestone ridges, towering "
        "cumulus clouds catch the last copper and violet rays of sunset, fading smoothly into "
        "deep indigo zenith skies speckled with the earliest evening stars. Shot on "
        "medium-format film with a thirty-five millimeter prime lens, crisp foreground "
        "micro-contrast, natural tonal roll-off in the highlights, subtle atmospheric "
        "perspective across every descending terrace, balanced dynamic range, and faithful "
        "color rendition throughout the shadowed alleyways. Along the eastern footpath, a stone "
        "arch bridges a dry creek bed lined with oleander shrubs, wild fennel, and stacked "
        "slate retaining walls patched with pale mortar. A stray tortoiseshell cat perches atop "
        "a sun-warmed mailbox watching swifts wheel around the chimney pots and clay roof "
        "tiles. Inside a corner printmaker studio with open French doors, copper etching "
        "plates, inked brayers, and drying sheets of cotton rag paper gleam under a "
        "green-shaded pendant lamp. Farther inland, terraced olive groves and stone threshing "
        "circles climb toward ruined watchtowers silhouetted against the cooling apricot "
        "horizon as twilight deepens across the harbor. Down at the stone pier, brass mooring "
        "bollards and salt-crusted timber pilings cast long reflections across the glassy "
        "harbor water while lanterns flicker inside hillside trattorias."
    )
    encoder_batches: dict[int, list[int]] = {}
    for seq_len in (64, 65, 512):
        tok_run = subprocess.run(
            [
                str(native_dir / "test_moss_image_tokenizer"),
                str(model_dir / "tokenizer" / "tokenizer.json"),
                str(seq_len),
            ],
            input=json.dumps([long_prompt]),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert tok_run.returncode == 0, tok_run.stderr[-4000:]
        parsed_ids = json.loads(tok_run.stdout)
        assert isinstance(parsed_ids, list) and len(parsed_ids) == 1
        ids = parsed_ids[0]
        assert len(ids) == seq_len
        encoder_batches[seq_len] = ids
    encoder_refs = generate(
        model_dir, case, initial, reference, encoder_token_batches=encoder_batches
    )
    assert _bytecode_state(model_dir) == initial_bytecode
    assert not _loaded_modules_under(model_dir)
    _check_text_encoder_chunks(bundle, encoder_batches, encoder_refs, tmp_path)
    record_evidence("reference", {"image": reference, "implementation": "MOSSImagePipeline"})

    with Image.open(native) as native_image, Image.open(reference) as reference_image:
        a = np.asarray(native_image, dtype=np.float64)
        b = np.asarray(reference_image, dtype=np.float64)
    assert a.shape == b.shape == (manifest["image_height"], manifest["image_width"], 3)

    # Per-channel spatial std rejects spatially uniform solid-color images (e.g., pure red).
    smallest_channel_std = min(
        min(float(a[..., c].std()), float(b[..., c].std())) for c in range(3)
    )
    min_channel_std = float(np.nextafter(5.0, np.inf))
    mse = float(np.mean((a - b) ** 2))
    psnr = float(10.0 * np.log10(255.0**2 / max(mse, 1e-12)))
    min_psnr = float(case.get("min_psnr_db", DEFAULT_MIN_PSNR))
    record_evidence(
        "reference_comparison",
        {
            "label": "Image from matched prompt, initial latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native,
            "reference": reference,
            "checks": [
                {
                    "name": "channel_std",
                    "label": "Smallest per-channel spatial RGB standard deviation",
                    "scope": "contract",
                    "actual": smallest_channel_std,
                    "operator": ">=",
                    "expected": min_channel_std,
                    "passed": smallest_channel_std >= min_channel_std,
                },
                {
                    "name": "psnr",
                    "label": "RGB PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": psnr,
                    "operator": ">=",
                    "expected": min_psnr,
                    "passed": psnr >= min_psnr,
                },
            ],
        },
    )
    assert smallest_channel_std >= min_channel_std
    assert psnr >= min_psnr, f"{case_name}: {psnr:.2f} dB < {min_psnr:.2f} dB"
