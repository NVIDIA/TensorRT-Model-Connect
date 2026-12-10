# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint E2E for Qwen4-MoE: backend-identified bundle + C++ SDK vs independent PyTorch reference."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "qwen4_moe"
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}


def _list_option(config, name: str) -> set[str]:
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in value.split(",")
        if item.strip()
    }


_UNMATCHED = "__qwen4_moe_unmatched__"


def _selected_filters(config) -> tuple[set[str], set[str]]:
    models = _list_option(config, "--e2e-model")
    names_file = config.getoption("--e2e-models-file", default=None)
    if names_file:
        models.update(
            line.strip()
            for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _list_option(config, "--e2e-testcase")
    return models, cases


def _has_other_runnable_e2e(items, models: set[str], cases: set[str]) -> bool:
    """Return True if another collected E2E test matches the active selectors (no sibling file reads)."""
    for item in items:
        if not (item.originalname.startswith("test_") and item.originalname.endswith("e2e")):
            continue
        if item.get_closest_marker("skip") is not None:
            continue
        if not hasattr(item, "callspec"):
            continue
        cname = item.callspec.params.get("case_name")
        if not isinstance(cname, str) or cname == _UNMATCHED or cname in CASES:
            continue
        # Always enforce --e2e-testcase even for siblings whose pytest_generate_tests unions flags.
        if cases and cname not in cases:
            continue
        if hasattr(getattr(item, "module", None), "pytest_generate_tests"):
            return True
        parts = Path(str(item.path)).parts
        owners = {cname}
        if "families" in parts:
            fidx = len(parts) - 1 - parts[::-1].index("families")
            if fidx + 1 < len(parts):
                owners.add(parts[fidx + 1])
        if not models or models.intersection(owners):
            return True
    return False


def pytest_generate_tests(metafunc) -> None:
    """Parametrize only Qwen4-MoE cases matching both --e2e-model and --e2e-testcase."""
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selected_filters(metafunc.config)
    enabled = bool(models or cases) or os.environ.get("TRTMC_E2E") == "1"
    names = [
        cname
        for cname in sorted(CASES)
        if (not models or models.intersection({FAMILY, CASES[cname][0]["name"], cname}))
        and (not cases or cname in cases)
    ]
    if not names and (models or cases):
        # Emit a sentinel instead of an empty parameter set (which pytest skips with exit 0)
        # so explicit selectors matching zero E2E cases across the session still fail.
        metafunc.parametrize("case_name", [pytest.param(_UNMATCHED, id="unmatched-selector")])
        return
    metafunc.parametrize(
        "case_name",
        [
            cname
            if enabled
            else pytest.param(
                cname,
                marks=pytest.mark.skip(
                    reason="Select a Qwen4-MoE E2E testcase explicitly or set TRTMC_E2E=1"
                ),
            )
            for cname in names
        ],
    )


def _checkpoint(repo_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    return Path(snapshot_download(repo_id, revision=revision, local_files_only=offline))


def _spec_options(manifest: dict, profile: dict) -> list[str]:
    if not profile:
        return []
    if "mtp_seq_len" in profile:
        return ["--mtp-seq-len", str(profile["mtp_seq_len"])]
    draft_id = profile["draft"]
    revisions = {dep["repo_id"]: dep["revision"] for dep in manifest["hf_dependencies"]}
    draft = _checkpoint(draft_id, revisions[draft_id])
    return ["--execution-variant", "dflash", "--companion", f"draft={draft}",
            "--spec-draft-top-k", str(profile["draft_top_k"]), "--spec-verify-tokens", str(profile["verify_nodes"])]


def _execution_backend(bundle: Path, sections: dict, profile: dict) -> str:
    """Classify the actual bundle; a successful fallback is not an Edge pass."""
    edge = "edge_llm.json" in sections
    assert edge != ("decoder_layout.json" in sections)
    requested_route = os.environ.get("TRTMC_QWEN4_EDGE_BUILDER")
    if not profile and not requested_route:
        return "edge" if edge else "native"
    name = "edge_llm.json" if edge else "decoder_layout.json"
    entry = sections[name]
    with bundle.open("rb") as f:
        f.seek(8)
        header_size = int.from_bytes(f.read(8), "little")
        assert 0 < entry["length"] < 1024 * 1024
        f.seek(16 + header_size + entry["offset"])
        config = json.loads(f.read(entry["length"]))
    if requested_route:
        assert edge and config.get("builder_route", "checkpoint") == requested_route
    if not profile:
        return "edge" if edge else "native"
    if "mtp_seq_len" in profile:
        assert config["mtp_seq_len"] == profile["mtp_seq_len"]
        if edge:
            assert config["execution_variant"] == "mtp"
    else:
        if edge:
            assert config["execution_variant"] == "dflash"
        actual = config if edge else config["dflash"]
        assert (actual["draft_top_k"], actual["verify_nodes"]) == (profile["draft_top_k"], profile["verify_nodes"])
    return "edge" if edge else "native"


def _verified_rounds(backend: str, stderr: str, profile: dict) -> int:
    if backend == "edge":
        marker = r"\[qwen4-edge\] verify_rounds=(\d+)"
    elif "mtp_seq_len" in profile:
        marker = r"\[qwen4-mtp\] rounds=(\d+) proposed=(\d+) accepted=(\d+)"
    else:
        marker = r"\[qwen4-dflash2\] rounds=(\d+) proposed=(\d+) accepted=(\d+) draft_top_k=(\d+)"
    m = re.search(marker, stderr)
    assert m, stderr
    rounds, *rest = map(int, m.groups())
    assert rounds > 0
    if rest:
        proposed, accepted, *top_k = rest
        assert proposed > 0 and 0 <= accepted <= proposed
        if top_k:
            assert top_k == [profile["draft_top_k"]]
    return rounds


def _encode_qwen4_chat_for_image(tokenizer_path: Path, cfg, prompt: str, num_image_tokens: int) -> tuple[list[int], list[tuple[int, int, int]], list[int], int]:
    from tokenizers import Tokenizer as HfTokenizer

    tok = HfTokenizer.from_file(str(tokenizer_path))

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    im_start = tok.token_to_id("<|im_start|>")
    im_end = tok.token_to_id("<|im_end|>")
    v_start = cfg.vision_start_token_id
    v_end = cfg.vision_end_token_id
    img_pad = cfg.image_token_id
    think_start = tok.token_to_id("<think>")
    think_end = tok.token_to_id("</think>")

    ids = (
        [im_start]
        + _enc("system\n")
        + _enc("Reasoning effort is set to off.")
        + [im_end]
        + _enc("\n")
        + [im_start]
        + _enc("user\n")
        + [v_start]
        + [img_pad] * num_image_tokens
        + [v_end]
        + _enc(prompt)
        + [im_end]
        + _enc("\n")
        + [im_start]
        + _enc("assistant\n")
        + [think_start, think_end]
    )
    return ids, [], [], 0


def _build_mrope_positions(ids: list[int], img_pad: int, grid_thw: tuple[int, int, int], merge: int):
    h_m = grid_thw[1] // merge
    w_m = grid_thw[2] // merge
    positions: list[tuple[int, int, int]] = []
    media_mask: list[int] = []
    cur = 0
    i = 0
    while i < len(ids):
        if ids[i] == img_pad:
            for y in range(h_m):
                for x in range(w_m):
                    positions.append((cur, cur + y, cur + x))
                    media_mask.append(1)
            cur += max(h_m, w_m)
            i += h_m * w_m
        else:
            positions.append((cur, cur, cur))
            media_mask.append(0)
            cur += 1
            i += 1
    return positions, media_mask, cur


def _strip_eos(ids: list[int], eos_set: set[int]) -> list[int]:
    for idx, tok in enumerate(ids):
        if tok in eos_set:
            return ids[:idx]
    return list(ids)


@covers_variant(precision="bf16")
@covers_variant(precision="fp16")
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    if case_name == _UNMATCHED:
        models, cases = _selected_filters(request.config)
        if _has_other_runnable_e2e(request.session.items, models, cases):
            pytest.skip("Another model family's E2E testcase matched the requested selection")
        pytest.fail("No collected E2E testcase matched --e2e-model / --e2e-testcase selectors")
    manifest, case = CASES[case_name]
    assert manifest["family"] == FAMILY
    assert manifest["tensor_parallel_size"] == 1

    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime_root))
    trtmc_bin = Path(os.environ["TRTMC_BINARY"])
    runner = build_dir / "qwen4_moe_sdk_runner"
    assert trtmc_bin.is_file(), trtmc_bin
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file(), runtime_root
    assert runner.is_file(), f"Build qwen4_moe_sdk_runner: {runner}"

    with evidence_stage("checkpoint"):
        ckpt = _checkpoint(manifest["hf_id"], manifest["hf_revision"])

    profile = case.get("speculation", {})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        if manifest["precision"] == "fp16":
            command = [sys.executable, "-m", "tensorrt_model_connect", FAMILY, "build",
                       str(ckpt), "-o", str(bundle), "--task", manifest["task"],
                       "--precision", "fp16", "--max-sequence-length", str(manifest["max_sequence_length"])]
            if quantization := manifest.get("quantization"):
                command.extend(["--quantization", quantization])
            command.extend(_spec_options(manifest, profile))
            if route := os.environ.get("TRTMC_QWEN4_EDGE_BUILDER"):
                command.extend(["--edge-builder", route])
            if edge_python := os.environ.get("TRTMC_QWEN4_EDGE_BUILDER_PYTHON"):
                command.extend(["--edge-builder-python", edge_python])
            subprocess.run(command, check=True)
        else:
            build(
                BuildRequest(
                    model_dir=ckpt,
                    output_path=bundle,
                    family=manifest["family"],
                    task=manifest["task"],
                    backend="trt",
                    precision=manifest["precision"],
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )

    with evidence_stage("inspect"):
        info = json.loads(subprocess.check_output([str(trtmc_bin), "inspect", str(bundle)]))
        assert info["family"] == manifest["family"]
        assert info["task"] == manifest["task"]
        backend = _execution_backend(bundle, info["sections"], profile)
        record_evidence("execution", {"actual_backend": backend, "speculation": profile})

    image_path = ROOT / case["test_image"]
    assert image_path.is_file(), image_path
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        raw_rgb = tmp_path / "input.rgb"
        raw_rgb.write_bytes(rgb_arr.tobytes())
        img_h, img_w = rgb.height, rgb.width

    env = dict(os.environ)
    if profile:
        env["TRTMC_QWEN4_SPEC_STATS"] = "1"
    env["LD_LIBRARY_PATH"] = f"{runtime_root}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
    # Loading an Edge bundle materializes a checkpoint and engines. Reuse the model
    # across the invalid request, recovery on an image, and raw text continuation.
    image = {
        "mode": "images",
        "prompt": case["prompt"],
        "max_new_tokens": case["max_new_tokens"],
        "files": [{"path": str(raw_rgb), "height": img_h, "width": img_w}],
    }
    requests = [
        ("invalid", {**image, "top_p": 0.0}),
        ("image", {**image, "enable_thinking": False}),
        ("text", {"mode": "text", "prompt": case["text_prompt"],
                  "max_new_tokens": case["text_max_new_tokens"], "use_chat_template": False}),
    ]
    with evidence_stage("inference"):
        command = [str(runner), str(bundle), str(runtime_root)]
        outputs = []
        for label, payload in requests:
            inp = tmp_path / ("request.json" if label == "image" else f"{label}_request.json")
            out = tmp_path / ("result.json" if label == "image" else f"{label}_result.json")
            inp.write_text(json.dumps(payload), encoding="utf-8")
            command.extend([str(inp), str(out)])
            outputs.append(out)

        run = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
        # Only the first request may fail; loading errors must not satisfy the negative control.
        assert run.returncode == 1, run.stderr
        segments = re.split(r"(?m)^\[qwen4-sdk\] request=(\d+)\n", run.stderr)
        assert segments[1::2] == ["0", "1", "2"], run.stderr
        invalid_log, image_log, text_log = segments[2::2]
        for log, expected in ((invalid_log, "1"), (image_log, "0"), (text_log, "0")):
            assert re.findall(r"(?m)^\[qwen4-sdk\] status=(\d+)$", log) == [expected], log
        assert "top_p" in invalid_log and not outputs[0].exists(), invalid_log
        native_out, native_text_out = (json.loads(path.read_text()) for path in outputs[1:])
        if profile:
            record_evidence("verification_rounds", {
                "image": _verified_rounds(backend, image_log, profile),
                "text": _verified_rounds(backend, text_log, profile),
            })

    with evidence_stage("reference"):
        import torch
        from tokenizers import Tokenizer as HfTokenizer

        from families.qwen4_moe.tests.pytorch_reference import (
            Qwen4MoeReference,
            preprocess_frames_reference,
        )

        tok_path = ckpt / "tokenizer-compat" / "tokenizer.json"
        tok = HfTokenizer.from_file(str(tok_path))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with Qwen4MoeReference(ckpt, device=device) as ref:
            patches, grid = preprocess_frames_reference([rgb_arr], ref.cfg, video=False)
            vis_feats = ref.encode_visual(patches, grid)
            num_img_tokens = (grid[1] // ref.cfg.vision.spatial_merge_size) * (
                grid[2] // ref.cfg.vision.spatial_merge_size
            )
            prompt_ids, _, _, _ = _encode_qwen4_chat_for_image(
                tok_path, ref.cfg, case["prompt"], num_img_tokens
            )
            positions, media_mask, next_pos = _build_mrope_positions(
                prompt_ids, ref.cfg.image_token_id, grid, ref.cfg.vision.spatial_merge_size
            )
            reference_ids = ref.greedy_generate(
                prompt_ids,
                positions,
                next_pos,
                max_new_tokens=case["max_new_tokens"],
                media_mask=media_mask,
                media_features=vis_feats,
            )
            reference_text = tok.decode(reference_ids, skip_special_tokens=True)

            # Text continuation reference check.
            txt_prompt_ids = tok.encode(case["text_prompt"], add_special_tokens=False).ids
            txt_pos = [(i, i, i) for i in range(len(txt_prompt_ids))]
            ref_txt_ids = ref.greedy_generate(
                txt_prompt_ids, txt_pos, len(txt_prompt_ids), max_new_tokens=case["text_max_new_tokens"]
            )
            ref_txt_decoded = tok.decode(ref_txt_ids, skip_special_tokens=True)
            eos_set = set(ref.cfg.eos_token_ids)

    with evidence_stage("quality"):
        native_ids = native_out["token_ids"]
        native_text = native_out["text"]
        native_txt_ids = native_text_out["token_ids"]
        native_txt_decoded = native_text_out["text"]

        native_norm = native_text.strip().casefold()
        ref_norm = reference_text.strip().casefold()
        expected_norm = case["expected_answer"].strip().casefold()

        native_json = tmp_path / "native_evidence.json"
        ref_json = tmp_path / "reference_evidence.json"
        native_json.write_text(
            json.dumps({"image_text": native_text, "image_token_ids": native_ids,
                        "text_output": native_txt_decoded, "text_token_ids": native_txt_ids}, indent=2),
            encoding="utf-8",
        )
        ref_json.write_text(
            json.dumps({"image_text": reference_text, "image_token_ids": reference_ids,
                        "text_output": ref_txt_decoded, "text_token_ids": ref_txt_ids}, indent=2),
            encoding="utf-8",
        )

        record_evidence(
            "inputs",
            {
                "prompt": case["prompt"],
                "image": image_path,
                "max_new_tokens": case["max_new_tokens"],
                "temperature": 0.0,
                "text_prompt": case["text_prompt"],
                "text_max_new_tokens": case["text_max_new_tokens"],
            },
        )
        record_evidence(
            "native",
            {
                "text": native_text,
                "token_ids": native_ids,
                "text_continuation_output": native_txt_decoded,
                "text_continuation_ids": native_txt_ids,
            },
        )
        record_evidence(
            "reference",
            {
                "reference_text": reference_text,
                "reference_ids": reference_ids,
                "reference_text_continuation": ref_txt_decoded,
                "reference_text_continuation_ids": ref_txt_ids,
            },
        )
        img_exact = _strip_eos(native_ids, eos_set) == _strip_eos(reference_ids, eos_set)
        txt_exact = _strip_eos(native_txt_ids, eos_set) == _strip_eos(ref_txt_ids, eos_set)
        record_evidence(
            "reference_comparison",
            {
                "label": ("images_text_to_text and text_continuation vs PyTorch mixed NVFP4 reference"
                          if manifest.get("quantization") == "nvfp4" else
                          "images_text_to_text and text_continuation vs PyTorch BF16 reference"),
                "scope": "independent_reference",
                "enforced": True,
                "native": native_json,
                "reference": ref_json,
                "checks": [
                    {
                        "name": "image_token_match",
                        "label": "Image VQA greedy token agreement",
                        "scope": "independent_reference",
                        "actual": 1.0 if img_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": img_exact,
                    },
                    {
                        "name": "text_token_match",
                        "label": "Text continuation greedy token agreement",
                        "scope": "independent_reference",
                        "actual": 1.0 if txt_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": txt_exact,
                    },
                ],
            },
        )

        assert native_norm == expected_norm, (native_text, case["expected_answer"])
        assert ref_norm == expected_norm, (reference_text, case["expected_answer"])
        assert native_ids == reference_ids, (native_ids, reference_ids, native_text, reference_text)
        assert native_txt_ids == ref_txt_ids, (native_txt_ids, ref_txt_ids, native_txt_decoded, ref_txt_decoded)
