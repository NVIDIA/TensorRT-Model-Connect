# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint E2E for Qwen4-MoE: native BF16 bundle + C++ SDK vs independent PyTorch reference."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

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


def _collected_e2e_entries(items) -> tuple[list[tuple[str, set[str]]], set[str]]:
    """Collect (case_name, owner_tokens) and family directory names from pytest items only."""
    entries: list[tuple[str, set[str]]] = []
    family_dirs: set[str] = set()
    for item in items:
        if not (item.originalname.startswith("test_") and item.originalname.endswith("e2e")):
            continue
        if not hasattr(item, "callspec"):
            continue
        params = item.callspec.params
        cname = params.get("case_name")
        if not isinstance(cname, str):
            continue
        owners: set[str] = {cname}
        parts = Path(str(item.path)).parts
        if "families" in parts:
            fidx = len(parts) - 1 - parts[::-1].index("families")
            if fidx + 1 < len(parts):
                fam = parts[fidx + 1]
                owners.add(fam)
                family_dirs.add(fam)
        for key in ("case_name", "model", "family", "manifest", "name"):
            val = params.get(key)
            if isinstance(val, str):
                owners.add(val)
            elif isinstance(val, dict):
                for subkey in ("name", "model", "family"):
                    if isinstance(val.get(subkey), str):
                        owners.add(val[subkey])
        if cname in CASES:
            manifest, _ = CASES[cname]
            owners.update({FAMILY, manifest["name"]})
        entries.append((cname, owners))
    return entries, family_dirs


def _check_selection(request, case_name: str) -> None:
    config = request.config
    families = _list_option(config, "--e2e-model")
    names_file = config.getoption("--e2e-models-file", default=None)
    if names_file:
        families.update(
            line.strip()
            for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _list_option(config, "--e2e-testcase")
    entries, collected_family_dirs = _collected_e2e_entries(request.session.items)

    # Validate --e2e-testcase against all collected E2E items before any early skip so combined
    # selectors like --e2e-model=other --e2e-testcase=not-a-case fail instead of skipping silently.
    if cases:
        all_cases = {cname for cname, _ in entries}
        if cases - all_cases:
            pytest.fail(f"Requested testcases were not collected: {sorted(cases - all_cases)}")

    qwen4_tokens = {FAMILY, *MANIFESTS, *CASES}
    eligible = (
        set(CASES)
        if not families or FAMILY in families
        else {
            cname
            for cname, (m, _) in CASES.items()
            if cname in families or m["name"] in families
        }
    )
    if cases:
        eligible &= cases

    if not families and not cases:
        if os.environ.get("TRTMC_E2E") != "1":
            pytest.skip("Select a Qwen4-MoE E2E testcase explicitly or set TRTMC_E2E=1")
        return

    if eligible:
        if case_name not in eligible:
            pytest.skip("Another testcase was selected")
        return

    if families and cases:
        qwen4_selected = bool(families.intersection(qwen4_tokens))
        unresolved_model_tokens = families - qwen4_tokens - collected_family_dirs
        other_matched = any(
            other_case in cases
            and (
                bool(families & other_owners)
                or (not qwen4_selected and bool(unresolved_model_tokens))
            )
            for other_case, other_owners in entries
            if other_case not in CASES
        )
        if other_matched:
            pytest.skip("Another model family's testcase matched both selectors")
        pytest.fail("No collected E2E case matches both --e2e-model and --e2e-testcase selectors")

    if families and not families.intersection(qwen4_tokens):
        pytest.skip("Another model family was selected")
    if cases:
        pytest.skip("Another model family's testcase was selected")
    pytest.fail("No Qwen4-MoE E2E testcase matched the requested selection")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    repo_id = manifest["hf_id"]
    revision = manifest["hf_revision"]
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    return Path(snapshot_download(repo_id, revision=revision, local_files_only=offline))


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
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    _check_selection(request, case_name)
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
        ckpt = _checkpoint(manifest)

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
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

    image_path = ROOT / case["test_image"]
    assert image_path.is_file(), image_path
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        raw_rgb = tmp_path / "input.rgb"
        raw_rgb.write_bytes(rgb_arr.tobytes())
        img_h, img_w = rgb.height, rgb.width

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{runtime_root}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
    req_json = tmp_path / "request.json"
    out_json = tmp_path / "result.json"

    # Negative control: reject invalid sampling parameters before running inference.
    req_json.write_text(
        json.dumps({
            "mode": "images",
            "prompt": case["prompt"],
            "max_new_tokens": case["max_new_tokens"],
            "top_p": 0.0,
            "files": [{"path": str(raw_rgb), "height": img_h, "width": img_w}],
        }),
        encoding="utf-8",
    )
    rejected = subprocess.run(
        [str(runner), str(bundle), str(runtime_root), str(req_json), str(out_json)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert rejected.returncode == 1, rejected.stderr
    assert not out_json.exists()

    with evidence_stage("inference"):
        req_json.write_text(
            json.dumps({
                "mode": "images",
                "prompt": case["prompt"],
                "max_new_tokens": case["max_new_tokens"],
                "enable_thinking": False,
                "files": [{"path": str(raw_rgb), "height": img_h, "width": img_w}],
            }),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(runner), str(bundle), str(runtime_root), str(req_json), str(out_json)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        native_out = json.loads(out_json.read_text(encoding="utf-8"))

        # Also exercise text_continuation on the same built bundle.
        text_out_json = tmp_path / "text_result.json"
        req_json.write_text(
            json.dumps({
                "mode": "text",
                "prompt": case["text_prompt"],
                "max_new_tokens": case["text_max_new_tokens"],
                "use_chat_template": False,
            }),
            encoding="utf-8",
        )
        res_txt = subprocess.run(
            [str(runner), str(bundle), str(runtime_root), str(req_json), str(text_out_json)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res_txt.returncode == 0, res_txt.stderr
        native_text_out = json.loads(text_out_json.read_text(encoding="utf-8"))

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
                "label": "images_text_to_text and text_continuation vs PyTorch BF16 reference",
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
