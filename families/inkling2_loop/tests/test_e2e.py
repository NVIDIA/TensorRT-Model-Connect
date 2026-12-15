# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint E2E for Inkling2-Loop: native BF16 bundle + C++ SDK vs PyTorch reference."""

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
FAMILY = "inkling2_loop"
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}

_UNMATCHED = "__inkling2_loop_unmatched__"
_UNMATCHED_EXPLICIT = "__inkling2_loop_unmatched_explicit__"


def _list_option(config, name: str) -> set[str]:
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in value.split(",")
        if item.strip()
    }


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
    """Return True if another collected E2E test matches the active selectors."""
    for item in items:
        if not (item.originalname.startswith("test_") and item.originalname.endswith("e2e")):
            continue
        if item.get_closest_marker("skip") is not None:
            continue
        if not hasattr(item, "callspec"):
            continue
        cname = item.callspec.params.get("case_name")
        if (
            not isinstance(cname, str)
            or cname in {_UNMATCHED, _UNMATCHED_EXPLICIT}
            or cname in CASES
        ):
            continue
        if cases and cname not in cases:
            continue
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
    """Parametrize only Inkling2-Loop cases matching --e2e-model and --e2e-testcase."""
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selected_filters(metafunc.config)
    enabled = bool(models or cases) or os.environ.get("TRTMC_E2E") == "1"
    inkling_ids = {FAMILY, *MANIFESTS, *CASES}
    inkling_explicit = bool(models.intersection(inkling_ids))
    names = [
        cname
        for cname in sorted(CASES)
        if (not models or models.intersection({FAMILY, CASES[cname][0]["name"], cname}))
        and (not cases or cname in cases)
    ]
    if not names and (models or cases):
        sentinel = _UNMATCHED_EXPLICIT if inkling_explicit else _UNMATCHED
        metafunc.parametrize("case_name", [pytest.param(sentinel, id="unmatched-selector")])
        return
    metafunc.parametrize(
        "case_name",
        [
            cname
            if enabled
            else pytest.param(
                cname,
                marks=pytest.mark.skip(
                    reason="Select an Inkling2-Loop E2E testcase explicitly or set TRTMC_E2E=1"
                ),
            )
            for cname in names
        ],
    )


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo_id = manifest["hf_id"]
    revision = manifest["hf_revision"]
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    try:
        return Path(
            snapshot_download(repo_id, revision=revision, local_files_only=True, token=False)
        )
    except (LocalEntryNotFoundError, FileNotFoundError):
        if offline:
            raise
    return Path(snapshot_download(repo_id, revision=revision, local_files_only=False, token=False))


_ALLOWED_SUBPROCESS_ENV_KEYS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "TZ",
    "LC_ALL",
    "LANG",
)


def _build_native_subprocess_env(runtime_root: Path) -> dict[str, str]:
    """Build a minimal credential-free environment with sanitized absolute LD_LIBRARY_PATH."""
    env = {k: os.environ[k] for k in _ALLOWED_SUBPROCESS_ENV_KEYS if k in os.environ}
    lib_dirs: list[str] = [str(runtime_root.resolve(strict=True))]
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if not entry or not os.path.isabs(entry):
            continue
        if entry not in lib_dirs:
            lib_dirs.append(entry)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs)
    return env


def _validate_bundle_filename(bundle_name: object) -> str:
    if (
        type(bundle_name) is not str
        or not bundle_name
        or "/" in bundle_name
        or "\\" in bundle_name
        or "\x00" in bundle_name
        or Path(bundle_name).is_absolute()
        or Path(bundle_name).name != bundle_name
        or bundle_name in (".", "..")
    ):
        raise ValueError(f"Manifest bundle must be a plain filename, got {bundle_name!r}")
    return bundle_name


def _strip_eos(ids: list[int], eos_set: set[int]) -> list[int]:
    for idx, tok in enumerate(ids):
        if tok in eos_set:
            return ids[:idx]
    return list(ids)


def _extract_final_answer_ids(
    ids: list[int], special_ids: dict[str, int], eos_set: set[int]
) -> list[int]:
    """Return tokens from the final <|content_text|>...<|end_message|> block before the first EOS."""
    trimmed = _strip_eos(ids, eos_set)
    content_text = special_ids["content_text"]
    end_message = special_ids["end_message"]
    last_start = -1
    for idx, tok in enumerate(trimmed):
        if tok == content_text:
            last_start = idx + 1
    if last_start < 0:
        return trimmed
    for idx in range(last_start, len(trimmed)):
        if trimmed[idx] == end_message:
            return trimmed[last_start:idx]
    return trimmed[last_start:]


def _normalize_one_word(text: str) -> str:
    return " ".join(text.casefold().split())


@covers_variant(precision="bf16")
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    if case_name == _UNMATCHED_EXPLICIT:
        pytest.fail("Inkling2-Loop was explicitly selected, but no Inkling2-Loop testcase matched")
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
    runner = build_dir / "inkling2_loop_sdk_runner"
    assert trtmc_bin.is_file(), trtmc_bin
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file(), runtime_root
    assert runner.is_file(), f"Build inkling2_loop_sdk_runner: {runner}"

    with evidence_stage("checkpoint"):
        ckpt = _checkpoint(manifest)

    bundle = tmp_path / _validate_bundle_filename(manifest["bundle"])
    env = _build_native_subprocess_env(runtime_root)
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
        info = json.loads(
            subprocess.check_output([str(trtmc_bin), "inspect", str(bundle)], env=env)
        )
        assert info["family"] == manifest["family"]
        assert info["task"] == manifest["task"]

    image_path = ROOT / case["test_image"]
    assert image_path.is_file(), image_path
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        raw_rgb = tmp_path / "input.rgb"
        raw_rgb.write_bytes(rgb_arr.tobytes())
        # Save a lossless PNG so stb_image (used by `trtmc run --image`) decodes the exact same
        # RGB pixels as PIL (libjpeg-turbo), avoiding cross-decoder JPEG IDCT drift.
        cli_image_path = tmp_path / "input.png"
        rgb.save(cli_image_path)
        img_h, img_w = rgb.height, rgb.width

    req_json = tmp_path / "request.json"

    # Negative control: reject invalid sampling parameters before inference.
    req_json.write_text(
        json.dumps(
            {
                "mode": "images",
                "prompt": case["prompt"],
                "max_new_tokens": case["max_new_tokens"],
                "top_p": 0.0,
                "files": [{"path": str(raw_rgb), "height": img_h, "width": img_w}],
            }
        ),
        encoding="utf-8",
    )
    rejected = subprocess.run(
        [str(runner), str(bundle), str(runtime_root), str(req_json)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert rejected.returncode == 1, rejected.stderr
    assert "0 < top_p <= 1" in rejected.stderr, rejected.stderr
    assert rejected.stdout.strip() == ""

    with evidence_stage("inference"):
        req_json.write_text(
            json.dumps(
                {
                    "mode": "images",
                    "prompt": case["prompt"],
                    "max_new_tokens": case["max_new_tokens"],
                    "enable_thinking": False,
                    "files": [{"path": str(raw_rgb), "height": img_h, "width": img_w}],
                }
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(runner), str(bundle), str(runtime_root), str(req_json)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        native_out = json.loads(res.stdout)

        req_json.write_text(
            json.dumps(
                {
                    "mode": "text",
                    "prompt": case["text_prompt"],
                    "max_new_tokens": case["text_max_new_tokens"],
                    "use_chat_template": False,
                }
            ),
            encoding="utf-8",
        )
        res_txt = subprocess.run(
            [str(runner), str(bundle), str(runtime_root), str(req_json)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res_txt.returncode == 0, res_txt.stderr
        native_text_out = json.loads(res_txt.stdout)

        # Exercise the documented CLI `trtmc run --image` path (which feeds Float32 RGB in [0, 1]).
        cli_run = subprocess.run(
            [
                str(trtmc_bin),
                "run",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--image",
                str(cli_image_path),
                "--prompt",
                case["prompt"],
                "--set",
                f"max_new_tokens={case['max_new_tokens']}",
                "--set",
                "enable_thinking=false",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert cli_run.returncode == 0, cli_run.stderr
        cli_out = json.loads(cli_run.stdout)

    with evidence_stage("reference"):
        import torch
        from tokenizers import Tokenizer as HfTokenizer

        from families.inkling2_loop.model import validate_tokenizer_and_specials
        from families.inkling2_loop.tests.pytorch_reference import (
            Inkling2LoopReference,
            encode_inkling2_chat_reference,
            preprocess_image_reference,
        )

        tok_path = ckpt / "tokenizer.json"
        tok = HfTokenizer.from_file(str(tok_path))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with Inkling2LoopReference(ckpt, device=device) as ref:
            special_ids = validate_tokenizer_and_specials(tok_path, ref.cfg)
            patches, rows, cols = preprocess_image_reference(rgb_arr, ref.cfg)
            vis_feats = ref.encode_visual(patches, rows, cols)
            num_img_tokens = rows * cols
            prompt_ids = encode_inkling2_chat_reference(
                tok, special_ids, case["prompt"], num_img_tokens, effort_literal="0"
            )
            img_tok_id = special_ids["image_token"]
            media_mask = [1 if tid == img_tok_id else 0 for tid in prompt_ids]
            reference_ids = ref.greedy_generate(
                prompt_ids,
                max_new_tokens=case["max_new_tokens"],
                media_mask=media_mask,
                media_features=vis_feats,
            )
            reference_text = tok.decode(reference_ids, skip_special_tokens=True)

            txt_prompt_ids = tok.encode(case["text_prompt"], add_special_tokens=False).ids
            ref_txt_ids = ref.greedy_generate(
                txt_prompt_ids, max_new_tokens=case["text_max_new_tokens"]
            )
            ref_txt_decoded = tok.decode(ref_txt_ids, skip_special_tokens=True)
            eos_set = set(ref.cfg.text.eos_token_ids)

    with evidence_stage("quality"):
        native_ids = native_out["token_ids"]
        native_text = native_out["text"]
        native_txt_ids = native_text_out["token_ids"]
        native_txt_decoded = native_text_out["text"]

        native_image_ids = _strip_eos(native_ids, eos_set)
        native_text_ids = _strip_eos(native_txt_ids, eos_set)
        reference_text_ids = _strip_eos(ref_txt_ids, eos_set)

        native_answer_text = tok.decode(
            _extract_final_answer_ids(native_ids, special_ids, eos_set),
            skip_special_tokens=True,
        )
        ref_answer_text = tok.decode(
            _extract_final_answer_ids(reference_ids, special_ids, eos_set),
            skip_special_tokens=True,
        )
        native_ans_norm = _normalize_one_word(native_answer_text)
        ref_ans_norm = _normalize_one_word(ref_answer_text)
        expected_norm = _normalize_one_word(case["expected_answer"])
        native_sdk_text_norm = _normalize_one_word(native_text)
        native_answer_exact = (
            native_ans_norm == expected_norm
            and native_text == reference_text
            and native_sdk_text_norm.endswith(expected_norm)
        )
        ref_answer_exact = ref_ans_norm == expected_norm

        native_eos_img = [idx for idx, t in enumerate(native_ids) if t in eos_set]
        ref_eos_img = [idx for idx, t in enumerate(reference_ids) if t in eos_set]
        img_eos_ok = (not ref_eos_img and not native_eos_img) or (
            bool(ref_eos_img)
            and ref_eos_img == [len(reference_ids) - 1]
            and native_eos_img == [len(native_ids) - 1]
        )
        cli_ids = cli_out["token_ids"]
        cli_text = cli_out["text"]

        native_eos_txt = [idx for idx, t in enumerate(native_txt_ids) if t in eos_set]
        ref_eos_txt = [idx for idx, t in enumerate(ref_txt_ids) if t in eos_set]
        txt_eos_ok = (not ref_eos_txt and not native_eos_txt) or (
            bool(ref_eos_txt)
            and ref_eos_txt == [len(ref_txt_ids) - 1]
            and native_eos_txt == [len(native_txt_ids) - 1]
        )
        txt_budget_ok = (
            len(native_text_ids) > 0
            and len(reference_text_ids) > 0
            and len(native_txt_ids) <= case["text_max_new_tokens"]
            and txt_eos_ok
        )
        img_exact = len(native_image_ids) > 0 and img_eos_ok and native_ids == reference_ids
        cli_img_exact = len(cli_ids) > 0 and cli_ids == reference_ids and cli_text == reference_text
        txt_exact = (
            txt_budget_ok
            and native_txt_ids == ref_txt_ids
            and native_txt_decoded == ref_txt_decoded
        )

        native_json = tmp_path / "native_evidence.json"
        ref_json = tmp_path / "reference_evidence.json"
        native_json.write_text(
            json.dumps(
                {
                    "image_text": native_text,
                    "image_answer": native_answer_text,
                    "image_token_ids": native_ids,
                    "cli_image_text": cli_text,
                    "cli_image_token_ids": cli_ids,
                    "text_output": native_txt_decoded,
                    "text_token_ids": native_txt_ids,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        ref_json.write_text(
            json.dumps(
                {
                    "image_text": reference_text,
                    "image_answer": ref_answer_text,
                    "image_token_ids": reference_ids,
                    "text_output": ref_txt_decoded,
                    "text_token_ids": ref_txt_ids,
                },
                indent=2,
            ),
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
                "cli_text": cli_text,
                "cli_token_ids": cli_ids,
                "text_continuation_output": native_txt_decoded,
                "text_continuation_ids": native_txt_ids,
            },
        )
        record_evidence(
            "reference",
            {
                "text": reference_text,
                "reference_text": reference_text,
                "reference_ids": reference_ids,
                "reference_text_continuation": ref_txt_decoded,
                "reference_text_continuation_ids": ref_txt_ids,
            },
        )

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
                        "label": "Image VQA greedy token agreement (SDK)",
                        "scope": "independent_reference",
                        "actual": 1.0 if img_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": img_exact,
                    },
                    {
                        "name": "cli_image_parity",
                        "label": "Image VQA greedy token and text agreement (CLI Float32 RGB)",
                        "scope": "independent_reference",
                        "actual": 1.0 if cli_img_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": cli_img_exact,
                    },
                    {
                        "name": "native_answer_exact",
                        "label": "Native normalized one-word VQA answer match",
                        "scope": "independent_reference",
                        "actual": 1.0 if native_answer_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": native_answer_exact,
                    },
                    {
                        "name": "reference_answer_exact",
                        "label": "Reference normalized one-word VQA answer match",
                        "scope": "independent_reference",
                        "actual": 1.0 if ref_answer_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": ref_answer_exact,
                    },
                    {
                        "name": "text_token_match",
                        "label": "Text continuation non-empty token and decoded text agreement",
                        "scope": "independent_reference",
                        "actual": 1.0 if txt_exact else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": txt_exact,
                    },
                ],
            },
        )

        assert native_answer_exact, (native_answer_text, case["expected_answer"])
        assert ref_answer_exact, (ref_answer_text, case["expected_answer"])
        assert img_exact, (native_text, reference_text, native_ids, reference_ids)
        assert cli_img_exact, (cli_text, reference_text, cli_ids, reference_ids)
        assert txt_exact, (native_txt_decoded, ref_txt_decoded, native_txt_ids, ref_txt_ids)
