# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint E2E validation for NeoMME against Hugging Face Transformers."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BundleWriter
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "neomme"
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
_UNMATCHED = "__neomme_unmatched__"


def _csv_option(config, name: str) -> set[str]:
    raw_list = config.getoption(name, default=[]) or []
    if not raw_list:
        return set()
    parsed = {item.strip() for raw in raw_list for item in raw.split(",") if item.strip()}
    if not parsed:
        raise pytest.UsageError(f"{name} contains no usable selector values: {raw_list!r}")
    return parsed


def _selected_filters(config) -> tuple[set[str], set[str]]:
    models = _csv_option(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        from_file = {
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        if not from_file:
            raise pytest.UsageError(f"--e2e-models-file contains no model selectors: {models_file}")
        models.update(from_file)
    cases = _csv_option(config, "--e2e-testcase")
    return models, cases


def _select_case_names(config, env: dict[str, str] | None = None) -> tuple[bool, list[str]]:
    active_env = os.environ if env is None else env
    models, cases = _selected_filters(config)
    neomme_models = {FAMILY, *MANIFESTS.keys(), *CASES.keys()}
    bad_neomme_models = {m for m in models if m.startswith("neomme-") and m not in neomme_models}
    bad_neomme_cases = {c for c in cases if c.startswith("neomme-") and c not in CASES}
    if bad_neomme_models or bad_neomme_cases:
        raise pytest.UsageError(
            f"Unknown NeoMME E2E selector(s): models={sorted(bad_neomme_models)}, "
            f"cases={sorted(bad_neomme_cases)}"
        )
    enabled = bool(models or cases) or active_env.get("TRTMC_E2E") == "1"
    names = [
        cname
        for cname in sorted(CASES)
        if (not models or models.intersection({FAMILY, CASES[cname][0]["name"], cname}))
        and (not cases or cname in cases)
    ]
    if not names and (models or cases):
        return True, [_UNMATCHED]
    return enabled, names


def _has_other_runnable_e2e(
    items, models: set[str] | None = None, cases: set[str] | None = None
) -> bool:
    this_file = Path(__file__).resolve()
    req_models = models or set()
    req_cases = cases or set()
    matching_items: list[tuple[set[str], set[str]]] = []
    for item in items:
        item_path = getattr(item, "path", None)
        if item_path is not None and Path(str(item_path)).resolve() == this_file:
            continue
        e2e_marker = item.get_closest_marker("e2e")
        is_e2e = e2e_marker is not None or (
            getattr(item, "originalname", "").startswith("test_")
            and getattr(item, "originalname", "").endswith("e2e")
        )
        if not is_e2e or item.get_closest_marker("skip") is not None:
            continue
        nodeid = str(getattr(item, "nodeid", "") or getattr(item, "name", ""))
        if _UNMATCHED in nodeid or "unmatched" in nodeid:
            continue
        path_part, _, _ = nodeid.partition("::")
        parts = Path(path_part).parts
        family_tokens: set[str] = set()
        if "families" in parts:
            f_idx = parts.index("families")
            if f_idx + 1 < len(parts) and parts[f_idx + 1] != FAMILY:
                family_tokens.add(parts[f_idx + 1])

        manifest_tokens: set[str] = set()
        case_tokens: set[str] = set()
        iter_fn = getattr(item, "iter_markers", None)
        e2e_markers = list(iter_fn("e2e")) if callable(iter_fn) else ([e2e_marker] if e2e_marker is not None else [])
        for mk in e2e_markers:
            marker_kwargs = getattr(mk, "kwargs", None)
            if isinstance(marker_kwargs, dict):
                fam_kw = marker_kwargs.get("family")
                if isinstance(fam_kw, str) and fam_kw and fam_kw != FAMILY:
                    family_tokens.add(fam_kw)
                for m_key in ("manifest", "manifest_name", "model"):
                    m_val = marker_kwargs.get(m_key)
                    if isinstance(m_val, str) and m_val:
                        manifest_tokens.add(m_val)
                c_kw = marker_kwargs.get("case_name")
                if isinstance(c_kw, str) and c_kw:
                    case_tokens.add(c_kw)

        for prop_pair in getattr(item, "user_properties", ()) or ():
            if isinstance(prop_pair, tuple) and len(prop_pair) == 2:
                p_key, p_val = prop_pair
                if not isinstance(p_val, str) or not p_val:
                    continue
                if p_key == "family" and p_val != FAMILY:
                    family_tokens.add(p_val)
                elif p_key in ("manifest", "manifest_name", "model"):
                    manifest_tokens.add(p_val)
                elif p_key == "case_name":
                    case_tokens.add(p_val)

        callspec = getattr(item, "callspec", None)
        params = getattr(callspec, "params", None) if callspec is not None else None
        if isinstance(params, dict):
            cname = params.get("case_name")
            if isinstance(cname, str) and cname:
                case_tokens.add(cname)
            mname = params.get("manifest_name")
            if isinstance(mname, str) and mname:
                manifest_tokens.add(mname)

        model_tokens = family_tokens | manifest_tokens | case_tokens
        model_ok = not req_models or bool(req_models & model_tokens)
        case_ok = not req_cases or bool(req_cases & case_tokens)
        if model_ok and case_ok:
            matching_items.append((model_tokens, case_tokens))

    if not matching_items:
        return False
    if req_models:
        covered_models = set().union(*(m_ids for m_ids, _ in matching_items))
        if not req_models.issubset(covered_models):
            return False
    if req_cases:
        covered_cases = set().union(*(c_ids for _, c_ids in matching_items))
        if not req_cases.issubset(covered_cases):
            return False
    return True


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    enabled, names = _select_case_names(metafunc.config)
    if names == [_UNMATCHED]:
        metafunc.parametrize("case_name", [pytest.param(_UNMATCHED, id="unmatched-selector")])
        return
    metafunc.parametrize(
        "case_name",
        [
            pytest.param(
                cname,
                marks=[
                    pytest.mark.e2e(
                        family=FAMILY, manifest=CASES[cname][0]["name"], case_name=cname
                    ),
                    *(
                        []
                        if enabled
                        else [
                            pytest.mark.skip(
                                reason="Select a NeoMME E2E testcase explicitly or set TRTMC_E2E=1"
                            )
                        ]
                    ),
                ],
            )
            for cname in names
        ],
    )


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _resolve_checkpoint(hf_id: str, hf_revision: str) -> Path:
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    cached_cfg = try_to_load_from_cache(
        repo_id=hf_id, filename="config.json", revision=hf_revision
    )
    if isinstance(cached_cfg, str):
        candidate = Path(cached_cfg).parent
        has_proc = (candidate / "processor_config.json").is_file() or (
            candidate / "preprocessor_config.json"
        ).is_file()
        if (
            (candidate / "model.safetensors").is_file()
            and (candidate / "tokenizer.json").is_file()
            and (candidate / "tokenizer_config.json").is_file()
            and has_proc
        ):
            return candidate

    allow = ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE", "README.md"]
    try:
        return Path(
            snapshot_download(
                repo_id=hf_id,
                revision=hf_revision,
                allow_patterns=allow,
                local_files_only=True,
                token=False,
            )
        )
    except Exception:
        offline = (
            os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}
            or os.environ.get("TRANSFORMERS_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}
        )
        if offline:
            raise
        return Path(
            snapshot_download(
                repo_id=hf_id,
                revision=hf_revision,
                allow_patterns=allow,
                token=False,
            )
        )


def _run_json(
    argv: list[str], *, timeout: int = 1800, env: dict[str, str] | None = None
) -> dict:
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, check=False, env=env
    )
    if result.returncode != 0:
        raise AssertionError(
            f"command exited {result.returncode}: {argv}\nstderr:\n{result.stderr[-4000:]}"
        )
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    raise AssertionError(f"command emitted no JSON object: {argv}\nstdout:\n{result.stdout[-2000:]}")


def _run_framed_f32(argv: list[str], *, timeout: int = 300) -> tuple[dict, bytes]:
    result = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace")[-4000:]
        raise AssertionError(f"command exited {result.returncode}: {argv}\nstderr:\n{err}")
    nl = result.stdout.find(b"\n")
    if nl < 0:
        raise AssertionError(f"command emitted no newline-delimited JSON header: {argv}")
    return json.loads(result.stdout[:nl].decode("utf-8")), result.stdout[nl + 1 :]


@contextmanager
def _fp32_reference_math():
    import torch

    matmul = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


@pytest.fixture(scope="session")
def bundle_cache(tmp_path_factory):
    cache: dict[tuple[str, str], tuple[Path, Path]] = {}

    def get_or_build(manifest: dict, task_override: str | None = None) -> tuple[Path, Path]:
        effective_task = task_override or manifest["task"]
        key = (manifest["name"], effective_task)
        if key not in cache:
            model_dir = _resolve_checkpoint(manifest["hf_id"], manifest["hf_revision"])
            bundle_name = (
                manifest["bundle"]
                if task_override is None
                else f"{manifest['name']}-{effective_task}.bundle"
            )
            out = tmp_path_factory.mktemp(f"{FAMILY}_{manifest['name']}_{effective_task}") / bundle_name
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=model_dir,
                        output_path=out,
                        family=FAMILY,
                        task=effective_task,
                        precision=manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            cache[key] = (model_dir, out)
        return cache[key]

    return get_or_build


@lru_cache(maxsize=2)
def _reference_processor(model_dir: Path):
    from transformers import NeoMMEProcessor

    return NeoMMEProcessor.from_pretrained(model_dir, local_files_only=True)


@lru_cache(maxsize=2)
def _reference_mlm_model(model_dir: Path):
    import torch
    from transformers import NeoMMEForMaskedLM

    model, info = NeoMMEForMaskedLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info
    return model.to("cuda").eval()


def _char_offsets_to_utf8_byte_offsets(text: str, char_offsets: list[tuple[int, int]]) -> list[list[int]]:
    prefix_bytes = [0]
    for ch in text:
        prefix_bytes.append(prefix_bytes[-1] + len(ch.encode("utf-8")))
    return [[prefix_bytes[a], prefix_bytes[b]] for a, b in char_offsets]


def _verify_host_parity_once(
    build_root: Path, model_dir: Path, image_path: Path, tmp_path: Path
) -> tuple[int, float, float]:
    import numpy as np
    from PIL import Image
    from tokenizers import Tokenizer

    tok_probe = _required_path(str(build_root / "test_neomme_tokenizer"), "test_neomme_tokenizer")
    img_probe = _required_path(
        str(build_root / "test_neomme_image_preprocess"), "test_neomme_image_preprocess"
    )
    tok_json = model_dir / "tokenizer.json"
    hf_tok = Tokenizer.from_file(str(tok_json))

    # 1. Full 131,072-entry vocabulary decode parity.
    vocab_decoded = json.loads(
        subprocess.check_output(
            [str(tok_probe), "--probe-decode-vocab", str(tok_json)], text=True, timeout=60
        )
    )
    expected_vocab = [
        hf_tok.decode([tid], skip_special_tokens=False) for tid in range(hf_tok.get_vocab_size())
    ]
    assert vocab_decoded == expected_vocab

    # 2. Multilingual & Digits & special-token encode/offset/decode parity + malformed UTF-8 rejection.
    samples = [
        "<doc>The capital of <mask> is London.",
        "<doc>Multilingual encoder check: Café 123 — 東京 — Καλημέρα.",
        "Digits: 0123456789 ２Ⅳ𐄇²½ 🙂 <query><row>",
        "  leading and trailing spaces  ",
        "CRLF control: \ra and a\rb and hello\r\nworld",
    ]
    samples_file = tmp_path / "tok_samples.json"
    samples_file.write_text(json.dumps(samples), encoding="utf-8")
    actual_enc = json.loads(
        subprocess.check_output(
            [str(tok_probe), "--probe-encode", str(tok_json), str(samples_file)],
            text=True,
            timeout=30,
        )
    )
    for s, got in zip(samples, actual_enc, strict=True):
        ref_e = hf_tok.encode(s)
        assert got["ids"] == ref_e.ids
        assert got["offsets"] == _char_offsets_to_utf8_byte_offsets(s, ref_e.offsets)
        assert got["decoded_skip"] == hf_tok.decode(ref_e.ids, skip_special_tokens=True)
        assert got["decoded_all"] == hf_tok.decode(ref_e.ids, skip_special_tokens=False)

    bad_utf8 = tmp_path / "bad_utf8.bin"
    bad_utf8.write_bytes(b"\xff\xfe")
    bad_res = subprocess.run(
        [str(tok_probe), "--probe-invalid", str(tok_json), str(bad_utf8)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert bad_res.returncode != 0 and "not valid UTF-8" in bad_res.stderr

    # 3. Image preprocessing parity (native resolution + max_side=128 resize) on both Release and FMA builds.
    img_probe_fma = _required_path(
        str(build_root / "test_neomme_image_preprocess_fma"), "test_neomme_image_preprocess_fma"
    )
    proc = _reference_processor(model_dir)
    with Image.open(image_path) as opened:
        pil_rgb = opened.convert("RGB")
    rgb_f32 = np.asarray(pil_rgb, dtype=np.float32) / np.float32(255.0)
    rgb_file = tmp_path / "probe.rgb.f32"
    rgb_f32.tofile(rgb_file)

    ref_img = proc(images=[pil_rgb], return_tensors="pt")
    ref_patches = ref_img["pixel_values"].numpy()
    ref_resized = proc.image_processor(images=[pil_rgb], max_side=128, return_tensors="pt")[
        "pixel_values"
    ].numpy()

    max_native_patch_err = 0.0
    max_res128_patch_err = 0.0
    for tag, probe_bin in (("no_fma", img_probe), ("fma", img_probe_fma)):
        meta, raw_patches = _run_framed_f32(
            [
                str(probe_bin),
                "--probe",
                str(rgb_file),
                str(pil_rgb.height),
                str(pil_rgb.width),
                "0",
            ],
            timeout=30,
        )
        got_patches = np.frombuffer(raw_patches, dtype=np.float32).reshape(ref_patches.shape)
        assert [meta["grid_height"], meta["grid_width"]] == [12, 20]
        np.testing.assert_array_equal(got_patches, ref_patches)
        max_native_patch_err = max(
            max_native_patch_err, float(np.max(np.abs(got_patches - ref_patches)))
        )

        res_meta, raw_res = _run_framed_f32(
            [
                str(probe_bin),
                "--probe",
                str(rgb_file),
                str(pil_rgb.height),
                str(pil_rgb.width),
                "128",
            ],
            timeout=30,
        )
        got_res = np.frombuffer(raw_res, dtype=np.float32).reshape(ref_resized.shape)
        assert [res_meta["grid_height"], res_meta["grid_width"]] == [3, 4]
        np.testing.assert_allclose(got_res, ref_resized, atol=8e-3, rtol=0.0)
        max_res128_patch_err = max(
            max_res128_patch_err, float(np.max(np.abs(got_res - ref_resized)))
        )
    return len(vocab_decoded), max_native_patch_err, max_res128_patch_err


def _check_corrupt_bundle_rejected(binary: Path, runtime_root: Path, model_dir: Path, tmp_path: Path) -> None:
    from families.neomme.config import (
        load_model_config,
        load_preprocess_config,
        validate_tokenizer_contract,
    )
    from families.neomme.model import make_runtime_contract

    cfg = load_model_config(model_dir)
    pre = load_preprocess_config(model_dir, cfg)
    tok = validate_tokenizer_contract(model_dir, cfg)
    contract = make_runtime_contract(
        cfg, pre, tok, precision="bf16", max_sequence_length=64, max_patches=61
    )
    contract["patch_dim"] = 999  # Disagree with 3 * patch_size^2.
    # Not named *.bundle: the nightly perf step runs the bundles a passing
    # case leaves behind, and this one is invalid on purpose.
    bad_bundle = tmp_path / "corrupt_neomme.invalid"
    writer = BundleWriter(bad_bundle)
    writer.set_header(family=FAMILY, task="text_to_token_features", backend="trt")
    writer.add_json("runtime.json", contract)
    writer.add_bytes("tokenizer.json", tok.payload)
    writer.add_bytes("engine.plan", b"invalid")
    writer.finish()

    res = subprocess.run(
        [
            str(binary),
            "encode",
            str(bad_bundle),
            "--runtime-root",
            str(runtime_root),
            "--text",
            "<doc>hello",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode != 0
    assert "patch_dim != 3 * patch_size^2" in res.stderr


def _metrics(actual, expected) -> tuple[float, float, float]:
    import numpy as np

    a64 = np.asarray(actual, dtype=np.float64)
    b64 = np.asarray(expected, dtype=np.float64)
    assert a64.ndim == 2 and a64.shape == b64.shape and a64.size > 0
    assert np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))
    a = a64.ravel()
    b = b64.ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denom > 0.0
    cosine = float(np.dot(a, b) / denom)
    rel_l2 = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    max_abs = float(np.max(np.abs(a - b)))
    return cosine, rel_l2, max_abs


def _token_relative_l2_p90(actual, expected) -> float:
    """90th percentile over tokens of the per-token relative L2 error.

    Scales that clip activations raise the error of most tokens, while a different
    TensorRT kernel choice on another GPU moves only a few tokens, so this percentile
    separates the two better than the error of the whole matrix.
    """
    import numpy as np

    a64 = np.asarray(actual, dtype=np.float64)
    b64 = np.asarray(expected, dtype=np.float64)
    per_token = np.linalg.norm(a64 - b64, axis=-1) / np.linalg.norm(b64, axis=-1)
    return float(np.quantile(per_token, 0.9))


@pytest.mark.e2e
def test_e2e(
    case_name: str,
    request,
    bundle_cache,
    tmp_path: Path,
) -> None:
    if case_name == _UNMATCHED:
        models, cases = _selected_filters(request.config)
        neomme_keys = {FAMILY, *MANIFESTS.keys(), *CASES.keys()}
        explicitly_names_neomme = bool(models & neomme_keys) or any(
            name.startswith("neomme-") for name in (models | cases)
        )
        if not explicitly_names_neomme and _has_other_runnable_e2e(
            request.session.items, models, cases
        ):
            pytest.skip("Explicit E2E selector targets another collected family")
        raise pytest.UsageError(
            f"Explicit E2E selection ({models=}, {cases=}) matched zero NeoMME testcases and "
            "no collected sibling item exposed exact family, manifest, or case selection metadata; "
            "verify selector spelling or run a per-family pytest session "
            "(e.g. pytest families/<family>/tests/test_e2e.py --e2e-model ...)"
        )

    with _fp32_reference_math():
        _run_selected_e2e_case(case_name, bundle_cache, tmp_path)


def _run_selected_e2e_case(case_name: str, bundle_cache, tmp_path: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    manifest, case = CASES[case_name]
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    sdk_c = _required_path(str(build_root / "test_neomme_sdk_c"), "test_neomme_sdk_c")
    sdk_cpp = _required_path(str(build_root / "test_neomme_sdk_cpp"), "test_neomme_sdk_cpp")

    mode = case["mode"]
    task_override = "text_to_token_features" if mode == "text" else None
    effective_task = task_override or manifest["task"]
    model_dir, bundle = bundle_cache(manifest, task_override=task_override)
    proc = _reference_processor(model_dir)
    ref_mlm = _reference_mlm_model(model_dir)

    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "task": effective_task,
        },
    )

    cos_min = float(case["cosine_min"])
    max_rel_l2 = float(case["max_relative_l2"])
    max_token_p90 = case.get("max_token_relative_l2_p90")

    if mode == "image":
        image_path = TEST_ROOT / case["image"]
        assert image_path.is_file()
        sdk_txt_prompt = "<doc>SDK smoke check."
        sdk_mlm_prompt = "<doc>The capital of <mask> is London."
        record_evidence(
            "inputs",
            {
                "image": image_path,
                "sdk_prompts": {"text": sdk_txt_prompt, "mlm": sdk_mlm_prompt},
            },
        )
        record_evidence(
            "reproduction",
            {
                "command": [
                    "trtmc",
                    "extract-features",
                    manifest["bundle"],
                    "--task",
                    "image_to_token_features",
                    "--image",
                    case["image"],
                ]
            },
        )

        host_parity_stats: tuple[int, float, float] | None = None
        if case_name == "neomme-260m-bf16-image":
            with evidence_stage("preprocess"):
                host_parity_stats = _verify_host_parity_once(
                    build_root, model_dir, image_path, tmp_path
                )
                _check_corrupt_bundle_rejected(binary, runtime_root, model_dir, tmp_path)

        with evidence_stage("native"):
            native_json = _run_json(
                [
                    str(binary),
                    "extract-features",
                    str(bundle),
                    "--runtime-root",
                    str(runtime_root),
                    "--task",
                    "image_to_token_features",
                    "--image",
                    str(image_path),
                ]
            )
        native_shape = native_json["last_hidden_state_shape"]
        assert len(native_shape) == 3 and native_shape[0] == 1
        native_features = np.asarray(native_json["last_hidden_state"], dtype=np.float32).reshape(
            native_shape[1], native_shape[2]
        )

        cli_sdk_txt = _run_json(
            [
                str(binary),
                "encode",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--task",
                "text_to_token_features",
                "--text",
                sdk_txt_prompt,
            ]
        )
        cli_sdk_txt_arr = np.asarray(cli_sdk_txt["values"], dtype=np.float32).reshape(
            tuple(cli_sdk_txt["shape"])
        )
        cli_sdk_mlm = _run_json(
            [
                str(binary),
                "encode",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--task",
                "masked_text_to_token_scores",
                "--text",
                sdk_mlm_prompt,
            ]
        )
        cli_sdk_mlm_arr = np.asarray(cli_sdk_mlm["logits"], dtype=np.float32).reshape(
            tuple(cli_sdk_mlm["shape"])
        )
        expected_sdk_mlm_top1 = int(np.argmax(cli_sdk_mlm_arr[0]))

        with Image.open(image_path) as opened:
            pil_img = opened.convert("RGB")
        rgb_f32 = np.asarray(pil_img, dtype=np.float32) / np.float32(255.0)
        rgb_raw = tmp_path / "sdk_in.rgb.f32"
        rgb_f32.tofile(rgb_raw)
        sdk_parity_ok = 1
        for _label, exe in (("c", sdk_c), ("cpp", sdk_cpp)):
            sdk_meta, sdk_payload = _run_framed_f32(
                [
                    str(exe),
                    str(bundle),
                    str(runtime_root),
                    str(rgb_raw),
                    str(pil_img.height),
                    str(pil_img.width),
                    sdk_txt_prompt,
                    sdk_mlm_prompt,
                ],
                timeout=300,
            )
            all_floats = np.frombuffer(sdk_payload, dtype=np.float32)
            n_img = int(native_features.size)
            n_txt = int(cli_sdk_txt_arr.size)
            n_mlm = int(cli_sdk_mlm_arr.size)
            shapes_ok = (
                [sdk_meta["grid_rows"], sdk_meta["grid_cols"]] == native_json["grid_shape"]
                and [sdk_meta["img_rows"], sdk_meta["img_cols"]] == list(native_features.shape)
                and [sdk_meta["txt_rows"], sdk_meta["txt_cols"]] == list(cli_sdk_txt_arr.shape)
                and [sdk_meta["mlm_rows"], sdk_meta["mlm_cols"]] == list(cli_sdk_mlm_arr.shape)
                and all_floats.size == n_img + n_txt + n_mlm
            )
            if not shapes_ok:
                sdk_parity_ok = 0
                continue
            sdk_img_arr = all_floats[:n_img].reshape(native_features.shape)
            sdk_txt_arr = all_floats[n_img : n_img + n_txt].reshape(cli_sdk_txt_arr.shape)
            sdk_mlm_arr = all_floats[n_img + n_txt :].reshape(cli_sdk_mlm_arr.shape)
            if not (
                np.array_equal(sdk_img_arr, native_features)
                and np.array_equal(sdk_txt_arr, cli_sdk_txt_arr)
                and np.array_equal(sdk_mlm_arr, cli_sdk_mlm_arr)
                and int(sdk_meta["mlm_pos0"]) == int(cli_sdk_mlm["positions"][0]["token_index"])
                and int(sdk_meta["mlm_top1"]) == expected_sdk_mlm_top1
            ):
                sdk_parity_ok = 0

        with evidence_stage("reference"):
            inputs = proc(images=[pil_img], return_tensors="pt")
            batch = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.inference_mode():
                ref_features = ref_mlm.model(**batch).last_hidden_state[0].float().cpu().numpy()
                # Negative control: horizontally flipped image must fail cosine/L2 threshold.
                flip_inputs = proc(
                    images=[pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)], return_tensors="pt"
                )
                flip_batch = {k: v.to("cuda") for k, v in flip_inputs.items()}
                flip_features = (
                    ref_mlm.model(**flip_batch).last_hidden_state[0].float().cpu().numpy()
                )

        cosine, rel_l2, max_abs = _metrics(native_features, ref_features)
        token_p90 = _token_relative_l2_p90(native_features, ref_features)
        flip_cos, flip_rel_l2, _ = _metrics(native_features, flip_features)

        native_npy = tmp_path / "native_image_features.npy"
        ref_npy = tmp_path / "reference_image_features.npy"
        np.save(native_npy, native_features)
        np.save(ref_npy, ref_features)

        patch_size = 32
        exp_grid_h = (pil_img.height + patch_size - 1) // patch_size
        exp_grid_w = (pil_img.width + patch_size - 1) // patch_size
        exp_grid = [exp_grid_h, exp_grid_w]

        expected_tokens = [{"role": "register"}, {"role": "register"}]
        for gr in range(exp_grid_h):
            y0 = float(np.float32(min(1.0, (gr * patch_size) / pil_img.height)))
            y1 = float(np.float32(min(1.0, ((gr + 1) * patch_size) / pil_img.height)))
            for gc in range(exp_grid_w):
                x0 = float(np.float32(min(1.0, (gc * patch_size) / pil_img.width)))
                x1 = float(np.float32(min(1.0, ((gc + 1) * patch_size) / pil_img.width)))
                expected_tokens.append(
                    {
                        "role": "patch",
                        "grid_row": gr,
                        "grid_column": gc,
                        "source_normalized_box": [x0, y0, x1, y1],
                    }
                )
            expected_tokens.append({"role": "register"})

        grid_ok = int(native_json["grid_shape"] == exp_grid)
        tok_meta_mismatches = abs(len(native_json["tokens"]) - len(expected_tokens))
        for actual_tok, exp_tok in zip(native_json["tokens"], expected_tokens, strict=False):
            if actual_tok.get("role") != exp_tok["role"]:
                tok_meta_mismatches += 1
            elif exp_tok["role"] == "patch":
                if (
                    actual_tok.get("grid_row") != exp_tok["grid_row"]
                    or actual_tok.get("grid_column") != exp_tok["grid_column"]
                    or not np.allclose(
                        actual_tok.get("source_normalized_box", [0, 0, 0, 0]),
                        exp_tok["source_normalized_box"],
                        atol=1e-7,
                        rtol=0.0,
                    )
                ):
                    tok_meta_mismatches += 1

        record_evidence(
            "native",
            {
                "features": native_features,
                "grid_shape": native_json["grid_shape"],
                "shape": list(native_features.shape),
            },
        )
        ref_desc = "Transformers NeoMMEModel FP32 eager"
        record_evidence(
            "reference",
            {
                "features": ref_features,
                "grid_shape": exp_grid,
                "shape": list(ref_features.shape),
                "source": ref_desc,
            },
        )
        record_evidence(
            "reference_comparison",
            {
                "label": ref_desc,
                "scope": "independent_reference",
                "enforced": True,
                "native": native_npy,
                "reference": ref_npy,
                "checks": [
                    {
                        "name": "grid_match",
                        "label": "Patch grid shape match",
                        "scope": "independent_reference",
                        "actual": grid_ok,
                        "operator": "==",
                        "expected": 1,
                        "passed": grid_ok == 1,
                    },
                    {
                        "name": "token_metadata_mismatches",
                        "label": "Token role/grid/footprint mismatches",
                        "scope": "independent_reference",
                        "actual": tok_meta_mismatches,
                        "operator": "==",
                        "expected": 0,
                        "passed": tok_meta_mismatches == 0,
                    },
                    {
                        "name": "cosine",
                        "label": "Feature matrix cosine similarity",
                        "scope": "independent_reference",
                        "actual": cosine,
                        "operator": ">=",
                        "expected": cos_min,
                        "passed": cosine >= cos_min,
                    },
                    {
                        "name": "relative_l2",
                        "label": "Feature matrix relative L2 error",
                        "scope": "independent_reference",
                        "actual": rel_l2,
                        "operator": "<=",
                        "expected": max_rel_l2,
                        "passed": rel_l2 <= max_rel_l2,
                    },
                    *(
                        [
                            {
                                "name": "token_relative_l2_p90",
                                "label": "90th percentile of the per-token relative L2 error",
                                "scope": "independent_reference",
                                "actual": token_p90,
                                "operator": "<=",
                                "expected": max_token_p90,
                                "passed": token_p90 <= max_token_p90,
                            }
                        ]
                        if max_token_p90 is not None
                        else []
                    ),
                    {
                        "name": "flip_negative_control",
                        "label": "Horizontally flipped image rejected by feature L2 threshold",
                        "scope": "independent_reference",
                        "actual": int(flip_rel_l2 > max_rel_l2 * 2.0),
                        "operator": "==",
                        "expected": 1,
                        "passed": flip_rel_l2 > max_rel_l2 * 2.0,
                    },
                    {
                        "name": "sdk_c_cpp_parity",
                        "label": "C and C++ SDK parity across image, text, and MLM",
                        "scope": "contract",
                        "actual": sdk_parity_ok,
                        "operator": "==",
                        "expected": 1,
                        "passed": sdk_parity_ok == 1,
                    },
                    *(
                        [
                            {
                                "name": "tokenizer_vocab_parity",
                                "label": "Native tokenizer vocabulary & offset parity count",
                                "scope": "independent_reference",
                                "actual": host_parity_stats[0],
                                "operator": "==",
                                "expected": proc.tokenizer.vocab_size,
                                "passed": host_parity_stats[0] == proc.tokenizer.vocab_size,
                            },
                            {
                                "name": "image_preprocess_native_max_abs_err",
                                "label": "Native & FMA unresized patch error vs NeoMMEProcessor",
                                "scope": "independent_reference",
                                "actual": host_parity_stats[1],
                                "operator": "<=",
                                "expected": 0.0,
                                "passed": host_parity_stats[1] <= 0.0,
                            },
                            {
                                "name": "image_preprocess_resize128_max_abs_err",
                                "label": "Native & FMA max_side=128 resize patch error vs NeoMMEProcessor",
                                "scope": "independent_reference",
                                "actual": host_parity_stats[2],
                                "operator": "<=",
                                "expected": 8e-3,
                                "passed": host_parity_stats[2] <= 8e-3,
                            },
                        ]
                        if host_parity_stats is not None
                        else []
                    ),
                ],
            },
        )
        with evidence_stage("compare"):
            assert sdk_parity_ok == 1
            assert native_features.shape == ref_features.shape == (254, 1024)
            assert native_json["grid_shape"] == exp_grid
            assert len(native_json["tokens"]) == len(expected_tokens)
            for actual_tok, exp_tok in zip(native_json["tokens"], expected_tokens, strict=True):
                assert actual_tok["role"] == exp_tok["role"]
                if exp_tok["role"] == "patch":
                    assert actual_tok["grid_row"] == exp_tok["grid_row"]
                    assert actual_tok["grid_column"] == exp_tok["grid_column"]
                    np.testing.assert_allclose(
                        actual_tok["source_normalized_box"],
                        exp_tok["source_normalized_box"],
                        atol=1e-7,
                        rtol=0.0,
                    )
            assert cosine >= cos_min, f"cosine={cosine} < {cos_min} (max_abs={max_abs})"
            assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2} > {max_rel_l2}"
            if max_token_p90 is not None:
                assert token_p90 <= max_token_p90, f"token_p90={token_p90} > {max_token_p90}"
            assert flip_rel_l2 > max_rel_l2 * 2.0, (
                f"negative control failed to separate flipped image (flip_cos={flip_cos}, "
                f"flip_rel_l2={flip_rel_l2})"
            )
        return

    if mode == "text":
        prompt = case["prompt"]
        record_evidence(
            "inputs",
            {
                "prompt": prompt,
                "manifest": {
                    "name": manifest["name"],
                    "task": effective_task,
                    "precision": manifest["precision"],
                    "bundle": bundle.name,
                },
            },
        )
        record_evidence(
            "reproduction",
            {
                "command": [
                    "trtmc",
                    "encode",
                    bundle.name,
                    "--text",
                    prompt,
                ]
            },
        )

        with evidence_stage("native"):
            # Omit --task on the primary text invocation so the bundle header's default task
            # (text_to_token_features) is exercised directly.
            native_json = _run_json(
                [
                    str(binary),
                    "encode",
                    str(bundle),
                    "--runtime-root",
                    str(runtime_root),
                    "--text",
                    prompt,
                ]
            )
            native_ids = [int(t["token_id"]) for t in native_json["tokens"]]
            by_ids_json = _run_json(
                [
                    str(binary),
                    "encode",
                    str(bundle),
                    "--runtime-root",
                    str(runtime_root),
                    "--task",
                    "text_to_token_features",
                    "--token-ids",
                    json.dumps(native_ids),
                ]
            )
            replay_ids = [int(t["token_id"]) for t in by_ids_json["tokens"]]

        native_features = np.asarray(native_json["values"], dtype=np.float32).reshape(
            tuple(native_json["shape"])
        )
        by_ids_features = np.asarray(by_ids_json["values"], dtype=np.float32).reshape(
            tuple(by_ids_json["shape"])
        )

        with evidence_stage("reference"):
            from tokenizers import Tokenizer

            inputs = proc(text=[prompt], return_tensors="pt")
            reference_ids = inputs["input_ids"][0].tolist()
            ref_enc_offsets = Tokenizer.from_file(str(model_dir / "tokenizer.json")).encode(
                prompt
            ).offsets
            expected_byte_offsets = _char_offsets_to_utf8_byte_offsets(prompt, ref_enc_offsets)
            batch = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.inference_mode():
                ref_features = ref_mlm.model(**batch).last_hidden_state[0].float().cpu().numpy()

        native_byte_offsets = [t.get("byte_offsets") for t in native_json["tokens"]]
        replay_byte_offsets = [t.get("byte_offsets") for t in by_ids_json["tokens"]]
        offset_mismatches = abs(len(native_byte_offsets) - len(expected_byte_offsets)) + sum(
            a != b for a, b in zip(native_byte_offsets, expected_byte_offsets, strict=False)
        )
        cosine, rel_l2, max_abs = _metrics(native_features, ref_features)
        token_p90 = _token_relative_l2_p90(native_features, ref_features)
        token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
            a != b for a, b in zip(native_ids, reference_ids, strict=False)
        )
        native_npy = tmp_path / "native_text_features.npy"
        ref_npy = tmp_path / "reference_text_features.npy"
        np.save(native_npy, native_features)
        np.save(ref_npy, ref_features)

        record_evidence(
            "native",
            {
                "features": native_features,
                "replay_features": by_ids_features,
                "token_ids": native_ids,
                "byte_offsets": native_byte_offsets,
                "replay_token_ids": replay_ids,
                "replay_byte_offsets": replay_byte_offsets,
                "shape": list(native_features.shape),
            },
        )
        ref_desc = "Transformers NeoMMEModel FP32 eager"
        record_evidence(
            "reference",
            {
                "features": ref_features,
                "reference_ids": reference_ids,
                "reference_byte_offsets": expected_byte_offsets,
                "shape": list(ref_features.shape),
                "source": ref_desc,
            },
        )
        replay_ok = int(
            np.array_equal(native_features, by_ids_features)
            and replay_ids == native_ids
            and replay_byte_offsets == [None] * len(native_ids)
        )
        record_evidence(
            "reference_comparison",
            {
                "label": ref_desc,
                "scope": "independent_reference",
                "enforced": True,
                "native": native_npy,
                "reference": ref_npy,
                "checks": [
                    {
                        "name": "token_mismatches",
                        "label": "Token ID mismatches",
                        "scope": "independent_reference",
                        "actual": token_mismatches,
                        "operator": "==",
                        "expected": 0,
                        "passed": token_mismatches == 0,
                    },
                    {
                        "name": "byte_offset_mismatches",
                        "label": "UTF-8 byte offset mismatches vs reference tokenizer",
                        "scope": "independent_reference",
                        "actual": offset_mismatches,
                        "operator": "==",
                        "expected": 0,
                        "passed": offset_mismatches == 0,
                    },
                    {
                        "name": "token_ids_replay_parity",
                        "label": "CLI --token-ids replay matches --text features bit-for-bit",
                        "scope": "contract",
                        "actual": replay_ok,
                        "operator": "==",
                        "expected": 1,
                        "passed": replay_ok == 1,
                    },
                    {
                        "name": "cosine",
                        "label": "Token feature cosine similarity",
                        "scope": "independent_reference",
                        "actual": cosine,
                        "operator": ">=",
                        "expected": cos_min,
                        "passed": cosine >= cos_min,
                    },
                    {
                        "name": "relative_l2",
                        "label": "Token feature relative L2 error",
                        "scope": "independent_reference",
                        "actual": rel_l2,
                        "operator": "<=",
                        "expected": max_rel_l2,
                        "passed": rel_l2 <= max_rel_l2,
                    },
                    *(
                        [
                            {
                                "name": "token_relative_l2_p90",
                                "label": "90th percentile of the per-token relative L2 error",
                                "scope": "independent_reference",
                                "actual": token_p90,
                                "operator": "<=",
                                "expected": max_token_p90,
                                "passed": token_p90 <= max_token_p90,
                            }
                        ]
                        if max_token_p90 is not None
                        else []
                    ),
                ],
            },
        )
        with evidence_stage("compare"):
            assert native_ids == reference_ids
            assert replay_ids == native_ids
            assert native_byte_offsets == expected_byte_offsets
            assert replay_byte_offsets == [None] * len(native_ids)
            np.testing.assert_array_equal(native_features, by_ids_features)
            assert native_features.shape == ref_features.shape
            assert cosine >= cos_min, f"cosine={cosine} < {cos_min} (max_abs={max_abs})"
            assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2} > {max_rel_l2}"
            if max_token_p90 is not None:
                assert token_p90 <= max_token_p90, f"token_p90={token_p90} > {max_token_p90}"
        return

    assert mode == "mlm", f"unknown testcase mode {mode!r}"
    prompt = case["prompt"]
    record_evidence("inputs", {"prompt": prompt})
    record_evidence(
        "reproduction",
        {
            "command": [
                "trtmc",
                "encode",
                manifest["bundle"],
                "--task",
                "masked_text_to_token_scores",
                "--text",
                prompt,
            ]
        },
    )

    with evidence_stage("native"):
        native_json = _run_json(
            [
                str(binary),
                "encode",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--task",
                "masked_text_to_token_scores",
                "--text",
                prompt,
            ]
        )
    native_logits = np.asarray(native_json["logits"], dtype=np.float32).reshape(
        tuple(native_json["shape"])
    )
    assert native_logits.shape[0] == 1
    native_top1_id = int(np.argmax(native_logits[0]))
    native_top1_text = proc.tokenizer.decode([native_top1_id], skip_special_tokens=False)

    with evidence_stage("reference"):
        inputs = proc(text=[prompt], return_tensors="pt")
        mask_idx = int(
            (inputs["input_ids"][0] == proc.tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()
        )
        batch = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.inference_mode():
            ref_logits = ref_mlm(**batch).logits[0, [mask_idx]].float().cpu().numpy()
    reference_top1_id = int(np.argmax(ref_logits[0]))
    reference_top1_text = proc.tokenizer.decode([reference_top1_id], skip_special_tokens=False)

    cosine, rel_l2, max_abs = _metrics(native_logits, ref_logits)
    native_npy = tmp_path / "native_mlm_logits.npy"
    ref_npy = tmp_path / "reference_mlm_logits.npy"
    np.save(native_npy, native_logits)
    np.save(ref_npy, ref_logits)

    native_positions = [int(p["token_index"]) for p in native_json["positions"]]
    record_evidence(
        "native",
        {
            "text": native_top1_text,
            "token_ids": [native_top1_id],
            "selected_positions": native_positions,
            "logits": native_logits,
        },
    )
    ref_desc = "Transformers NeoMMEForMaskedLM FP32 eager"
    record_evidence(
        "reference",
        {
            "reference_text": reference_top1_text,
            "reference_ids": [reference_top1_id],
            "reference_positions": [mask_idx],
            "logits": ref_logits,
            "source": ref_desc,
        },
    )
    normalized_top1 = " ".join(native_top1_text.casefold().split())
    expected_word_ok = int(normalized_top1 == case["expected_top1_normalized"])
    record_evidence(
        "reference_comparison",
        {
            "label": ref_desc,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_npy,
            "reference": ref_npy,
            "checks": [
                {
                    "name": "mask_position_match",
                    "label": "Selected <mask> token position list",
                    "scope": "independent_reference",
                    "actual": int(native_positions == [mask_idx]),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_positions == [mask_idx],
                },
                {
                    "name": "top1_match",
                    "label": "Masked token top-1 prediction match",
                    "scope": "independent_reference",
                    "actual": int(native_top1_id == reference_top1_id),
                    "operator": "==",
                    "expected": 1,
                    "passed": native_top1_id == reference_top1_id,
                },
                {
                    "name": "expected_word_match",
                    "label": f"Predicted word matches {case['expected_top1_normalized']!r}",
                    "scope": "independent_reference",
                    "actual": expected_word_ok,
                    "operator": "==",
                    "expected": 1,
                    "passed": expected_word_ok == 1,
                },
                {
                    "name": "cosine",
                    "label": "Vocabulary logit cosine similarity",
                    "scope": "independent_reference",
                    "actual": cosine,
                    "operator": ">=",
                    "expected": cos_min,
                    "passed": cosine >= cos_min,
                },
                {
                    "name": "relative_l2",
                    "label": "Vocabulary logit relative L2 error",
                    "scope": "independent_reference",
                    "actual": rel_l2,
                    "operator": "<=",
                    "expected": max_rel_l2,
                    "passed": rel_l2 <= max_rel_l2,
                },
            ],
        },
    )
    with evidence_stage("compare"):
        assert native_positions == [mask_idx]
        assert len(native_positions) == native_logits.shape[0]
        assert native_top1_id == reference_top1_id
        assert native_top1_text == reference_top1_text
        assert " ".join(native_top1_text.casefold().split()) == case["expected_top1_normalized"]
        assert cosine >= cos_min, f"cosine={cosine} < {cos_min} (max_abs={max_abs})"
        assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2} > {max_rel_l2}"
