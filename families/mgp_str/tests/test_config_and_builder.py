# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for MGP-STR configuration, safetensors validation, builder options, and E2E selectors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.numpy import save_file

from families.mgp_str import config as cfg_mod, model as model_mod
from families.mgp_str.tests import common as e2e_common
from tensorrt_model_connect import BuildRequest


def _gpt2_full_vocab_and_merges() -> tuple[dict[str, int], list[tuple[str, str]]]:
    # Independent construction of GPT-2's 256 byte-to-Unicode entries (not calling _gpt2_canonical_byte_tokens).
    base_tokens = (
        [chr(b) for b in range(33, 127)]
        + [chr(b) for b in range(161, 173)]
        + [chr(b) for b in range(174, 256)]
        + [chr(256 + k) for k in range(68)]
    )
    assert len(base_tokens) == 256
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(base_tokens)}
    merges: list[tuple[str, str]] = []
    next_id = len(base_tokens)
    for i in range(200):
        left = base_tokens[i]
        for j in range(250):
            right = base_tokens[j]
            vocab[left + right] = next_id
            next_id += 1
            merges.append((left, right))
    assert next_id == 50256 and len(merges) == 50000
    vocab["<|endoftext|>"] = 50256
    return vocab, merges


def _gpt2_full_vocab() -> dict[str, int]:
    vocab, _ = _gpt2_full_vocab_and_merges()
    return vocab


def _bert_full_vocab() -> str:
    lines = [f"wp_{i}" for i in range(30522)]
    lines[0] = "[PAD]"
    lines[100] = "[UNK]"
    lines[101] = "[CLS]"
    lines[102] = "[SEP]"
    lines[103] = "[MASK]"
    return "\n".join(lines) + "\n"


def _write_checkpoint(
    root: Path,
    *,
    config_overrides: dict | None = None,
    preproc_overrides: dict | None = None,
    with_weights: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "mgp-str",
        "architectures": ["MGPSTRModel"],
        "image_size": [8, 16],
        "patch_size": 4,
        "num_channels": 3,
        "max_token_length": 4,
        "num_character_labels": 6,
        "num_bpe_labels": 50257,
        "num_wordpiece_labels": 30522,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "mlp_ratio": 2,
        "qkv_bias": True,
        "distilled": False,
        "layer_norm_eps": 1e-5,
    }
    if config_overrides:
        for k, v in config_overrides.items():
            if v is cfg_mod._MISSING:
                cfg.pop(k, None)
            else:
                cfg[k] = v
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    preproc = {
        "feature_extractor_type": "ViTFeatureExtractor",
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": False,
        "resample": 3,
        "size": {"height": 8, "width": 16},
    }
    if preproc_overrides:
        for k, v in preproc_overrides.items():
            if v is cfg_mod._MISSING:
                preproc.pop(k, None)
            else:
                preproc[k] = v
    (root / "preprocessor_config.json").write_text(json.dumps(preproc), encoding="utf-8")

    char_vocab = {"[GO]": 0, "[s]": 1, "a": 2, "b": 3, "c": 4, "d": 5}
    (root / "vocab.json").write_text(json.dumps(char_vocab), encoding="utf-8")

    if with_weights:
        resolved = cfg_mod.resolve_config(root)
        tensors = {
            name: np.zeros(shape, dtype=np.float32)
            for name, shape in cfg_mod.expected_weight_shapes(resolved).items()
        }
        save_file(tensors, str(root / "model.safetensors"))
    return root


def test_omitted_fields_use_mgpstr_reference_defaults(tmp_path: Path) -> None:
    root = tmp_path / "defaults"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "mgp-str"}), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "ViTImageProcessor",
                "size": {"height": 32, "width": 128},
            }
        ),
        encoding="utf-8",
    )
    resolved = cfg_mod.resolve_config(root)
    assert (resolved.image_height, resolved.image_width) == (32, 128)
    assert (resolved.patch_height, resolved.patch_width) == (4, 4)
    assert resolved.max_token_length == 27
    assert resolved.num_character_labels == 38
    assert resolved.hidden_size == 768
    assert resolved.num_hidden_layers == 12
    assert resolved.num_attention_heads == 12
    assert resolved.mlp_hidden_dim == 3072
    assert resolved.qkv_bias is True
    assert resolved.preprocess.resample == 2
    assert resolved.preprocess.do_normalize is True
    assert resolved.preprocess.image_mean == (0.5, 0.5, 0.5)
    assert resolved.preprocess.image_std == (0.5, 0.5, 0.5)

    # Architecture-only config.json (no model_type) must be accepted by both support and config.
    arch_only = tmp_path / "arch_only"
    arch_only.mkdir()
    (arch_only / "config.json").write_text(
        json.dumps({"architectures": ["MgpstrForSceneTextRecognition"]}), encoding="utf-8"
    )
    (arch_only / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "ViTImageProcessor",
                "size": {"height": 32, "width": 128},
                "resample": 3,
                "do_normalize": False,
            }
        ),
        encoding="utf-8",
    )
    from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

    arch_meta = ModelMetadata(
        config=json.loads((arch_only / "config.json").read_text(encoding="utf-8")),
        model_index={},
        files=("config.json",),
    )
    owner, _ = resolve_family(arch_meta)
    assert owner == "mgp_str"
    arch_cfg = cfg_mod.resolve_config(arch_only)
    assert arch_cfg.image_height == 32 and arch_cfg.image_width == 128

    # Wheel-metadata LICENSE lookup works when checkout root LICENSE is absent.
    fake_license = tmp_path / "dist_info_licenses" / "LICENSE"
    fake_license.parent.mkdir()
    fake_license.write_bytes(b"Apache License\nVersion 2.0\n")

    class FakeDistFile:
        def __str__(self) -> str:
            return "tensorrt_model_connect-0.1.0.dist-info/licenses/LICENSE"

        def locate(self) -> Path:
            return fake_license

    class FakeDist:
        files = [FakeDistFile()]

    orig_dist = model_mod.importlib_metadata.distribution
    model_mod.importlib_metadata.distribution = lambda _: FakeDist()
    try:
        isolated_family_dir = tmp_path / "site_packages" / "families" / "mgp_str"
        isolated_family_dir.mkdir(parents=True)
        assert b"Apache License" in model_mod._read_apache_license_bytes(isolated_family_dir)
    finally:
        model_mod.importlib_metadata.distribution = orig_dist


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"model_type": "vit"}, "model_type"),
        ({"model_type": None}, "null"),
        ({"architectures": ["MgpstrModel"]}, "architectures"),
        ({"architectures": None}, "null"),
        ({"mlp_ratio": 10**400}, "overflows"),
        ({"layer_norm_eps": 1e100}, "float32"),
        (
            {"hidden_size": 8192, "num_hidden_layers": 32, "num_attention_heads": 64},
            "parameter bytes",
        ),
        ({"hidden_size": 16.0}, "integer"),
        ({"hidden_size": True}, "integer"),
        ({"hidden_size": None}, "null"),
        ({"hidden_size": 20, "num_attention_heads": 2}, "A3 conv groups"),
        ({"hidden_size": 24, "num_attention_heads": 5}, "divisible by num_attention_heads"),
        ({"image_size": [10, 16]}, "divisible by patch_size"),
        ({"image_size": [4096, 4096], "patch_size": 4}, "exceeds supported attention volume"),
        ({"distilled": True}, "distilled=true"),
        ({"output_a3_attentions": True}, "output_a3_attentions=true"),
        ({"output_a3_attentions": 1}, "boolean"),
        ({"qkv_bias": 1}, "boolean"),
        ({"max_token_length": 1}, "max_token_length"),
        ({"num_bpe_labels": 100}, "50257"),
        ({"num_wordpiece_labels": 100}, "30522"),
        ({"layer_norm_eps": 1e-46}, "layer_norm_eps"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"drop_rate": 1.0}, "drop_rate"),
    ],
)
def test_config_rejects_invalid_values(tmp_path: Path, overrides: dict, match: str) -> None:
    ckpt = _write_checkpoint(tmp_path / "bad_cfg", config_overrides=overrides)
    with pytest.raises(ValueError, match=match):
        cfg_mod.resolve_config(ckpt)


@pytest.mark.parametrize(
    "pre_overrides,match",
    [
        ({"feature_extractor_type": "CLIPImageProcessor"}, "ViTImageProcessor"),
        ({"image_processor_type": "ViTImageProcessor", "feature_extractor_type": None}, "null"),
        ({"do_normalize": True, "image_mean": [10**400, 0.0, 0.0]}, "overflows"),
        (
            {"do_normalize": True, "image_mean": [int(np.finfo(np.float32).max) + 1, 0.0, 0.0]},
            "overflows",
        ),
        ({"do_resize": False}, "do_resize=true"),
        ({"do_rescale": False}, "do_rescale=true"),
        ({"resample": 1}, "resample"),
        ({"resample": 3.0}, "integer"),
        ({"size": {"height": 32, "width": 128}}, "match config image_size"),
        ({"do_normalize": True, "image_std": [0.5, 0.0, 0.5]}, "positive"),
        ({"do_normalize": True, "image_std": [1e38, 1e38, 1e38]}, "degenerate"),
        (
            {
                "do_normalize": True,
                "image_mean": [float(2**24), 0.5, 0.5],
                "image_std": [1.0, 1.0, 1.0],
            },
            "degenerate",
        ),
        ({"do_normalize": True, "image_mean": [1e300, 0.0, 0.0]}, "float32"),
        ({"rescale_factor": 1e300}, "invalid"),
        ({"do_convert_rgb": False}, "do_convert_rgb"),
        ({"do_convert_rgb": None}, "null"),
    ],
)
def test_preprocessor_rejects_invalid_values(
    tmp_path: Path, pre_overrides: dict, match: str
) -> None:
    ckpt = _write_checkpoint(tmp_path / "bad_pre", preproc_overrides=pre_overrides)
    with pytest.raises(ValueError, match=match):
        cfg_mod.resolve_config(ckpt)


def test_json_rejects_duplicate_keys_and_raw_nul(tmp_path: Path) -> None:
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        cfg_mod.read_json_object(dup)

    nul = tmp_path / "nul.json"
    nul.write_bytes(b'{"a": 1}\x00')
    with pytest.raises(ValueError, match="NUL"):
        cfg_mod.read_json_object(nul)


def test_vocabularies_and_safetensors_validation(tmp_path: Path) -> None:
    ckpt = _write_checkpoint(tmp_path / "ckpt", with_weights=True)
    cfg = cfg_mod.resolve_config(ckpt)

    gpt2_path = tmp_path / "gpt2_vocab.json"
    gpt2_path.write_text(json.dumps(_gpt2_full_vocab()), encoding="utf-8")
    bert_path = tmp_path / "bert_vocab.txt"
    bert_path.write_text(_bert_full_vocab(), encoding="utf-8")

    vocabs = cfg_mod.resolve_vocabularies(ckpt, gpt2_path, bert_path, cfg)
    assert len(vocabs.char_tokens) == 6
    assert len(vocabs.bpe_tokens) == 50257
    assert len(vocabs.wp_tokens) == 30522

    bad_gpt2 = _gpt2_full_vocab()
    for tok, idx in list(bad_gpt2.items()):
        if idx == 300:
            del bad_gpt2[tok]
            bad_gpt2["€"] = 300
            break
    bad_gpt2_path = tmp_path / "bad_gpt2_vocab.json"
    bad_gpt2_path.write_text(json.dumps(bad_gpt2, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="non-GPT-2 byte-unicode"):
        cfg_mod.resolve_vocabularies(ckpt, bad_gpt2_path, bert_path, cfg)

    # Lone surrogate in vocab.json must be rejected with the invalid token ID before engine build.
    surrogate_ckpt = _write_checkpoint(tmp_path / "surrogate_ckpt", with_weights=False)
    (surrogate_ckpt / "vocab.json").write_text(
        '{"[GO]": 0, "[s]": 1, "\\ud800": 2, "a": 3, "b": 4, "c": 5}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="id 2 is not valid UTF-8"):
        cfg_mod.resolve_vocabularies(surrogate_ckpt, gpt2_path, bert_path, cfg)

    # Oversized > 8 MiB vocabulary (with valid <= 4 KiB tokens) must be rejected in build() before loading weights.
    num_big_chars = 2200
    huge_vocab_ckpt = _write_checkpoint(
        tmp_path / "huge_vocab_ckpt",
        config_overrides={"num_character_labels": num_big_chars},
        with_weights=False,
    )
    big_vocab = {"[GO]": 0, "[s]": 1}
    for idx in range(2, num_big_chars):
        big_vocab[f"t{idx:05d}_" + ("x" * 3900)] = idx
    (huge_vocab_ckpt / "vocab.json").write_text(json.dumps(big_vocab), encoding="utf-8")
    orig_resolve_aux = model_mod._resolve_aux_vocab_file
    model_mod._resolve_aux_vocab_file = lambda repo_id, _rev, _fn: (
        gpt2_path if "gpt2" in repo_id else bert_path
    )
    try:
        req = BuildRequest(
            model_dir=huge_vocab_ckpt,
            output_path=tmp_path / "huge.bundle",
            family="mgp_str",
            task="images_text_to_text",
            precision="fp32",
        )
        # Note huge_vocab_ckpt has NO model.safetensors: if _load_weights ran first, FileNotFoundError would raise!
        with pytest.raises(ValueError, match="vocabularies.json exceeds"):
            model_mod.build(req, writer=SimpleNamespace())
    finally:
        model_mod._resolve_aux_vocab_file = orig_resolve_aux

    loaded = model_mod._load_weights(ckpt, cfg)
    assert len(loaded) == len(cfg_mod.expected_weight_shapes(cfg))

    # Public build() emits trtmc.provenance.json alongside all family sections.
    import struct
    import sys

    import families.mgp_str as mgp_pkg
    from tensorrt_model_connect import build as public_build

    orig_aux = model_mod._resolve_aux_vocab_file
    orig_graph_mod = sys.modules.get("families.mgp_str.graph")
    had_pkg_attr = hasattr(mgp_pkg, "graph")
    orig_pkg_attr = getattr(mgp_pkg, "graph", None)
    stub_calls: list[str] = []
    stub = SimpleNamespace(build_engine=lambda *_a, **_kw: stub_calls.append("called") or b"PLAN")
    model_mod._resolve_aux_vocab_file = lambda repo_id, _rev, _fn: (
        gpt2_path if "gpt2" in repo_id else bert_path
    )
    sys.modules["families.mgp_str.graph"] = stub
    setattr(mgp_pkg, "graph", stub)
    try:
        out_bundle = tmp_path / "public.bundle"
        public_build(
            BuildRequest(
                model_dir=ckpt,
                output_path=out_bundle,
                family="mgp_str",
                task="images_text_to_text",
                precision="fp32",
            )
        )
        assert stub_calls == ["called"]
        with out_bundle.open("rb") as fh:
            assert fh.read(8) == b"BUNDLE\x01\x00"
            (hlen,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen).decode("utf-8"))
        assert set(header["sections"]) == {
            "model.plan",
            "runtime.json",
            "vocabularies.json",
            "vocabulary_provenance.json",
            "NOTICE",
            "APACHE_LICENSE_2_0.txt",
            "trtmc.provenance.json",
        }
        # Verify the native C++ envelope allowlist matches every section emitted by public_build().
        import os
        import re
        import subprocess

        pipeline_cpp = (
            Path(model_mod.__file__).resolve().parent / "runtime" / "pipeline.cpp"
        ).read_text(encoding="utf-8")
        m = re.search(r"allowed\s*\{([^}]*)\}", pipeline_cpp, re.S)
        assert m is not None
        cpp_allowed = set(re.findall(r'"([^"]+)"', m.group(1)))
        assert set(header["sections"]).issubset(cpp_allowed)
        native_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
        if native_dir:
            contract_bin = (
                Path(native_dir) / "families" / "mgp_str" / "test_mgp_str_runtime_contract"
            )
            if contract_bin.is_file():
                subprocess.run(
                    [str(contract_bin), "--validate-bundle-envelope", str(out_bundle)],
                    check=True,
                    timeout=30,
                )
    finally:
        model_mod._resolve_aux_vocab_file = orig_aux
        if orig_graph_mod is None:
            sys.modules.pop("families.mgp_str.graph", None)
        else:
            sys.modules["families.mgp_str.graph"] = orig_graph_mod
        if had_pkg_attr:
            setattr(mgp_pkg, "graph", orig_pkg_attr)
        else:
            delattr(mgp_pkg, "graph")

    # Wrong shape rejected
    bad_tensors = dict(loaded)
    bad_tensors["char_head.bias"] = np.zeros((7,), dtype=np.float32)
    save_file(bad_tensors, str(ckpt / "model.safetensors"))
    with pytest.raises(ValueError, match="char_head.bias shape"):
        model_mod._load_weights(ckpt, cfg)

    # Non-finite weight rejected
    nan_tensors = dict(loaded)
    nan_tensors["char_head.bias"] = np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    save_file(nan_tensors, str(ckpt / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        model_mod._load_weights(ckpt, cfg)

    # Missing recognition heads rejected
    headless = {k: v for k, v in loaded.items() if k.startswith("mgp_str.")}
    save_file(headless, str(ckpt / "model.safetensors"))
    with pytest.raises(ValueError, match="checkpoint tensor mismatch"):
        model_mod._load_weights(ckpt, cfg)


def test_offline_auxiliary_vocab_lookup_never_hits_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    cached_dir = tmp_path / "gpt2_cache"
    cached_dir.mkdir()
    (cached_dir / "vocab.json").write_text("{}", encoding="utf-8")

    def fake_snapshot_download(repo_id, revision=None, allow_patterns=None, local_files_only=False):
        calls.append({"repo_id": repo_id, "revision": revision, "local": local_files_only})
        if local_files_only and revision == "deadbeef":
            return str(cached_dir)
        raise LocalEntryNotFoundError("unpinned main or wrong revision must not be used")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    found = model_mod._resolve_aux_vocab_file("openai-community/gpt2", "deadbeef", "vocab.json")
    assert found == cached_dir / "vocab.json"
    assert calls == [{"repo_id": "openai-community/gpt2", "revision": "deadbeef", "local": True}]

    def always_missing(*args, **kwargs):
        raise LocalEntryNotFoundError("missing")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", always_missing)
    with pytest.raises(FileNotFoundError, match="requires cached openai-community/gpt2/vocab.json"):
        model_mod._resolve_aux_vocab_file("openai-community/gpt2", "deadbeef", "vocab.json")


def test_builder_rejects_unsupported_build_requests(tmp_path: Path) -> None:
    ckpt = _write_checkpoint(tmp_path / "ckpt", with_weights=False)
    base_kwargs = {
        "model_dir": ckpt,
        "output_path": tmp_path / "out.bundle",
        "family": "mgp_str",
        "task": "images_text_to_text",
        "precision": "fp32",
    }

    bad_requests = [
        ({"task": "image_to_token_features"}, ValueError),
        ({"backend": "trt_rtx"}, ValueError),
        ({"precision": "int8"}, ValueError),
        ({"quantization": "int4"}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"video_num_frames": 4}, NotImplementedError),
        ({"mtp_seq_len": 2}, NotImplementedError),
        ({"image_height": 64}, ValueError),
        ({"image_width": 64}, ValueError),
        ({"max_sequence_length": 10}, ValueError),
    ]
    for override, exc_type in bad_requests:
        req = BuildRequest(**{**base_kwargs, **override})
        with pytest.raises(exc_type):
            model_mod.build(req, writer=SimpleNamespace())


def test_e2e_selector_rejects_empty_explicit_match() -> None:
    class FakeConfig:
        def __init__(self, models=None, testcases=None):
            self._opts = {
                "--e2e-model": models or [],
                "--e2e-models-file": None,
                "--e2e-testcase": testcases or [],
            }

        def getoption(self, name):
            return self._opts.get(name)

    with pytest.raises(pytest.UsageError, match="mgp_str E2E is selected, but no case matches"):
        e2e_common.selected_cases(FakeConfig(models=["mgp_str"], testcases=["nonexistent-case"]))

    selected, enabled = e2e_common.selected_cases(FakeConfig(models=["other_family"]))
    assert enabled is True and selected == []

    # A non-E2E parametrized test in another family must not satisfy --e2e-testcase.
    non_e2e_item = SimpleNamespace(
        originalname="test_helper",
        name="test_helper[foreign-case]",
        fspath="/repo/families/other/tests/test_unit.py",
        callspec=SimpleNamespace(params={"case_name": "foreign-case"}),
    )
    fake_req_unknown = SimpleNamespace(
        config=FakeConfig(testcases=["foreign-case"]),
        session=SimpleNamespace(items=[non_e2e_item]),
    )
    with pytest.raises(pytest.fail.Exception, match="matches no E2E case"):
        e2e_common.require_case_or_other_owner("mgp-str-base", fake_req_unknown)

    # A real test_*e2e item in another family skips cleanly.
    foreign_e2e_item = SimpleNamespace(
        originalname="test_official_checkpoint_e2e",
        name="test_official_checkpoint_e2e[foreign-case]",
        fspath="/repo/families/other/tests/test_e2e.py",
        callspec=SimpleNamespace(params={"case_name": "foreign-case"}),
    )
    fake_req_owned = SimpleNamespace(
        config=FakeConfig(testcases=["foreign-case"]),
        session=SimpleNamespace(items=[foreign_e2e_item]),
    )
    with pytest.raises(pytest.skip.Exception, match="belongs to another family"):
        e2e_common.require_case_or_other_owner("mgp-str-base", fake_req_owned)


def test_community_gpu_ci_plan_stages_external_tokenizers_for_empty_hf_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(model_mod.__file__).resolve().parents[2]
    from families.mgp_str.reference import prepare as prep_mod
    from families.mgp_str.reference.adapter import load_reference_model
    from families.mgp_str.tests import common as e2e_common
    from tools.community_gpu_ci import family_plan

    plan = family_plan(repo_root, "mgp_str")
    assert set(plan.testcases) == {"mgp-str-base", "mgp-str-base-fp16", "mgp-str-base-bf16"}
    assert dict(plan.external_files) == {
        entry["path"]: entry["url"] for entry in prep_mod.EXPECTED_EXTERNAL_FILES
    }

    # Simulate Community GPU CI: empty HF_HOME (no GPT-2/BERT cache) + staged external_files in TRTMC_MGP_STR_MODEL_DIR.
    import sys

    import families.mgp_str as mgp_pkg
    import transformers
    from tokenizers import Tokenizer, decoders
    from tokenizers.models import BPE, WordPiece
    from tensorrt_model_connect import build as public_build

    ckpt = _write_checkpoint(tmp_path / "hub_ckpt", with_weights=True)
    ext_dir = tmp_path / "ext_staged"
    (ext_dir / "gpt2").mkdir(parents=True)
    (ext_dir / "bert").mkdir(parents=True)
    (ext_dir / "gpt2" / "added_tokens.json").write_text('{"<injected>": 99999}', encoding="utf-8")

    gpt2_vocab_dict, gpt2_merges = _gpt2_full_vocab_and_merges()
    gpt2_bytes = json.dumps(gpt2_vocab_dict, ensure_ascii=False).encode("utf-8")
    gpt2_merges_bytes = (
        "#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in gpt2_merges) + "\n"
    ).encode("utf-8")
    gpt2_tok = Tokenizer(BPE(vocab=gpt2_vocab_dict, merges=gpt2_merges))
    gpt2_tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True)
    gpt2_tok_json = gpt2_tok.to_str().encode("utf-8")

    bert_bytes = _bert_full_vocab().encode("utf-8")
    wp_lines = bert_bytes.decode("utf-8").removesuffix("\n").split("\n")
    wp_vocab_dict = {tok: idx for idx, tok in enumerate(wp_lines)}
    bert_tok = Tokenizer(
        WordPiece(vocab=wp_vocab_dict, unk_token="[UNK]", continuing_subword_prefix="##")
    )
    bert_tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    bert_tok_json = bert_tok.to_str().encode("utf-8")

    bpe_payloads = {
        "config.json": b'{"model_type": "gpt2"}',
        "vocab.json": gpt2_bytes,
        "merges.txt": gpt2_merges_bytes,
        "tokenizer.json": gpt2_tok_json,
        "tokenizer_config.json": b'{"model_max_length": 1024}',
    }
    wp_payloads = {
        "config.json": b'{"model_type": "bert"}',
        "vocab.txt": bert_bytes,
        "tokenizer.json": bert_tok_json,
        "tokenizer_config.json": b'{"do_lower_case": true, "model_max_length": 512}',
    }
    fake_sizes = {}
    fake_bpe_sizes = {}
    fake_wp_sizes = {}
    for fn, payload in bpe_payloads.items():
        (ext_dir / "gpt2" / fn).write_bytes(payload)
        fake_sizes[f"gpt2/{fn}"] = len(payload)
        fake_bpe_sizes[fn] = len(payload)
    for fn, payload in wp_payloads.items():
        (ext_dir / "bert" / fn).write_bytes(payload)
        fake_sizes[f"bert/{fn}"] = len(payload)
        fake_wp_sizes[fn] = len(payload)

    monkeypatch.setattr(prep_mod, "PINNED_EXTERNAL_FILE_BYTES", fake_sizes)
    monkeypatch.setattr(model_mod, "PINNED_BPE_FILE_BYTES", fake_bpe_sizes)
    monkeypatch.setattr(model_mod, "PINNED_WP_FILE_BYTES", fake_wp_sizes)
    monkeypatch.delenv("TRTMC_MGP_STR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("TRTMC_MGP_STR_MODEL_DIR", str(ext_dir))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor_cache"))

    pinned_rev = "5d06493b6b2a8c4c023d2c030175c03be30f4202"

    def snapshot_only_main_ckpt(
        repo_id, revision=None, allow_patterns=None, local_files_only=False
    ):
        assert local_files_only is True
        if repo_id == "alibaba-damo/mgp-str-base":
            assert revision == pinned_rev
            assert set(allow_patterns or ()) == set(e2e_common.CHECKPOINT_FILES)
            return str(ckpt)
        raise LocalEntryNotFoundError(f"empty HF cache has no {repo_id}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_only_main_ckpt)
    manifest = {"hf_id": "alibaba-damo/mgp-str-base", "hf_revision": pinned_rev}
    resolved_dir = e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work")
    resolved_dir2 = e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work")
    assert resolved_dir != resolved_dir2
    assert not (resolved_dir / "gpt2" / "added_tokens.json").exists()

    stub = SimpleNamespace(build_engine=lambda *_a, **_kw: b"PLAN")
    monkeypatch.setitem(sys.modules, "families.mgp_str.graph", stub)
    monkeypatch.setattr(mgp_pkg, "graph", stub, raising=False)
    built_bundle = tmp_path / "empty_cache.bundle"
    public_build(
        BuildRequest(
            model_dir=resolved_dir,
            output_path=built_bundle,
            family="mgp_str",
            task="images_text_to_text",
            precision="fp32",
        )
    )
    assert built_bundle.is_file()
    import struct

    with built_bundle.open("rb") as fh:
        assert fh.read(8) == b"BUNDLE\x01\x00"
        (hlen,) = struct.unpack("<Q", fh.read(8))
        bheader = json.loads(fh.read(hlen).decode("utf-8"))
        psec = bheader["sections"]["vocabulary_provenance.json"]
        fh.seek(16 + hlen + int(psec["offset"]))
        prov_json = json.loads(fh.read(int(psec["length"])).decode("utf-8"))
    assert prov_json["bpe"]["source"] == "colocated_model_dir"
    assert prov_json["wp"]["source"] == "colocated_model_dir"

    # Same-byte-length ID swap in BERT vocab.txt on disk must fail through BOTH resolve_checkpoint and public_build.
    swapped_wp = list(wp_lines)
    swapped_wp[2000], swapped_wp[2001] = swapped_wp[2001], swapped_wp[2000]
    swapped_wp_bytes = ("\n".join(swapped_wp) + "\n").encode("utf-8")
    assert len(swapped_wp_bytes) == len(bert_bytes)
    (ext_dir / "bert" / "vocab.txt").write_bytes(swapped_wp_bytes)
    with pytest.raises(ValueError, match="disagrees with vocab.txt"):
        e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_bad_wp")
    (ext_dir / "bert" / "vocab.txt").write_bytes(bert_bytes)

    bad_wp_coloc = e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_bad_wp_build")
    (bad_wp_coloc / "bert" / "vocab.txt").write_bytes(swapped_wp_bytes)
    with pytest.raises(ValueError, match="disagrees with vocab.txt"):
        public_build(
            BuildRequest(
                model_dir=bad_wp_coloc,
                output_path=tmp_path / "bad_wp.bundle",
                family="mgp_str",
                task="images_text_to_text",
                precision="fp32",
            )
        )

    # Same-byte-length ID swap in BOTH GPT-2 vocab.json and tokenizer.json on disk must fail through BOTH entry points.
    bpe_tokens_list = list(cfg_mod._parse_id_map(gpt2_bytes, 50257, "gpt2"))
    t_a, t_b = bpe_tokens_list[1000], bpe_tokens_list[1200]
    swapped_bpe_dict = dict(gpt2_vocab_dict)
    swapped_bpe_dict[t_a], swapped_bpe_dict[t_b] = swapped_bpe_dict[t_b], swapped_bpe_dict[t_a]
    swapped_bpe_bytes = json.dumps(swapped_bpe_dict, ensure_ascii=False).encode("utf-8")
    assert len(swapped_bpe_bytes) == len(gpt2_bytes)
    swapped_bpe_tok_obj = Tokenizer(BPE(vocab=swapped_bpe_dict, merges=gpt2_merges))
    swapped_bpe_tok_obj.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True)
    swapped_bpe_tok = swapped_bpe_tok_obj.to_str().encode("utf-8")
    bad_bpe_sizes = dict(fake_sizes, **{"gpt2/tokenizer.json": len(swapped_bpe_tok)})
    monkeypatch.setattr(prep_mod, "PINNED_EXTERNAL_FILE_BYTES", bad_bpe_sizes)
    monkeypatch.setattr(
        model_mod,
        "PINNED_BPE_FILE_BYTES",
        dict(fake_bpe_sizes, **{"tokenizer.json": len(swapped_bpe_tok)}),
    )
    (ext_dir / "gpt2" / "vocab.json").write_bytes(swapped_bpe_bytes)
    (ext_dir / "gpt2" / "tokenizer.json").write_bytes(swapped_bpe_tok)
    with pytest.raises(ValueError, match="merges.txt"):
        e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_bad_bpe")
    (ext_dir / "gpt2" / "vocab.json").write_bytes(gpt2_bytes)
    (ext_dir / "gpt2" / "tokenizer.json").write_bytes(gpt2_tok_json)
    monkeypatch.setattr(prep_mod, "PINNED_EXTERNAL_FILE_BYTES", fake_sizes)
    monkeypatch.setattr(model_mod, "PINNED_BPE_FILE_BYTES", fake_bpe_sizes)

    bad_bpe_coloc = e2e_common.resolve_checkpoint(
        manifest, work_dir=tmp_path / "work_bad_bpe_build"
    )
    (bad_bpe_coloc / "gpt2" / "vocab.json").write_bytes(swapped_bpe_bytes)
    (bad_bpe_coloc / "gpt2" / "tokenizer.json").write_bytes(swapped_bpe_tok)
    monkeypatch.setattr(
        model_mod,
        "PINNED_BPE_FILE_BYTES",
        dict(fake_bpe_sizes, **{"tokenizer.json": len(swapped_bpe_tok)}),
    )
    with pytest.raises(ValueError, match="merges.txt"):
        public_build(
            BuildRequest(
                model_dir=bad_bpe_coloc,
                output_path=tmp_path / "bad_bpe.bundle",
                family="mgp_str",
                task="images_text_to_text",
                precision="fp32",
            )
        )
    monkeypatch.setattr(model_mod, "PINNED_BPE_FILE_BYTES", fake_bpe_sizes)

    # Non-int ID (1.0 or True), unsupported version, swapped canonical byte IDs, and mutated decoder must fail.
    bad_ver_bpe = gpt2_tok_json.replace(b'"version":"1.0"', b'"version":"9.0"', 1)
    if bad_ver_bpe == gpt2_tok_json:
        bad_ver_bpe = gpt2_tok_json.replace(b'"version": "1.0"', b'"version": "9.0"', 1)
    assert len(bad_ver_bpe) == len(gpt2_tok_json)
    bad_ver_coloc = e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_bad_ver")
    (bad_ver_coloc / "gpt2" / "tokenizer.json").write_bytes(bad_ver_bpe)
    compiled_flag: list[bool] = []
    monkeypatch.setattr(
        stub, "build_engine", lambda *_a, **_kw: compiled_flag.append(True) or b"PLAN"
    )
    with pytest.raises(ValueError, match="version='1.0'"):
        public_build(
            BuildRequest(
                model_dir=bad_ver_coloc,
                output_path=tmp_path / "bad_ver.bundle",
                family="mgp_str",
                task="images_text_to_text",
                precision="fp32",
            )
        )
    assert compiled_flag == []

    # Swapping canonical GPT-2 byte IDs 10 and 11 must fail.
    swapped_canon_dict = dict(gpt2_vocab_dict)
    c10, c11 = bpe_tokens_list[10], bpe_tokens_list[11]
    swapped_canon_dict[c10], swapped_canon_dict[c11] = 11, 10
    swapped_canon_bytes = json.dumps(swapped_canon_dict, ensure_ascii=False).encode("utf-8")
    with pytest.raises(ValueError, match="canonical GPT-2 byte order"):
        cfg_mod.resolve_vocabularies(
            ckpt, swapped_canon_bytes, bert_bytes, cfg_mod.resolve_config(ckpt)
        )

    # Valid colocated tokenizers must ignore corrupt staged external_files without aborting.
    full_coloc = e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_full_coloc")
    (ext_dir / "bert" / "vocab.txt").write_bytes(swapped_wp_bytes)
    monkeypatch.setenv("TRTMC_MGP_STR_CHECKPOINT_DIR", str(full_coloc))
    assert e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work_unused") == full_coloc
    _ = e2e_common.load_pinned_processor(
        full_coloc,
        [
            {"repo_id": "openai-community/gpt2", "revision": model_mod.BPE_REVISION},
            {"repo_id": "google-bert/bert-base-uncased", "revision": model_mod.WP_REVISION},
        ],
    )
    monkeypatch.delenv("TRTMC_MGP_STR_CHECKPOINT_DIR", raising=False)
    (ext_dir / "bert" / "vocab.txt").write_bytes(bert_bytes)

    bad_dec_json = dict(json.loads(bert_tok_json))
    bad_dec_json["decoder"] = {"type": "WordPiece", "prefix": "@@", "cleanup": True}
    with pytest.raises(ValueError, match="WordPiece decoder"):
        cfg_mod.validate_wp_tokenizer_bundle(
            dict(wp_payloads, **{"tokenizer.json": json.dumps(bad_dec_json).encode("utf-8")}),
            tuple(wp_lines),
        )
    bad_float_id = dict(json.loads(bert_tok_json))
    bad_float_id["model"] = dict(bad_float_id["model"])
    bad_float_id["model"]["vocab"] = dict(bad_float_id["model"]["vocab"], **{wp_lines[1]: 1.0})
    with pytest.raises(ValueError, match="disagrees with vocab.txt"):
        cfg_mod.validate_wp_tokenizer_bundle(
            dict(wp_payloads, **{"tokenizer.json": json.dumps(bad_float_id).encode("utf-8")}),
            tuple(wp_lines),
        )
    bad_bool_id = dict(json.loads(gpt2_tok_json))
    bad_bool_id["model"] = dict(bad_bool_id["model"])
    bad_bool_id["model"]["vocab"] = dict(bad_bool_id["model"]["vocab"], **{'"': True})
    with pytest.raises(ValueError, match="disagrees with vocab.json"):
        cfg_mod.validate_bpe_tokenizer_bundle(
            dict(bpe_payloads, **{"tokenizer.json": json.dumps(bad_bool_id).encode("utf-8")}),
            tuple(bpe_tokens_list),
        )

    # Incomplete colocated directory (missing ONLY gpt2/tokenizer.json) must fail naming gpt2/tokenizer.json.
    incomplete_ckpt = e2e_common.resolve_checkpoint(
        manifest, work_dir=tmp_path / "work_inc_only_tok"
    )
    (incomplete_ckpt / "gpt2" / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"gpt2/tokenizer\.json"):
        public_build(
            BuildRequest(
                model_dir=incomplete_ckpt,
                output_path=tmp_path / "inc.bundle",
                family="mgp_str",
                task="images_text_to_text",
                precision="fp32",
            )
        )

    # Separately verify load_pinned_processor isolates allowlisted files even if an extra sidecar sits in the overlay.
    (resolved_dir / "gpt2" / "added_tokens.json").write_text(
        '{"<injected2>": 99998}', encoding="utf-8"
    )
    seen_gpt2_files: list[set[str]] = []
    orig_gpt2_from_pretrained = transformers.GPT2TokenizerFast.from_pretrained

    def spy_gpt2_from_pretrained(directory, *args, **kwargs):
        seen_gpt2_files.append({p.name for p in Path(directory).iterdir()})
        return orig_gpt2_from_pretrained(directory, *args, **kwargs)

    monkeypatch.setattr(transformers.GPT2TokenizerFast, "from_pretrained", spy_gpt2_from_pretrained)
    proc = e2e_common.load_pinned_processor(
        resolved_dir,
        [
            {"repo_id": "openai-community/gpt2", "revision": model_mod.BPE_REVISION},
            {"repo_id": "google-bert/bert-base-uncased", "revision": model_mod.WP_REVISION},
        ],
    )
    assert seen_gpt2_files == [set(prep_mod.BPE_TOKENIZER_FILES)]
    assert "<injected2>" not in proc.bpe_tokenizer.get_vocab()

    # Verify fractional mlp_ratio (e.g. hidden_size=56, mlp_ratio=1.09 -> mlp_hidden_dim=61) round-trips in load_reference_model.
    frac_ckpt = _write_checkpoint(
        tmp_path / "frac_mlp_ckpt",
        config_overrides={"hidden_size": 56, "num_attention_heads": 1, "mlp_ratio": 1.09},
        with_weights=True,
    )
    frac_model = load_reference_model(frac_ckpt, local_files_only=True)
    assert frac_model.config.mlp_ratio == 1.09

    broken_dir = tmp_path / "broken_override"
    broken_dir.mkdir()
    (broken_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("TRTMC_MGP_STR_MODEL_DIR", str(broken_dir))
    with pytest.raises(AssertionError, match="missing"):
        e2e_common.resolve_checkpoint(manifest, work_dir=tmp_path / "work2")
