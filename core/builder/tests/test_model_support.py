# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tensorrt_model_connect as trtmc
from tensorrt_model_connect.model_support import (
    AmbiguousFamilyError,
    FamilyResolutionError,
    FamilySupport,
    ModelMetadata,
    Variant,
    _family_directories,
    family_support,
    load_model_metadata,
    resolve_external_family_request,
    resolve_family,
    resolve_local_model,
    validate_external_family_dir,
)
from . import block_huggingface_hub, make_external_family, make_external_model


def test_family_support_matches_exact_model_architecture_or_pipeline() -> None:
    describe = family_support(
        model_types=("example-model",),
        architectures=("ExampleForGeneration",),
        pipeline_classes=("ExamplePipeline",),
        required_files=("owner/config.yaml",),
        tasks=("generation", "editing"),
        default_task="generation",
    )

    expected = FamilySupport(("generation", "editing"), "generation")
    assert describe(ModelMetadata({"model_type": "example_model"}, {})) == expected
    assert describe(ModelMetadata({"architectures": ["ExampleForGeneration"]}, {})) == expected
    assert describe(ModelMetadata({}, {"_class_name": "ExamplePipeline"})) == expected
    assert describe(ModelMetadata({}, {}, ("owner/config.yaml",))) == expected
    assert describe(ModelMetadata({"model_type": "other"}, {})) is None


def test_family_support_rejects_invalid_declarations() -> None:
    with pytest.raises(ValueError, match="model identity"):
        family_support(tasks=("generation",), default_task="generation")
    with pytest.raises(ValueError, match="default_task"):
        FamilySupport(tasks=("generation",), default_task="editing")
    with pytest.raises(ValueError, match="lowercase identifiers"):
        FamilySupport(tasks=("not-valid",), default_task="not-valid")
    with pytest.raises(ValueError, match="default_precision"):
        FamilySupport(tasks=("generation",), default_task="generation", default_precision="int8")


def test_load_model_metadata_reads_only_standard_identity_files(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"model_type":"gpt2","architectures":["GPT2LMHeadModel"]}',
        encoding="utf-8",
    )
    (tmp_path / "model_index.json").write_text(
        '{"_class_name":"ExamplePipeline"}', encoding="utf-8"
    )

    metadata = load_model_metadata(tmp_path)

    assert metadata.model_type == "gpt2"
    assert metadata.architectures == ("GPT2LMHeadModel",)
    assert metadata.pipeline_class == "ExamplePipeline"
    assert metadata.files == ("config.json", "model_index.json")


def test_load_model_metadata_reads_modular_pipeline_identity(tmp_path: Path) -> None:
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"ExampleModularPipeline"}', encoding="utf-8"
    )
    metadata = load_model_metadata(tmp_path)
    assert metadata.pipeline_class == "ExampleModularPipeline"
    assert metadata.files == ("modular_model_index.json",)


def test_standard_pipeline_identity_takes_precedence_over_modular(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text(
        '{"_class_name":"ExamplePipeline"}', encoding="utf-8"
    )
    (tmp_path / "modular_model_index.json").write_text("invalid JSON", encoding="utf-8")
    assert load_model_metadata(tmp_path).pipeline_class == "ExamplePipeline"


def test_invalid_modular_pipeline_identity_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "modular_model_index.json").write_text("invalid JSON", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read model metadata"):
        load_model_metadata(tmp_path)


def test_load_model_metadata_keeps_exact_snapshot_files_without_root_json(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "manifest.ocdbt").write_text("owned", encoding="utf-8")

    metadata = load_model_metadata(tmp_path)

    assert metadata.config == {}
    assert metadata.model_index == {}
    assert metadata.files == ("checkpoint/manifest.ocdbt",)


def test_load_model_metadata_discovers_a_modular_pipeline(tmp_path: Path) -> None:
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"ExampleModularPipeline"}', encoding="utf-8"
    )

    metadata = load_model_metadata(tmp_path)

    assert metadata.pipeline_class == "ExampleModularPipeline"
    assert metadata.files == ("modular_model_index.json",)


def test_standard_pipeline_index_takes_precedence_over_modular_index(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"ExampleModularPipeline"}', encoding="utf-8"
    )

    assert load_model_metadata(tmp_path).model_index == {}


@pytest.mark.parametrize("content", ["{", "[]"])
def test_modular_index_does_not_mask_an_invalid_standard_index(
    tmp_path: Path, content: str
) -> None:
    (tmp_path / "model_index.json").write_text(content, encoding="utf-8")
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"ExampleModularPipeline"}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="model metadata"):
        load_model_metadata(tmp_path)


def test_resolve_family_requires_exactly_one_match(monkeypatch) -> None:
    metadata = ModelMetadata({"model_type": "owned"}, {})
    directories = [Path("alpha"), Path("beta")]
    modules = {
        "families.alpha.support": SimpleNamespace(
            describe=lambda value: FamilySupport(("generation",), "generation")
        ),
        "families.beta.support": SimpleNamespace(describe=lambda value: None),
    }
    imported: list[str] = []

    def fake_import(name: str):
        imported.append(name)
        return modules[name]

    support_module = importlib.import_module("tensorrt_model_connect.model_support")
    monkeypatch.setattr(support_module, "_family_directories", lambda: directories)
    monkeypatch.setattr(importlib, "import_module", fake_import)

    assert resolve_family(metadata) == (
        "alpha",
        FamilySupport(("generation",), "generation"),
    )
    assert imported == ["families.alpha.support", "families.beta.support"]

    modules["families.alpha.support"] = SimpleNamespace(describe=lambda value: None)
    with pytest.raises(ValueError, match="no family supports"):
        resolve_family(metadata)

    modules["families.alpha.support"] = SimpleNamespace(
        describe=lambda value: FamilySupport(("generation",), "generation")
    )
    modules["families.beta.support"] = modules["families.alpha.support"]
    with pytest.raises(AmbiguousFamilyError, match="multiple families.*alpha, beta") as error:
        resolve_family(metadata)
    assert error.value.matches == (
        ("alpha", FamilySupport(("generation",), "generation")),
        ("beta", FamilySupport(("generation",), "generation")),
    )


def test_explicit_family_selects_only_that_compatible_owner(monkeypatch) -> None:
    metadata = ModelMetadata({"model_type": "shared"}, {})
    directories = [Path("alpha"), Path("beta")]
    modules = {
        "families.alpha.support": SimpleNamespace(
            describe=lambda value: FamilySupport(("generation",), "generation")
        ),
        "families.beta.support": SimpleNamespace(
            describe=lambda value: FamilySupport(("editing",), "editing")
        ),
    }
    imported = []

    support_module = importlib.import_module("tensorrt_model_connect.model_support")
    monkeypatch.setattr(support_module, "_family_directories", lambda: directories)

    def fake_import(name: str):
        imported.append(name)
        return modules[name]

    monkeypatch.setattr(importlib, "import_module", fake_import)

    assert resolve_family(metadata, "beta") == (
        "beta",
        FamilySupport(("editing",), "editing"),
    )
    assert imported == ["families.beta.support"]


def test_explicit_family_rejects_unknown_or_incompatible_selection(monkeypatch) -> None:
    metadata = ModelMetadata({"model_type": "shared"}, {})
    directories = [Path("alpha")]
    support_module = importlib.import_module("tensorrt_model_connect.model_support")
    monkeypatch.setattr(support_module, "_family_directories", lambda: directories)

    with pytest.raises(FamilyResolutionError, match="unknown family 'missing'.*omit --family"):
        resolve_family(metadata, "missing")

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: SimpleNamespace(describe=lambda value: None),
    )
    with pytest.raises(
        FamilyResolutionError, match="family 'alpha' does not support.*omit --family"
    ):
        resolve_family(metadata, "alpha")


@pytest.mark.parametrize(
    ("model_type", "expected_family"),
    [
        ("gpt_neox", "gpt_neox"),
        ("phi_moe", "phi_moe"),
        ("qwen2_moe", "qwen_moe"),
        ("sam2", "sam2"),
    ],
)
def test_specific_model_identity_never_falls_through_to_a_broad_family(
    model_type: str, expected_family: str
) -> None:
    family, _ = resolve_family(ModelMetadata({"model_type": model_type}, {}))
    assert family == expected_family


def test_rootless_moge_sentinel_does_not_steal_a_config_owned_checkpoint() -> None:
    family, _ = resolve_family(
        ModelMetadata(
            {"model_type": "gpt2"},
            {},
            ("config.json", "model.pt"),
        )
    )
    assert family == "gpt2"

    family, _ = resolve_family(ModelMetadata({}, {}, ("model.pt",)))
    assert family == "moge"


def test_qwen38_marker_has_one_owner() -> None:
    family, _ = resolve_family(
        ModelMetadata(
            {
                "model_type": "qwen3_5",
                "text_config": {"output_gate_type": "sigmoid"},
            },
            {},
        )
    )
    assert family == "qwen3_8"


@pytest.mark.parametrize(
    ("metadata", "expected_family"),
    [
        (
            ModelMetadata(
                {
                    "model_type": "t5",
                    "architectures": ["ChronosBoltModelForForecasting"],
                },
                {},
            ),
            "chronos_bolt",
        ),
        (
            ModelMetadata(
                {"model_type": "t5", "architectures": ["T5ForConditionalGeneration"]},
                {},
            ),
            "t5",
        ),
        (
            ModelMetadata({"model_name": "Lance", "organization": "bytedance-research"}, {}),
            "lance",
        ),
        (
            ModelMetadata(
                {
                    "_rnnt_merge_info": {},
                    "model": {"speech_generation": {}, "stt": {}},
                },
                {},
            ),
            "nemotron_voicechat",
        ),
        (
            ModelMetadata({"architecture": "vit_base_patch16_224"}, {}),
            "timm_vit",
        ),
        (
            ModelMetadata({"architecture": "vit_small_patch16_dinov3_qkvb"}, {}),
            "dinov3",
        ),
        (
            ModelMetadata(
                {},
                {},
                (
                    "config.yaml",
                    "dit/sana_wm_1600m_720p.safetensors",
                    "refiner/transformer/config.json",
                ),
            ),
            "sana_wm",
        ),
        (
            ModelMetadata({}, {}, ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt")),
            "sam2",
        ),
        (
            ModelMetadata({}, {}, ("magpie_tts_multilingual_357m.nemo",)),
            "magpie_tts",
        ),
        (
            ModelMetadata(
                {},
                {},
                (
                    "ELF-B-owt.yml",
                    "checkpoint_0/_CHECKPOINT_METADATA",
                    "checkpoint_0/manifest.ocdbt",
                ),
            ),
            "elf_flow",
        ),
    ],
)
def test_family_owned_exact_metadata_shapes_resolve_without_priority(
    metadata: ModelMetadata, expected_family: str
) -> None:
    family, _ = resolve_family(metadata)
    assert family == expected_family


def test_family_support_carries_declared_variants() -> None:
    variants = (Variant("bf16"), Variant("bf16", "fp8", status="experimental"))
    describe = family_support(
        model_types=("example",),
        tasks=("generation",),
        default_task="generation",
        default_precision="bf16",
        variants=variants,
    )

    support = describe(ModelMetadata({"model_type": "example"}, {}))
    assert support is not None
    assert support.variants == variants


@pytest.mark.parametrize(
    "arguments",
    [
        {"precision": "BF16"},
        {"precision": "bf16", "quantization": "none"},
        {"precision": "bf16", "quantization": "FP8"},
        {"precision": "bf16", "status": "qualified"},
        {"precision": "bf16", "manifests": ("a", "a")},
        {"precision": "bf16", "manifests": ("",)},
    ],
)
def test_variant_rejects_invalid_declarations(arguments: dict) -> None:
    with pytest.raises(ValueError):
        Variant(**arguments)


def test_family_support_rejects_duplicate_variants() -> None:
    with pytest.raises(ValueError, match="unique"):
        FamilySupport(("generation",), "generation", variants=(Variant("fp16"), Variant("fp16")))


def test_ambiguous_family_error_carries_support_resolution_phase() -> None:
    err = AmbiguousFamilyError((("fam_a", object()), ("fam_b", object())))
    assert "[support_resolution]" in str(err)


def test_top_level_package_reexports_external_family_types() -> None:
    assert trtmc.FamilySupport is FamilySupport
    assert trtmc.ModelMetadata is ModelMetadata
    assert "FamilySupport" in trtmc.__all__
    assert "ModelMetadata" in trtmc.__all__


def test_resolve_local_model_requires_existing_directory_without_hub(
    tmp_path: Path,
) -> None:
    with block_huggingface_hub():
        model_dir = tmp_path / "checkpoint"
        model_dir.mkdir()
        assert resolve_local_model(model_dir) == model_dir

        not_a_dir = tmp_path / "weights.safetensors"
        not_a_dir.write_bytes(b"data")
        with pytest.raises(ValueError, match="not a directory"):
            resolve_local_model(not_a_dir)

        with pytest.raises(ValueError, match="does not exist"):
            resolve_local_model("org/private-model")


@pytest.mark.parametrize("bad_name", ["PrivateFamily", "private-family", "1private"])
def test_validate_external_family_dir_rejects_invalid_identifiers(
    tmp_path: Path, bad_name: str
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    bad_dir = make_external_family(tmp_path, family_name=bad_name)
    with pytest.raises(ValueError, match="lowercase identifier"):
        validate_external_family_dir(bad_dir, model_dir)


def test_validate_external_family_dir_rejects_bad_paths_and_overlaps(tmp_path: Path) -> None:
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()

    with pytest.raises(ValueError, match="does not exist"):
        validate_external_family_dir(tmp_path / "missing_family", model_dir)

    regular_file = tmp_path / "plain_file"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        validate_external_family_dir(regular_file, model_dir)

    no_model = tmp_path / "no_model_family"
    no_model.mkdir()
    (no_model / "support.py").write_text("def describe(m): return None\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required file model.py"):
        validate_external_family_dir(no_model, model_dir)

    nested = make_external_family(model_dir)
    symlink_family = tmp_path / "alias_family"
    symlink_family.symlink_to(nested)
    parent_family = make_external_family(tmp_path, family_name="outer_family")
    inner_model = parent_family / "ckpt"
    inner_model.mkdir()
    same_dir = make_external_family(tmp_path, family_name="same_dir")
    for family_path, ckpt_path in (
        (nested, model_dir),
        (symlink_family, model_dir),
        (parent_family, inner_model),
        (same_dir, same_dir),
    ):
        with pytest.raises(ValueError, match="must not overlap"):
            validate_external_family_dir(family_path, ckpt_path)


def test_resolve_external_family_request_symlink_builtin_conflict_and_errors(
    tmp_path: Path,
) -> None:
    model_dir = make_external_model(tmp_path)
    sentinel = tmp_path / "ran.txt"
    builtin_family = _family_directories()[0].name
    conflict = make_external_family(
        tmp_path,
        family_name=builtin_family,
        support_code=f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n",
    )
    with pytest.raises(FamilyResolutionError, match="conflicts with a built-in family"):
        resolve_external_family_request(conflict, model_dir)
    assert not sentinel.exists()

    real_dir = make_external_family(
        tmp_path / "real",
        extra_files={"__init__.py": "raise AssertionError('__init__.py must not run')\n"},
    )
    link_dir = tmp_path / "Not-A-Valid-Link-Name"
    link_dir.symlink_to(real_dir)
    before_path = list(sys.path)
    before_modules = set(sys.modules)
    resolved_model, resolved = resolve_external_family_request(link_dir, model_dir)
    assert resolved_model == model_dir
    assert resolved.family_id == "private_forecast"
    assert resolved.family_dir == real_dir.resolve()
    assert resolved.support.default_task == "series_to_point_forecast"
    assert list(sys.path) == before_path
    assert not [name for name in set(sys.modules) - before_modules if "_trtmc_ext_support_" in name]

    other_model = make_external_model(tmp_path, "other_ckpt", model_type="other")
    for family_name, support_code, exc_type, pattern in (
        ("unmatched_family", None, ValueError, "does not support model"),
        ("missing_describe", "X = 1\n", RuntimeError, "support.describe"),
        ("bad_return", "def describe(metadata): return 'invalid'\n", TypeError, "invalid value"),
        (
            "bad_import",
            "import nonexistent_private_dep_xyz\ndef describe(m): return None\n",
            ImportError,
            "nonexistent_private_dep_xyz",
        ),
    ):
        family_dir = make_external_family(
            tmp_path / "errs", family_name=family_name, support_code=support_code
        )
        with pytest.raises(exc_type, match=pattern):
            resolve_external_family_request(family_dir, other_model)

    for bad_name, content, pattern in (
        ("malformed_ckpt", "{not valid json", "config.json"),
        ("non_object_ckpt", "[1, 2, 3]", "JSON object"),
    ):
        bad_ckpt = tmp_path / bad_name
        bad_ckpt.mkdir()
        (bad_ckpt / "config.json").write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            resolve_external_family_request(real_dir, bad_ckpt)
