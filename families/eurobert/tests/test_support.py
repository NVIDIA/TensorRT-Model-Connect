# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.eurobert.model import build
from families.eurobert.support import describe
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize(
    ("architecture", "supported"),
    [
        ("EuroBertForTokenClassification", True),
        ("EuroBertForMaskedLM", False),
        ("EuroBertForSequenceClassification", False),
        ("EuroBertModel", False),
    ],
)
def test_family_owns_only_the_token_head(architecture, supported):
    metadata = ModelMetadata(
        config={"model_type": "eurobert", "architectures": [architecture]}, model_index={}
    )
    result = describe(metadata)
    if supported:
        assert result.tasks == ("text_to_head_scores",)
        assert result.default_task == "text_to_head_scores"
        assert result.default_precision == "fp16"
    else:
        assert result is None


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_rejects_unsupported_precision_build(tmp_path, precision):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "never-built.bundle",
        family="eurobert",
        task="text_to_head_scores",
        precision=precision,
    )
    with pytest.raises(ValueError, match="fp16 or fp32 engines"):
        build(request, None)


def test_shape_profile_setter_has_no_return(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from families.eurobert.model import _build_engine

    def set_shape(name, minimum, optimum, maximum):
        assert (name, minimum, optimum, maximum) == ("input_ids", (1,), (64,), (512,))

    profile = SimpleNamespace(set_shape=set_shape)
    config = SimpleNamespace(clear_flag=lambda flag: None, add_optimization_profile=lambda p: 0)
    builder = SimpleNamespace(
        create_network=lambda flags: object(),
        create_builder_config=lambda: config,
        create_optimization_profile=lambda: profile,
        build_serialized_network=lambda *args: b"plan",
    )
    trt = SimpleNamespace(
        Logger=type("Logger", (), {"WARNING": 1, "__init__": lambda self, level: None}),
        Builder=lambda logger: builder,
        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=0),
        BuilderFlag=SimpleNamespace(TF32=0),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(
        sys.modules, "families.eurobert.weights", SimpleNamespace(load_weights=lambda *args: {})
    )
    monkeypatch.setitem(
        sys.modules,
        "families.eurobert.graph",
        SimpleNamespace(INPUT_NAME="input_ids", build_network=lambda *args: object()),
    )

    assert _build_engine(None, tmp_path, 512, False) == b"plan"
