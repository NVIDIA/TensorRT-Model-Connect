# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.slanext.support import describe


@pytest.mark.parametrize("architectures", [(), ("SLANeXtForTableRecognition",)])
def test_published_model_type_with_or_without_architecture(architectures):
    support = describe(SimpleNamespace(model_type="slanext", architectures=architectures))
    assert support is not None
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}
    assert ("fp16", "fp8") in {
        (variant.precision, variant.quantization) for variant in support.variants
    }


@pytest.mark.parametrize(
    "model_type,architectures",
    [("slanet", ("SLANetForTableRecognition",)), ("slanext", ("SLANeXtSLAHead",))],
)
def test_rejects_neighboring_slanet_and_text_only_projection(model_type, architectures):
    assert describe(SimpleNamespace(model_type=model_type, architectures=architectures)) is None
