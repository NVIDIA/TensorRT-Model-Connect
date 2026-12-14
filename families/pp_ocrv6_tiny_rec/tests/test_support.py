# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from types import SimpleNamespace

import pytest

from families.pp_ocrv6_tiny_rec.support import MODEL, describe, validate_processor


def test_only_claims_tiny_recognition():
    support = describe(SimpleNamespace(config=MODEL))
    assert support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text",)
    mutant = copy.deepcopy(MODEL)
    mutant["backbone_config"]["block_configs"][2][0][3] = [2, 2]
    assert describe(SimpleNamespace(config=mutant)) is None


@pytest.mark.parametrize("field,value", [("do_pad", 1), ("max_image_width", 3201)])
def test_rejects_incompatible_processor(field, value):
    with pytest.raises(ValueError, match=field):
        validate_processor({field: value})
