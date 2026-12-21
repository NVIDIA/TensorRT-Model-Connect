# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


def test_fp32_branch_folding_preserves_large_finite_values():
    from families.pp_ocrv5_mobile_rec.weights import fold_batch_norm

    kernel, bias = fold_batch_norm(
        np.array([[[[60_000.0]]]], dtype=np.float32),
        np.array([2.0], dtype=np.float32),
        np.array([60_000.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
    )
    assert kernel.dtype == bias.dtype == np.float32
    np.testing.assert_allclose(kernel.item(), 120_000.0, rtol=1e-5)
    np.testing.assert_array_equal(bias, [60_000.0])


def test_negative_batch_norm_variance_is_rejected():
    from families.pp_ocrv5_mobile_rec.weights import fold_batch_norm

    scalar = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="variance"):
        fold_batch_norm(np.ones((1, 1, 1, 1), dtype=np.float32), scalar, scalar, scalar, -scalar)


def test_ctc_vocabulary_keeps_duplicate_glyphs_as_distinct_ids():
    from families.pp_ocrv5_mobile_rec.support import validate_processor

    characters = ["blank", *map(str, range(835)), "é", "é"]
    config = {
        "model_type": "pp_ocrv5_mobile_rec",
        "do_convert_rgb": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_pad": True,
        "max_image_width": 3200,
        "size": {"height": 48, "width": 320},
        "pad_size": {"height": 48, "width": 320},
        "character_list": characters,
    }
    assert validate_processor(config) == characters


def test_conflicting_explicit_e2e_selectors_fail_instead_of_skipping():
    from .test_e2e import _selected_cases

    with pytest.raises(pytest.UsageError, match="no case"):
        _selected_cases({"latin-pp-ocrv5-mobile-backbone"}, {"latin-pp-ocrv5-mobile-rec-cafe"})
    assert _selected_cases(set(), {"another-family-case"}) == []
    with pytest.raises(pytest.UsageError, match="unknown"):
        _selected_cases(set(), {"latin-pp-ocrv5-mobile-rec-typo", "another-family-case"})
    with pytest.raises(pytest.UsageError, match="unknown"):
        _selected_cases(set(), {"latin-pp-ocrv5-mobile-rec-typo"}, own_only=True)
