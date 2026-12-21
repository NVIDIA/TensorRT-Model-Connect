# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from .test_e2e import _verify_selected_case


def test_selection_accepts_sibling_case_parameter():
    from types import SimpleNamespace

    config = SimpleNamespace(getoption=lambda _: ["sibling-case"])
    item = SimpleNamespace(
        originalname="test_sibling_e2e",
        callspec=SimpleNamespace(params={"sibling_case": "sibling-case"}),
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[item]))
    with pytest.raises(pytest.skip.Exception):
        _verify_selected_case(request)
