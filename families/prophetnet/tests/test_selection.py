# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.prophetnet.tests.conftest import pytest_collection_modifyitems


def test_mixed_collection_preserves_sibling_selectors_and_rejects_typos():
    own = Path(__file__).parent / "test_e2e.py"
    sibling = own.parent.parent.parent / "sibling" / "tests" / "test_e2e.py"
    items = [
        SimpleNamespace(
            path=own,
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(
                params={"case_name": "prophetnet-museum"}, id="prophetnet-museum"
            ),
            get_closest_marker=lambda _: None,
        ),
        SimpleNamespace(
            path=sibling,
            originalname="test_sibling_e2e",
            callspec=SimpleNamespace(
                params={"dlrm_case": "sibling-example", "precision": "bridge"}, id="sibling-example"
            ),
            get_closest_marker=lambda _: None,
        ),
        SimpleNamespace(
            path=sibling,
            originalname="test_e2e",
            callspec=SimpleNamespace(params={"case": {"name": "clef-invoice"}}, id="clef-invoice"),
            get_closest_marker=lambda _: None,
        ),
    ]
    requested = ["prophetnet-museum", "sibling-example", "clef-invoice"]
    config = SimpleNamespace(getoption=lambda name: requested if name == "--e2e-testcase" else None)
    pytest_collection_modifyitems(config, items)
    requested.append("bridge")
    with pytest.raises(pytest.UsageError, match="bridge"):
        pytest_collection_modifyitems(config, items)
