# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from families.canine.tests.test_e2e import _known_testcases


def test_unrelated_pytest_parameter_does_not_register_e2e_case():
    items = [
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(params={"case_name": "valid"}),
        ),
        SimpleNamespace(
            originalname="test_reference_e2e", callspec=SimpleNamespace(params={"case_name": None})
        ),
        SimpleNamespace(
            originalname="test_unit", callspec=SimpleNamespace(params={"case_name": "unrelated"})
        ),
        SimpleNamespace(originalname="test_unparametrized_e2e"),
    ]
    assert _known_testcases(items) == {"valid"}
