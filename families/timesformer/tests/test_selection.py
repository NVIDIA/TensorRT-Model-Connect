# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from families.timesformer.tests.test_e2e import CASE, pytest_generate_tests


def test_mixed_selection_defers_to_the_collected_case_owner():
    options = {
        "--e2e-model": ["timesformer,vivit"],
        "--e2e-testcase": ["vivit-b-16x2-fp32"],
        "--e2e-models-file": None,
    }
    generated = []
    metafunc = SimpleNamespace(
        fixturenames=["case_name"],
        config=SimpleNamespace(getoption=options.__getitem__),
        parametrize=lambda name, values: generated.extend(values),
    )
    pytest_generate_tests(metafunc)
    assert [parameter.values for parameter in generated] == [(None,)]

    generated.clear()
    options["--e2e-testcase"] = [CASE["name"]]
    pytest_generate_tests(metafunc)
    assert [parameter.values for parameter in generated] == [(CASE["name"],)]
