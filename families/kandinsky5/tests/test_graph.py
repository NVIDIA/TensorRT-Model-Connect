# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the affine and non-affine RMS export against PyTorch."""

import pytest


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("epsilon", [None, 1e-6])
def test_explicit_rms_matches_pytorch(affine, epsilon):
    import torch
    from families.kandinsky5.graph import RootMeanSquareNorm

    torch.manual_seed(42)
    original = torch.nn.RMSNorm(128, eps=epsilon, elementwise_affine=affine)
    with torch.inference_mode():
        if affine:
            original.weight.uniform_(0.5, 1.5)
        values = torch.randn(1, 1024, 20, 128)
        torch.testing.assert_close(
            RootMeanSquareNorm(original)(values), original(values), atol=2e-6, rtol=1e-5
        )


def test_prompt_tables_preserve_html5_edge_cases(tmp_path):
    from families.kandinsky5.runtime.generate_prompt_tables import main

    header = tmp_path / "prompt_tables.h"
    main(header)
    named, remainder = header.read_text(encoding="utf-8").split("kNamedReferences[] = {\n", 1)[
        1
    ].split("};", 1)
    names = [line.split('"')[1] for line in named.splitlines()]
    assert names == sorted(set(names))
    assert r'{"amp", "\x26"}' in named
    assert r'{"amp;", "\x26"}' in named
    assert r'{"NotEqualTilde;", "\xe2\x89\x82\xcc\xb8"}' in named
    assert r'{0x80, "\xe2\x82\xac"}' in remainder
    assert '{0xfdd0, ""}' in remainder
    whitespace = remainder.split("kWhitespace[] = {\n", 1)[1].split("};", 1)[0]
    assert {int(line.strip().rstrip(","), 16) for line in whitespace.splitlines()} == {
        codepoint for codepoint in range(0x110000) if chr(codepoint).isspace()
    }
