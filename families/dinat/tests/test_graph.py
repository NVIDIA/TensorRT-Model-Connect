# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent NATTEN CPU kernels check shifted borders and dilated residue classes."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest


@pytest.mark.parametrize("height,width,kernel,dilation", [(7,7,7,1),(14,14,7,2),(15,17,3,2),(56,56,7,8)])
def test_explicit_neighborhood_matches_natten(height, width, kernel, dilation, tmp_path):
    torch = pytest.importorskip("torch")
    oracle = os.environ.get("TRTMC_DINAT_REFERENCE_PYTHON")
    if not oracle:
        pytest.importorskip("natten")
        oracle = sys.executable
    from families.dinat.graph import neighborhood_attention, neighborhood_indices
    torch.manual_seed(19)
    q, k, v = [torch.randn(1,2,height,width,4) for _ in range(3)]
    bias = torch.randn(2,2*kernel-1,2*kernel-1)
    source, destination = tmp_path / "inputs.npz", tmp_path / "output.npy"
    np.savez(source, q=q.numpy(), k=k.numpy(), v=v.numpy(), bias=bias.numpy(), kernel=kernel, dilation=dilation)
    subprocess.run([oracle, str(Path(__file__).with_name("reference.py")), "neighborhood", str(source), str(destination)],
        check=True, capture_output=True, text=True, timeout=120)
    expected = torch.from_numpy(np.load(destination)).flatten(2,3)
    with torch.inference_mode():
        indices, rpb = neighborhood_indices(height,width,kernel,dilation)
        actual = neighborhood_attention(q.flatten(2,3), k.flatten(2,3), v.flatten(2,3), bias, indices, rpb)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
