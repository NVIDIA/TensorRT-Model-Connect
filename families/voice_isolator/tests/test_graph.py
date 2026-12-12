# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def test_dual_path_graph_against_official_network():
    import torch
    from inworld.voice_isolation.model import VoiceIsolatorConfig, VoiceIsolatorNetwork
    from families.voice_isolator.graph import compile_engine

    torch.manual_seed(76)
    config = VoiceIsolatorConfig(
        width=16,
        num_heads=2,
        n_fft=64,
        hop_length=16,
        band_plan=((12000, 24000),),
        mamba_state=3,
        block_types=("transformer", "mamba", "transformer"),
    )
    reference = VoiceIsolatorNetwork(config).eval()
    with torch.no_grad():
        reference.denoise_decoder.condition.weight[: config.width, 0].fill_(-0.2)
        reference.denoise_decoder.condition.weight[config.width :, 0].fill_(0.15)
        reference.denoise_decoder.condition.weight[:, 1].fill_(0.35)
        reference.denoise_decoder.condition.bias.fill_(0.1)
        for head in reference.denoise_decoder.heads:
            head[-1].weight.normal_(0, 0.03)
            head[-1].bias.normal_(0, 0.03)
        spectrum = torch.randn(1, 33, 7, 2) * 0.3
        expected = reference.denoise_decoder(reference.features(torch.view_as_complex(spectrum)))
    weights = {name: value.detach().cpu().numpy() for name, value in reference.state_dict().items()}
    plan = compile_engine(weights, config.to_dict(), 7)
    from families.voice_isolator.tests.engine_runner import execute

    output = execute(plan, spectrum.numpy())
    np.testing.assert_allclose(output, expected.numpy(), atol=3e-5, rtol=3e-4)
