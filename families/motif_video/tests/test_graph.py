# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the profile's local-window equivalence against the upstream masks."""


def test_full_profile_masks_match_upstream_encoder():
    import torch
    from transformers.models.t5gemma2.configuration_t5gemma2 import T5Gemma2TextConfig
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextEncoder
    from families.motif_video.graph import TextGraph

    torch.manual_seed(54)
    config = T5Gemma2TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=64,
        dropout_rate=0.0,
        layer_types=["sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    model = T5Gemma2TextEncoder(config, eoi_token_index=62).eval()
    ids = torch.randint(3, 40, (1, 32), dtype=torch.int32)
    mask = torch.ones_like(ids)
    ids[:, 19:] = 0
    mask[:, 19:] = 0
    with torch.inference_mode():
        expected = model(input_ids=ids.long(), attention_mask=mask).last_hidden_state
        actual = TextGraph(model)(ids, mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_exact_spatial_doubling_matches_upstream_on_odd_shapes():
    import torch
    from families.motif_video.graph import ExactSpatialDouble

    torch.manual_seed(8)
    values = torch.randn(2, 5, 3, 7)
    expected = torch.nn.functional.interpolate(
        values, scale_factor=(2.0, 2.0), mode="nearest-exact"
    )
    torch.testing.assert_close(ExactSpatialDouble()(values), expected, atol=0, rtol=0)


def test_explicit_decoder_attention_matches_upstream_for_multiple_frames():
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock
    from families.motif_video.graph import SpatialAttention

    torch.manual_seed(23)
    original = WanAttentionBlock(16).eval()
    exported = SpatialAttention(original).eval()
    with torch.inference_mode():
        for shape in [(1, 16, 1, 5, 7), (2, 16, 3, 5, 7)]:
            values = torch.randn(shape)
            torch.testing.assert_close(exported(values), original(values), atol=0, rtol=0)


def test_complete_causal_decoder_matches_chunked_upstream():
    import copy
    import torch
    from diffusers import AutoencoderKLWan
    from families.motif_video.graph import DecodeGraph

    torch.manual_seed(91)
    model = AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1] * 16,
        latents_std=[0.8] * 16,
    ).eval()
    latent = torch.randn(1, 16, 3, 4, 4)
    graph = DecodeGraph(copy.deepcopy(model)).eval()
    with torch.inference_mode():
        expected = model.decode(latent * 0.8 + 0.1, return_dict=False)[0]
        expected = (expected / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)
        actual = graph(latent)
    assert actual.shape == (1, 9, 32, 32, 3)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_export_retains_the_decoder_signed_clamp_bounds(tmp_path):
    import torch
    import onnx
    from diffusers import AutoencoderKLWan
    from families.motif_video.graph import DecodeGraph

    model = AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1] * 16,
        latents_std=[0.8] * 16,
    ).eval()
    path = tmp_path / "decoder.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            DecodeGraph(model),
            (torch.zeros(1, 16, 3, 4, 4),),
            str(path),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
    exported = onnx.load(path)
    constants = {
        node.output[0]: onnx.numpy_helper.to_array(node.attribute[0].t).item()
        for node in exported.graph.node
        if node.op_type == "Constant" and node.attribute[0].t.dims == []
    }
    clamps = [
        (constants[node.input[1]], constants[node.input[2]])
        for node in exported.graph.node
        if node.op_type == "Clip" and len(node.input) == 3 and node.input[2]
    ]
    assert clamps == [(-1.0, 1.0), (0.0, 1.0)]
