# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


def test_padded_protein_and_grouped_language_graphs_match_the_original_model():
    import torch
    from transformers import EvollaConfig, EvollaForProteinText2Text
    from families.evolla.graph import ProteinGraph, LanguageGraph

    config = EvollaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        aligner_num_add_layers=2,
        resampler_depth=2,
        resampler_dim_head=8,
        resampler_heads=2,
        resampler_num_latents=4,
        protein_encoder_config=dict(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            vocab_size=446,
            pad_token_id=1,
            mask_token_id=4,
            max_position_embeddings=258,
            position_embedding_type="rotary",
            token_dropout=True,
        ),
    )
    torch.manual_seed(41)
    model = EvollaForProteinText2Text(config).eval().float()
    model.set_attn_implementation("sdpa")
    for block in model.model.layers:
        if hasattr(block, "adapter"):
            with torch.no_grad():
                block.adapter.gate_attention.fill_(0.35)
                block.adapter.gate_ffw.fill_(0.2)
    protein = torch.tensor([[0, 25, 46, 67, 88, 109, 130, 2, 1, 1, 1, 1]], dtype=torch.int32)
    mask = (protein != 1).to(torch.int32)
    with torch.inference_mode():
        features = ProteinGraph(model.model.protein_encoder)(protein, mask)
        unpadded = ProteinGraph(model.model.protein_encoder)(protein[:, :8], mask[:, :8])
        torch.testing.assert_close(features, unpadded, atol=3e-6, rtol=3e-6)
        expected = {}
        for length in [5, 11]:
            ids = torch.arange(1, length + 1, dtype=torch.int32)[None]
            expected[length] = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                protein_input_ids=protein,
                protein_attention_mask=mask,
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, 0]
        language = LanguageGraph(model)
        for length in [5, 11]:
            ids = torch.arange(1, length + 1, dtype=torch.int32)[None]
            actual = language(ids, features)
            torch.testing.assert_close(actual, expected[length], atol=1e-6, rtol=1e-6)
            assert not torch.allclose(actual, language(ids, features + 0.1), atol=1e-6, rtol=1e-6)


def test_a_half_language_graph_keeps_the_protein_encoder_and_the_engine_boundary_in_fp32():
    import torch
    from transformers import EvollaConfig, EvollaForProteinText2Text
    from families.evolla.graph import LanguageGraph, ProteinGraph

    config = EvollaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        aligner_num_add_layers=1,
        resampler_depth=1,
        resampler_dim_head=8,
        resampler_heads=2,
        resampler_num_latents=4,
        protein_encoder_config=dict(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            vocab_size=446,
            pad_token_id=1,
            mask_token_id=4,
            max_position_embeddings=258,
            position_embedding_type="rotary",
            token_dropout=True,
        ),
    )
    torch.manual_seed(7)
    model = EvollaForProteinText2Text(config).eval().float()
    model.set_attn_implementation("sdpa")
    protein = torch.tensor([[0, 25, 46, 67, 88, 2, 1, 1]], dtype=torch.int32)
    mask = (protein != 1).to(torch.int32)
    language = LanguageGraph(model, torch.float16)
    # The language parts took the body type; the protein encoder of the same checkpoint did not.
    assert language.layers[0].self_attn.q_proj.weight.dtype == torch.float16
    assert language.head.weight.dtype == torch.float16
    assert (
        model.model.protein_encoder.model.encoder.layer[0].LayerNorm.weight.dtype == torch.float32
    )
    with torch.inference_mode():
        features = ProteinGraph(model.model.protein_encoder)(protein, mask)
        assert features.dtype == torch.float32
        logits = language(torch.arange(1, 6, dtype=torch.int32)[None], features)
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
