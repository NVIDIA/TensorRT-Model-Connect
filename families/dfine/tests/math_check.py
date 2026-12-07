# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare all detector stages against an unmodified rectangular upstream model."""


def check_stages(tmp_path):
    from unittest.mock import patch

    import torch
    import transformers
    from transformers import DFineConfig, DFineForObjectDetection, HGNetV2Config
    from transformers.models.d_fine import modeling_d_fine
    from families.dfine.model import build_engine
    from families.dfine.tests.trt_check import execute

    assert transformers.__version__ == "5.3.0"
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(399)
    backbone = HGNetV2Config(
        stem_channels=[3, 8, 16],
        embedding_size=16,
        hidden_sizes=[16, 32, 64, 128],
        stage_in_channels=[16, 16, 32, 64],
        stage_mid_channels=[4, 8, 12, 16],
        stage_out_channels=[16, 32, 64, 128],
        stage_num_blocks=[1, 1, 1, 1],
        stage_numb_of_layers=[2, 2, 2, 2],
        stage_downsample=[False, True, True, True],
        stage_light_block=[False, False, True, True],
        stage_kernel_size=[3, 3, 5, 5],
        out_indices=[2, 3, 4],
        use_learnable_affine_block=False,
    )
    config = DFineConfig(
        backbone_config=backbone.to_dict(),
        encoder_in_channels=[32, 64, 128],
        encoder_hidden_dim=24,
        decoder_in_channels=[24, 24, 24],
        d_model=16,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        decoder_layers=2,
        num_queries=4,
        num_labels=5,
        max_num_bins=8,
        decoder_n_points=[2, 3, 1],
        depth_mult=1 / 3,
        encoder_layers=1,
        lqe_hidden_dim=8,
        num_denoising=0,
        attn_implementation="eager",
    )
    model = DFineForObjectDetection(config).eval().cuda()
    # Keep the tiny model's encoder proposals distinct so TopK tie order
    # cannot obscure decoder parity.
    for layer in model.model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            torch.nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(model.model.enc_output[0].weight)
        torch.nn.init.xavier_uniform_(model.model.enc_score_head.weight)
        model.model.enc_score_head.bias.zero_()
        for index, head in enumerate(model.bbox_embed):
            output = head.layers[-1]
            torch.nn.init.normal_(output.weight, std=0.05)
            bias = torch.linspace(-0.8, 0.8, config.max_num_bins + 1, device=output.bias.device)
            output.bias.view(4, -1).copy_(bias.expand(4, -1) * (index + 1))
    image = torch.rand(1, 3, 64, 96, device="cuda")
    weights = {
        name: value.detach().cpu().numpy().copy() for name, value in model.state_dict().items()
    }
    decoder_boxes = []
    distance_to_boxes = modeling_d_fine.distance2bbox

    def capture_boxes(*args, **kwargs):
        boxes = distance_to_boxes(*args, **kwargs)
        decoder_boxes.append(boxes)
        return boxes

    with torch.inference_mode():
        with patch.object(modeling_d_fine, "distance2bbox", capture_boxes):
            expected = model(image)
        backbone = model.model.backbone(image, torch.ones(1, 64, 96, device="cuda"))
        projected = [
            layer(value[0]) for layer, value in zip(model.model.encoder_input_proj, backbone)
        ]
        encoded = model.model.encoder(projected).last_hidden_state
    proposal_scores = expected.enc_outputs_class.amax(dim=-1)
    selected_scores = proposal_scores.topk(config.num_queries + 1).values
    assert torch.all(selected_scores[:, :-1] > selected_scores[:, 1:]), selected_scores
    plan = build_engine(weights, config.to_dict(), 64, 96, debug=True)
    actual = execute(plan, {"pixel_values": image})
    references = {
        "logits": expected.logits,
        "pred_boxes": expected.pred_boxes,
        "enc_outputs_class": expected.enc_outputs_class,
        "enc_outputs_coord_logits": expected.enc_outputs_coord_logits,
        "init_reference_points": expected.init_reference_points,
    }
    references.update({f"backbone_{i}": value[0] for i, value in enumerate(backbone)})
    references.update({f"encoder_{i}": value for i, value in enumerate(encoded)})
    assert len(decoder_boxes) == config.decoder_layers
    assert all(
        not torch.allclose(previous, current, atol=5e-4, rtol=5e-4)
        for previous, current in zip(decoder_boxes, decoder_boxes[1:])
    ), "decoder box stages must differ at the comparison tolerance"
    references.update({f"decoder_boxes_{i}": value for i, value in enumerate(decoder_boxes)})
    references.update(
        {
            f"decoder_hidden_{i}": value
            for i, value in enumerate(expected.intermediate_hidden_states)
        }
    )
    for name, value in references.items():
        value = value.cpu()
        print("dfine stage", name, float((actual[name] - value).abs().max()), flush=True)
        torch.testing.assert_close(actual[name], value, atol=5e-4, rtol=5e-4)
    del model, image
    torch.cuda.empty_cache()
