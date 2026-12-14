# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected tensors for the released HunyuanDiT profile."""

from dataclasses import dataclass, field


@dataclass
class Shapes:
    tensors: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def affine(self, key, out, *inputs):
        self.tensors[f"{key}.weight"] = (out, *inputs)
        self.tensors[f"{key}.bias"] = (out,)


def _bert():
    s = Shapes(
        {
            "embeddings.word_embeddings.weight": (47020, 1024),
            "embeddings.position_embeddings.weight": (512, 1024),
            "embeddings.token_type_embeddings.weight": (2, 1024),
        }
    )
    s.affine("embeddings.LayerNorm", 1024)
    for i in range(24):
        block = f"encoder.layer.{i}"
        for projection in ("query", "key", "value"):
            s.affine(f"{block}.attention.self.{projection}", 1024, 1024)
        s.affine(f"{block}.attention.output.dense", 1024, 1024)
        s.affine(f"{block}.attention.output.LayerNorm", 1024)
        s.affine(f"{block}.intermediate.dense", 4096, 1024)
        s.affine(f"{block}.output.dense", 1024, 4096)
        s.affine(f"{block}.output.LayerNorm", 1024)
    return s.tensors


def _t5():
    shapes = {
        "shared.weight": (250112, 2048),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (32, 32),
        "encoder.final_layer_norm.weight": (2048,),
    }
    for i in range(24):
        block = f"encoder.block.{i}.layer"
        for projection in ("q", "k", "v", "o"):
            shapes[f"{block}.0.SelfAttention.{projection}.weight"] = (2048, 2048)
        for layer in (0, 1):
            shapes[f"{block}.{layer}.layer_norm.weight"] = (2048,)
        for projection in ("wi_0", "wi_1"):
            shapes[f"{block}.1.DenseReluDense.{projection}.weight"] = (5120, 2048)
        shapes[f"{block}.1.DenseReluDense.wo.weight"] = (2048, 5120)
    return shapes


def _dit():
    d = 1408
    s = Shapes(
        {
            "text_embedding_padding": (333, 1024),
            "time_extra_emb.pooler.positional_embedding": (257, 2048),
            "time_extra_emb.style_embedder.weight": (1, d),
        }
    )
    for key, inputs, hidden, out in (
        ("text_embedder", 2048, 8192, 1024),
        ("time_extra_emb.extra_embedder", 3968, 5632, d),
        ("time_extra_emb.timestep_embedder", 256, d, d),
    ):
        s.affine(f"{key}.linear_1", hidden, inputs)
        s.affine(f"{key}.linear_2", out, hidden)
    for projection in ("q", "k", "v"):
        s.affine(f"time_extra_emb.pooler.{projection}_proj", 2048, 2048)
    s.affine("time_extra_emb.pooler.c_proj", 1024, 2048)
    s.affine("pos_embed.proj", d, 4, 2, 2)
    s.affine("norm_out.linear", 2 * d, d)
    s.affine("proj_out", 32, d)
    for i in range(40):
        block = f"blocks.{i}"
        for key in ("norm1.norm", "norm2", "norm3"):
            s.affine(f"{block}.{key}", d)
        s.affine(f"{block}.norm1.linear", d, d)
        for attention, source in (("attn1", d), ("attn2", 1024)):
            key = f"{block}.{attention}"
            for projection in ("k", "v"):
                s.affine(f"{key}.to_{projection}", d, source)
            s.affine(f"{key}.to_q", d, d)
            s.affine(f"{key}.to_out.0", d, d)
            s.affine(f"{key}.norm_q", 88)
            s.affine(f"{key}.norm_k", 88)
        s.affine(f"{block}.ff.net.0.proj", 6144, d)
        s.affine(f"{block}.ff.net.2", d, 6144)
        if i > 20:
            s.affine(f"{block}.skip_norm", 2 * d)
            s.affine(f"{block}.skip_linear", d, 2 * d)
    return s.tensors


def _vae():
    s = Shapes()

    def resnet(key, inputs, out):
        s.affine(f"{key}.norm1", inputs)
        s.affine(f"{key}.norm2", out)
        s.affine(f"{key}.conv1", out, inputs, 3, 3)
        s.affine(f"{key}.conv2", out, out, 3, 3)
        if inputs != out:
            s.affine(f"{key}.conv_shortcut", out, inputs, 1, 1)

    s.affine("post_quant_conv", 4, 4, 1, 1)
    s.affine("decoder.conv_in", 512, 4, 3, 3)
    for i in range(2):
        resnet(f"decoder.mid_block.resnets.{i}", 512, 512)
    attention = "decoder.mid_block.attentions.0"
    for key in ("to_q", "to_k", "to_v", "to_out.0"):
        s.affine(f"{attention}.{key}", 512, 512)
    s.affine(f"{attention}.group_norm", 512)
    inputs = 512
    for i, out in enumerate((512, 512, 256, 128)):
        block = f"decoder.up_blocks.{i}"
        resnet(f"{block}.resnets.0", inputs, out)
        for layer in (1, 2):
            resnet(f"{block}.resnets.{layer}", out, out)
        if i != 3:
            s.affine(f"{block}.upsamplers.0.conv", out, out, 3, 3)
        inputs = out
    s.affine("decoder.conv_norm_out", 128)
    s.affine("decoder.conv_out", 3, 128, 3, 3)
    return s.tensors


def expected_shapes(component):
    return {"text_encoder": _bert, "text_encoder_2": _t5, "transformer": _dit, "vae": _vae}[
        component
    ]()
