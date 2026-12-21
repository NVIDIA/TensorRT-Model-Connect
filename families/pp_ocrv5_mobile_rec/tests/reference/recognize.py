# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unfused PyTorch oracle for the public PP-OCRv5 mobile checkpoint."""

import json
import math
from itertools import groupby

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def processor(image):
    width, height = image.size
    resized_width = min(3200, math.ceil(48 * width / height))
    pixels = torch.tensor(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float()
    resized = F.interpolate(
        pixels, (48, resized_width), mode="bilinear", align_corners=False, antialias=True
    )
    normalized = (resized / 255 - 0.5) / 0.5
    return F.pad(normalized, (0, max(0, 320 - resized_width))), resized_width


class Reference:
    """Evaluate the Torch operations of the published LCNetV3 and SVTR models."""

    def __init__(self, checkpoint):
        self.weights = load_file(checkpoint / "model.safetensors")
        self.config = json.loads((checkpoint / "config.json").read_text())
        self.characters = json.loads((checkpoint / "preprocessor_config.json").read_text())[
            "character_list"
        ]

    def conv(self, x, path, stride=1, groups=1):
        weight = self.weights[path + ".weight"]
        return F.conv2d(
            x,
            weight,
            self.weights.get(path + ".bias"),
            stride,
            padding=tuple(d // 2 for d in weight.shape[2:]),
            groups=groups,
        )

    def bn(self, x, path):
        p = self.weights
        return F.batch_norm(
            x,
            p[path + ".running_mean"],
            p[path + ".running_var"],
            p[path + ".weight"],
            p[path + ".bias"],
            training=False,
        )

    def conv_bn(self, x, path, stride=1, groups=1):
        return self.bn(self.conv(x, path + ".convolution", stride, groups), path + ".normalization")

    def affine(self, x, path):
        return x * self.weights[path + ".scale"] + self.weights[path + ".bias"]

    def rep(self, x, path, stride, groups):
        branches = [self.conv_bn(x, f"{path}.conv_symmetric.{i}", stride, groups) for i in range(4)]
        if path + ".conv_small_symmetric.convolution.weight" in self.weights:
            branches.insert(0, self.conv_bn(x, path + ".conv_small_symmetric", stride, groups))
        if path + ".identity.weight" in self.weights:
            branches.insert(0, self.bn(x, path + ".identity"))
        out = self.affine(sum(branches), path + ".lab")
        return out if stride == 2 else self.affine(F.hardswish(out), path + ".act.lab")

    def features(self, x):
        prefix = "model.backbone.encoder"
        x = self.conv_bn(x, prefix + ".convolution", 2)
        for stage, blocks in enumerate(self.config["backbone_config"]["block_configs"]):
            for index, (_, _, _, stride, use_se) in enumerate(blocks):
                path = f"{prefix}.blocks.{stage}.layers.{index}"
                x = self.rep(x, path + ".depthwise_convolution", stride, x.shape[1])
                if use_se:
                    se = path + ".squeeze_excitation_module.convolutions"
                    gate = F.adaptive_avg_pool2d(x, 1)
                    gate = F.relu(self.conv(gate, se + ".0"))
                    x = x * F.hardsigmoid(self.conv(gate, se + ".2"))
                x = self.rep(x, path + ".pointwise_convolution", 1, 1)
        return F.avg_pool2d(x, (3, 2))

    def norm(self, x, path):
        return F.layer_norm(
            x,
            (x.shape[-1],),
            self.weights[path + ".weight"],
            self.weights[path + ".bias"],
            eps=1e-6,
        )

    def linear(self, x, path):
        return F.linear(x, self.weights[path + ".weight"], self.weights[path + ".bias"])

    def head_conv(self, x, index):
        return F.silu(self.conv_bn(x, f"head.encoder.conv_block.{index}"))

    def logits(self, features):
        x = self.head_conv(self.head_conv(features, 0), 1)
        x = x.flatten(2).transpose(1, 2)
        for index in range(self.config["depth"]):
            path = f"head.encoder.svtr_block.{index}"
            attention = path + ".self_attn"
            qkv = self.linear(self.norm(x, path + ".layer_norm1"), attention + ".qkv")
            q, k, v = qkv.reshape(1, -1, 3, 8, 15).permute(2, 0, 3, 1, 4)
            context = F.scaled_dot_product_attention(q, k, v)
            x = x + self.linear(
                context.transpose(1, 2).reshape(1, -1, 120), attention + ".projection"
            )
            hidden = self.linear(self.norm(x, path + ".layer_norm2"), path + ".mlp.fc1")
            x = x + self.linear(F.silu(hidden), path + ".mlp.fc2")
        x = self.norm(x, "head.encoder.norm").transpose(1, 2).unsqueeze(2)
        x = self.head_conv(self.head_conv(torch.cat((features, self.head_conv(x, 2)), dim=1), 3), 4)
        return self.linear(x.squeeze(2).transpose(1, 2), "head.head")

    def decode(self, logits):
        ids = [index for index, _ in groupby(logits[0].argmax(dim=-1).tolist()) if index]
        return "".join(self.characters[index] for index in ids), ids
