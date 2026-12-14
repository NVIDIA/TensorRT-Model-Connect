# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling decoder attention, short-convolution state, and expert routing."""

import torch
from torch import nn
from torch.nn import functional as F


def norm(value, weight, epsilon):
    x = value.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight.float()


def convolve(value, weight, keep, history):
    joined = torch.cat((history, value), dim=0)
    convolved = value
    for tap in range(keep + 1):
        convolved = convolved + joined[tap : tap + value.shape[0]] * weight[:, 0, tap]
    return convolved, joined[-keep:]


class Router(nn.Module):
    """Use corrected scores for selection and uncorrected scores for mixing."""

    def __init__(self, config):
        super().__init__()
        self.routed = config.n_routed_experts
        self.topk = config.num_experts_per_tok
        self.scale = config.route_scale

    def forward(self, hidden, gate, bias, global_scale):
        logits = F.linear(hidden.float(), gate.float())
        routed = logits[:, :self.routed]
        shared = logits[:, self.routed:]
        indices = (routed.sigmoid() + bias.float()).topk(self.topk, dim=-1).indices
        selected = torch.cat((routed.gather(-1, indices), shared), dim=-1)
        log_prob = F.logsigmoid(selected)
        weights = log_prob.softmax(dim=-1) * self.scale * global_scale.float()
        return indices.to(torch.int32), weights[:, :self.topk], weights[:, self.topk:]
