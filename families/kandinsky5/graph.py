# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete dual-text encoding, channels-last image flow and VAE decoding."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        mask = torch.where(
            positions[None, :] <= positions[:, None], 0.0, torch.finfo(torch.float32).min
        )[None, None]
        return self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask=mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state[:, 41:]


class ClipGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids.to(torch.int64), return_dict=True).pooler_output


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        normalized = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.epsilon)
        return normalized if self.weight is None else normalized * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class DenoisingGraph(torch.nn.Module):
    visual_grid = (1, 64, 64)

    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_rms_norms(model)

    def forward(self, sample, conditioning, pooled, timestep):
        positions = [torch.arange(size, device=sample.device) for size in self.visual_grid]
        result = self.model(
            hidden_states=sample.permute(0, 2, 3, 1).unsqueeze(1),
            encoder_hidden_states=conditioning,
            pooled_projections=pooled,
            timestep=timestep,
            visual_rope_pos=positions,
            text_rope_pos=torch.arange(conditioning.shape[1], device=sample.device),
            scale_factor=[1.0, 1.0, 1.0],
            sparse_params=None,
            return_dict=False,
        )
        return result[:, 0].permute(0, 3, 1, 2)

    @torch.inference_mode()
    def visual_rotary_table(self):
        embedding = deepcopy(self.model.visual_rope_embeddings).cuda()
        positions = [torch.arange(size, device="cuda") for size in self.visual_grid]
        table = embedding((1, *self.visual_grid), positions, [1.0, 1.0, 1.0])
        return table.flatten(1, 3).cpu().numpy()


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor

    def forward(self, latents):
        # The published Kandinsky pipeline divides by scaling_factor without a shift.
        image = self.model.decode(latents / self.scale, return_dict=False)[0]
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def preserve_rotary_precision(path, module):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path), load_external_data=False)
    producers = {output: node for node in model.graph.node for output in node.output}
    reductions = {}
    for cast in model.graph.node:
        if cast.op_type != "Cast" or not any(
            attr.name == "to" and attr.i == TensorProto.BFLOAT16 for attr in cast.attribute
        ):
            continue
        reshape = producers.get(cast.input[0])
        if reshape is None or reshape.op_type != "Reshape":
            continue
        reduction = producers.get(reshape.input[0])
        if reduction is None or reduction.op_type != "ReduceSum":
            continue
        product = producers.get(reduction.input[0])
        if product is not None and product.op_type == "Mul":
            reductions[reduction.output[0]] = product.input[0]

    config = module.model.config
    tables = Counter(reductions.values())
    visual_uses = 2 * config.num_visual_blocks
    if sorted(tables.values()) != sorted((visual_uses, 2 * config.num_text_blocks)):
        raise ValueError("Kandinsky5 rotary export has unexpected position table consumers")
    visual = next(table for table, uses in tables.items() if uses == visual_uses)
    # CPU and CUDA sine/cosine differ at some positions. Match the CUDA table
    # the publisher uses before the BF16 rounding boundary.
    table = numpy_helper.from_array(module.visual_rotary_table())
    producers[visual].CopyFrom(
        helper.make_node("Constant", [], [visual], name="VisualRotaryTable", value=table)
    )

    # PyTorch rounds each FP32 product before summing. Keeping the products
    # within their full finite FP32 range prevents multiply-add contraction.
    bound = torch.finfo(torch.float32).max
    model.graph.initializer.extend(
        [
            helper.make_tensor("rotary_product_min", TensorProto.FLOAT, [], [-bound]),
            helper.make_tensor("rotary_product_max", TensorProto.FLOAT, [], [bound]),
        ]
    )
    nodes = []
    for node in model.graph.node:
        if node.op_type == "ReduceSum" and node.output[0] in reductions:
            product = node.input[0]
            rounded = f"{product}_rounded"
            nodes.append(
                helper.make_node(
                    "Clip",
                    [product, "rotary_product_min", "rotary_product_max"],
                    [rounded],
                    name=node.name + "_keep_fp32_product",
                )
            )
            node.input[0] = rounded
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save_model(model, str(path))


def export_plan(module, inputs, names, output, directory: Path, *, mode, verbose=False):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
            dynamic_axes=(
                {"input_ids": {1: "input_length"}, output: {1: "text_length"}}
                if mode == "text"
                else {"conditioning": {1: "text_length"}}
                if mode == "denoiser"
                else None
            ),
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )
    if mode == "denoiser":
        preserve_rotary_precision(path, module)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "kandinsky5 import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("kandinsky5 graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if mode in ("text", "denoiser"):
        profile = builder.create_optimization_profile()
        if mode == "text":
            profile.set_shape("input_ids", (1, 42), (1, 64), (1, 553))
        else:
            profile.set_shape("conditioning", (1, 1, 3584), (1, 32, 3584), (1, 512, 3584))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("kandinsky5 TensorRT component build failed")
    return bytes(plan)


def compile_schedules(scheduler):
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": scheduler.timesteps.float().tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
