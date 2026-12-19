# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete atom37 decoder from the RFD4-Proteina autoencoder checkpoint."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from .vocabulary import PROTEIN_ATOMS


def resolve(root, max_sequence_length=None):
    root = Path(root)
    pipeline = json.loads((root / "model_index.json").read_text())
    cfg = json.loads((root / "vae/config.json").read_text())
    if pipeline.get("_class_name") != "RFD4ProteinaPipeline" or pipeline.get("vae") != [
        "diffusers",
        "RFD4ProteinaAutoencoder",
    ]:
        raise ValueError(
            "rfd4_proteina requires the published Proteina pipeline and paired autoencoder"
        )
    if cfg.get("_class_name") != "RFD4ProteinaAutoencoder" or cfg.get("decoder_feats_seq") != [
        "ca_coors_nm",
        "z_latent_seq",
        "token_type",
        "cond_residue_type",
    ]:
        raise NotImplementedError(
            "rfd4_proteina requires the checkpoint's complete local-latent atom37 decoder features"
        )
    for key in (
        "latent_dim",
        "n_residue_types",
        "num_token_types",
        "nlayers",
        "token_dim",
        "nheads",
        "dim_cond",
        "token_type_emb_dim",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"rfd4_proteina requires a positive integer {key}")
    if (
        cfg["token_dim"] % cfg["nheads"]
        or cfg["latent_dim"] != 32
        or cfg["n_residue_types"] != 147
        or cfg["num_token_types"] != 7
    ):
        raise NotImplementedError(
            "rfd4_proteina requires complete heads and the published 32-latent/147-residue vocabulary"
        )
    masks = np.asarray(cfg.get("atom37_mask"), dtype=np.bool_)
    allowed = np.asarray(cfg.get("allowed_residue_types"), dtype=np.bool_)
    if masks.shape != (147, 37) or allowed.shape != (7, 147):
        raise ValueError("rfd4_proteina residue tables have incompatible dimensions")
    expected = np.zeros(147, dtype=np.bool_)
    expected[1:22] = True
    if not np.array_equal(allowed[0], expected):
        raise ValueError("rfd4_proteina protein classes disagree with the published vocabulary")
    names = ["MASK", *PROTEIN_ATOMS]
    atoms = [["-"] * 37, *[line.split() for line in PROTEIN_ATOMS.values()]]
    if any(len(row) != 37 for row in atoms) or not np.array_equal(
        masks[:22], np.asarray(atoms) != "-"
    ):
        raise ValueError("rfd4_proteina protein atom slots disagree with checkpoint masks")
    maximum = 64 if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= 1024:
        raise ValueError("rfd4_proteina decoder profile must contain 1 through 1024 residues")
    return dict(cfg, max_sequence_length=maximum), dict(
        max_sequence_length=maximum,
        latent_dim=cfg["latent_dim"],
        residue_names=names,
        atom_names=atoms,
    )


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    width, heads, maximum = cfg["token_dim"], cfg["nheads"], cfg["max_sequence_length"]
    dim = width // heads
    latent = network.add_input("z_latent", trt.float32, (1, -1, 32))
    coordinates = network.add_input("ca_coors_nm", trt.float32, (1, -1, 3))
    sequence = network.add_input("condition_sequence", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name, tail in (("z_latent", (32,)), ("ca_coors_nm", (3,)), ("condition_sequence", ())):
        profile.set_shape(name, (1, 1, *tail), (1, min(32, maximum), *tail), (1, maximum, *tail))
    settings.add_optimization_profile(profile)

    def constant(values, dtype=np.float32):
        values = np.asarray(values, dtype=dtype)
        return network.add_constant(
            values.shape, np.ascontiguousarray(values).reshape(values.shape)
        ).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(source, prefix):
        result = network.add_matrix_multiply(
            source,
            trt.MatrixOperation.NONE,
            constant(weights[prefix + ".weight"][None]),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if prefix + ".bias" in weights:
            result = add(result, constant(weights[prefix + ".bias"].reshape(1, 1, -1)))
        return result

    def norm(source, prefix=None):
        channels = source.shape[-1]
        gamma = weights[prefix + ".weight"] if prefix else np.ones(channels)
        beta = weights[prefix + ".bias"] if prefix else np.zeros(channels)
        layer = network.add_normalization_v2(
            source,
            constant(gamma.reshape(1, 1, channels)),
            constant(beta.reshape(1, 1, channels)),
            1 << 2,
        )
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def sigmoid(source):
        return network.add_activation(source, trt.ActivationType.SIGMOID).get_output(0)

    def part(source, start, count):
        layer = network.add_slice(source, (0, 0, start), (1, 1, count), (1, 1, 1))
        shape = network.add_cast(network.add_shape(source).get_output(0), trt.int32).get_output(0)
        prefix = network.add_slice(shape, (0,), (2,), (1,)).get_output(0)
        sizes = network.add_concatenation([prefix, constant([count], np.int32)])
        sizes.axis = 0
        layer.set_input(2, sizes.get_output(0))
        return layer.get_output(0)

    def transition(source, prefix, expansion):
        packed = linear(source, prefix + ".swish_linear.0")
        left, gate = (
            part(packed, 0, source.shape[-1] * expansion),
            part(packed, source.shape[-1] * expansion, source.shape[-1] * expansion),
        )
        return linear(multiply(left, multiply(gate, sigmoid(gate))), prefix + ".linear_out")

    def adaptive(source, condition, prefix):
        normalized_condition = norm(condition, prefix + ".norm_cond")
        gamma = sigmoid(linear(normalized_condition, prefix + ".to_gamma.0"))
        beta = linear(normalized_condition, prefix + ".to_beta")
        return add(multiply(norm(source), gamma), beta)

    condition = constant(np.zeros((1, 1, cfg["dim_cond"])))
    condition = transition(transition(condition, "transition_c_1", 2), "transition_c_2", 2)
    token_embedding = weights["init_repr_factory.feature_modules.token_type.weight"][0]
    table = np.zeros((147, cfg["token_type_emb_dim"]), dtype=np.float32) + token_embedding
    token_features = network.add_gather(constant(table), sequence, 0).get_output(0)
    one_hot = np.eye(147, dtype=np.float32)
    one_hot[0] = 0
    conditioned = network.add_gather(constant(one_hot), sequence, 0).get_output(0)
    joined = network.add_concatenation([coordinates, latent, token_features, conditioned])
    joined.axis = 2
    hidden = linear(joined.get_output(0), "init_repr_factory.linear_out")
    found = {int(k.split(".")[1]) for k in weights if k.startswith("transformer_layers.")}
    if found != set(range(cfg["nlayers"])):
        raise ValueError("rfd4_proteina decoder depth disagrees with checkpoint")
    for index in range(cfg["nlayers"]):
        prefix = f"transformer_layers.{index}"
        source = adaptive(hidden, condition, prefix + ".mhba.adaln")
        source = norm(source, prefix + ".mhba.mha.node_norm")
        q, k, v = [linear(source, prefix + f".mhba.mha.to_{name}") for name in ("q", "k", "v")]
        q, k = norm(q, prefix + ".mhba.mha.norm_q"), norm(k, prefix + ".mhba.mha.norm_k")
        q, k, v = [shuffle(x, (0, 0, heads, dim), (0, 2, 1, 3)) for x in (q, k, v)]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, constant(np.full((1, 1, 1, 1), dim**-0.5)))
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        output = linear(
            multiply(merged.get_output(0), sigmoid(linear(source, prefix + ".mhba.mha.to_g"))),
            prefix + ".mhba.mha.to_out",
        )
        scale = sigmoid(linear(condition, prefix + ".mhba.scale_output.0"))
        hidden = add(hidden, multiply(output, scale))
        output = transition(
            adaptive(hidden, condition, prefix + ".transition.adaln"),
            prefix + ".transition.transition",
            4,
        )
        scale = sigmoid(linear(condition, prefix + ".transition.scale_output.0"))
        hidden = add(hidden, multiply(output, scale))
    for name, prefix in (
        ("residue_logits", "logit_linear"),
        ("relative_coordinates", "struct_linear"),
        ("atom_presence_logits", "atom_presence_linear"),
    ):
        output = linear(norm(hidden, prefix + ".0"), prefix + ".1")
        output.name = name
        network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("rfd4_proteina engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "molecular_document_to_structure" or request.backend != "trt":
        raise ValueError("rfd4_proteina supports molecular_document_to_structure on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("rfd4_proteina supports unquantized fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("rfd4_proteina does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("rfd4_proteina does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("rfd4_proteina decodes one prepared chain on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise NotImplementedError(
            "rfd4_proteina decoder has no image, video or language build options"
        )
    cfg, runtime = resolve(request.model_dir, request.max_sequence_length)
    from safetensors import safe_open

    weights = {}
    with safe_open(
        str(Path(request.model_dir) / "vae/diffusion_pytorch_model.safetensors"),
        framework="pt",
        device="cpu",
    ) as stream:
        for name in stream.keys():
            if name.startswith("decoder."):
                weights[name.removeprefix("decoder.")] = stream.get_tensor(name).float().numpy()
    if not weights:
        raise ValueError("rfd4_proteina checkpoint has no atom37 decoder weights")
    writer.set_header(family="rfd4_proteina", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
