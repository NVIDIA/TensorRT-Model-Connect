# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SEANet convolutions, recurrent LSTM and residual codebooks in TensorRT."""

import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, config, samples, codebooks, debug):
        self.n, self.w, self.c = network, weights, config
        self.samples, self.books, self.debug = samples, codebooks, debug
        self.storage, self.folded = [], {}

    def weight(self, name):
        if name in self.folded:
            return self.folded[name]
        if name in self.w:
            value = self.w[name]
        elif name.endswith(".weight"):
            p = name[:-7]
            if p + ".weight_g" in self.w:
                gain, vector = self.w[p + ".weight_g"], self.w[p + ".weight_v"]
            elif p + ".parametrizations.weight.original0" in self.w:
                gain, vector = (
                    self.w[p + ".parametrizations.weight.original0"],
                    self.w[p + ".parametrizations.weight.original1"],
                )
            else:
                raise ValueError(f"encodec checkpoint is missing {name}")
            norm = np.sqrt(
                np.sum(
                    vector.astype(np.float64) ** 2, axis=tuple(range(1, vector.ndim)), keepdims=True
                )
            ).astype(np.float32)
            value = vector * (gain / norm)
        else:
            raise ValueError(f"encodec checkpoint is missing {name}")
        value = np.ascontiguousarray(value, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"encodec nonfinite checkpoint tensor {name}")
        self.storage.append(value)
        self.folded[name] = value
        return value

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def binary(self, a, b, op):
        if not isinstance(b, trt.ITensor):
            b = self.constant(np.full((1,) * len(a.shape), b, np.float32))
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def activate(self, x, kind):
        layer = self.n.add_activation(x, kind)
        if kind == trt.ActivationType.ELU:
            layer.alpha = 1
        return layer.get_output(0)

    def output(self, x, name):
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def slice(self, x, start, size):
        return self.n.add_slice(x, start, size, (1,) * len(size)).get_output(0)

    def conv(self, x, name, stride=1, dilation=1, transpose=False):
        w = self.weight(name + ".conv.weight")
        bias = self.weight(name + ".conv.bias")
        if not transpose:
            length = x.shape[2]
            left = (w.shape[-1] - 1) * dilation + 1 - stride
            right = (-length) % stride
            if length <= max(left, right):
                raise ValueError(
                    "encodec fixed profile cannot reflect this short convolution input"
                )
            positions = np.pad(np.arange(length, dtype=np.int32), (left, right), mode="reflect")
            x = self.n.add_gather(x, self.constant(positions, np.int32), 2).get_output(0)
        create = self.n.add_deconvolution_nd if transpose else self.n.add_convolution_nd
        layer = create(
            x,
            w.shape[1] if transpose else w.shape[0],
            (w.shape[-1], 1),
            trt.Weights(w[..., None]),
            trt.Weights(bias),
        )
        layer.stride_nd = (stride, 1)
        if not transpose:
            layer.dilation_nd = (dilation, 1)
        x = layer.get_output(0)
        if transpose:
            trim = w.shape[-1] - stride
            x = self.slice(x, (0, 0, 0, 0), (1, x.shape[1], x.shape[2] - trim, 1))
        return x

    def residual(self, x, name):
        y = self.conv(self.activate(x, trt.ActivationType.ELU), name + ".block.1", dilation=1)
        y = self.conv(self.activate(y, trt.ActivationType.ELU), name + ".block.3")
        return self.add(self.conv(x, name + ".shortcut"), y)

    def lstm(self, x, name):
        channels, frames = x.shape[1:3]
        sequence = self.reshape(x, (1, channels, frames))
        loop = self.n.add_loop()
        count_data = np.array(frames, dtype=np.int32)
        self.storage.append(count_data)
        count = self.n.add_constant((), trt.Weights(count_data)).get_output(0)
        loop.add_trip_limit(count, trt.TripLimit.COUNT)
        value = loop.add_iterator(sequence, 2).get_output(0)

        def linear(v, weight, bias):
            w = self.constant(self.weight(weight))
            v = self.n.add_matrix_multiply(
                v, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            return self.add(v, self.constant(self.weight(bias)[None]))

        for layer in range(self.c["num_lstm_layers"]):
            h = loop.add_recurrence(self.constant(np.zeros((1, channels), np.float32)))
            c = loop.add_recurrence(self.constant(np.zeros((1, channels), np.float32)))
            prefix = name + ".lstm."
            gates = self.add(
                linear(value, prefix + f"weight_ih_l{layer}", prefix + f"bias_ih_l{layer}"),
                linear(
                    h.get_output(0), prefix + f"weight_hh_l{layer}", prefix + f"bias_hh_l{layer}"
                ),
            )
            chunks = [self.slice(gates, (0, i * channels), (1, channels)) for i in range(4)]
            i, f, g, o = [
                self.activate(
                    v, trt.ActivationType.TANH if index == 2 else trt.ActivationType.SIGMOID
                )
                for index, v in enumerate(chunks)
            ]
            cell = self.add(self.mul(f, c.get_output(0)), self.mul(i, g))
            value = self.mul(o, self.activate(cell, trt.ActivationType.TANH))
            h.set_input(1, value)
            c.set_input(1, cell)
        collected = loop.add_loop_output(value, trt.LoopOutput.CONCATENATE, 2)
        collected.set_input(1, count)
        return self.reshape(self.add(sequence, collected.get_output(0)), (1, channels, frames, 1))

    def network(self, x, decoder):
        p = "decoder.layers" if decoder else "encoder.layers"
        index = 0

        def emit(value):
            nonlocal index
            if self.debug:
                self.output(
                    self.reshape(value, (1, value.shape[1], value.shape[2])),
                    f"{'decoder' if decoder else 'encoder'}_{index}",
                )
            index += 1
            return value

        x = emit(self.conv(x, f"{p}.{index}"))
        if decoder:
            x = emit(self.lstm(x, f"{p}.{index}"))
        ratios = (
            self.c["upsampling_ratios"] if decoder else list(reversed(self.c["upsampling_ratios"]))
        )
        for ratio in ratios:
            if decoder:
                x = emit(self.activate(x, trt.ActivationType.ELU))
                x = emit(self.conv(x, f"{p}.{index}", stride=ratio, transpose=True))
                x = emit(self.residual(x, f"{p}.{index}"))
            else:
                x = emit(self.residual(x, f"{p}.{index}"))
                x = emit(self.activate(x, trt.ActivationType.ELU))
                x = emit(self.conv(x, f"{p}.{index}", stride=ratio))
        if not decoder:
            x = emit(self.lstm(x, f"{p}.{index}"))
        x = emit(self.activate(x, trt.ActivationType.ELU))
        return emit(self.conv(x, f"{p}.{index}"))

    def code_vectors(self, indices, name, frames):
        vectors = self.n.add_gather(
            self.constant(self.weight(name + ".codebook.embed")), indices, 0
        ).get_output(0)
        vectors = self.reshape(vectors, (1, frames, self.c["codebook_dim"]), (0, 2, 1))
        return self.reshape(vectors, (1, self.c["codebook_dim"], frames, 1))

    def encode(self):
        x = self.n.add_input("input_values", trt.float32, (1, 1, self.samples, 1))
        x = self.network(x, False)
        frames = x.shape[2]
        codes = []
        for i in range(self.books):
            p = f"quantizer.layers.{i}"
            values = self.reshape(x, (1, self.c["hidden_size"], frames), (0, 2, 1))
            table = self.constant(self.weight(p + ".codebook.embed")[None])
            dots = self.n.add_matrix_multiply(
                values, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            values_norm = self.n.add_reduce(
                self.mul(values, values), trt.ReduceOperation.SUM, 4, True
            ).get_output(0)
            table_norm = self.n.add_reduce(
                self.mul(table, table), trt.ReduceOperation.SUM, 4, True
            ).get_output(0)
            table_norm = self.reshape(table_norm, (1, 1, self.c["codebook_size"]))
            score = self.mul(self.add(self.sub(values_norm, self.mul(dots, 2)), table_norm), -1)
            indices = self.n.add_topk(score, trt.TopKOperation.MAX, 1, 4).get_output(1)
            codes.append(self.reshape(indices, (1, 1, frames)))
            x = self.sub(x, self.code_vectors(indices, p, frames))
        concat = self.n.add_concatenation(codes)
        concat.axis = 1
        self.output(concat.get_output(0), "audio_codes")

    def decode(self):
        frames = self.samples // math.prod(self.c["upsampling_ratios"])
        codes = self.n.add_input("audio_codes", trt.int32, (1, self.books, frames))
        x = None
        for i in range(self.books):
            indices = self.n.add_gather(codes, self.constant([i], np.int32), 1).get_output(0)
            vectors = self.code_vectors(indices, f"quantizer.layers.{i}", frames)
            x = vectors if x is None else self.add(x, vectors)
        if self.debug:
            self.output(self.reshape(x, (1, self.c["hidden_size"], frames)), "quantized")
        x = self.network(x, True)
        self.output(self.reshape(x, (1, self.samples)), "audio_values")


def compile_engine(weights, config, samples, codebooks, mode, verbose=False, debug=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, config, samples, codebooks, debug)
    if mode == "encode":
        graph.encode()
    elif mode == "decode":
        graph.decode()
    else:
        raise ValueError("encodec unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"encodec {mode} TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("encodec does not support dynamic_kv_cache")
    if (
        request.task not in {"audio_to_codec_tokens", "codec_tokens_to_audio", "audio_codec"}
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision != "fp32"
    ):
        raise ValueError("encodec supports FP32 codec encoding and decoding on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("encodec supports batch one without parallel sharding")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("encodec does not support quantization, mixed precision or MTP")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("encodec does not support max_prefill_tokens")
    if (
        request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("encodec does not support text, image or video profiles")
    from transformers import EncodecConfig

    root = Path(request.model_dir)
    config = EncodecConfig.from_pretrained(root, local_files_only=True).to_dict()
    expected = dict(
        model_type="encodec",
        sampling_rate=24000,
        audio_channels=1,
        normalize=False,
        chunk_length_s=None,
        use_causal_conv=True,
        pad_mode="reflect",
        norm_type="weight_norm",
        trim_right_ratio=1.0,
        upsampling_ratios=[8, 5, 4, 2],
        num_residual_layers=1,
        use_conv_shortcut=True,
        codebook_dim=128,
        hidden_size=128,
        codebook_size=1024,
    )
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("encodec unsupported 24 kHz codec topology")
    if config["target_bandwidths"][0] != 1.5:
        raise ValueError("encodec requires the published 1.5 kbps default")
    weights = load_file(root / "model.safetensors")
    writer.set_header(family="encodec", task=request.task, backend=request.backend)
    for mode in ("encode", "decode"):
        writer.add_bytes(
            mode + ".plan", compile_engine(weights, config, 6400, 2, mode, request.verbose)
        )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            sample_rate=24000,
            channels=1,
            samples=6400,
            codebooks=2,
            codebook_size=1024,
            frames=20,
            hop_length=320,
            max_samples=6400,
            codec_id="facebook/encodec_24khz@c1dbe2ae3f1de713481a3b3e7c47f357092ee040/1500bps",
        ),
    )
