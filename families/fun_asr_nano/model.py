# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FunASR SAN-M audio encoder, adaptor and Qwen3 transcription decoder.

The engines run in FP32 or BF16 work tensors. In BF16 the LayerNorm and RMS-norm statistics,
the audio position encoding and every engine input and output stay FP32, so the runtime and
``runtime.json`` do not depend on the precision.
"""

import json
from pathlib import Path
import ml_dtypes  # noqa: F401 -- BF16 safetensors storage
import numpy as np
from safetensors import safe_open
import tensorrt as trt

# Build precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    def __init__(
        self,
        network,
        config,
        weights,
        frames=67,
        capacity=512,
        debug=False,
        precision="fp32",
        quant=None,
    ):
        self.n, self.c, self.w = network, config, weights
        self.frames, self.capacity, self.debug = frames, capacity, debug
        self.storage = []
        self.work = WORK_TYPES[precision]
        # FP8 projections (quantization.FunAsrNanoQuantContext) or None.
        self.quant = quant

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"fun_asr_nano missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"fun_asr_nano nonfinite tensor {name}")
        self.storage.append(value)
        return value

    def weights(self, value):
        """``trt.Weights`` of FP32 values in the work type."""
        if self.work == trt.bfloat16:
            value = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
            self.storage.append(value)
            return trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        value = np.ascontiguousarray(value, dtype=np.float32)
        self.storage.append(value)
        return trt.Weights(value)

    def constant(self, value, dtype=np.float32):
        """A constant; FP32 values use the work type unless ``dtype`` is ``None`` (FP32)."""
        if dtype is np.float32:
            value = np.asarray(value, dtype=np.float32)
            return self.n.add_constant(value.shape, self.weights(value)).get_output(0)
        value = np.ascontiguousarray(value, dtype=np.float32 if dtype is None else dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            fp32 = x.dtype == trt.float32
            y = self.constant(
                np.full((1,) * len(x.shape), y, np.float32), None if fp32 else np.float32
            )
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def output(self, x, name):
        x = self.n.add_identity(self.cast(x, trt.float32)).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def emit(self, x, name):
        if self.debug:
            self.output(x, name)
        return x

    def linear(self, x, name, *, require_bias=False):
        w = self.weight(name + ".weight")
        rank = len(x.shape)
        if self.quant is not None and self.quant.should_quantize(name):
            y = self.quant.matmul(self.n, x, name, w)
        else:
            rhs = self.constant(w.T.reshape((1,) * (rank - 2) + w.T.shape))
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
            ).get_output(0)
        if require_bias or name + ".bias" in self.w:
            y = self.add(
                y, self.constant(self.weight(name + ".bias").reshape((1,) * (rank - 1) + (-1,)))
            )
        return y

    def norm(self, x, name, eps):
        rank = len(x.shape)
        shape = (1,) * (rank - 1) + (-1,)
        layer = self.n.add_normalization(
            self.cast(x, trt.float32),
            self.constant(self.weight(name + ".weight").reshape(shape), None),
            self.constant(self.weight(name + ".bias").reshape(shape), None),
            1 << (rank - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), self.work)

    def rms(self, x, name, eps):
        rank = len(x.shape)
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        root = self.n.add_unary(self.add(mean, eps), trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(x, root, trt.ElementWiseOperation.DIV)
        weight = self.weight(name + ".weight").reshape((1,) * (rank - 1) + (-1,))
        return self.cast(self.mul(normalized, self.constant(weight, None)), self.work)

    def attention(self, q, k, v, mask, dim):
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        # The FP32 mask is added in the work type (BF16 keeps the FP32 range).
        scores = self.add(self.mul(scores, dim**-0.5), self.cast(mask, self.work))
        probs = self.n.add_softmax(scores)
        probs.axes = 1 << 3
        context = self.n.add_matrix_multiply(
            probs.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merge = self.n.add_shuffle(context)
        merge.first_transpose = (0, 2, 1, 3)
        merge.reshape_dims = (1, q.shape[2], q.shape[1] * dim)
        return merge.get_output(0)

    def sanm(self, x, c, p, mask, valid, use_fsmn, *, add_norm=False):
        heads = c["num_attention_heads"]
        hidden = c["hidden_size"]
        dim = hidden // heads
        y = self.norm(x, p + ".input_layernorm", c["layer_norm_eps"])
        values = self.linear(y, p + ".self_attn.v_proj", require_bias=True)
        q, k, v = [
            self.reshape(value, (1, self.frames, heads, dim), (0, 2, 1, 3))
            for value in (
                self.linear(y, p + ".self_attn.q_proj", require_bias=True),
                self.linear(y, p + ".self_attn.k_proj", require_bias=True),
                values,
            )
        ]
        y = self.linear(
            self.attention(q, k, v, mask, dim), p + ".self_attn.o_proj", require_bias=True
        )
        if use_fsmn:
            source = self.mul(
                values, self.reshape(self.cast(valid, self.work), (1, self.frames, 1))
            )
            source = self.reshape(source, (1, self.frames, hidden, 1), (0, 2, 1, 3))
            w = self.weight(p + ".self_attn.fsmn.conv.weight")
            conv = self.n.add_convolution_nd(
                source, hidden, (w.shape[-1], 1), self.weights(w[..., None]), trt.Weights()
            )
            conv.num_groups = hidden
            conv.pre_padding = ((w.shape[-1] - 1) // 2, 0)
            conv.post_padding = (w.shape[-1] // 2, 0)
            fsmn = self.add(source, conv.get_output(0))
            fsmn = self.reshape(fsmn, (1, hidden, self.frames), (0, 2, 1))
            y = self.add(y, fsmn)
        if x.shape[-1] == hidden:
            y = self.add(x, y)
        residual = y
        y = self.norm(y, p + ".post_attention_layernorm", c["layer_norm_eps"])
        y = self.n.add_activation(
            self.linear(y, p + ".mlp.fc1", require_bias=True), trt.ActivationType.RELU
        ).get_output(0)
        y = self.add(residual, self.linear(y, p + ".mlp.fc2", require_bias=True))
        if add_norm:
            y = self.norm(y, p + ".final_layernorm", c["layer_norm_eps"])
        return y

    def audio(self):
        c = self.c["audio_config"]
        width = c["num_mel_bins"] * c["num_stacked_frames"]
        x = self.n.add_input("input_features", trt.float32, (1, self.frames, width))
        valid = self.n.add_input("input_features_mask", trt.float32, (1, self.frames))
        mask = self.mul(
            self.sub(self.constant(np.ones((1, self.frames), np.float32), None), valid),
            -np.finfo(np.float32).max,
        )
        mask = self.reshape(mask, (1, 1, 1, self.frames))
        step = np.float32(np.log(10000) / (width // 2 - 1))
        inverse = np.exp(-step * np.arange(width // 2, dtype=np.float32))
        angles = np.arange(1, self.frames + 1, dtype=np.float32)[:, None] * inverse[None]
        position = np.concatenate((np.sin(angles), np.cos(angles)), -1)[None]
        position = self.constant(position, None)
        x = self.emit(
            self.cast(self.add(self.mul(x, c["hidden_size"] ** 0.5), position), self.work),
            "audio_positions",
        )
        layer_count = c["num_hidden_layers"]
        norm_layers = (layer_count - c["num_timestamp_prediction_layers"] - 1, layer_count - 1)
        for i in range(layer_count):
            x = self.emit(
                self.sanm(
                    x,
                    c,
                    f"model.audio_tower.layers.{i}",
                    mask,
                    valid,
                    True,
                    add_norm=i in norm_layers,
                ),
                f"encoder_{i}",
            )
        a = self.c["adaptor_config"]
        p = "model.multi_modal_projector"
        x = self.n.add_activation(
            self.linear(x, p + ".linear_1"), trt.ActivationType.RELU
        ).get_output(0)
        x = self.emit(self.linear(x, p + ".linear_2"), "projected")
        for i in range(a["num_hidden_layers"]):
            x = self.emit(self.sanm(x, a, p + f".layers.{i}", mask, valid, False), f"adaptor_{i}")
        self.output(x, "audio_embeddings")

    def rotary(self, x, theta):
        dim = x.shape[-1]
        cap = x.shape[2]
        powers = np.power(
            float(theta), (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
        ).astype(np.float32)
        angles = np.arange(cap, dtype=np.float32)[:, None] * (np.float32(1) / powers)[None]
        angles = np.concatenate((angles, angles), -1)
        cos = self.constant(np.cos(angles)[None, None])
        sin = self.constant(np.sin(angles)[None, None])
        first = self.n.add_slice(
            x, (0, 0, 0, 0), (1, x.shape[1], cap, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = self.n.add_slice(
            x, (0, 0, 0, dim // 2), (1, x.shape[1], cap, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        concat = self.n.add_concatenation([self.mul(second, -1), first])
        concat.axis = 3
        return self.add(self.mul(x, cos), self.mul(concat.get_output(0), sin))

    def text(self):
        c = self.c["text_config"]
        cap = self.capacity
        h = c["hidden_size"]
        heads = c["num_attention_heads"]
        kv = c["num_key_value_heads"]
        dim = c["head_dim"]
        ids = self.n.add_input("input_ids", trt.int32, (1, cap))
        indices = self.n.add_input("audio_indices", trt.int32, (1, cap))
        audio = self.cast(
            self.n.add_input("audio_embeddings", trt.float32, (self.frames, h)), self.work
        )
        mask = self.n.add_input("attention_mask", trt.float32, (1, 1, cap, cap))
        last = self.n.add_input("last_position", trt.int32, (1,))
        x = self.n.add_gather(
            self.constant(self.weight("model.language_model.embed_tokens.weight")), ids, 0
        ).get_output(0)
        safe = self.n.add_elementwise(
            indices, self.constant([[0]], np.int32), trt.ElementWiseOperation.MAX
        ).get_output(0)
        replacements = self.n.add_gather(audio, safe, 0).get_output(0)
        chosen = self.n.add_elementwise(
            indices, self.constant([[-1]], np.int32), trt.ElementWiseOperation.GREATER
        ).get_output(0)
        x = self.n.add_select(self.reshape(chosen, (1, cap, 1)), replacements, x).get_output(0)
        self.emit(x, "text_embeddings")
        for i in range(c["num_hidden_layers"]):
            p = f"model.language_model.layers.{i}"
            y = self.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
            values = []
            for part, nheads in (("q", heads), ("k", kv), ("v", kv)):
                t = self.reshape(
                    self.linear(y, p + ".self_attn." + part + "_proj"), (1, cap, nheads, dim)
                )
                if part != "v":
                    t = self.rms(t, p + ".self_attn." + part + "_norm", c["rms_norm_eps"])
                t = self.reshape(t, (1, cap, nheads, dim), (0, 2, 1, 3))
                if part != "v":
                    t = self.rotary(t, c["rope_parameters"]["rope_theta"])
                if nheads != heads:
                    repeat = self.constant(
                        np.repeat(np.arange(kv, dtype=np.int32), heads // kv), np.int32
                    )
                    t = self.n.add_gather(t, repeat, 1).get_output(0)
                values.append(t)
            y = self.linear(self.attention(*values, mask, dim), p + ".self_attn.o_proj")
            x = self.add(x, y)
            y = self.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"])
            gate = self.linear(y, p + ".mlp.gate_proj")
            gate = self.mul(
                gate, self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            )
            y = self.mul(gate, self.linear(y, p + ".mlp.up_proj"))
            x = self.emit(self.add(x, self.linear(y, p + ".mlp.down_proj")), f"text_layer_{i}")
        x = self.emit(self.rms(x, "model.language_model.norm", c["rms_norm_eps"]), "text_hidden")
        x = self.n.add_gather(x, last, 1).get_output(0)
        x = self.reshape(x, (1, h))
        self.output(self.linear(x, "lm_head"), "logits")


def compile_engine(
    weights,
    config,
    mode,
    verbose=False,
    frames=67,
    capacity=512,
    debug=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan show that the projections run as FP8 GEMMs.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, frames, capacity, debug, precision, quant)
    if mode == "audio":
        graph.audio()
    elif mode == "text":
        graph.text()
    else:
        raise ValueError("fun_asr_nano invalid engine kind")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"fun_asr_nano {mode} engine build failed")
    return bytes(plan)


def tokenizer_contract(root, vocab_size):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = byte_values.copy()
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            characters.append(256 + extra)
            extra += 1
    decoder = {chr(character): byte for byte, character in zip(byte_values, characters)}
    special = set(tokenizer.all_special_ids)
    tokens = [[] for _ in range(vocab_size)]
    for token, index in tokenizer.get_vocab().items():
        if index >= vocab_size or index in special:
            continue
        # Added non-special tokens decode literally; ordinary BPE uses byte symbols.
        if index in tokenizer.added_tokens_decoder:
            tokens[index] = list(token.encode("utf-8"))
        else:
            tokens[index] = [decoder[c] for c in token]
    prefix = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n语音转写"
    )
    prefixes = {
        lang: tokenizer.encode(
            prefix + ("成" + name if name else "") + "：", add_special_tokens=False
        )
        for lang, name in (("", ""), ("zh", "中文"), ("en", "英文"), ("ja", "日文"))
    }
    suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    return dict(
        tokens=tokens, prefixes=prefixes, suffix=suffix, audio_token_id=151646, eos_token_id=151645
    )


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("fun_asr_nano does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("fun_asr_nano does not support max_prefill_tokens")
    if request.task != "transcription" or request.backend != "trt":
        raise ValueError("fun_asr_nano requires transcription and backend=trt")
    if request.precision not in WORK_TYPES:
        raise ValueError("fun_asr_nano supports bf16 and fp32")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"fun_asr_nano does not support {field}")
    if request.max_sequence_length not in (None, 512):
        raise ValueError("fun_asr_nano supports 512 text positions")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("fun_asr_nano supports quantization none or fp8")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise ValueError("fun_asr_nano FP8 builds require bf16 precision")
    root = Path(request.model_dir)
    from transformers import FunAsrNanoConfig

    raw = json.loads((root / "config.json").read_text())
    if raw.get("model_type") != "fun_asr_nano":
        raise ValueError("fun_asr_nano requires its published model type")
    config = FunAsrNanoConfig.from_dict(raw).to_dict()
    a, d, t = config["audio_config"], config["adaptor_config"], config["text_config"]
    if (
        a["hidden_size"],
        a["num_hidden_layers"],
        a["num_mel_bins"],
        a["num_stacked_frames"],
        a["fsmn_kernel_size"],
        d["hidden_size"],
        t["hidden_size"],
        t["vocab_size"],
    ) != (512, 70, 80, 7, 11, 1024, 1024, 151936):
        raise ValueError("fun_asr_nano unsupported encoder or adaptor geometry")
    if (
        a["hidden_act"] != "relu"
        or d["hidden_act"] != "relu"
        or d["projector_hidden_act"] != "relu"
        or t["hidden_act"] != "silu"
        or t["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("fun_asr_nano unsupported activation or position encoding")
    with safe_open(root / "model.safetensors", framework="np") as source:
        weights = {name: source.get_tensor(name).astype(np.float32) for name in source.keys()}
    if "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.language_model.embed_tokens.weight"]
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights.keys(), config, request.quantization)
    writer.set_header(family="fun_asr_nano", task=request.task, backend=request.backend)
    for mode in ("audio", "text"):
        plan = compile_engine(
            weights,
            config,
            mode,
            request.verbose,
            precision=request.precision,
            # Only the decoder projections are quantized.
            quant=quant if mode == "text" else None,
        )
        writer.add_bytes(mode + ".plan", plan)
    from .fbank import hamming_window, mel_filters

    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            frames=67,
            capacity=512,
            hidden_size=1024,
            sample_rate=16000,
            min_samples=400,
            max_samples=64000,
            window=hamming_window(400).tolist(),
            mel_filters=mel_filters(80, 512, 16000).reshape(-1).tolist(),
        ),
    )
    writer.add_json("tokens.json", tokenizer_contract(root, t["vocab_size"]))
