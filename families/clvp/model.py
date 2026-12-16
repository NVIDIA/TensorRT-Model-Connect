# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the family-owned CLVP-to-waveform pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import checkpoint_path, default_voice, load_weights, read_tokenizer

_MAX_TEXT = 160
_MAX_CODES = 256


def _export_onnx(module, inputs, profiles, outputs, output_axes, path):
    import torch

    dynamic_axes = {
        name: {
            axis: f"{name}_{axis}"
            for axis, bounds in enumerate(zip(*shapes))
            if bounds[0] != bounds[2]
        }
        for name, shapes in profiles.items()
    }
    dynamic_axes.update(output_axes)
    torch.onnx.export(
        module,
        inputs,
        str(path),
        input_names=list(profiles),
        output_names=outputs,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )


def _add_profile(builder, config, profiles):
    profile = builder.create_optimization_profile()
    for name, shapes in profiles.items():
        profile.set_shape(name, *shapes)
    if not profile or config.add_optimization_profile(profile) < 0:
        raise RuntimeError("CLVP could not register the TensorRT optimization profile")


def _engine(module, inputs, profiles, outputs, output_axes, directory, verbose):
    import tensorrt as trt

    path = directory / "graph.onnx"
    _export_onnx(module, inputs, profiles, outputs, output_axes, path)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"CLVP engine ONNX import failed for {outputs}:\n{errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    _add_profile(builder, config, profiles)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"CLVP engine build failed for {outputs}")
    return bytes(plan)


def _schedule(num_steps=32):
    import numpy as np

    alphas = np.cumprod(1 - np.linspace(0.000025, 0.005, 4000, dtype=np.float64))
    indices = [round(index * (3999 / (num_steps - 1))) for index in range(num_steps)]
    return [
        [step, float(alphas[step]), float(alphas[indices[rank - 1]]) if rank else 1.0]
        for rank, step in reversed(list(enumerate(indices)))
    ]


def build(request, writer):
    """Build decoder, ranker, acoustic conditioner, denoiser and vocoder plans."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("clvp does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("clvp does not support max_prefill_tokens")
    if (request.family, request.task, request.backend, request.precision) != (
        "clvp",
        "text_to_speech",
        "trt",
        "fp32",
    ):
        raise ValueError("CLVP supports FP32 TensorRT text_to_speech")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("CLVP requires batch size one and a single device")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            option is not None
            for option in (request.image_height, request.image_width, request.video_num_frames)
        )
    ):
        raise ValueError("CLVP received an unsupported build option")
    max_text = request.max_sequence_length or _MAX_TEXT
    if not 8 <= max_text <= _MAX_TEXT:
        raise ValueError(f"CLVP text sequence limit must be in [8, {_MAX_TEXT}]")
    import torch
    from transformers import ClvpModelForConditionalGeneration

    from .decoder import SpeechDecoder
    from .diffusion import load_diffusion
    from .scorer import CandidateScorer
    from .vocoder import load_vocoder

    root = Path(request.model_dir)
    tokenizer = read_tokenizer(root / "tokenizer.json")
    model, info = ClvpModelForConditionalGeneration.from_pretrained(
        root,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(
        info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"CLVP checkpoint weights do not match the architecture: {info}")
    conf = model.config
    decoder_conf = conf.decoder_config
    if (
        (decoder_conf.hidden_size, decoder_conf.vocab_size) != (1024, 8194)
        or max_text + 3 > decoder_conf.max_text_tokens
        or _MAX_CODES + 1 > decoder_conf.max_position_embeddings
        or (decoder_conf.bos_token_id, decoder_conf.eos_token_id) != (8192, 8193)
        or (conf.text_config.bos_token_id, conf.text_config.eos_token_id) != (255, 0)
        or tuple(decoder_conf.decoder_fixing_codes) != (83, 45, 45, 248)
        or conf.speech_config.vocab_size != 8192
    ):
        raise ValueError("Unsupported CLVP checkpoint geometry or token IDs")
    model.float().eval()
    voice, diffusion_voice = default_voice()
    text = torch.full((1, 8), 14, dtype=torch.int32)
    speech = torch.full((1, 16), 83, dtype=torch.int32)
    mel = torch.zeros((1, 100, 69))
    max_mel = _MAX_CODES * 4 * 24000 // 22050
    text_shapes = ((1, 4), (1, min(32, max_text + 3)), (1, max_text + 3))
    scorer_text_shapes = ((1, 2), (1, min(32, max_text + 1)), (1, max_text + 1))
    speech_shapes = ((1, 1), (1, 64), (1, _MAX_CODES + 1))
    mel_shapes = ((1, 100, 4), (1, 100, 256), (1, 100, max_mel))
    writer.set_header(family="clvp", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_bytes("voice.bin", voice.contiguous().numpy().tobytes())
    writer.add_bytes("diffusion_voice.bin", diffusion_voice.contiguous().numpy().tobytes())
    writer.add_json(
        "runtime.json", {"max_text": max_text, "max_codes": _MAX_CODES, "ddim": _schedule()}
    )
    with (
        TemporaryDirectory(prefix="clvp-onnx-", dir=request.output_path.parent) as tmp,
        torch.no_grad(),
    ):
        directory = Path(tmp)
        writer.add_bytes(
            "decoder.plan",
            _engine(
                SpeechDecoder(model.speech_decoder_model, model.conditioning_encoder).eval(),
                (text, speech, voice.unsqueeze(1)),
                {"text": text_shapes, "speech": speech_shapes, "voice": ((1, 1, 1024),) * 3},
                ["logits", "latents"],
                {"latents": {1: "speech_1"}},
                directory,
                request.verbose,
            ),
        )
        writer.add_bytes(
            "scorer.plan",
            _engine(
                CandidateScorer(model).eval(),
                (text, speech),
                {"text": scorer_text_shapes, "speech": speech_shapes},
                ["score"],
                {},
                directory,
                request.verbose,
            ),
        )
        del model
        conditioner, denoiser = load_diffusion(
            load_weights(checkpoint_path("diffusion_decoder.pth"))
        )
        writer.add_bytes(
            "conditioner.plan",
            _engine(
                conditioner,
                (torch.zeros((1, 16, 1024)), diffusion_voice, mel),
                {
                    "latents": ((1, 1, 1024), (1, 64, 1024), (1, _MAX_CODES, 1024)),
                    "voice": ((1, 2048),) * 3,
                    "mel": mel_shapes,
                },
                ["aligned", "unconditional"],
                {"aligned": {2: "mel_2"}, "unconditional": {2: "mel_2"}},
                directory,
                request.verbose,
            ),
        )
        del conditioner
        writer.add_bytes(
            "denoiser.plan",
            _engine(
                denoiser,
                (mel, torch.tensor([1000], dtype=torch.int32), torch.zeros((1, 1024, 69))),
                {
                    "mel": mel_shapes,
                    "step": ((1,),) * 3,
                    "aligned": ((1, 1024, 4), (1, 1024, 256), (1, 1024, max_mel)),
                },
                ["epsilon"],
                {"epsilon": {2: "mel_2"}},
                directory,
                request.verbose,
            ),
        )
        del denoiser
        vocoder = load_vocoder(load_weights(checkpoint_path("vocoder.pth"))["model_g"])
        writer.add_bytes(
            "vocoder.plan",
            _engine(
                vocoder,
                (mel, torch.zeros((1, 64, 79))),
                {"mel": mel_shapes, "noise": ((1, 64, 14), (1, 64, 266), (1, 64, max_mel + 10))},
                ["pcm"],
                {"pcm": {2: "samples"}},
                directory,
                request.verbose,
            ),
        )
