# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare native audio and vision conditioning with the pinned Inkling towers."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image


from .checkpoint import PIN
from ...conditioning import Conditioning


def export(checkpoint, weights_path, wav_path, image_path, root):
    from safetensors.torch import load_file
    from transformers import InklingConfig, InklingFeatureExtractor, InklingImageProcessor
    from transformers.models.inkling.modeling_inkling import InklingAudioModel, InklingVisionModel

    if checkpoint.name != PIN:
        raise ValueError(f"expected checkpoint directory named {PIN}")
    torch.set_num_threads(8)
    config = InklingConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device("meta"):
        audio = InklingAudioModel(config.audio_config).eval()
    vision = InklingVisionModel(config.vision_config).eval()
    weights = {key: value.float() for key, value in load_file(weights_path).items()}
    audio.load_state_dict(
        {
            "embed_audio_tokens.embed_audio_tokens.weight": weights["model.audio.encoder.weight"],
            "norm.weight": weights["model.audio.final_norm.weight"],
        },
        strict=True,
        assign=True,
    )
    config_audio = config.audio_config
    audio.embed_audio_tokens.audio_tokens_offsets = (
        torch.arange(config_audio.n_mel_bins, dtype=torch.long) * config_audio.mel_vocab_size
    )
    folds = [(layer.t_fold, layer.hw_fold) for layer in vision.encoder_layers]
    target = {"final_norm.weight": weights["model.visual.final_norm.weight"]}
    norm_eps = [audio.norm.variance_epsilon]
    for layer, encoder in enumerate(vision.encoder_layers):
        target[f"encoder_layers.{layer}.projection.weight"] = weights[
            f"model.visual.layers.linear_{layer}.weight"
        ]
        if encoder.add_norm:
            target[f"encoder_layers.{layer}.layer_norm.weight"] = weights[
                f"model.visual.layers.norm_{layer}.weight"
            ]
            norm_eps.append(encoder.layer_norm.variance_epsilon)
    norm_eps.append(vision.final_norm.variance_epsilon)
    vision.load_state_dict(target, strict=True, assign=True)

    with wave.open(str(wav_path), "rb") as stream:
        assert (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) == (
            16000,
            2,
            1,
        )
        wave_samples = (
            np.frombuffer(stream.readframes(5 * 16000), dtype="<i2").astype(np.float32) / 32768
        )
    features = InklingFeatureExtractor(feature_size=config_audio.n_mel_bins)(
        wave_samples, sampling_rate=16000, return_tensors="pt"
    ).input_features
    low, high = config_audio.dmel_min_value, config_audio.dmel_max_value
    centers = torch.linspace(low, high, config_audio.mel_vocab_size, dtype=torch.float64).float()
    input_ids = (features.clamp(low, high)[..., None] - centers).abs().argmin(-1).to(torch.int32)
    assert input_ids.unique().numel() >= 8
    with Image.open(image_path) as handle:
        patches = InklingImageProcessor()(
            handle.convert("RGB").resize((120, 80)), return_tensors="pt"
        ).pixel_values
    assert tuple(patches.shape) == (8, 2, 40, 40, 3)
    native = Conditioning(
        weights, config_audio.n_mel_bins, config_audio.mel_vocab_size, folds, norm_eps
    ).eval()
    with torch.inference_mode():
        expected = (audio(input_ids).pooler_output, vision(patches).pooler_output)
        torch.testing.assert_close(native(input_ids, patches), expected, atol=0, rtol=0)
        torch.onnx.export(
            native,
            (input_ids, patches),
            str(root / "towers.onnx"),
            input_names=["codes", "patches"],
            output_names=["audio", "image"],
            opset_version=18,
            dynamo=False,
        )
        np.savez(
            root / "towers.npz",
            codes=input_ids.numpy(),
            patches=patches.numpy(),
            audio=expected[0].numpy(),
            image=expected[1].numpy(),
        )
    print(
        json.dumps(
            {"checkpoint": PIN, "audio_rows": input_ids.shape[1], "image_patches": len(patches)}
        )
    )


def verify(root):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(root / "towers.onnx")):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the component")
    (root / "towers.plan").write_bytes(memoryview(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT could not deserialize the component")
    context = engine.create_execution_context()
    data = np.load(root / "towers.npz")
    arrays = {
        name: torch.from_numpy(data[name]).contiguous().cuda() for name in ("codes", "patches")
    }
    arrays.update(
        {
            name: torch.empty(data[name].shape, dtype=torch.float32, device="cuda")
            for name in ("audio", "image")
        }
    )
    for name, array in arrays.items():
        if not context.set_tensor_address(name, array.data_ptr()):
            raise RuntimeError(f"TensorRT could not bind {name}")
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("TensorRT could not execute the component")
    results = {}
    for name in ("audio", "image"):
        result = arrays[name].cpu().numpy()
        delta = result - data[name]
        np.testing.assert_allclose(result, data[name], atol=0.002, rtol=0.001)
        results[name] = {
            "shape": list(result.shape),
            "max_abs": float(np.abs(delta).max()),
            "rmse": float(np.sqrt(np.mean(delta**2))),
        }
    evidence = {"checkpoint": PIN, "towers": results}
    (root / "result.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.checkpoint, args.weights, args.wav, args.image, args.output)
    verify(args.output)


if __name__ == "__main__":
    main()
