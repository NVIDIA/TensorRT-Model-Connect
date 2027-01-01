# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from families.vits.model import build, compile_engine, load_weights, tokenizer_vocabulary
from families.vits.model import validate_config


def test_rejects_mismatched_flow_and_speaker_geometry():
    from transformers import VitsConfig

    config = VitsConfig(flow_size=191).to_dict()
    with pytest.raises(ValueError, match="coupling"):
        validate_config(config)
    config.update(flow_size=192, num_speakers=2)
    with pytest.raises(ValueError, match="speaker"):
        validate_config(config)


def test_rejects_empty_vocoder_residual_blocks():
    from transformers import VitsConfig

    config = VitsConfig().to_dict()
    validate_config(config)
    config.update(resblock_kernel_sizes=[], resblock_dilation_sizes=[])
    with pytest.raises(ValueError, match="at least one vocoder residual block"):
        validate_config(config)


def test_rejects_unavailable_text_normalization(tmp_path):
    config = {
        "language": "eng",
        "is_uroman": False,
        "phonemize": False,
        "add_blank": True,
        "normalize": True,
        "pad_token": "k",
    }
    vocab = {"k": 0, " ": 1, **{f"piece{i}": i for i in range(2, 38)}}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps(config))
    assert tokenizer_vocabulary(tmp_path) == vocab

    path.write_text(json.dumps({**config, "is_uroman": True}))
    with pytest.raises(ValueError, match="character normalization"):
        tokenizer_vocabulary(tmp_path)

    path.write_text(json.dumps(config))
    for missing, replacement in ((" ", "@"), ("piece2", "")):
        invalid = dict(vocab)
        invalid[replacement] = invalid.pop(missing)
        (tmp_path / "vocab.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="invalid English MMS vocabulary"):
            tokenizer_vocabulary(tmp_path)


def test_missing_checkpoint_tensor_cannot_become_initialized_weights(tmp_path):
    from safetensors.torch import load_file, save_file
    from transformers import VitsConfig, VitsModel

    config = VitsConfig(
        hidden_size=8,
        ffn_dim=16,
        flow_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        upsample_initial_channel=16,
        upsample_rates=[2],
        upsample_kernel_sizes=[4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1]],
    )
    VitsModel(config).save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(path)
    del tensors["text_encoder.embed_tokens.weight"]
    save_file(tensors, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing or mismatched"):
        load_weights(tmp_path)


def test_rejects_bf16_before_loading():
    from types import SimpleNamespace

    request = SimpleNamespace(
        dynamic_kv_cache=False, task="text_to_speech", backend="trt", precision="bf16"
    )
    with pytest.raises(ValueError, match="precision=fp16 or fp32"):
        build(request, None)
    with pytest.raises(ValueError, match="fp16 and fp32"):
        compile_engine({}, {}, 16, "synthesis", precision="bf16")


def test_fp16_synthesis_keeps_fp32_io_and_tracks_fp32(tmp_path):
    import tensorrt as trt
    import torch
    from transformers import VitsConfig, VitsModel

    config = VitsConfig(
        hidden_size=8,
        ffn_dim=16,
        flow_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        prior_encoder_num_flows=2,
        prior_encoder_num_wavenet_layers=2,
        upsample_initial_channel=16,
        upsample_rates=[2, 2],
        upsample_kernel_sizes=[4, 4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3]],
        wavenet_kernel_size=3,
    )
    torch.manual_seed(0)
    VitsModel(config).save_pretrained(tmp_path)
    weights = load_weights(tmp_path)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    frames = 37
    inputs = {
        "means": torch.randn(1, 8, frames) * 0.5,
        "logs": torch.full((1, 8, frames), -1.0),
        "noise": torch.randn(1, 8, frames),
        "output_mask": torch.ones(1, 1, frames),
    }
    waveforms = {}
    for precision in ("fp16", "fp32"):
        plan = compile_engine(config.to_dict(), weights, 16, "synthesis", precision=precision)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        tensors = {name: value.cuda() for name, value in inputs.items()}
        for name, value in tensors.items():
            assert engine.get_tensor_dtype(name) == trt.float32
            assert context.set_input_shape(name, tuple(value.shape))
            context.set_tensor_address(name, value.data_ptr())
        for name in ("spectrogram", "waveform"):
            assert engine.get_tensor_dtype(name) == trt.float32
            tensors[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
            context.set_tensor_address(name, tensors[name].data_ptr())
        stream = torch.cuda.Stream()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        waveforms[precision] = tensors["waveform"].cpu()
    assert waveforms["fp16"].shape == (1, 1, frames * 4)
    assert torch.isfinite(waveforms["fp16"]).all()
    assert waveforms["fp32"].abs().max() > 1e-3
    # Random weights amplify rounding more than the real checkpoint; bound the error energy.
    error = waveforms["fp16"] - waveforms["fp32"]
    assert error.norm() <= 0.1 * waveforms["fp32"].norm()
    assert error.abs().max() <= 0.1
