# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native public-API parity against independent upstream decoder modules.

Randomly initialized small models exercise the architecture, not checkpoint
accuracy or audio quality. The pinned checkpoint has a separate E2E test.
"""

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest


@cache
def native_binary():
    directory = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        [
            "cmake",
            "--build",
            str(directory),
            "--parallel",
            "2",
            "--target",
            "test_neucodec_runtime",
        ],
        check=True,
        timeout=600,
    )
    return directory / "test_neucodec_runtime"


def run_native(bundle, directory, codes):
    source, output = directory / "codes.i32", directory / "audio.f32"
    source.write_bytes(np.asarray(codes, dtype="<i4").tobytes())
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(runtime) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    result = subprocess.run(
        [
            str(native_binary()),
            str(bundle),
            str(runtime),
            str(source),
            str(output),
            str(codes.size),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == {
        "samples": codes.size * 480,
        "rate": 24000,
        "channels": 1,
    }
    return np.fromfile(output, dtype="<f4")


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("frames", [1, 7, 50])
def test_small_upstream_decoder_through_native_api(frames, tmp_path, request):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and the native NeuCodec runtime")
    from safetensors.torch import save_file
    from transformers import NeuCodecConfig
    from transformers.models.neucodec.modeling_neucodec import NeuCodecDecoder, NeuCodecQuantizer

    from tensorrt_model_connect import BuildRequest, build

    from .test_model import tiny_config

    previous = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(previous))
    torch.set_float32_matmul_precision("highest")
    cudnn = torch.backends.cudnn.allow_tf32
    request.addfinalizer(lambda: setattr(torch.backends.cudnn, "allow_tf32", cudnn))
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2769)
    raw = tiny_config()
    raw["semantic_model_config"]["model_type"] = "wav2vec2-bert"
    config = NeuCodecConfig(**raw)
    config._attn_implementation = "eager"
    decoder = NeuCodecDecoder(config).eval()
    quantizer = NeuCodecQuantizer(config).eval()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(config.to_json_string())
    state = {"acoustic_decoder." + k: v.contiguous() for k, v in decoder.state_dict().items()}
    state.update({"quantizer." + k: v.contiguous() for k, v in quantizer.state_dict().items()})
    save_file(state, checkpoint / "model.safetensors")
    bundle = tmp_path / "tiny.bundle"
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family="neucodec",
            task="audio_codebook_tokens_to_audio",
            precision="fp32",
            max_sequence_length=frames,
        )
    )
    decoder, quantizer = decoder.cuda(), quantizer.cuda()
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        codes = rng.integers(0, 65536, size=frames, dtype=np.int32)
        codes[0] = 0 if seed == 0 else 65535
        with torch.inference_mode():
            tensor = torch.from_numpy(codes.astype(np.int64))[None, :, None].cuda()
            expected = decoder(quantizer.from_codes(tensor)).flatten().cpu().numpy()
        actual = run_native(bundle, tmp_path, codes)
        assert actual.shape == expected.shape and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=1e-4)
        print(
            f"NeuCodec small upstream model frames={frames} seed={seed} max_abs={np.max(np.abs(actual - expected)):.8g}"
        )
