# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import uuid

import numpy as np
import pytest


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
@pytest.mark.parametrize("second_value", [0.5, 0.75])
def test_independent_builds_do_not_share_token_identity(
    tmp_path, monkeypatch, second_value, precision
):
    from safetensors.numpy import save_file
    from tensorrt_model_connect import BuildRequest
    from families.dac import model

    config = dict(
        model_type="dac",
        sampling_rate=44100,
        downsampling_ratios=[2, 4, 8, 8],
        upsampling_ratios=[8, 8, 4, 2],
        n_codebooks=9,
        codebook_size=1024,
        codebook_dim=8,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            dict(
                feature_size=1,
                hop_length=512,
                padding_side="right",
                padding_value=0.0,
                sampling_rate=44100,
            )
        )
    )
    compiled = []

    def compile_plan(weights, config, samples, mode, verbose, precision):
        compiled.append((mode, weights["codebook"].copy()))
        assert precision == request.precision
        return b"plan"

    monkeypatch.setattr(model, "compile_engine", compile_plan)

    class Writer:
        def set_header(self, **kwargs):
            pass

        def add_bytes(self, name, data):
            pass

        def add_json(self, name, data):
            self.runtime = data

    request = BuildRequest(tmp_path, tmp_path / "codec.bundle", "dac", "audio_codec", precision)
    identities = []
    for value in (0.5, second_value):
        save_file({"codebook": np.array([value], np.float32)}, tmp_path / "model.safetensors")
        writer = Writer()
        model.build(request, writer)
        identities.append(writer.runtime["codec_id"])
        prefix = f"dac-44khz-{precision}:bundle-v1:"
        assert identities[-1].startswith(prefix)
        assert uuid.UUID(hex=identities[-1][len(prefix) :]).version == 4
        assert [mode for mode, _ in compiled[-2:]] == ["encode", "decode"]
        assert all(weights[0] == value for _, weights in compiled[-2:])
        # Persisting/copying the bundle metadata preserves its compatibility ID.
        assert json.loads(json.dumps(writer.runtime))["codec_id"] == identities[-1]
    assert identities[0] != identities[1]
