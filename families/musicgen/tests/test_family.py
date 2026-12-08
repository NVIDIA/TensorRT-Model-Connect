# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import struct
import subprocess

import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter

from families.musicgen import model
from families.musicgen.model import build, relative_buckets, write_tokenizer
from families.musicgen.tests.inputs import checkpoint_dir, tokenizer_binary


@pytest.mark.parametrize(
    "options",
    [
        {"precision": "bf16"},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"task": "text_to_speech"},
        {"quantization": "fp8"},
        {"fp32_layers": (0,)},
        {"mtp_seq_len": 2},
        {"image_height": 32},
        {"max_sequence_length": 10},
        {"max_sequence_length": 1505},
        {"backend": "trt_rtx"},
    ],
)
def test_unsupported_build_options_fail_before_weights(options):
    kwargs = dict(
        model_dir=Path("unused"),
        output_path=Path("unused.bundle"),
        family="musicgen",
        task="text_to_audio",
        precision="fp32",
    )
    kwargs.update(options)
    error = NotImplementedError if options.get("dynamic_kv_cache") else ValueError
    with pytest.raises(error):
        build(BuildRequest(**kwargs), None)


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_decoder_matmul_types(precision, monkeypatch):
    import numpy as np
    import tensorrt as trt
    from families.musicgen.graph import Graph

    layers, hidden, ffn = 48, 8, 16
    config = {
        "decoder": {
            "hidden_size": hidden,
            "num_attention_heads": 2,
            "num_codebooks": 4,
            "num_hidden_layers": layers,
        }
    }
    rng = np.random.default_rng(0)
    root = "decoder.model.decoder"
    state = {
        f"{root}.embed_tokens.{i}.weight": rng.standard_normal((2049, hidden)) for i in range(4)
    }
    state.update(
        {f"decoder.lm_heads.{i}.weight": rng.standard_normal((2048, hidden)) for i in range(4)}
    )
    for name in ("layer_norm",) + tuple(
        f"layers.{i}.{norm}"
        for i in range(layers)
        for norm in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm")
    ):
        state[f"{root}.{name}.weight"] = np.ones(hidden)
        state[f"{root}.{name}.bias"] = np.zeros(hidden)
    for i in range(layers):
        for attention in ("self_attn", "encoder_attn"):
            for key in ("q", "k", "v", "out"):
                state[f"{root}.layers.{i}.{attention}.{key}_proj.weight"] = rng.standard_normal(
                    (hidden, hidden)
                )
        state[f"{root}.layers.{i}.fc1.weight"] = rng.standard_normal((ffn, hidden))
        state[f"{root}.layers.{i}.fc2.weight"] = rng.standard_normal((hidden, ffn))
    seen = {}

    def finish(self, output, name):
        seen["tf32"] = self.tf32
        seen["types"] = [
            self.net.get_layer(index).get_input(0).dtype
            for index in range(self.net.num_layers)
            if self.net.get_layer(index).type == trt.LayerType.MATRIX_MULTIPLY
        ]
        seen["output"] = output.dtype
        return b""

    monkeypatch.setattr(Graph, "finish", finish)
    model.build_decoder(state, config, 11, False, precision=precision)
    # Per layer: 8 projections, 2 MLP matmuls, 2 attention matmuls in each of 2 attentions.
    per_layer = 14
    fp32 = seen["types"].count(trt.float32)
    fp16 = seen["types"].count(trt.float16)
    assert seen["output"] == trt.float32
    if precision == "fp32":
        assert (fp32, fp16, seen["tf32"]) == (layers * per_layer + 4, 0, False)
    else:
        kept = len(model.TF32_LAYERS)
        assert (fp32, fp16, seen["tf32"]) == (
            kept * per_layer,
            (layers - kept) * per_layer + 4,
            True,
        )


def test_relative_position_buckets_match_official_t5():
    import torch
    from transformers.models.t5.modeling_t5 import T5Attention

    positions = torch.arange(64)[None, :] - torch.arange(64)[:, None]
    expected = T5Attention._relative_position_bucket(positions, True, 32, 128)
    assert (relative_buckets(64) == expected.numpy()).all()


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_manifest_revision_and_duration_are_explicit(precision):
    path = Path(__file__).parent / f"manifests/musicgen-medium-{precision}.json"
    manifest = json.loads(path.read_text())
    assert manifest["precision"] == precision
    assert len(manifest["hf_revision"]) == 40
    assert (manifest["max_sequence_length"] - 4) * 640 == 32000


def test_native_tokenizer_matches_official_checkpoint(tmp_path):
    from transformers import AutoTokenizer

    model_dir = checkpoint_dir()
    binary = tokenizer_binary()
    prompts = [
        "A mellow jazz piano with soft drums.",
        "Energetic rock music with electric guitar.",
        "  jazz\t piano\n drums  ",
        "Café music",
        "Cafe\u0301 music",
        "Ｆｕｎｋ music",
        "warm\u00a0bass",
        "",
        "\u2460 guitar \ufb01ngerstyle",
        "gentle \u200b piano",
        "piano <extra_id_0> drums",
        "piano<extra_id_0>drums",
        "jazz </s> piano",
        "<pad> soft music",
        "<unk><extra_id_99></s>",
        "guitar 🎹🎶",
        "▁hello",
        "▁hello world",
        "▁▁hello",
    ]
    official = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer_json = tmp_path / "tokenizer.json"
    tokenizer_json.write_text(official.backend_tokenizer.to_str())
    expected = [official.encode(prompt) for prompt in prompts]
    result = subprocess.run(
        [str(binary), str(tokenizer_json), *prompts],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected


def test_bundle_preserves_the_official_tokenizer_backend(tmp_path):
    from transformers import AutoTokenizer

    model_dir = checkpoint_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    path = tmp_path / "tokenizer.bundle"
    writer = BundleWriter(path)
    writer.set_header(family="musicgen", task="text_to_audio", backend="trt")
    write_tokenizer(model_dir, writer)
    writer.finish()
    with path.open("rb") as bundle:
        assert bundle.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", bundle.read(8))[0]
        header = json.loads(bundle.read(header_size))
        assert (header["family"], header["task"], header["backend"]) == (
            "musicgen",
            "text_to_audio",
            "trt",
        )
        section = header["sections"]["tokenizer.json"]
        bundle.seek(16 + header_size + section["offset"])
        actual = json.loads(bundle.read(section["length"]))
    assert actual == json.loads(tokenizer.backend_tokenizer.to_str())
