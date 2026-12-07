# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import math
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter

from families.musicgen_melody import model
from families.musicgen_melody.model import (
    _open_safetensors,
    build,
    expected_tensor_shapes,
    relative_buckets,
    sinusoidal_positions,
    validate_config,
    validate_tokenizer,
    write_tokenizer,
)
from families.musicgen_melody.tests.inputs import checkpoint_dir, tokenizer_binary

_OWNED_NAMES = {"musicgen_melody", "musicgen-melody-fp16", "musicgen-melody-fp32"}
_OWNED_CASES = {"musicgen-melody-fp16", "musicgen-melody-fp32"}


def _require_checkpoint_host_selected(request):
    config = request.config
    models = {
        item.strip()
        for raw in (config.getoption("--e2e-model", default=[]) or [])
        for item in str(raw).split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models |= {
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    testcases = {
        item.strip()
        for raw in (config.getoption("--e2e-testcase", default=[]) or [])
        for item in str(raw).split(",")
        if item.strip()
    }
    if not models and not testcases:
        return
    if models:
        if not models & _OWNED_NAMES:
            pytest.skip("checkpoint host check skipped for another family selection")
        if testcases:
            selected_cases = (
                _OWNED_CASES if "musicgen_melody" in models else (models & _OWNED_CASES)
            )
            if not selected_cases & testcases:
                pytest.fail(
                    f"--e2e-testcase {sorted(testcases)} matches none of selected "
                    f"musicgen_melody cases: {sorted(selected_cases)}"
                )
    elif testcases and not testcases & _OWNED_CASES:
        pytest.skip("checkpoint host check skipped for another family testcase selection")


def _valid_config():
    return {
        "model_type": "musicgen_melody",
        "chroma_length": 235,
        "num_chroma": 12,
        "decoder": {
            "model_type": "musicgen_melody_decoder",
            "hidden_size": 1536,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "ffn_dim": 6144,
            "num_codebooks": 4,
            "vocab_size": 2048,
            "audio_channels": 1,
            "bos_token_id": 2048,
            "pad_token_id": 2048,
            "max_position_embeddings": 2048,
            "activation_function": "gelu",
            "scale_embedding": False,
            "add_cross_attention": False,
        },
        "text_encoder": {
            "model_type": "t5",
            "d_model": 768,
            "num_layers": 12,
            "num_heads": 12,
            "d_kv": 64,
            "d_ff": 3072,
            "vocab_size": 32128,
            "feed_forward_proj": "relu",
            "relative_attention_num_buckets": 32,
            "relative_attention_max_distance": 128,
            "layer_norm_epsilon": 1e-6,
        },
        "audio_encoder": {
            "model_type": "encodec",
            "audio_channels": 1,
            "sampling_rate": 32000,
            "hidden_size": 128,
            "codebook_size": 2048,
            "use_causal_conv": False,
            "use_conv_shortcut": False,
            "normalize": False,
            "upsampling_ratios": [8, 5, 4, 4],
            "num_residual_layers": 1,
            "num_filters": 64,
            "num_lstm_layers": 2,
            "kernel_size": 7,
            "last_kernel_size": 7,
            "residual_kernel_size": 3,
            "compress": 2,
            "norm_type": "weight_norm",
            "pad_mode": "reflect",
        },
    }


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
        {"max_sequence_length": True},
        {"backend": "trt_rtx"},
    ],
)
def test_unsupported_build_options_fail_before_weights(options):
    kwargs = dict(
        model_dir=Path("unused"),
        output_path=Path("unused.bundle"),
        family="musicgen_melody",
        task="text_to_audio",
        precision="fp32",
    )
    kwargs.update(options)
    error = NotImplementedError if options.get("dynamic_kv_cache") else ValueError
    with pytest.raises(error):
        build(BuildRequest(**kwargs), None)


def test_config_validation_rejects_omitted_unsupported_encodec_defaults():
    config = _valid_config()
    validate_config(config)

    # EncodecConfig defaults to use_causal_conv=True, use_conv_shortcut=True, num_filters=32,
    # upsampling_ratios=[8, 5, 4, 2] which differ from this topology and must fail if omitted.
    for key in ("use_causal_conv", "use_conv_shortcut", "num_filters", "upsampling_ratios"):
        bad = copy.deepcopy(config)
        del bad["audio_encoder"][key]
        with pytest.raises(ValueError):
            validate_config(bad)

    # Omitting all fields whose reference defaults match the supported topology must pass both
    # validate_config and expected_tensor_shapes without KeyError.
    ok = copy.deepcopy(config)
    for key in ("chroma_length", "num_chroma"):
        del ok[key]
    for key in (
        "num_codebooks",
        "vocab_size",
        "audio_channels",
        "bos_token_id",
        "pad_token_id",
        "max_position_embeddings",
        "activation_function",
        "scale_embedding",
        "add_cross_attention",
    ):
        del ok["decoder"][key]
    for key in ("d_kv", "vocab_size", "feed_forward_proj", "relative_attention_num_buckets",
                "relative_attention_max_distance", "layer_norm_epsilon"):
        del ok["text_encoder"][key]
    for key in (
        "audio_channels",
        "hidden_size",
        "normalize",
        "num_residual_layers",
        "num_lstm_layers",
        "kernel_size",
        "last_kernel_size",
        "residual_kernel_size",
        "compress",
        "norm_type",
        "pad_mode",
    ):
        del ok["audio_encoder"][key]
    validate_config(ok)
    assert expected_tensor_shapes(ok) == expected_tensor_shapes(config)

    # layer_norm_epsilon that underflows to 0 or overflows to inf in FP32 must be rejected.
    for bad_eps in (1e-100, 1e40, 0.0, -1e-6, float("nan")):
        bad = copy.deepcopy(config)
        bad["text_encoder"]["layer_norm_epsilon"] = bad_eps
        with pytest.raises(ValueError):
            validate_config(bad)


def test_safetensors_loader_checks_header_before_reading_tensor_data(tmp_path, monkeypatch):
    import safetensors

    save_file({"a": np.ones((2, 3), dtype=np.float32)}, str(tmp_path / "model.safetensors"))
    real_safe_open = safetensors.safe_open
    calls = []

    class TrackingReader:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def get_slice(self, name):
            return self._inner.get_slice(name)

        def get_tensor(self, name):
            calls.append(name)
            return self._inner.get_tensor(name)

    monkeypatch.setattr(
        safetensors, "safe_open", lambda path, framework="numpy": TrackingReader(real_safe_open(path, framework=framework))
    )
    with pytest.raises(ValueError, match="expected shape"):
        _open_safetensors(tmp_path, {"a": (3, 2)})
    assert calls == []


def test_validate_tokenizer_rejects_vocab_exceeding_text_embeddings(request):
    _require_checkpoint_host_selected(request)
    model_dir = checkpoint_dir()
    validate_tokenizer(model_dir, 32128)
    with pytest.raises(ValueError, match="exceeds text_encoder.vocab_size"):
        validate_tokenizer(model_dir, 32000)


def test_safetensors_loader_checks_shape_dtype_finiteness_and_path_traversal(tmp_path):
    tensors = {
        "a": np.ones((2, 3), dtype=np.float32),
        "b": np.zeros((4,), dtype=np.float32),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    loaded = _open_safetensors(tmp_path, {"a": (2, 3), "b": (4,)})
    assert set(loaded) == {"a", "b"}

    with pytest.raises(ValueError, match="expected shape"):
        _open_safetensors(tmp_path, {"a": (3, 2)})

    bad_dtype_dir = tmp_path / "bad_dtype"
    bad_dtype_dir.mkdir()
    save_file({"a": np.ones((2, 3), dtype=np.float16)}, str(bad_dtype_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="expected float32"):
        _open_safetensors(bad_dtype_dir, {"a": (2, 3)})

    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    save_file(
        {"a": np.array([[1.0, np.nan]], dtype=np.float32)}, str(nan_dir / "model.safetensors")
    )
    with pytest.raises(ValueError, match="non-finite"):
        _open_safetensors(nan_dir, {"a": (1, 2)})

    traversal_dir = tmp_path / "traversal"
    traversal_dir.mkdir()
    (traversal_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../model.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid safetensors shard path"):
        _open_safetensors(traversal_dir, {"a": (2, 3)})

    # HF Hub snapshots store shards as symlinks into a sibling blobs/ directory.
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    blob_file = blobs_dir / "blob-hash"
    save_file({"a": np.ones((2, 3), dtype=np.float32)}, str(blob_file))
    snap_dir = tmp_path / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model-00001-of-00001.safetensors").symlink_to(blob_file)
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    snap_loaded = _open_safetensors(snap_dir, {"a": (2, 3)})
    assert snap_loaded["a"].shape == (2, 3)


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_decoder_matmul_types_keep_attention_and_logits_fp32(precision, monkeypatch):
    trt = pytest.importorskip("tensorrt")
    from families.musicgen_melody.graph import Graph

    layers, hidden, ffn = 48, 8, 16
    config = {
        "chroma_length": 4,
        "decoder": {
            "hidden_size": hidden,
            "num_attention_heads": 2,
            "num_codebooks": 4,
            "num_hidden_layers": layers,
            "max_position_embeddings": 256,
        },
    }
    rng = np.random.default_rng(0)
    root = "decoder.model.decoder"
    state = {
        "audio_enc_to_dec_proj.weight": rng.standard_normal((hidden, 12)).astype(np.float32),
        "audio_enc_to_dec_proj.bias": rng.standard_normal((hidden,)).astype(np.float32),
    }
    state.update(
        {
            f"{root}.embed_tokens.{i}.weight": rng.standard_normal((2049, hidden)).astype(
                np.float32
            )
            for i in range(4)
        }
    )
    state.update(
        {
            f"decoder.lm_heads.{i}.weight": rng.standard_normal((2048, hidden)).astype(np.float32)
            for i in range(4)
        }
    )
    for name in ("layer_norm",) + tuple(
        f"layers.{i}.{norm}"
        for i in range(layers)
        for norm in ("self_attn_layer_norm", "final_layer_norm")
    ):
        state[f"{root}.{name}.weight"] = np.ones(hidden, dtype=np.float32)
        state[f"{root}.{name}.bias"] = np.zeros(hidden, dtype=np.float32)
    for i in range(layers):
        for key in ("q", "k", "v", "out"):
            state[f"{root}.layers.{i}.self_attn.{key}_proj.weight"] = rng.standard_normal(
                (hidden, hidden)
            ).astype(np.float32)
        state[f"{root}.layers.{i}.fc1.weight"] = rng.standard_normal((ffn, hidden)).astype(
            np.float32
        )
        state[f"{root}.layers.{i}.fc2.weight"] = rng.standard_normal((hidden, ffn)).astype(
            np.float32
        )

    seen = {}

    def finish(self, output, name):
        seen["tf32"] = self.tf32
        seen["mm_types"] = [
            self.net.get_layer(index).get_input(0).dtype
            for index in range(self.net.num_layers)
            if self.net.get_layer(index).type == trt.LayerType.MATRIX_MULTIPLY
        ]
        seen["softmax_types"] = [
            self.net.get_layer(index).get_input(0).dtype
            for index in range(self.net.num_layers)
            if self.net.get_layer(index).type == trt.LayerType.SOFTMAX
        ]
        seen["gelu_types"] = [
            self.net.get_layer(index).get_input(0).dtype
            for index in range(self.net.num_layers)
            if self.net.get_layer(index).type == trt.LayerType.ACTIVATION
        ]
        seen["output"] = output.dtype
        return b""

    monkeypatch.setattr(Graph, "finish", finish)
    model.build_decoder(state, config, 11, False, precision=precision)

    # Every layer: 4 attention projections + 2 FP32 attention matmuls + 2 FP32 MLP matmuls.
    # Plus 4 FP32 lm_head matmuls at the end.
    assert seen["output"] == trt.float32
    assert all(dtype == trt.float32 for dtype in seen["softmax_types"])
    assert len(seen["softmax_types"]) == layers
    assert all(dtype == trt.float32 for dtype in seen["gelu_types"])
    assert len(seen["gelu_types"]) == layers
    fp32 = seen["mm_types"].count(trt.float32)
    fp16 = seen["mm_types"].count(trt.float16)
    if precision == "fp32":
        assert (fp32, fp16, seen["tf32"]) == (layers * 8 + 4, 0, False)
    else:
        kept = len(model.TF32_LAYERS)
        # In FP16: 4 self-attention projections in (layers - kept) run in FP16;
        # edge-layer attention projections, all attention matmuls, all MLP projections,
        # and all 4 lm_heads stay in FP32.
        assert (fp32, fp16, seen["tf32"]) == (
            kept * 4 + layers * 4 + 4,
            (layers - kept) * 4,
            True,
        )


def test_precision_regression_fp16_attention_mask_fc1_select_and_logits():
    """Demonstrates the FP16 precision and masking defects fixed by the graph design."""
    # 1) A masked future score of +35000 leaks through a 16-bit -30000 mask (+5000 > unmasked 0),
    # whereas FP32 attention with float32 min keeps future weights strictly zero.
    q = np.array([100.0, 100.0], dtype=np.float32)
    k_past = np.array([0.0, 0.0], dtype=np.float32)
    k_future = np.array([175.0, 175.0], dtype=np.float32)
    scores_fp32 = np.array([np.dot(q, k_past), np.dot(q, k_future)], dtype=np.float32)
    assert scores_fp32[1] == 35000.0
    old_masked = scores_fp32 + np.array([0.0, -30000.0], dtype=np.float32)
    old_probs = np.exp(old_masked - old_masked.max())
    old_probs /= old_probs.sum()
    assert old_probs[1] > 0.99
    fixed_masked = scores_fp32 + np.array([0.0, np.finfo(np.float32).min], dtype=np.float32)
    fixed_probs = np.exp(fixed_masked - fixed_masked.max())
    fixed_probs /= fixed_probs.sum()
    assert fixed_probs[0] == 1.0 and fixed_probs[1] == 0.0

    # 2) Large fc1 / pre-CFG projection (70000) overflows FP16 to inf even if cast to FP32 later,
    # while running fc1 and lm_heads in FP32 keeps values exact and finite.
    x = np.full((1, 16), 25.0, dtype=np.float32)
    w = np.full((16, 1), 175.0, dtype=np.float32)
    with np.errstate(over="ignore"):
        old_fp16 = (x.astype(np.float16) @ w.astype(np.float16)).astype(np.float32).item()
    assert math.isinf(old_fp16)
    fixed_fp32 = (x @ w).item()
    assert math.isfinite(fixed_fp32) and fixed_fp32 == 70000.0

    # 3) Selecting masked text prefix positions directly avoids 0 * inf = NaN when 4 finite
    # embeddings sum to float32 infinity.
    huge = np.full((1, 1, 2), 1e38, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        emb_sum = huge + huge + huge + huge
        assert np.isinf(emb_sum).all()
        text_slot = np.array([[[1.5, -2.5]]], dtype=np.float32)
        old_masked_tail = text_slot + emb_sum * np.float32(0.0)
        assert np.isnan(old_masked_tail).all()
    fixed_tail = np.where(np.array([[[False]]]), emb_sum, text_slot)
    assert np.array_equal(fixed_tail, text_slot)


def test_relative_position_buckets_match_official_t5():
    torch = pytest.importorskip("torch")
    from transformers.models.t5.modeling_t5 import T5Attention

    positions = torch.arange(64)[None, :] - torch.arange(64)[:, None]
    expected = T5Attention._relative_position_bucket(positions, True, 32, 128)
    assert (relative_buckets(64) == expected.numpy()).all()


def test_sinusoidal_positions_match_official_musicgen_melody():
    pytest.importorskip("torch")
    from transformers.models.musicgen_melody.modeling_musicgen_melody import (
        MusicgenMelodySinusoidalPositionalEmbedding,
    )

    expected = MusicgenMelodySinusoidalPositionalEmbedding.get_embedding(353, 1536).numpy()
    actual = sinusoidal_positions(353, 1536)
    assert actual.shape == expected.shape
    # 1-ULP libm vs PyTorch exp() difference scales by position index (353 * ~1e-7 <= 1e-4).
    assert np.max(np.abs(actual - expected)) < 1e-4


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_manifest_revision_and_duration_are_explicit(precision):
    path = Path(__file__).parent / f"manifests/musicgen-melody-{precision}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["precision"] == precision
    assert manifest["family"] == "musicgen_melody"
    assert len(manifest["hf_revision"]) == 40
    assert (manifest["max_sequence_length"] - 4) * 640 == 32000


def test_native_tokenizer_matches_official_checkpoint(request, tmp_path):
    _require_checkpoint_host_selected(request)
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
    tokenizer_json.write_text(official.backend_tokenizer.to_str(), encoding="utf-8")
    expected = [official.encode(prompt) for prompt in prompts]
    result = subprocess.run(
        [str(binary), str(tokenizer_json), *prompts],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected


def test_bundle_preserves_the_official_tokenizer_backend(request, tmp_path):
    _require_checkpoint_host_selected(request)
    from transformers import AutoTokenizer

    model_dir = checkpoint_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    path = tmp_path / "tokenizer.bundle"
    writer = BundleWriter(path)
    writer.set_header(family="musicgen_melody", task="text_to_audio", backend="trt")
    write_tokenizer(model_dir, writer)
    writer.finish()
    with path.open("rb") as bundle:
        assert bundle.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", bundle.read(8))[0]
        header = json.loads(bundle.read(header_size))
        assert (header["family"], header["task"], header["backend"]) == (
            "musicgen_melody",
            "text_to_audio",
            "trt",
        )
        section = header["sections"]["tokenizer.json"]
        bundle.seek(16 + header_size + section["offset"])
        actual = json.loads(bundle.read(section["length"]))
    assert actual == json.loads(tokenizer.backend_tokenizer.to_str())
