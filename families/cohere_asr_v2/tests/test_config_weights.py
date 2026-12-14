# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Cohere ASR v2 config validation, weight loading, and request guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.cohere_asr_v2 import config as cohere_config
from families.cohere_asr_v2 import model as cohere_model
from families.cohere_asr_v2 import weights as cohere_weights


def _tiny_config_dict() -> dict:
    return {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "tie_word_embeddings": True,
        "vocab_size": 300,
        "bos_token_id": 4,
        "decoder_start_token_id": 290,
        "eos_token_id": 3,
        "pad_token_id": 2,
        "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": 0,
            "word_boundary_layer": 0,
            "hidden_size": 16,
            "vocab_size": 32,
        },
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "num_mel_bins": 16,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 4,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "conv_kernel_size": 5,
            "hidden_act": "silu",
            "subsampling_act": "silu",
            "mlp_bias": True,
            "attention_bias": False,
            "attention_output_bias": True,
            "qk_norm": True,
            "feed_forward_residual_scale": 0.5,
            "convolution_bias": True,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "max_position_embeddings": 512,
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": 300,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "intermediate_size": 32,
            "hidden_act": "silu",
            "mlp_bias": False,
            "attention_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "max_position_embeddings": 64,
        },
    }


def _tiny_processor_dict() -> dict:
    return {
        "feature_extractor": {
            "feature_extractor_type": "CohereAsrFeatureExtractor",
            "feature_size": 16,
            "sampling_rate": 16000,
            "hop_length": 160,
            "n_fft": 512,
            "win_length": 400,
            "preemphasis": 0.97,
            "padding_value": 0.0,
            "dither": 1e-5,
            "max_audio_clip_s": 10.0,
            "overlap_chunk_second": 2.0,
        },
        "processor_class": "CohereAsrV2Processor",
        "prompt_template": [
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ],
        "prompt_slots": {
            "language": {
                "values": list(cohere_config.SUPPORTED_LANGUAGES),
                "default": None,
                "auto": "unklang",
            },
            "transcript_mode": {
                "values": ["verbatim", "clean"],
                "default": "verbatim",
            },
        },
    }


def _tiny_tokenizer_dict(vocab_size: int = 300) -> dict:
    vocab: dict[str, int] = {}
    specials = [
        ("<unk>", 0),
        ("<|nospeech|>", 1),
        ("<pad>", 2),
        ("<|endoftext|>", 3),
        ("<|startoftranscript|>", 4),
        ("<|pnc|>", 5),
        ("<|startofcontext|>", 7),
        ("<|unklang|>", 8),
        ("<|verbatim|>", 9),
        ("<|clean|>", 10),
    ]
    lang_start = 11
    for offset, lang in enumerate(cohere_config.SUPPORTED_LANGUAGES):
        specials.append((f"<|{lang}|>", lang_start + offset))
    used = {idx: name for name, idx in specials}
    for byte_val in range(256):
        used[30 + byte_val] = f"<0x{byte_val:02X}>"
    used[290] = "\u2581"
    for i in range(vocab_size):
        piece = used.get(i, f"p{i}")
        vocab[piece] = i
    added = [{"id": idx, "content": name, "special": True} for name, idx in specials]
    return {
        "version": "1.0",
        "added_tokens": added,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }


def write_tiny_checkpoint(root: Path) -> tuple[cohere_config.ModelSpec, dict[str, np.ndarray]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(_tiny_config_dict()), encoding="utf-8")
    (root / "processor_config.json").write_text(
        json.dumps(_tiny_processor_dict()), encoding="utf-8"
    )
    (root / "tokenizer.json").write_text(json.dumps(_tiny_tokenizer_dict()), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps({"max_length": 48}), encoding="utf-8")

    spec, _, _ = cohere_config.load_checkpoint_spec(root)
    rng = np.random.default_rng(42)
    tensors: dict[str, np.ndarray] = {}
    for key, shape in cohere_weights._expected_shapes(spec).items():
        if key.endswith("running_var"):
            arr = rng.uniform(0.5, 2.0, size=shape).astype(np.float32)
        elif key.endswith("norm.weight") or ".norm_" in key or "q_norm" in key or "k_norm" in key:
            arr = rng.uniform(0.8, 1.2, size=shape).astype(np.float32)
        else:
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        tensors[key] = arr.astype(ml_dtypes.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return spec, tensors


def test_load_checkpoint_spec_and_weights(tmp_path: Path) -> None:
    spec, _ = write_tiny_checkpoint(tmp_path)
    assert spec.max_target_positions == 48
    assert spec.frontend.max_mel_frames == 1001
    assert spec.max_enc_frames == 126

    loaded = cohere_weights.load_weights(tmp_path, spec)
    assert len(loaded) == len(cohere_weights._expected_shapes(spec))
    assert all(arr.dtype == ml_dtypes.bfloat16 for arr in loaded.values())

    _, pieces, special_ids = cohere_config.load_checkpoint_spec(tmp_path)
    runtime_payload = json.loads(
        cohere_model._build_runtime_json(spec, pieces, special_ids, "bf16").decode("utf-8")
    )
    assert runtime_payload["version"] == 1
    assert runtime_payload["cache_dtype"] == "bf16"
    assert runtime_payload["prompt_length"] == cohere_config.PROMPT_LENGTH
    assert runtime_payload["max_target_positions"] == spec.max_target_positions
    assert runtime_payload["max_enc_frames"] == spec.max_enc_frames
    assert runtime_payload["frontend"]["max_chunk_samples"] == spec.frontend.max_chunk_samples
    assert runtime_payload["frontend"]["overlap_samples"] == spec.frontend.overlap_samples
    assert runtime_payload["frontend"]["dither"] == pytest.approx(1e-5)
    assert len(runtime_payload["pieces"]) == spec.decoder.vocab_size


def test_decoder_head_dim_and_dither_defaults(tmp_path: Path) -> None:
    # Omitted dither defaults to 1e-5 (Transformers CohereAsrFeatureExtractor default).
    write_tiny_checkpoint(tmp_path)
    proc = _tiny_processor_dict()
    del proc["feature_extractor"]["dither"]
    (tmp_path / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    spec, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec.frontend.dither == pytest.approx(1e-5)

    # Explicit head_dim: null derives hidden_size // num_attention_heads.
    write_tiny_checkpoint(tmp_path)
    cfg_null = _tiny_config_dict()
    cfg_null["decoder_config"]["head_dim"] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg_null), encoding="utf-8")
    spec_null, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_null.decoder.head_dim == 8

    # Omitted head_dim defaults to 128 (Transformers CohereAsrV2DecoderConfig default), so a
    # 16-dim decoder with 2 heads fails validation while a 256-dim decoder with 2 heads succeeds.
    write_tiny_checkpoint(tmp_path)
    cfg_omit_bad = _tiny_config_dict()
    del cfg_omit_bad["decoder_config"]["head_dim"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_omit_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="head_dim"):
        cohere_config.load_checkpoint_spec(tmp_path)

    cfg_omit_ok = _tiny_config_dict()
    cfg_omit_ok["decoder_config"]["hidden_size"] = 256
    del cfg_omit_ok["decoder_config"]["head_dim"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_omit_ok), encoding="utf-8")
    spec_omit, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_omit.decoder.head_dim == 128

    # Encoder head_dim: null derives hidden_size // num_attention_heads; decoder omitted
    # num_key_value_heads defaults to 4 and explicit null derives num_attention_heads (8 here).
    write_tiny_checkpoint(tmp_path)
    cfg_kv = _tiny_config_dict()
    cfg_kv["encoder_config"]["head_dim"] = None
    cfg_kv["decoder_config"]["num_attention_heads"] = 8
    cfg_kv["decoder_config"]["head_dim"] = 2
    del cfg_kv["decoder_config"]["num_key_value_heads"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_kv), encoding="utf-8")
    spec_kv, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_kv.encoder.head_dim == 8
    assert spec_kv.decoder.num_key_value_heads == 4

    cfg_kv["decoder_config"]["num_key_value_heads"] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg_kv), encoding="utf-8")
    spec_kv_null, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_kv_null.decoder.num_key_value_heads == 8

    # Omitted rms_norm_eps and decoder max_position_embeddings apply Transformers defaults;
    # explicit null or non-positive values remain rejected.
    write_tiny_checkpoint(tmp_path)
    cfg_defaults = _tiny_config_dict()
    del cfg_defaults["encoder_config"]["rms_norm_eps"]
    del cfg_defaults["decoder_config"]["rms_norm_eps"]
    del cfg_defaults["decoder_config"]["max_position_embeddings"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_defaults), encoding="utf-8")
    spec_defaults, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_defaults.encoder.rms_norm_eps == pytest.approx(2.44140625e-10)
    assert spec_defaults.decoder.rms_norm_eps == pytest.approx(2.44140625e-10)
    assert spec_defaults.decoder.max_position_embeddings == 4096

    cfg_defaults["decoder_config"]["max_position_embeddings"] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg_defaults), encoding="utf-8")
    with pytest.raises(ValueError, match="max_position_embeddings"):
        cohere_config.load_checkpoint_spec(tmp_path)


def test_e2e_testcase_selection_ownership() -> None:
    from families.cohere_asr_v2.tests import test_e2e as cohere_e2e

    def make_item(name: str, case: str):
        return SimpleNamespace(
            name=f"{name}[{case}]",
            originalname=name,
            callspec=SimpleNamespace(params={"case_name": case}),
        )

    def make_request(
        *, models: list[str] | None = None, testcases: list[str] | None = None, items=None
    ):
        opts = {
            "--e2e-model": models or [],
            "--e2e-models-file": None,
            "--e2e-testcase": testcases or [],
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=opts.get),
            session=SimpleNamespace(items=items or []),
        )

    foreign_items = [
        make_item("test_cohere_asr_v2_e2e", "cohere-transcribe-2.0-en-verbatim"),
        make_item("test_other_e2e", "other-family-case"),
    ]
    # A testcase owned by another collected family skips cleanly instead of failing.
    with pytest.raises(pytest.skip.Exception, match="another family"):
        cohere_e2e._select(
            make_request(testcases=["other-family-case"], items=foreign_items),
            "cohere-transcribe-2.0-en-verbatim",
        )
    # A testcase absent from the entire session fails loudly.
    with pytest.raises(pytest.fail.Exception, match="not collected"):
        cohere_e2e._select(
            make_request(testcases=["nonexistent-case"], items=foreign_items),
            "cohere-transcribe-2.0-en-verbatim",
        )
    # A local testcase runs when collected.
    cohere_e2e._select(
        make_request(testcases=["cohere-transcribe-2.0-en-verbatim"], items=foreign_items),
        "cohere-transcribe-2.0-en-verbatim",
    )
    # Disjoint --e2e-model case and --e2e-testcase fail loudly instead of skipping silently.
    with pytest.raises(pytest.fail.Exception, match="does not own any selected testcase"):
        cohere_e2e._select(
            make_request(
                models=["cohere-transcribe-2.0-en-verbatim"],
                testcases=["cohere-transcribe-2.0-auto-clean"],
                items=foreign_items,
            ),
            "cohere-transcribe-2.0-en-verbatim",
        )


def test_rejects_bad_config_and_request(tmp_path: Path) -> None:
    write_tiny_checkpoint(tmp_path)

    bad_cfg = _tiny_config_dict()
    bad_cfg["tie_word_embeddings"] = False
    (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Reject duplicate JSON keys and float token IDs.
    write_tiny_checkpoint(tmp_path)
    raw_cfg = (tmp_path / "config.json").read_text(encoding="utf-8")
    (tmp_path / "config.json").write_text(
        '{"model_type":"cohere_asr_v2",' + raw_cfg[1:], encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    float_id_cfg = _tiny_config_dict()
    float_id_cfg["eos_token_id"] = 3.0
    (tmp_path / "config.json").write_text(json.dumps(float_id_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="eos_token_id"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Require generation_config.json and reject explicit null max_length.
    write_tiny_checkpoint(tmp_path)
    (tmp_path / "generation_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="generation_config.json"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"max_length": None}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="max_length"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Reject unsupported generation_config constraints before building.
    for gen_payload, match in (
        ({"max_length": 48, "suppress_tokens": [5]}, "suppress_tokens"),
        ({"max_length": 48, "forced_eos_token_id": 3}, "forced_eos_token_id"),
        ({"max_length": 48, "num_beams": 4}, "num_beams"),
        ({"max_length": 48, "eos_token_id": 99}, "eos_token_id"),
        ({"max_length": 48, "sequence_bias": {"1": 2.0}}, "sequence_bias"),
        ({"max_length": 48, "stop_strings": ["stop"]}, "stop_strings"),
        ({"max_length": 48, "custom_logits_processor": True}, "custom_logits_processor"),
    ):
        write_tiny_checkpoint(tmp_path)
        (tmp_path / "generation_config.json").write_text(json.dumps(gen_payload), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            cohere_config.load_checkpoint_spec(tmp_path)

    # Reject unbounded encoder layer count before weight-shape allocation.
    write_tiny_checkpoint(tmp_path)
    huge_layers_cfg = _tiny_config_dict()
    huge_layers_cfg["encoder_config"]["num_hidden_layers"] = 10000
    (tmp_path / "config.json").write_text(json.dumps(huge_layers_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="num_hidden_layers"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Reject mel filterbanks larger than the runtime 8 MiB section cap before engine build.
    write_tiny_checkpoint(tmp_path)
    big_cfg = _tiny_config_dict()
    big_cfg["encoder_config"]["num_mel_bins"] = 1024
    big_proc = _tiny_processor_dict()
    big_proc["feature_extractor"]["feature_size"] = 1024
    big_proc["feature_extractor"]["n_fft"] = 4096
    (tmp_path / "config.json").write_text(json.dumps(big_cfg), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps(big_proc), encoding="utf-8")
    with pytest.raises(ValueError, match="8388608-byte cap"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Reject malformed tokenizer decoder step lists and boolean Strip counts.
    write_tiny_checkpoint(tmp_path)
    bad_tok = _tiny_tokenizer_dict()
    bad_tok["decoder"]["decoders"].insert(0, "not-an-object")
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="decoder sequence"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    bool_strip_tok = _tiny_tokenizer_dict()
    bool_strip_tok["decoder"]["decoders"][3]["start"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(bool_strip_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Strip decoder"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Enforce runtime frontend bounds, overlap cap, and dither limit in the builder.
    for field, value, match in (
        ("sampling_rate", 500, "sampling_rate"),
        ("n_fft", 32768, "n_fft"),
        ("max_audio_clip_s", 1e9, "max_audio_clip_s"),
        ("overlap_chunk_second", 9.9, "overlap"),
        ("dither", 0.05, "dither"),
    ):
        write_tiny_checkpoint(tmp_path)
        proc = _tiny_processor_dict()
        proc["feature_extractor"][field] = value
        (tmp_path / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            cohere_config.load_checkpoint_spec(tmp_path)

    # Legacy subsampling_act="silu" must not mask a non-silu canonical subsampler_hidden_act.
    write_tiny_checkpoint(tmp_path)
    bad_sub_act = _tiny_config_dict()
    bad_sub_act["encoder_config"]["subsampling_act"] = "silu"
    bad_sub_act["encoder_config"]["subsampler_hidden_act"] = "relu"
    (tmp_path / "config.json").write_text(json.dumps(bad_sub_act), encoding="utf-8")
    with pytest.raises(ValueError, match="subsampler_hidden_act"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Tokenizer leaving EOS unmarked as special must be rejected before building plans.
    write_tiny_checkpoint(tmp_path)
    unspecial_eos_tok = _tiny_tokenizer_dict()
    for entry in unspecial_eos_tok["added_tokens"]:
        if entry["content"] == "<|endoftext|>":
            entry["special"] = False
    (tmp_path / "tokenizer.json").write_text(json.dumps(unspecial_eos_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="special"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Reject FP32-underflowing RMSNorm epsilons, excessive chunk scratch size, prompt-slot default
    # mismatches, newline-suffixed byte-fallback pieces, duplicate/non-bool added_tokens, and
    # unsupported graph_transform.
    write_tiny_checkpoint(tmp_path)
    tiny_eps_cfg = _tiny_config_dict()
    tiny_eps_cfg["encoder_config"]["rms_norm_eps"] = 1e-50
    (tmp_path / "config.json").write_text(json.dumps(tiny_eps_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    huge_chunk_proc = _tiny_processor_dict()
    huge_chunk_proc["feature_extractor"]["sampling_rate"] = 192000
    huge_chunk_proc["feature_extractor"]["hop_length"] = 1600
    huge_chunk_proc["feature_extractor"]["max_audio_clip_s"] = 30.0
    huge_chunk_proc["feature_extractor"]["overlap_chunk_second"] = 1.0
    (tmp_path / "processor_config.json").write_text(json.dumps(huge_chunk_proc), encoding="utf-8")
    with pytest.raises(ValueError, match="max_audio_clip_s"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    clean_default_proc = _tiny_processor_dict()
    clean_default_proc["prompt_slots"]["transcript_mode"]["default"] = "clean"
    (tmp_path / "processor_config.json").write_text(
        json.dumps(clean_default_proc), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="transcript_mode"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    nl_byte_tok = _tiny_tokenizer_dict()
    nl_byte_tok["model"]["vocab"]["<0xFF>\n"] = nl_byte_tok["model"]["vocab"].pop("<0xFF>")
    (tmp_path / "tokenizer.json").write_text(json.dumps(nl_byte_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="byte-fallback"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    dup_added_tok = _tiny_tokenizer_dict()
    dup_added_tok["added_tokens"].append({"id": 3, "content": "<|endoftext|>", "special": False})
    (tmp_path / "tokenizer.json").write_text(json.dumps(dup_added_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    nonbool_added_tok = _tiny_tokenizer_dict()
    nonbool_added_tok["added_tokens"][0]["special"] = 1
    (tmp_path / "tokenizer.json").write_text(json.dumps(nonbool_added_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Half-away-from-zero rounding matches C++ std::llround at exact ties and immediately below
    # 0.5 (where ``value + 0.5`` would round up to 1.0 in IEEE-754 float64).
    below_half = math.nextafter(0.5, 0.0)
    assert cohere_config._round_half_away_from_zero(below_half) == 0
    assert cohere_config._round_half_away_from_zero(0.5) == 1
    assert cohere_config._round_half_away_from_zero(math.nextafter(100.5, 0.0)) == 100
    assert cohere_config._round_half_away_from_zero(100.5) == 101

    write_tiny_checkpoint(tmp_path)
    proc = _tiny_processor_dict()
    proc["feature_extractor"]["sampling_rate"] = 1024
    proc["feature_extractor"]["hop_length"] = 128
    proc["feature_extractor"]["max_audio_clip_s"] = 800.5 / 1024.0
    proc["feature_extractor"]["overlap_chunk_second"] = below_half / 1024.0
    (tmp_path / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    spec_below, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_below.frontend.max_chunk_samples == 801
    assert spec_below.frontend.overlap_samples == 0

    proc["feature_extractor"]["overlap_chunk_second"] = 0.5 / 1024.0
    (tmp_path / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    spec_tie, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    assert spec_tie.frontend.max_chunk_samples == 801
    assert spec_tie.frontend.overlap_samples == 1

    req = SimpleNamespace(
        model_dir=tmp_path,
        task="speech_transcription",
        precision="fp16",
        backend="trt",
        max_sequence_length=None,
        quantization=None,
        dynamic_kv_cache=False,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        fp32_layers=(),
        image_width=None,
        image_height=None,
        video_num_frames=None,
        mtp_seq_len=None,
        verbose=False,
    )
    with pytest.raises(ValueError, match="bf16"):
        cohere_model.build(req, None)  # type: ignore[arg-type]

    req_transform = SimpleNamespace(
        **{**req.__dict__, "precision": "bf16", "graph_transform": object()}
    )
    with pytest.raises(ValueError, match="graph_transform"):
        cohere_model.build(req_transform, None)  # type: ignore[arg-type]


def test_fold_batchnorm1d_matches_eval_formula() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 8, 5)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    b = rng.standard_normal((8,)).astype(np.float32)
    mean = rng.standard_normal((8,)).astype(np.float32)
    var = rng.uniform(0.2, 3.0, size=(8,)).astype(np.float32)
    scale, shift = cohere_weights.fold_batchnorm1d(w, b, mean, var, eps=1e-5)
    expected = (x - mean[None, :, None]) / np.sqrt(var[None, :, None] + 1e-5) * w[
        None, :, None
    ] + b[None, :, None]
    actual = x * scale[None, :, None] + shift[None, :, None]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)

    # Reject folded scale or shift that overflows FP32 despite finite FP32 inputs.
    zeros = np.zeros((2,), dtype=np.float32)
    ones = np.ones((2,), dtype=np.float32)
    huge = np.array([3e38, 1.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        cohere_weights.fold_batchnorm1d(huge, zeros, zeros, zeros, eps=1e-5)
    with pytest.raises(ValueError, match="non-finite"):
        cohere_weights.fold_batchnorm1d(ones, zeros, huge, zeros, eps=1e-5)


def test_config_and_weight_overflow_and_merge_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Oversized derived encoder head_dim (when head_dim is null) is rejected.
    write_tiny_checkpoint(tmp_path)
    bad_hdim = _tiny_config_dict()
    bad_hdim["encoder_config"]["head_dim"] = None
    bad_hdim["encoder_config"]["num_attention_heads"] = 1
    bad_hdim["encoder_config"]["num_key_value_heads"] = 1
    bad_hdim["encoder_config"]["hidden_size"] = 2048
    (tmp_path / "config.json").write_text(json.dumps(bad_hdim), encoding="utf-8")
    with pytest.raises(ValueError, match="encoder head_dim"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Tiny rope_theta overflows FP32 RoPE angles.
    write_tiny_checkpoint(tmp_path)
    bad_rope = _tiny_config_dict()
    bad_rope["encoder_config"]["rope_parameters"]["rope_theta"] = 1e-300
    (tmp_path / "config.json").write_text(json.dumps(bad_rope), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite RoPE angles"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Excessive combined FFT + mel work is isolated from other limits and rejected up front.
    write_tiny_checkpoint(tmp_path)
    wide_enc = _tiny_config_dict()
    wide_enc["encoder_config"]["max_position_embeddings"] = 16384
    (tmp_path / "config.json").write_text(json.dumps(wide_enc), encoding="utf-8")
    bad_mel_ops = _tiny_processor_dict()
    bad_mel_ops["feature_extractor"]["sampling_rate"] = 16000
    bad_mel_ops["feature_extractor"]["hop_length"] = 2
    bad_mel_ops["feature_extractor"]["n_fft"] = 16384
    bad_mel_ops["feature_extractor"]["win_length"] = 16384
    bad_mel_ops["feature_extractor"]["max_audio_clip_s"] = 1.024
    bad_mel_ops["feature_extractor"]["overlap_chunk_second"] = 0.0
    (tmp_path / "processor_config.json").write_text(json.dumps(bad_mel_ops), encoding="utf-8")
    with pytest.raises(ValueError, match="frontend FFT\\+mel work"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Unsupported tokenizer version and invalid/mixed BPE merges are rejected.
    write_tiny_checkpoint(tmp_path)
    bad_ver = _tiny_tokenizer_dict()
    bad_ver["version"] = "2.0"
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        cohere_config.load_checkpoint_spec(tmp_path)

    write_tiny_checkpoint(tmp_path)
    bad_merges = _tiny_tokenizer_dict()
    bad_merges["model"]["merges"] = [["a", "nonexistent_piece"]]
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_merges), encoding="utf-8")
    with pytest.raises(ValueError, match="missing vocab piece"):
        cohere_config.load_checkpoint_spec(tmp_path)

    bad_merges["model"]["vocab"]["<0x00><0x01>"] = bad_merges["model"]["vocab"].pop("p291")
    bad_merges["model"]["merges"] = [["<0x00>", "<0x01>"], "<0x00> <0x01>"]
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_merges), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes string and pair formats"):
        cohere_config.load_checkpoint_spec(tmp_path)

    bad_merges["model"]["merges"] = ["#version: 0.2", ["<0x00>", "<0x01>"]]
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_merges), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes string and pair formats"):
        cohere_config.load_checkpoint_spec(tmp_path)

    bad_prefix = _tiny_tokenizer_dict()
    bad_prefix["model"]["continuing_subword_prefix"] = "##"
    (tmp_path / "tokenizer.json").write_text(json.dumps(bad_prefix), encoding="utf-8")
    with pytest.raises(ValueError, match="continuing_subword_prefix"):
        cohere_config.load_checkpoint_spec(tmp_path)

    # Oversized checkpoint JSON is rejected before reading/parsing.
    write_tiny_checkpoint(tmp_path)
    monkeypatch.setattr(cohere_config, "_MAX_CHECKPOINT_JSON_BYTES", 64)
    with pytest.raises(ValueError, match="metadata limit"):
        cohere_config.load_checkpoint_spec(tmp_path)
    monkeypatch.undo()

    # generation_config.max_length above supported decoder capacity is rejected when unoverridden.
    write_tiny_checkpoint(tmp_path)
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"max_length": 9999}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="generation_config.max_length"):
        cohere_config.load_checkpoint_spec(tmp_path)
    spec_override, _, _ = cohere_config.load_checkpoint_spec(tmp_path, max_sequence_length=32)
    assert spec_override.max_target_positions == 32

    # Serialized runtime.json exceeding the native 32 MiB limit is rejected up front.
    write_tiny_checkpoint(tmp_path)
    monkeypatch.setattr(cohere_config, "_MAX_RUNTIME_JSON_BYTES", 256)
    with pytest.raises(ValueError, match="runtime.json"):
        cohere_config.load_checkpoint_spec(tmp_path)
    monkeypatch.undo()

    # F32 weight exceeding BF16 finite range is rejected for bf16 builds, allowed for fp32 builds.
    write_tiny_checkpoint(tmp_path)
    spec, _, _ = cohere_config.load_checkpoint_spec(tmp_path)
    expected = cohere_weights._expected_shapes(spec)
    tensors: dict[str, np.ndarray] = {}
    for key, shape in expected.items():
        if key.endswith("running_var"):
            tensors[key] = np.ones(shape, dtype=np.float32)
        else:
            tensors[key] = np.zeros(shape, dtype=np.float32)
    overflow_key = "transf_decoder._decoder.embedding.token_embedding.weight"
    tensors[overflow_key][0, 0] = np.float32(3.4e38)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match=overflow_key):
        cohere_weights.load_weights(tmp_path, spec, precision="bf16")
    loaded_fp32 = cohere_weights.load_weights(tmp_path, spec, precision="fp32")
    assert loaded_fp32[overflow_key][0, 0] == np.float32(3.4e38)

    # Header validation runs across all indexed shards before any tensor payload is materialized.
    tensors[overflow_key][0, 0] = np.float32(0.0)
    (tmp_path / "model.safetensors").unlink()
    sorted_keys = sorted(expected)
    split = len(sorted_keys) // 2
    shard1 = {k: tensors[k] for k in sorted_keys[:split]}
    shard2 = {k: tensors[k] for k in sorted_keys[split:]}
    last_key = sorted_keys[-1]
    shard2[last_key] = np.zeros((1,), dtype=np.float32)
    save_file(shard1, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(tmp_path / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    called_get_tensor = False
    from safetensors import safe_open as real_safe_open

    class _NoPayloadSafeOpen:
        def __init__(self, path: str, framework: str = "numpy") -> None:
            self._inner = real_safe_open(path, framework=framework)

        def __enter__(self):
            self._ctx = self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._ctx.keys()

        def get_slice(self, name: str):
            return self._ctx.get_slice(name)

        def get_tensor(self, name: str):
            nonlocal called_get_tensor
            called_get_tensor = True
            return self._ctx.get_tensor(name)

    monkeypatch.setattr("safetensors.safe_open", _NoPayloadSafeOpen)
    with pytest.raises(ValueError, match=last_key):
        cohere_weights.load_weights(tmp_path, spec)
    assert not called_get_tensor
