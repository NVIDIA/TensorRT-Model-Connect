# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from tensorrt_model_connect import BuildRequest

from families.prophetnet import model, weights
from families.prophetnet.model import _generation_limit, _read_config, _tokenizer


@pytest.mark.parametrize("special", ["[UNK]", "[MASK]", "[X_SEP]"])
def test_incomplete_vocabulary_is_rejected_before_bundle_creation(tmp_path, special):
    tokens = ["[PAD]", "[UNK]", "[SEP]", "[MASK]", "[X_SEP]"]
    tokens[tokens.index(special)] = "unexpected"
    (tmp_path / "prophetnet.tokenizer").write_text("\n".join(tokens), encoding="utf-8")
    with pytest.raises(ValueError, match="special"):
        _tokenizer(tmp_path, SimpleNamespace(vocab=5, pad=0))


def test_bad_checkpoint_shape_is_rejected_before_materializing(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    save_file({weights.EMBED: np.zeros((4, 1), dtype=np.float32)}, path)
    cfg = SimpleNamespace(
        width=2,
        vocab=4,
        encoder_layers=0,
        decoder_layers=0,
        encoder_ffn=1,
        decoder_ffn=1,
        positions=4,
        ngram=1,
    )
    real_open = weights.safe_open

    class ObserveReads:
        def __enter__(self):
            self.reader = real_open(path, framework="np")
            return self

        def __exit__(self, *exc):
            return self.reader.__exit__(*exc)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, key):
            return self.reader.get_slice(key)

        def get_tensor(self, key):
            pytest.fail(f"Materialized invalid tensor {key}")

    monkeypatch.setattr(weights, "safe_open", lambda *args, **kwargs: ObserveReads())
    with pytest.raises(ValueError, match="must be FP32 with shape"):
        weights.load_weights(tmp_path, cfg)


def test_generation_config_requires_supported_model_defaults(tmp_path):
    import json

    config = SimpleNamespace(pad=0, eos=102, decoder_start=102, capacity=128)
    policy = {
        "decoder_start_token_id": 102,
        "eos_token_id": 102,
        "pad_token_id": 0,
        "early_stopping": True,
        "length_penalty": 2.0,
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
        "max_length": 142,
    }
    path = tmp_path / "generation_config.json"
    with pytest.raises(ValueError, match="generation_config"):
        _generation_limit(tmp_path, config)
    path.write_text(json.dumps(policy), encoding="utf-8")
    assert _generation_limit(tmp_path, config) == 128
    path.write_text(json.dumps(policy | {"max_length": 50}), encoding="utf-8")
    assert _generation_limit(tmp_path, config) == 49
    for altered in (
        {"no_repeat_ngram_size": 2},
        {"do_sample": True},
        {"early_stopping": 1},
        {"max_length": 1},
        {"max_length": 2.0},
        {"max_length": True},
    ):
        path.write_text(json.dumps(policy | altered), encoding="utf-8")
        with pytest.raises(ValueError, match="generation_config"):
            _generation_limit(tmp_path, config)
    path.write_text(
        json.dumps({k: v for k, v in policy.items() if k != "max_length"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="generation_config"):
        _generation_limit(tmp_path, config)
    duplicate = json.dumps(policy).replace('"num_beams": 4', '"num_beams": 1, "num_beams": 4')
    path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*generation_config"):
        _generation_limit(tmp_path, config)


@pytest.mark.parametrize("name", ["config.json", "generation_config.json"])
@pytest.mark.parametrize("payload", ["[]", "1"])
def test_configs_require_a_json_object(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        _read_config(path)


def test_build_rejects_duplicate_checkpoint_config_fields(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"hidden_size": 1, "hidden_size": 1024}', encoding="utf-8"
    )
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "unused.bundle",
        family="prophetnet",
        task="conditional_text_generation",
        backend="trt",
        precision="fp32",
        max_sequence_length=128,
    )
    with pytest.raises(ValueError, match="Duplicate.*config.json.*hidden_size"):
        model.build(request, None)


@pytest.mark.parametrize("change", [{"precision": "bf16"}, {"quantization": "fp8"}])
def test_build_rejects_unsupported_precision_and_quantization(tmp_path, change):
    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "unused.bundle",
            "family": "prophetnet",
            "task": "conditional_text_generation",
            "backend": "trt",
            "precision": "fp16",
            "max_sequence_length": 128,
        }
        | change
    )
    with pytest.raises(ValueError, match="ProphetNet requires"):
        model.build(request, None)
