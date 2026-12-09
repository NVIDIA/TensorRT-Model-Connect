# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from families.glpn import model


def test_stage_shapes_for_a_rectangular_image():
    assert model.stage_shapes(96, 160) == (
        (1, 64, 24, 40),
        (1, 128, 12, 20),
        (1, 320, 6, 10),
        (1, 512, 3, 5),
    )


@pytest.mark.parametrize("size", [0, 31, 33, 1056, 96.0, True])
def test_rejects_unsupported_engine_size(size):
    with pytest.raises(ValueError, match="multiple of 32"):
        model.stage_shapes(size, 160)


def test_weight_shapes_use_glpn_encoder_prefix():
    shapes = model.encoder_weight_shapes()
    assert shapes["glpn.encoder.patch_embeddings.0.proj.weight"] == (64, 3, 7, 7)
    assert shapes["glpn.encoder.block.0.0.attention.self.sr.weight"] == (64, 64, 8, 8)
    assert shapes["glpn.encoder.block.2.26.mlp.dwconv.dwconv.weight"] == (1280, 1, 3, 3)
    assert not any(".sr." in name for name in shapes if name.startswith("glpn.encoder.block.3."))
    assert all(name.startswith("glpn.encoder.") for name in shapes)


def test_config_allows_matching_reference_defaults(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"glpn","architectures":["GLPNForDepthEstimation"],'
        '"hidden_sizes":[64,128,320,512],"depths":[3,8,27,3]}',
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    model.validate_config(tmp_path)


@pytest.mark.parametrize("invalid", [
    '"num_channels":null',
    '"num_attention_heads":[1,2,5.0,8]',
    '"hidden_act":"relu"',
])
def test_config_rejects_explicit_invalid_topology(tmp_path, invalid):
    (tmp_path / "config.json").write_text(
        '{"model_type":"glpn","architectures":["GLPNForDepthEstimation"],'
        '"hidden_sizes":[64,128,320,512],"depths":[3,8,27,3],' + invalid + '}',
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=invalid.split('"')[1]):
        model.validate_config(tmp_path)


@pytest.mark.parametrize("version", ["2.5.1+cpu", "2.9.1+cpu", "2.14.1+cu130", "2.15.0a0"])
def test_legacy_checkpoint_requires_safe_torch_loader(tmp_path, monkeypatch, version):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "__version__", version)
    with pytest.raises(RuntimeError, match="requires a patched PyTorch release"):
        model.load_weights(tmp_path / "nonexistent.bin")


@pytest.mark.parametrize("version", ["2.10.0", "2.13.0+cu130", "2.15.0"])
def test_patched_torch_versions_reach_tensor_validation(tmp_path, monkeypatch, version):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "__version__", version)
    checkpoint = tmp_path / "pytorch_model.bin"
    torch.save({}, checkpoint)
    with pytest.raises(ValueError, match="encoder tensor names"):
        model.load_weights(checkpoint)


@pytest.fixture
def config_paths(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model_type": "glpn",
        "architectures": ["GLPNForDepthEstimation"],
        "hidden_sizes": [64, 128, 320, 512],
        "depths": [3, 8, 27, 3],
    }), encoding="utf-8")
    processor = tmp_path / "preprocessor_config.json"
    processor.write_text("{}", encoding="utf-8")
    return config, processor


@pytest.mark.parametrize("key", ["hidden_sizes", "depths", "model_type", "architectures"])
def test_config_rejects_missing_required_key(config_paths, key):
    model_config, _ = config_paths
    config = json.loads(model_config.read_text(encoding="utf-8"))
    del config[key]
    model_config.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        model.validate_config(model_config.parent)


@pytest.mark.parametrize(("key", "value"), [
    ("do_resize", False),
    ("do_rescale", None),
    ("size_divisor", 32.0),
    ("size_divisor", 16),
    ("resample", None),
    ("resample", 3),
    ("rescale_factor", "0.00392156862745098"),
    ("rescale_factor", 1 / 256),
])
def test_processor_rejects_unsupported_values(config_paths, key, value):
    config, processor = config_paths
    processor.write_text(json.dumps({key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match="bilinear rounding"):
        model.validate_config(config.parent)


@pytest.mark.parametrize(("fault", "message"), [
    ("missing", "encoder tensor names"),
    ("extra", "encoder tensor names"),
    ("dtype", "must be FP32 with shape"),
    ("shape", "must be FP32 with shape"),
    ("layout", "must be FP32 with shape"),
    ("nonfinite", "contains nonfinite weights"),
])
def test_rejects_malformed_encoder_tensor(tmp_path, fault, message):
    torch = pytest.importorskip("torch")
    shapes = model.encoder_weight_shapes()
    backing = torch.zeros((), dtype=torch.float32)
    state = {name: backing.expand(shape) for name, shape in shapes.items()}
    first = next(iter(shapes))
    shape = shapes[first]
    if fault == "missing":
        del state[first]
    elif fault == "extra":
        state["glpn.encoder.unexpected.weight"] = backing
    elif fault == "dtype":
        state[first] = backing.to(torch.float16).expand(shape)
    elif fault == "shape":
        state[first] = backing.reshape(1)
    elif fault == "layout":
        state[first] = torch.zeros(shape, dtype=torch.float32).to_sparse()
    else:
        state[first] = torch.full((), float("nan"), dtype=torch.float32).expand(shape)
    checkpoint = tmp_path / "pytorch_model.bin"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match=message):
        model.load_weights(checkpoint)
