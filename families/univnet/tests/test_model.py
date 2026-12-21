# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util

import pytest


def test_builder_exists():
    assert importlib.util.find_spec("families.univnet.model") is not None


@pytest.mark.parametrize("frames", [True, 0, 3, 1025])
def test_reflection_profile_rejects_invalid_frames(frames):
    from families.univnet.checkpoint import validate_frames

    with pytest.raises(ValueError, match="4 to 1024"):
        validate_frames(frames)


@pytest.mark.parametrize("frames, hop", [(4, 8), (7, 64), (4, 256)])
def test_location_variable_convolution_layout(frames, hop):
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from families.univnet.model import _Graph

    class ArrayGraph(_Graph):
        def constant(self, value):
            return value

        def slice(self, value, start, shape):
            return value[
                tuple(slice(i, i + extent) for i, extent in zip(start, shape, strict=True))
            ]

        def shuffle(self, value, shape, *, before=None, after=None):
            if before is not None:
                value = value.transpose(before)
            value = value.reshape(shape)
            return value.transpose(after) if after is not None else value

        def concat(self, values, axis):
            return np.concatenate(values, axis=axis)

        def binary(self, first, second, kind):
            assert kind == "sum"
            return first + second

    def matmul(first, _left_op, second, _right_op):
        return SimpleNamespace(get_output=lambda index: first @ second)

    trt = SimpleNamespace(
        MatrixOperation=SimpleNamespace(NONE="none"),
        ElementWiseOperation=SimpleNamespace(SUM="sum"),
    )
    graph = ArrayGraph(trt, SimpleNamespace(add_matrix_multiply=matmul), {})
    rng = np.random.default_rng(992)
    x = rng.normal(size=(32, frames * hop)).astype(np.float32)
    kernels = rng.normal(size=(4, 32, 64, 3, frames)).astype(np.float32)
    biases = rng.normal(size=(4, 64, frames)).astype(np.float32)

    output = graph.location_variable_conv(
        x.reshape(1, 32, 1, -1),
        kernels.reshape(1, -1, 1, frames),
        biases.reshape(1, -1, 1, frames),
        frames,
        hop,
        2,
    )
    assert output.shape == (1, 64, 1, frames * hop)
    expected = np.empty((64, frames * hop), dtype=np.float32)
    padded = np.pad(x, ((0, 0), (1, 1)))
    for sample in range(frames * hop):
        frame = sample // hop
        expected[:, sample] = (
            np.einsum(
                "ck,cok->o",
                padded[:, sample : sample + 3],
                kernels[2, :, :, :, frame],
            )
            + biases[2, :, frame]
        )
    np.testing.assert_allclose(output[0, :, 0], expected, rtol=3e-5, atol=3e-5)


def test_checkpoint_config_rejects_equal_but_mistyped_dimensions(tmp_path):
    import json

    from families.univnet.checkpoint import _CONFIG, validate_config

    config = tmp_path / "config.json"
    config.write_text(json.dumps(_CONFIG), encoding="utf-8")
    validate_config(config)
    config.write_text(
        json.dumps(dict(_CONFIG, resblock_stride_sizes=[8, 8, 4.0])), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="resblock_stride_sizes"):
        validate_config(config)


@pytest.mark.parametrize(
    "identity", [{"model_type": "univnet"}, {"architectures": ["UnivNetModel"]}]
)
def test_checkpoint_config_accepts_reference_defaults(tmp_path, identity):
    import json

    from families.univnet.checkpoint import validate_config

    config = tmp_path / "config.json"
    config.write_text(json.dumps(identity), encoding="utf-8")
    validate_config(config)
    config.write_text(json.dumps(dict(identity, num_mel_bins=None)), encoding="utf-8")
    with pytest.raises(ValueError, match="num_mel_bins"):
        validate_config(config)


def test_checkpoint_config_requires_identity(tmp_path):
    from families.univnet.checkpoint import validate_config

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        validate_config(config)
