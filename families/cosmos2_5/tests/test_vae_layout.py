# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.cosmos2_5.vae import _StreamingWanGraph, _WanGraph, latent_layout


def test_causal_wan_vae_only_accepts_complete_four_frame_groups():
    layout = latent_layout(9, 256, 448)
    assert layout.velocity_shape == (1, 16, 3, 32, 56)
    for shape in ((8, 256, 448), (9, 257, 448), (9, 256, 450)):
        with pytest.raises(ValueError, match="video shape"):
            latent_layout(*shape)


class _CpuTemporalGraph(_WanGraph):
    def __init__(self):
        pass

    def shape(self, tensor, dimensions, permutation=None):
        reshaped = tensor.reshape(dimensions)
        return reshaped.transpose(permutation) if permutation is not None else reshaped

    def slice(self, tensor, offset, size):
        return tensor[
            tuple(slice(start, start + count) for start, count in zip(offset, size, strict=True))
        ]

    def concat(self, tensors, axis):
        return np.concatenate(tensors, axis=axis)

    def conv(self, tensor, prefix, *, stride=None, pre=None, post=None):
        assert prefix == "time_conv"
        if stride is not None:
            assert stride == (2, 1, 1)
            return tensor[:, :, :-2:2] + 10 * tensor[:, :, 1:-1:2] + 100 * tensor[:, :, 2::2]
        assert pre == (2, 0, 0)
        value = np.pad(tensor, [(0, 0), (0, 0), (2, 0), (0, 0), (0, 0)])
        value = value[:, :, :-2] + 10 * value[:, :, 1:-1] + 100 * value[:, :, 2:]
        return np.concatenate([value, -value], axis=1)


def test_temporal_downsample_retains_first_feature_and_reuses_last_input():
    graph = _CpuTemporalGraph()
    value = np.array([1, 2, 3, 4, 5]).reshape(1, 1, 5, 1, 1)
    actual = graph.temporal_down(value, "time_conv")
    np.testing.assert_array_equal(actual.reshape(-1), [1, 321, 543])


def test_temporal_upsample_skips_first_feature_and_interleaves_tail_phases():
    graph = _CpuTemporalGraph()
    value = np.array([1, 2, 3, 4]).reshape(1, 1, 4, 1, 1)
    actual = graph.temporal_up(value, "time_conv")
    np.testing.assert_array_equal(actual.reshape(-1), [1, 200, -200, 320, -320, 432, -432])


@pytest.mark.parametrize("first_zero,expected", [(False, [0, 7]), (True, [0, 0])])
def test_stream_history_initializes_the_first_frame_without_future_values(first_zero, expected):
    class Graph(_StreamingWanGraph):
        def __init__(self):
            self.first = True
            self.marked = []
            self.network = SimpleNamespace(
                add_identity=lambda value: SimpleNamespace(
                    get_output=lambda _: SimpleNamespace(value=value)
                ),
                mark_output=self.marked.append,
            )

        def _zeros(self, shape):
            return np.zeros(shape, dtype=np.int32)

        def concat(self, tensors, axis):
            return np.concatenate(tensors, axis=axis)

    graph = Graph()
    frame = np.array([7]).reshape(1, 1, 1, 1, 1)
    assert graph._history(frame, "time_conv", 2, first_zero=first_zero) is frame
    assert graph.marked[0].name == "cache_out.time_conv"
    np.testing.assert_array_equal(graph.marked[0].value.reshape(-1), expected)
