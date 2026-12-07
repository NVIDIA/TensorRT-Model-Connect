# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.timesformer.reference.adapter import Adapter


@pytest.mark.parametrize("fail", [False, True])
def test_cuda_fp32_reference_disables_tf32_and_restores_settings(fail):
    import torch

    def model(_):
        assert torch.is_inference_mode_enabled()
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cudnn.allow_tf32
        if fail:
            raise RuntimeError("model failed")
        return SimpleNamespace(logits=torch.zeros((1, 400)))

    def timed(call):
        return call(), 0.0

    adapter = Adapter.__new__(Adapter)
    adapter.spec = SimpleNamespace(device="cuda:0", dtype=torch.float32)
    adapter.model = model
    adapter.processor = lambda *args, **kwargs: SimpleNamespace(
        pixel_values=SimpleNamespace(to=lambda *_: None)
    )
    image = SimpleNamespace(convert=lambda _: None)
    adapter.host = SimpleNamespace(
        required=lambda request, key: request[key],
        load_image=lambda _: image,
        timed=timed,
        invocation=lambda values, elapsed: values,
        deferred_values=lambda values, arrays: {**values, **arrays},
    )
    old_matmul = torch.get_float32_matmul_precision()
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = True
        if fail:
            with pytest.raises(RuntimeError, match="model failed"):
                adapter.invoke({"frame_paths": ["frame"] * 8}, None)
        else:
            assert adapter.invoke({"frame_paths": ["frame"] * 8}, None)["top_class"] == 0
        assert torch.get_float32_matmul_precision() == "medium"
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.set_float32_matmul_precision(old_matmul)
        torch.backends.cudnn.allow_tf32 = old_cudnn


@pytest.mark.parametrize(
    "paths", [[], ["frame"] * 7, "12345678", None, ["frame"] * 7 + [None], [""] * 8]
)
def test_invalid_frame_paths_are_request_errors_before_image_loading(paths):
    class RequestError(Exception):
        pass

    def unexpected_load(path):
        pytest.fail("frame validation must finish before loading images")

    adapter = Adapter.__new__(Adapter)
    adapter.host = SimpleNamespace(
        Error=RequestError,
        required=lambda request, key: request[key],
        load_image=unexpected_load,
    )
    with pytest.raises(RequestError, match="eight frame paths"):
        adapter.invoke({"frame_paths": paths}, None)


@pytest.mark.parametrize("stage,error_type", [("load", OSError), ("convert", ValueError)])
def test_frame_decode_failures_are_request_errors(stage, error_type):
    class RequestError(Exception):
        pass

    def convert(_):
        raise error_type("invalid image")

    def load(_):
        if stage == "load":
            raise error_type("invalid image")
        return SimpleNamespace(convert=convert)

    adapter = Adapter.__new__(Adapter)
    adapter.host = SimpleNamespace(
        Error=RequestError,
        required=lambda request, key: request[key],
        load_image=load,
    )
    with pytest.raises(RequestError, match="unable to decode frame 1") as raised:
        adapter.invoke({"frame_paths": ["frame"] * 8}, None)
    assert isinstance(raised.value.__cause__, error_type)
