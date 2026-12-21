# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest.mock import Mock
import pytest
from tensorrt_model_connect import BuildRequest
from families.kandinsky5.model import build


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"image_width": 640},
        {"image_height": 32},
        {"max_sequence_length": 128},
    ],
)
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky5",
        task="text_to_image",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


@pytest.mark.parametrize("stochastic", [False, True], ids=["deterministic", "stochastic"])
def test_build_uses_deterministic_scheduler_and_fp32_exports(tmp_path, monkeypatch, stochastic):
    import torch

    diffusers = pytest.importorskip("diffusers")
    from families.kandinsky5 import graph

    (tmp_path / "model_index.json").write_text('{"_class_name":"Kandinsky5T2IPipeline"}')
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky5",
        task="text_to_image",
        precision="fp32",
    )
    pipeline = Mock(
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(stochastic_sampling=stochastic),
        prompt_template="prefix {} suffix",
        prompt_template_encode_start_idx=41,
    )
    pipeline.vae.modules.return_value = []
    pipeline.transformer.named_children.return_value = []
    pipeline.transformer.config = Mock(
        in_visual_dim=16,
        in_text_dim=3584,
        in_text_dim2=768,
        num_visual_blocks=50,
        visual_cond=False,
        attention_type="regular",
    )
    monkeypatch.setattr(
        diffusers.Kandinsky5T2IPipeline, "from_pretrained", Mock(return_value=pipeline)
    )
    export_plan = Mock(return_value=b"plan")
    monkeypatch.setattr(graph, "export_plan", export_plan)
    monkeypatch.setattr(graph, "compile_schedules", Mock(return_value=[]))
    writer = Mock()

    if stochastic:
        with pytest.raises(NotImplementedError, match="deterministic static-shift"):
            build(request, writer)
        export_plan.assert_not_called()
        writer.set_header.assert_not_called()
        return

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        build(request, writer)
    finally:
        torch.set_default_dtype(default_dtype)

    assert [call.kwargs["mode"] for call in export_plan.call_args_list] == [
        "text",
        "clip",
        "denoiser",
        "decoder",
    ]
    for call in export_plan.call_args_list[2:]:
        assert all(tensor.dtype == torch.float32 for tensor in call.args[1])
