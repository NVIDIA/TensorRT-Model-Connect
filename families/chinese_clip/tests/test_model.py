# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chinese-CLIP engines at a tiny config: the fp16 build (the default) tracks fp32."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import config as config_module, model  # noqa: E402

D, FFN, LAYERS, HEADS, PATCH, GRID, VOCAB, WINDOW, PROJ = 128, 256, 3, 4, 16, 4, 100, 16, 64


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor both towers read, at a tiny geometry."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    def norm(prefix):
        return {f"{prefix}.weight": np.ones(D, np.float32), f"{prefix}.bias": normal(D)}

    def linear(prefix, out, inp):
        return {f"{prefix}.weight": normal(out, inp), f"{prefix}.bias": normal(out)}

    weights = {"logit_scale": np.asarray(2.6592, np.float32)}
    for layer in range(LAYERS):
        prefix = f"vision_model.encoder.layers.{layer}"
        weights.update(norm(f"{prefix}.layer_norm1"))
        weights.update(norm(f"{prefix}.layer_norm2"))
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights.update(linear(f"{prefix}.self_attn.{name}", D, D))
        weights.update(linear(f"{prefix}.mlp.fc1", FFN, D))
        weights.update(linear(f"{prefix}.mlp.fc2", D, FFN))
        prefix = f"text_model.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            weights.update(linear(f"{prefix}.attention.self.{name}", D, D))
        weights.update(linear(f"{prefix}.attention.output.dense", D, D))
        weights.update(norm(f"{prefix}.attention.output.LayerNorm"))
        weights.update(linear(f"{prefix}.intermediate.dense", FFN, D))
        weights.update(linear(f"{prefix}.output.dense", D, FFN))
        weights.update(norm(f"{prefix}.output.LayerNorm"))
    weights["text_model.embeddings.word_embeddings.weight"] = normal(VOCAB, D)
    weights["text_model.embeddings.position_embeddings.weight"] = normal(WINDOW, D)
    weights["text_model.embeddings.token_type_embeddings.weight"] = normal(2, D)
    weights.update(norm("text_model.embeddings.LayerNorm"))
    weights["text_projection.weight"] = normal(PROJ, D)
    weights["vision_model.embeddings.patch_embedding.weight"] = normal(D, 3, PATCH, PATCH)
    weights["vision_model.embeddings.class_embedding"] = normal(D)
    weights["vision_model.embeddings.position_embedding.weight"] = normal(GRID * GRID + 1, D)
    weights.update(norm("vision_model.pre_layrnorm"))
    weights.update(norm("vision_model.post_layernorm"))
    weights["visual_projection.weight"] = normal(PROJ, D)
    return weights


def tiny_config(tmp_path: Path) -> dict:
    """Resolve the tiny geometry the way ``build`` does."""
    tower = {
        "hidden_size": D,
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "intermediate_size": FFN,
    }
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "chinese_clip",
                "projection_dim": PROJ,
                "text_config": dict(
                    tower, hidden_act="gelu", vocab_size=VOCAB, max_position_embeddings=WINDOW
                ),
                "vision_config": dict(
                    tower, hidden_act="quick_gelu", image_size=PATCH * GRID, patch_size=PATCH
                ),
            }
        )
    )
    return config_module.resolve(tmp_path)


class Engine:
    """A deserialized plan that can be run on CUDA tensors."""

    def __init__(self, plan: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def run(self, torch, inputs: dict, output: str):
        out = torch.empty(tuple(self.engine.get_tensor_shape(output)), device="cuda")
        for name, value in inputs.items():
            self.context.set_tensor_address(name, value.data_ptr())
        self.context.set_tensor_address(output, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out.reshape(-1)

    def layer_kinds(self) -> list[str]:
        inspector = self.engine.create_engine_inspector()
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        return [json.dumps(layer) for layer in info["Layers"]]


def tiny_inputs(torch, cfg):
    size = cfg["vision"]["image_size"]
    pixels = torch.randn(1, 3, size, size, device="cuda")
    ids = torch.randint(0, VOCAB, (WINDOW,), dtype=torch.int32, device="cuda")
    mask = torch.ones(WINDOW, dtype=torch.int32, device="cuda")
    mask[WINDOW - 4 :] = 0
    return pixels, ids, mask


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engines_track_fp32(tmp_path: Path) -> None:
    """The fp16 towers (the default precision) stay close to the fp32 towers."""
    torch = pytest.importorskip("torch")
    weights = tiny_weights()
    cfg = tiny_config(tmp_path)
    pixels, ids, mask = tiny_inputs(torch, cfg)
    size = cfg["vision"]["image_size"]
    for precision_pair in (("fp32", "fp16"),):
        outs = []
        for precision in precision_pair:
            vision = model.build_vision_engine(weights, cfg, image_size=size, precision=precision)
            text = model.build_text_engine(weights, cfg, max_text_len=WINDOW, precision=precision)
            outs.append(
                (
                    Engine(vision).run(torch, {"pixel_values": pixels}, "image_embeds"),
                    Engine(text).run(
                        torch, {"input_ids": ids, "attention_mask": mask}, "text_embeds"
                    ),
                )
            )
        for reference, actual in zip(*outs):
            assert torch.isfinite(actual).all()
            cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
            assert cosine > 0.999, cosine


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("quantization", "nvfp4", "quantization fp8 or none"), ("precision", "bf16", "fp16 or fp32")],
)
def test_build_rejects_unsupported_requests(tmp_path: Path, field, value, match) -> None:
    """Only fp16 / fp32 and fp8 / none are accepted."""
    from tensorrt_model_connect import BuildRequest

    fields = {"precision": "fp16", "quantization": None, field: value}
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="chinese_clip",
        task="text_image_to_relevance",
        **fields,
    )
    with pytest.raises(NotImplementedError, match=match):
        model.build(request, None)
