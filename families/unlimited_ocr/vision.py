# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert the checkpoint's SAM, CLIP and projector into fixed-size TensorRT engines."""

from pathlib import Path
from tempfile import TemporaryDirectory

import tensorrt as trt
import torch


class _Vision(torch.nn.Module):
    def __init__(self, model, size):
        super().__init__()
        self.tower = model.vision_tower
        self.projector = model.multi_modal_projector
        sam = self.tower.sam_encoder
        clip = self.tower.vision_encoder.embeddings
        sam_grid = size // sam.config.patch_size
        clip_grid = (sam_grid + 3) // 4
        clip_size = clip_grid * clip.patch_size

        # These two interpolations depend solely on the static engine shape.
        # Materialize them in PyTorch to preserve bicubic antialiasing.
        position = sam.interpolate_pos_encoding(sam_grid, sam_grid).detach() if sam.pos_embed is not None else None
        self.register_buffer("sam_position", position, persistent=False)
        stub = clip.position_embedding.weight.new_empty((1, clip_grid ** 2 + 1, clip.embed_dim))
        clip.register_buffer(
            "export_position", clip.interpolate_pos_encoding(stub, clip_size, clip_size).detach(),
            persistent=False,
        )

    def forward(self, pixels):
        sam = self.tower.sam_encoder
        clip = self.tower.vision_encoder.embeddings
        hidden = sam.patch_embed(pixels)
        if self.sam_position is not None:
            hidden = hidden + self.sam_position
        for layer in sam.layers:
            hidden = layer(hidden)
        sam_features = sam.proj(sam.neck(hidden))

        rows = sam_features.flatten(2).transpose(1, 2)
        cls = clip.class_embedding.expand(rows.shape[0], 1, -1)
        hidden = torch.cat((cls, rows), dim=1) + clip.export_position
        vision = self.tower.vision_encoder
        hidden = vision.pre_layrnorm(hidden)
        hidden = vision.encoder(hidden).last_hidden_state
        return self.projector(torch.cat((hidden[:, 1:], rows), dim=-1))


class _Writer(trt.IStreamWriter):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def write(self, data):
        return self.output.write(data)


def write_plans(model, writer, verbose):
    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    with TemporaryDirectory(prefix="unlimited-ocr-vision-") as tmp, torch.no_grad():
        for name, size in (("global", 1024), ("local", 640)):
            onnx = Path(tmp) / f"{name}.onnx"
            vision = _Vision(model.eval(), size)
            pixels = torch.zeros(1, 3, size, size, dtype=torch.float32)
            torch.onnx.export(
                vision, (pixels,), onnx, input_names=["pixels"], output_names=["features"],
                opset_version=18, dynamo=False,
            )
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx)):
                errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
                raise RuntimeError(f"Unlimited-OCR {name} vision conversion failed:\n{errors}")
            config = builder.create_builder_config()
            config.builder_optimization_level = 1
            config.clear_flag(trt.BuilderFlag.TF32)
            with writer.open_section(f"{name}.plan") as output:
                stream = _Writer(output)
                if not builder.build_serialized_network_to_stream(network, config, stream):
                    raise RuntimeError(f"Unlimited-OCR {name} vision engine build failed")
            onnx.unlink()
