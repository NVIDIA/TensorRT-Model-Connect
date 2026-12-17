# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent reference using the checkpoint author's pooling and classification head."""

from pathlib import Path


def load_reference(checkpoint: Path):
    import torch
    from safetensors.torch import load_file
    from transformers import DonutImageProcessor, DonutSwinConfig, DonutSwinModel

    config = DonutSwinConfig.from_pretrained(checkpoint, local_files_only=True)

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.swin = DonutSwinModel(config)
            self.classifier = torch.nn.Linear(self.swin.num_features, config.num_labels)

        def forward(self, pixel_values):
            return self.classifier(self.swin(pixel_values=pixel_values).pooler_output)

    model = Reference()
    model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
    processor = DonutImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    labels = [config.id2label[index] for index in range(config.num_labels)]
    return model.eval(), processor, labels


def reference_pixels(processor, path: Path):
    from PIL import Image

    # The model card resizes the RGB page before applying the saved processor.
    with Image.open(path) as source:
        page = source.convert("RGB").resize(
            (processor.size["width"], processor.size["height"]), Image.Resampling.LANCZOS,
        )
    return processor(images=page, return_tensors="pt")["pixel_values"]
