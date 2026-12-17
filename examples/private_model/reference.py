# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a local ResNet-18 checkpoint and compute independent PyTorch answers."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

from PIL import Image
import torch
from safetensors.torch import load_file
from torchvision import models, transforms

# Already distributed test inputs, relative to the root of a source checkout.
IMAGES = {
    "car": "timm_resnet/tests/data/test_img_car.jpeg",
    "lighthouse": "kandinsky6/tests/data/coastal_lighthouse.png",
    "plant": "efficientloftr/tests/data/aloe-left.jpg",
    "person": "florence2/tests/data/person.jpg",
    "minivan": "timm_resnet/tests/data/test_img.jpeg",
}
WEIGHTS_SHA256 = "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"


@torch.inference_mode()
def prepare(source: Path, lab: Path) -> None:
    weights = source / "model.safetensors"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Use the timm/resnet18.a1_in1k revision listed in README.md")
    config = json.loads((source / "config.json").read_text())
    cfg = config["pretrained_cfg"]
    if config["architecture"] != "resnet18" or cfg["tag"] != "a1_in1k":
        raise ValueError("Expected the ResNet-18 a1_in1k configuration")

    checkpoint = lab / "checkpoint"
    if checkpoint.resolve() == source.resolve():
        raise ValueError("Keep the original checkpoint separate from the tutorial workspace")
    checkpoint.mkdir(parents=True, exist_ok=True)
    config["model_type"] = "private_resnet18"
    (checkpoint / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copyfile(weights, checkpoint / weights.name)

    model = models.resnet18(weights=None)
    model.load_state_dict(load_file(weights), strict=True)
    model.eval()
    resize = transforms.Resize(int(224 / cfg["crop_pct"]), transforms.InterpolationMode.BICUBIC)
    crop = transforms.CenterCrop(224)
    normalize = transforms.Normalize(cfg["mean"], cfg["std"])
    inputs = lab / "inputs"
    inputs.mkdir(exist_ok=True)
    for name, relative in IMAGES.items():
        with Image.open(Path("families") / relative) as original:
            image = crop(resize(original.convert("RGB")))
        image.save(inputs / f"{name}.png")
        x = normalize(transforms.ToTensor()(image))
        logits = model(x.unsqueeze(0))[0]
        label = int(logits.argmax())
        answer = dict(
            logits=logits.tolist(), top_class=label, top_score=float(logits.softmax(0)[label])
        )
        (inputs / f"{name}.json").write_text(json.dumps(answer, allow_nan=False))
        print(name, label, models.ResNet18_Weights.DEFAULT.meta["categories"][label])


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
