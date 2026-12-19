# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refresh the official CPU oracle in an isolated Transformers 5.16.1 environment."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from .fixtures import ROTATIONS, document_image

MANIFEST_PATH = Path(__file__).parent / "manifests" / "pp-lcnet-x1-doc-ori.json"


def reference_snapshot(manifest, cache_dir=None):
    return Path(
        snapshot_download(
            manifest["hf_id"],
            revision=manifest["hf_revision"],
            cache_dir=cache_dir,
            local_files_only=True,
            allow_patterns=("config.json", "preprocessor_config.json", "model.safetensors"),
        )
    )


def main():
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, help="Hub cache containing the pinned snapshot")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model_dir = reference_snapshot(manifest, args.cache_dir)
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True
    ).eval()
    torch.set_num_threads(1)
    reference = {"hf_revision": manifest["hf_revision"], "logits": {}}
    with torch.inference_mode():
        for orientation in ROTATIONS:
            tensors = processor(images=document_image(orientation), return_tensors="pt")
            logits = model(**tensors).last_hidden_state[0]
            reference["logits"][orientation] = logits.tolist()
    print(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main()
