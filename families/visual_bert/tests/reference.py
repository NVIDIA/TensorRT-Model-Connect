# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Transformers reference for the exact SDK request file."""

import json

def load_reference(model_dir):
    import torch
    from transformers import VisualBertForPreTraining

    model, loading = VisualBertForPreTraining.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
        use_safetensors=False,
    )
    assert not loading["missing_keys"], loading
    assert not loading["mismatched_keys"], loading
    unexpected = set(loading["unexpected_keys"]) - {"visual_bert.embeddings.position_ids"}
    assert not unexpected, loading
    return model.eval()


def run_reference(model, path):
    import torch

    values = json.loads(path.read_text(encoding="utf-8"))
    inputs = {
        name: torch.tensor([value], dtype=torch.float32 if name == "visual_embeds" else torch.long)
        for name, value in values.items()
    }
    with torch.inference_mode():
        output = model(**inputs)
    return output.prediction_logits[0].numpy(), output.seq_relationship_logits[0].numpy()
