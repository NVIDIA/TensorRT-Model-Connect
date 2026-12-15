# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the checkpoint's waveform-to-x-vector computation."""


def export_embedding_graph(checkpoint, graph_path, sample_count):
    import torch
    from transformers import UniSpeechSatForXVector

    class EmbeddingGraph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, waveform):
            return self.model(input_values=waveform, return_dict=True).embeddings

    model, loading = UniSpeechSatForXVector.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=False,
        weights_only=True,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("UniSpeech-SAT checkpoint is missing trained parameters")

    graph = EmbeddingGraph(model.eval()).eval()
    with torch.inference_mode():
        torch.onnx.export(
            graph,
            (torch.zeros((1, sample_count), dtype=torch.float32),),
            str(graph_path),
            input_names=["waveform"],
            output_names=["embedding"],
            dynamic_axes={"waveform": {1: "samples"}},
            opset_version=17,
            dynamo=False,
        )
