# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the checkpoint's waveform-to-x-vector computation.

The encoder computes in fp16 (the default) or fp32. In fp16 the convolutions,
projections and attention of the speech encoder run in fp16; every norm takes its
statistics and affine term in fp32, and the weighted layer sum, the TDNN head and
the statistics pooling stay in fp32. The graph reads the fp32 waveform and writes
the fp32 embedding at both precisions.
"""

PRECISIONS = ("fp16", "fp32")


def export_embedding_graph(checkpoint, graph_path, sample_count, precision="fp32", opset=17):
    import torch
    from transformers import UniSpeechSatForXVector

    if precision not in PRECISIONS:
        raise ValueError(f"UniSpeech-SAT builds fp16 or fp32, not {precision}")

    class Float32Norm(torch.nn.Module):
        """Run a norm in fp32 and return the input type."""

        def __init__(self, norm):
            super().__init__()
            self.norm = norm.float()

        def forward(self, hidden_states):
            return self.norm(hidden_states.float()).to(hidden_states.dtype)

    class EmbeddingGraph(torch.nn.Module):
        def __init__(self, model, work_type):
            super().__init__()
            self.model = model
            self.work_type = work_type

        def forward(self, waveform):
            embeddings = self.model(
                input_values=waveform.to(self.work_type), return_dict=True
            ).embeddings
            return embeddings.float()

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

    work_type = torch.float32
    if precision == "fp16":
        work_type = torch.float16
        encoder = model.unispeech_sat
        # Fold the weight norm of the positional convolution in fp32 first.
        convolution = encoder.encoder.pos_conv_embed.conv
        if torch.nn.utils.parametrize.is_parametrized(convolution, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(convolution, "weight")
        encoder.half()
        norms = [
            (name, module)
            for name, module in encoder.named_modules()
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.GroupNorm))
        ]
        for name, module in norms:
            parent_name, _, child = name.rpartition(".")
            setattr(
                encoder.get_submodule(parent_name) if parent_name else encoder,
                child,
                Float32Norm(module),
            )

    graph = EmbeddingGraph(model.eval(), work_type).eval()
    with torch.inference_mode():
        torch.onnx.export(
            graph,
            (torch.zeros((1, sample_count), dtype=torch.float32),),
            str(graph_path),
            input_names=["waveform"],
            output_names=["embedding"],
            dynamic_axes={"waveform": {1: "samples"}},
            opset_version=opset,
            dynamo=False,
        )
