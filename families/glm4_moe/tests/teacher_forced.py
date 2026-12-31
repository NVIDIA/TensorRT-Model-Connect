# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced scoring of a bundle's layer plans against Transformers logits."""

import json
import struct
import sys

import numpy as np


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


class LayerPlans:
    """The bundle's layer plans and head with their KV caches, stepped one token at a time."""

    def __init__(self, bundle):
        import tensorrt as trt
        import torch

        config = json.loads(read_section(bundle, "runtime.json"))
        hidden = config["hidden_size"]
        self.embedding = np.frombuffer(
            read_section(bundle, "embed_tokens.bin"), dtype=np.uint16
        ).reshape(-1, hidden)
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.hidden = [torch.zeros((1, hidden), dtype=torch.bfloat16, device="cuda") for _ in "ab"]
        self.position = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.engines, self.layers, self.caches = [], [], []
        for layer in range(config["num_hidden_layers"]):
            engine = runtime.deserialize_cuda_engine(read_section(bundle, f"layer.{layer}.plan"))
            context = engine.create_execution_context()
            output = torch.zeros((1, hidden), dtype=torch.bfloat16, device="cuda")
            context.set_tensor_address("hidden", self.hidden[layer % 2].data_ptr())
            context.set_tensor_address("position_id", self.position.data_ptr())
            context.set_tensor_address("hidden_out", output.data_ptr())
            for stem in ("k", "v"):
                shape = tuple(engine.get_tensor_shape(f"cache_{stem}"))
                cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
                context.set_tensor_address(f"cache_{stem}", cache.data_ptr())
                context.set_tensor_address(f"present_{stem}", cache.data_ptr())
                self.caches.append(cache)
            self.engines.append(engine)
            self.layers.append((context, output, self.hidden[(layer + 1) % 2]))
        engine = runtime.deserialize_cuda_engine(read_section(bundle, "head.plan"))
        self.engines.append(engine)
        self.head = engine.create_execution_context()
        self.final = self.hidden[config["num_hidden_layers"] % 2]
        self.logits = torch.zeros(tuple(engine.get_tensor_shape("logits")), device="cuda")
        self.head.set_tensor_address("hidden", self.final.data_ptr())
        self.head.set_tensor_address("logits", self.logits.data_ptr())
        self.stream = torch.cuda.Stream()

    def run(self, ids, start):
        """Engine logits at positions ``start - 1`` to ``len(ids) - 2`` (each next token)."""
        import torch

        for cache in self.caches:
            cache.zero_()
        rows = []
        with torch.cuda.stream(self.stream):
            for position in range(len(ids) - 1):
                row = torch.from_numpy(self.embedding[ids[position]].copy())
                self.hidden[0].copy_(row.view(torch.bfloat16).view(1, -1))
                self.position.fill_(position)
                for context, output, target in self.layers:
                    assert context.execute_async_v3(self.stream.cuda_stream)
                    target.copy_(output)
                if position + 1 >= start:
                    assert self.head.execute_async_v3(self.stream.cuda_stream)
                    rows.append(self.logits.view(-1).clone())
        self.stream.synchronize()
        return torch.stack(rows).float().cpu()


def scores(expected, actual):
    """Per step: top-1 agreement and KL(reference || engine) over the reference vocabulary."""
    import torch

    width = expected.shape[-1]
    actual = actual[:, :width]
    agree = (actual.argmax(-1) == expected.argmax(-1)).tolist()
    target = torch.log_softmax(expected.double(), -1)
    kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1)
    return agree, kl.tolist(), bool(torch.isfinite(actual).all())


def _stream_from_cpu(module):
    """Keep ``module``'s weights in pinned CPU memory and copy them to the GPU for each call."""
    slots = []
    for owner in module.modules():
        for table in (owner._parameters, owner._buffers):
            for name, tensor in table.items():
                if tensor is not None:
                    tensor.data = tensor.data.pin_memory()
                    slots.append((table, name, tensor))

    def load(*_):
        for table, name, tensor in slots:
            table[name] = tensor.to("cuda:0", non_blocking=True)

    def release(*_):
        for table, name, tensor in slots:
            table[name] = tensor

    module.register_forward_pre_hook(load)
    module.register_forward_hook(release)
    return sum(tensor.nbytes for _, _, tensor in slots)


def place(model, budget):
    """Move ``model`` to ``cuda:0``; decoder layers past ``budget`` bytes stream from the CPU.

    Everything outside the decoder layers, and the layers in order while they fit, stay on the
    GPU. This replaces Accelerate's ``device_map="auto"`` offload without needing Accelerate.
    """
    layers = model.model.layers
    model.model.layers = None
    model.to("cuda:0")
    model.model.layers = layers
    used = sum(t.nbytes for t in model.parameters()) + sum(t.nbytes for t in model.buffers())
    streamed = 0
    for layer in layers:
        size = sum(t.nbytes for t in layer.parameters()) + sum(t.nbytes for t in layer.buffers())
        if used + size <= budget:
            layer.to("cuda:0")
            used += size
        else:
            streamed += _stream_from_cpu(layer)
    return used, streamed


def reference(checkpoint, prompts, tokens):
    """Transformers BF16 greedy tokens of each chat prompt and the logits along them.

    Decoder layers that do not fit on the GPU stream their weights from the CPU, so GPUs
    smaller than the BF16 checkpoint can run it.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    gpu_bytes = torch.cuda.get_device_properties(0).total_memory
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    used, streamed = place(model, gpu_bytes - 40 * 2**30)
    print(f"reference: {used / 2**30:.1f} GiB on GPU, {streamed / 2**30:.1f} GiB streamed")
    references = []
    with torch.inference_mode():
        for prompt in prompts:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            inputs = torch.tensor([ids], device="cuda:0")
            generated = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=False,
                max_new_tokens=tokens,
            )
            logits = model(generated).logits[0, len(ids) - 1 : generated.shape[1] - 1]
            references.append(
                {"ids": generated[0].tolist(), "start": len(ids), "logits": logits.float().cpu()}
            )
    return references


def main(spec_path):
    import torch

    with open(spec_path, encoding="utf-8") as spec_file:
        spec = json.load(spec_file)
    torch.save(reference(spec["checkpoint"], spec["prompts"], spec["tokens"]), spec["output"])


if __name__ == "__main__":
    main(sys.argv[1])
