# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced scoring of a bundle's decoder plans against Transformers logits."""

import json
import struct

import numpy as np

_THETA = 500000.0
_PHASES = 64


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def rotary_phases(position):
    """The runtime's phases: the final 20 frequencies use time, the others height and width."""
    axes = [1 + i % 2 if i < 44 else 0 for i in range(_PHASES)]
    exponents = np.arange(_PHASES, dtype=np.float32) / np.float32(_PHASES)
    values = np.asarray([position[axis] for axis in axes], dtype=np.float32)
    return (values / np.power(np.float32(_THETA), exponents)).astype(np.float32)


class DecoderPlans:
    """The bundle's per-layer decoder plans and head, stepped one token at a time."""

    def __init__(self, bundle):
        import tensorrt as trt
        import torch

        runtime_config = json.loads(read_section(bundle, "runtime.json"))
        capacity = runtime_config["capacity"]
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engines, self.contexts, self.caches = [], [], []
        self.hidden = [torch.zeros((1, 2560), dtype=torch.bfloat16, device="cuda") for _ in "ab"]
        self.slot = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.phases = torch.zeros((_PHASES,), dtype=torch.float32, device="cuda")
        self.bank = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
        self.logits = None
        layer = 0
        while True:
            try:
                plan = read_section(bundle, f"layer_{layer}.plan")
            except KeyError:
                break
            engine = runtime.deserialize_cuda_engine(plan)
            context = engine.create_execution_context()
            context.set_tensor_address("hidden", self.hidden[layer % 2].data_ptr())
            context.set_tensor_address("next_hidden", self.hidden[(layer + 1) % 2].data_ptr())
            context.set_tensor_address("slot", self.slot.data_ptr())
            context.set_tensor_address("phases", self.phases.data_ptr())
            if layer:
                context.set_tensor_address("modality", self.bank.data_ptr())
            for stem in ("k", "v"):
                cache = torch.zeros((1, 4, capacity, 128), dtype=torch.bfloat16, device="cuda")
                context.set_tensor_address(f"cache_{stem}", cache.data_ptr())
                context.set_tensor_address(f"present_{stem}", cache.data_ptr())
                self.caches.append(cache)
            self.engines.append(engine)
            self.contexts.append(context)
            layer += 1
        engine = runtime.deserialize_cuda_engine(read_section(bundle, "lm_head.plan"))
        self.head = engine.create_execution_context()
        self.engines.append(engine)
        self.logits = torch.zeros(tuple(engine.get_tensor_shape("logits")), device="cuda")
        self.head.set_tensor_address("hidden", self.hidden[layer % 2].data_ptr())
        self.head.set_tensor_address("logits", self.logits.data_ptr())
        self.stream = torch.cuda.Stream()

    def run(self, reference):
        """Engine logits at every generated position of one ``teacher_forced_reference``."""
        import torch

        for cache in self.caches:
            cache.zero_()
        rows = []
        ids, start = reference["ids"], reference["start"]
        with torch.cuda.stream(self.stream):
            for index in range(len(ids) - 1):
                self.hidden[0].copy_(reference["embeddings"][index].view(1, -1))
                self.slot.fill_(index)
                self.phases.copy_(torch.from_numpy(rotary_phases(reference["positions"][index])))
                self.bank.fill_(reference["banks"][index])
                for context in self.contexts:
                    assert context.execute_async_v3(self.stream.cuda_stream)
                if index + 1 >= start:
                    assert self.head.execute_async_v3(self.stream.cuda_stream)
                    rows.append(self.logits[0].clone())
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
    finite = bool(torch.isfinite(actual).all())
    return agree, kl.tolist(), finite
