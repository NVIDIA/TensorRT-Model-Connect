# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 E2E comparison: FP32 Transformers and the bundle's decoder, forced through native tokens.

Both sides step one token at a time, as the native decoder does. The reference
runs in the isolated environment (``python -m families.bitnet.tests.fp8_check``);
the engine side runs in the test environment.
"""

import json
from pathlib import Path
import struct
import sys


def forced_reference(model_dir, sequences):
    """FP32 log-probabilities along each sequence and the logit gap of each native token."""
    import torch
    from transformers import BitNetForCausalLM

    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        BitNetForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float32,
            trust_remote_code=False,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )
    results = []
    for source, generated in sequences:
        tokens = [*source, *generated]
        cache, rows = None, []
        with torch.inference_mode():
            for position in range(len(tokens) - 1):
                output = model(
                    input_ids=torch.tensor([[tokens[position]]], device="cuda"),
                    attention_mask=torch.ones(1, position + 1, dtype=torch.long, device="cuda"),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
                rows.append(output.logits[0, -1].float())
        logits = torch.stack(rows)
        steps = range(len(source) - 1, len(tokens) - 1)
        gaps = [float(logits[step].max() - logits[step, tokens[step + 1]]) for step in steps]
        results.append({"log_probs": torch.log_softmax(logits, -1).cpu(), "gaps": gaps})
    return results


def _section(bundle, name):
    with Path(bundle).open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
        section = header["sections"][name]
        stream.seek(section["offset"], 1)
        return stream.read(section["length"])


def engine_log_probs(bundle, tokens):
    """The bundle's decoder forced through ``tokens``, one step per token."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _section(bundle, "decoder.plan")
    )
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    tensors = {
        name: torch.zeros(
            tuple(engine.get_tensor_shape(name)),
            device="cuda",
            dtype=torch.int32 if name in ("input_ids", "position") else torch.float32,
        )
        for name in names
    }
    caches = {name: tensors[name] for name in names if name.startswith("past_")}
    stream = torch.cuda.Stream()
    rows = []
    for position, token in enumerate(tokens[:-1]):
        tensors["input_ids"].fill_(token)
        tensors["position"].fill_(position)
        for name in names:
            assert context.set_tensor_address(
                name, (caches if name.startswith("past_") else tensors)[name].data_ptr()
            )
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(torch.log_softmax(tensors["logits"].reshape(-1), -1).cpu())
        caches = {name: tensors["present_" + name.removeprefix("past_")].clone() for name in caches}
    return torch.stack(rows)


if __name__ == "__main__":
    import torch

    model_dir, work = map(Path, sys.argv[1:3])
    sequences = json.loads((work / "sequences.json").read_text())
    torch.save(forced_reference(model_dir, sequences), work / "forced_reference.pt")
