# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Hugging Face request, tokenizer and pixel oracles."""

from contextlib import contextmanager
import json
import subprocess

import numpy as np


def reference_request(processor, image, question):
    rendered = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return processor(text=rendered, images=image, return_tensors="pt")


def compare_inputs(probe, checkpoint, processor, image, question, tmp_path):
    rgb = tmp_path / "pixels.rgb"
    request = tmp_path / "inputs.json"
    native_pixels = tmp_path / "native-pixels.f32"
    reference_pixels = tmp_path / "reference-pixels.f32"
    native_tokens = tmp_path / "native-input-tokens.json"
    reference_tokens = tmp_path / "reference-input-tokens.json"
    rgb.write_bytes(image.tobytes())
    questions = [question, "x\u2003\u0085\n1\t\n猫", " ö Straße 123\t１２３\r\n", "\u0085ABC\u2003Δ ¿sí? 你好🙂\u0085", ""]
    decode_sequences = [[i] for i in range(102400)]
    decode_sequences.extend([[100000, 100002, 100001], [2, 33, 254, 200]])
    request.write_text(json.dumps({
        "questions": questions, "decode": decode_sequences, "height": image.height, "width": image.width,
    }))
    long_request = tmp_path / "long-prompt.json"
    long_request.write_text(json.dumps({
        "questions": [" " * (1 << 19) + "1"], "decode": [], "height": image.height, "width": image.width,
    }))
    # This input exceeds the token budget but stays below the byte limit.
    # A quadratic suffix search times out before it reaches the budget check.
    rejected = subprocess.run(
        [probe, checkpoint / "tokenizer.json", long_request, rgb, native_pixels],
        capture_output=True, timeout=12,
    )
    assert rejected.returncode == 1 and b"exceeds its token budget" in rejected.stderr, rejected.stderr
    native_tokens.write_bytes(subprocess.check_output(
        [probe, checkpoint / "tokenizer.json", request, rgb, native_pixels],
    ))
    actual = json.loads(native_tokens.read_bytes())
    expected = {
        "prompts": [reference_request(processor, image, text)["input_ids"][0].tolist() for text in questions],
        "decoded": processor.tokenizer.batch_decode(decode_sequences, skip_special_tokens=True),
    }
    reference_tokens.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    pixels = reference_request(processor, image, question)["pixel_values"].numpy().reshape(-1)
    pixels.astype(np.float32, copy=False).tofile(reference_pixels)
    return (
        ("RGB preprocessing", native_pixels, reference_pixels, {
            "pixels_exact": np.array_equal(np.fromfile(native_pixels, dtype=np.float32), pixels),
        }),
        ("Prompt tokenization and decoding", native_tokens, reference_tokens, {
            "prompt_tokens_exact": actual["prompts"] == expected["prompts"],
            "decoded_vocabulary_exact": actual["decoded"] == expected["decoded"],
        }),
    )


@contextmanager
def full_precision(torch):
    previous = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(previous)


def generate(checkpoint, processor, image, prompt, max_new_tokens, device):
    import torch
    from transformers import DeepseekVLForConditionalGeneration

    inputs = reference_request(processor, image, prompt).to(device)
    model = DeepseekVLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to(device).eval()
    with full_precision(torch), torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
        )
    ids = output[0, inputs.input_ids.shape[1]:].tolist()
    text = processor.tokenizer.decode(ids, skip_special_tokens=True)
    return ids, text


def teacher_forced(checkpoint, processor, image, prompt, tokens, device):
    """The FP32 greedy continuation of ``tokens`` tokens and its log-probabilities.

    The continuation never stops early, so every case scores the same number
    of positions. Returns the prompt ids, the pixel values, the tokens and
    their log-probabilities (``[tokens, vocab]``, CPU).
    """
    import torch
    from transformers import DeepseekVLForConditionalGeneration

    inputs = reference_request(processor, image, prompt).to(device)
    model = DeepseekVLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to(device).eval()
    with full_precision(torch), torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=tokens, min_new_tokens=tokens,
            eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
        )
        continuation = output[0, inputs.input_ids.shape[1]:].tolist()
        sequence = output[:, :inputs.input_ids.shape[1] + len(continuation)]
        logits = model(input_ids=sequence, pixel_values=inputs.pixel_values,
                       attention_mask=torch.ones_like(sequence)).logits[0]
    start = inputs.input_ids.shape[1] - 1
    return {
        "prompt_ids": inputs.input_ids[0].tolist(),
        "pixel_values": inputs.pixel_values.float().cpu(),
        "tokens": continuation,
        "log_probs": torch.log_softmax(logits[start:start + len(continuation)].float(), -1).cpu(),
    }
