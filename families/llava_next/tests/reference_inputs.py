# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference inputs and native preprocessing probe."""

import json
import subprocess

import numpy as np


def check_inputs(processor, image, look_up, probe, directory, question):
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    reference = processor(text=text, images=image, return_tensors="np")
    pixels = directory / "image.f32"
    (np.asarray(image, dtype=np.float32) / 255).astype("<f4").tofile(pixels)
    target = directory / "tiles.f32"
    native = json.loads(
        subprocess.run(
            [str(probe)],
            input=json.dumps(
                {
                    "tokenizer": str(look_up / "tokenizer.json"),
                    "height": image.height,
                    "width": image.width,
                    "pixels": str(pixels),
                    "output": str(target),
                    "question": question,
                }
            ),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    expected = reference["pixel_values"][0]
    ids = reference["input_ids"][0].tolist()
    assert native["ids"] == ids
    assert native["decoded"] == processor.decode(ids, skip_special_tokens=True)
    actual = np.fromfile(target, dtype="<f4").reshape(expected.shape)
    assert native["tiles"] == expected.shape[0]
    np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=0)
    return {"tiles": native["tiles"], "tokens": len(ids)}
