# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native Inkling SDK generation against the complete pinned checkpoint."""

import json
import os
import subprocess
import wave
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/inkling.json").read_text())


def selected(config, case):
    families = {value.strip() for raw in config.getoption("--e2e-model") for value in raw.split(",")}
    cases = {value.strip() for raw in config.getoption("--e2e-testcase") for value in raw.split(",")}
    path = config.getoption("--e2e-models-file")
    if path:
        families.update(line.strip() for line in Path(path).read_text().splitlines() if line.strip())
    return case in cases or (not cases and "inkling" in families)


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not selected(pytestconfig, case_name):
        pytest.skip("select the Inkling E2E explicitly")
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, InklingConfig

    from families.inkling.tests.reference import Reference
    from tensorrt_model_connect.build import BuildRequest, build

    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    checkpoint = Path(os.environ.get("TRTMC_INKLING_MODEL_DIR") or snapshot_download(
        MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True,
    ))
    assert checkpoint.name == MANIFEST["hf_revision"]
    image = np.empty((80, 120, 3), dtype=np.uint8)
    image[:] = [17, 58, 170]
    image[15:65, 20:100] = [240, 31, 36]
    audio_path = ROOT / case["test_input_audio"]
    with wave.open(str(audio_path), "rb") as stream:
        assert (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) == (16000, 2, 1)
        audio = np.frombuffer(stream.readframes(80000), dtype="<i2").astype(np.float32) / 32768.0
    image_file, audio_file = tmp_path / "image.rgb", tmp_path / "audio.f32"
    image.tofile(image_file)
    audio.tofile(audio_file)
    prompt = case["prompt"]
    maximum = case["max_new_tokens"]
    record_evidence("inputs", {"checkpoint": checkpoint.name, "prompt": prompt, "audio_seconds": len(audio) / 16000,
                               "image_shape": image.shape, "audio_source": audio_path})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family="inkling", task=MANIFEST["task"],
            precision=MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        ))
    with evidence_stage("native"):
        native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
        subprocess.run(["cmake", "--build", str(native_build), "--target", "test_inkling_sdk_cpp"],
                       check=True, capture_output=True, text=True, timeout=1800)
        command = [str(native_build / "test_inkling_sdk_cpp"), str(bundle), os.environ["TRTMC_RUNTIME_ROOT"],
                   str(image_file), str(audio_file), prompt, str(maximum)]
        record_evidence("commands", {"argv": command})
        run = subprocess.run(command, check=True, capture_output=True, text=True, timeout=3600)
        native = json.loads(run.stdout)
        record_evidence("native", native)
    with evidence_stage("reference"):
        torch.set_num_threads(16)
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        chat = processor.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "audio"}, {"type": "text", "text": prompt},
        ]}], tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        inputs = processor(
            text=chat, images=[Image.fromarray(image)], audio=[audio], sampling_rate=16000, return_tensors="pt"
        )
        reference = Reference(checkpoint, InklingConfig.from_pretrained(checkpoint, local_files_only=True))
        expected = reference.greedy(processor, inputs, maximum)
        record_evidence("reference", {"token_ids": expected, "text": processor.tokenizer.decode(expected)})
    with evidence_stage("compare"):
        assert expected
        assert native["token_ids"] == expected
