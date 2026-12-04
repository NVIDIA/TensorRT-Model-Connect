# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Mllama build, public images_text_to_text Task and transformers reference.

The requests use the repository's shared test photograph and three synthetic
scenes chosen so the reference processor tiles them differently: a wide photo
(1 x 2 tiles), a small scene (one tile, three padding tiles), a tall scene
(2 x 1) and a large square scene (2 x 2). One request is a two-turn
conversation. The reference is the transformers model run in FP32 with the
released processor and chat template.

``teacher_forced_near_tie`` (BF16 bundle): the FP32 reference, forced through
the native tokens on its own generation path, ranks every native token within
``near_tie_logit_tolerance`` (``thresholds/``) of its top logit, and the native
text equals the reference processor's decoding of the native tokens.
Free-running greedy text may leave the FP32 text after such a near tie; each
request also names a word the answer must contain. The input check requires
the native prompt ids and the native image tiles, aspect-ratio id and tile
mask to equal the reference processor's exactly, and the native decoding of
the reference tokens to equal the reference text.

The evidence keeps the input images, both outputs and one reference
comparison per request.
"""

from functools import cache
from pathlib import Path
import gc
import json
import os
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).resolve().parent
FAMILY = "mllama"
PHOTO = ROOT / "data" / "test_img.jpeg"
CASES = {}
for path in sorted((ROOT / "manifests").glob("*.json")):
    manifest = json.loads(path.read_text())
    for case in manifest["testcases"]:
        CASES[case["name"]] = (manifest, case)


def _user(image, text):
    return {"role": "user", "parts": [{"type": "image", "image": image}, {"type": "text", "text": text}]}


# Each request names a word its answer must contain (case-insensitive).
REQUESTS = (
    {"messages": [_user("photo", "What color is the car? Answer with one word.")],
     "max_new_tokens": 8, "expect": "white"},
    {"messages": [_user("photo", "Describe this image in one sentence.")],
     "max_new_tokens": 40, "expect": "car"},
    {"messages": [_user("small", "What shape is in this image? Answer with one word.")],
     "max_new_tokens": 8, "expect": "circle"},
    {"messages": [_user("tall", "What color is the shape at the bottom of this image? Answer with one word.")],
     "max_new_tokens": 8, "expect": "blue"},
    {"messages": [_user("square", "How many squares are in this image? Answer with one number.")],
     "max_new_tokens": 8, "expect": "4"},
    {"messages": [_user("photo", "What vehicle is in this image? Answer with one word."),
                  {"role": "assistant", "parts": [{"type": "text", "text": "Car."}]},
                  {"role": "user", "parts": [{"type": "text", "text": "Is it parked indoors or outdoors? "
                                                                      "Answer with one word."}]}],
     "max_new_tokens": 8, "expect": "outdoors"},
)


def _selection(config, name):
    return {part.strip() for value in (config.getoption(name, default=[]) or [])
            for part in value.split(",") if part.strip()}


def _selected(config, manifest, case):
    models = _selection(config, "--e2e-model")
    path = config.getoption("--e2e-models-file", default=None)
    if path:
        models.update(line.strip() for line in Path(path).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    cases = _selection(config, "--e2e-testcase")
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("real family E2E requires explicit selection")
    if models and not models.intersection({FAMILY, manifest["name"], case["name"]}):
        pytest.skip("model profile was not selected")
    if cases and case["name"] not in cases:
        pytest.skip("testcase was not selected")


def _checkpoint(manifest):
    explicit = os.environ.get("TRTMC_MLLAMA_MODEL_DIR")
    if explicit:
        root = Path(explicit)
        assert (root / "config.json").is_file()
        return root
    from huggingface_hub import snapshot_download
    # The checkpoint is gated: accept the Llama 3.2 license on its model page and provide a token.
    return Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"],
                                  allow_patterns=["*.json", "*.safetensors"]))


def _images(directory):
    """Decoded RGB pixels of each request image and the image file they come from."""
    from PIL import Image

    with Image.open(PHOTO) as image:
        photo = np.asarray(image.convert("RGB"))
    # 240 x 320: upscaled onto one tile; three padding tiles.
    y, x = np.mgrid[:240, :320]
    small = np.full((240, 320, 3), 255, np.uint8)
    small[(y - 120) ** 2 + (x - 160) ** 2 <= 80 ** 2] = (220, 30, 30)
    # 1000 x 400: a 2 x 1 tile grid; red circle above a blue square.
    y, x = np.mgrid[:1000, :400]
    tall = np.full((1000, 400, 3), 255, np.uint8)
    tall[(y - 250) ** 2 + (x - 200) ** 2 <= 140 ** 2] = (220, 30, 30)
    tall[(np.abs(y - 750) <= 140) & (np.abs(x - 200) <= 140)] = (30, 60, 200)
    # 1200 x 1200: downscaled onto a 2 x 2 grid; four green squares.
    y, x = np.mgrid[:1200, :1200]
    square = np.full((1200, 1200, 3), 255, np.uint8)
    for cy in (300, 900):
        for cx in (300, 900):
            square[(np.abs(y - cy) <= 160) & (np.abs(x - cx) <= 160)] = (40, 160, 60)
    pixels = {"photo": photo, "small": small, "tall": tall, "square": square}
    files = {"photo": PHOTO}
    for name in ("small", "tall", "square"):
        files[name] = directory / f"{name}.png"
        Image.fromarray(pixels[name]).save(files[name])
    return pixels, files


def _label(item):
    turns = []
    for message in item["messages"]:
        text = " ".join(part.get("text", f"[{part.get('image')}]") for part in message["parts"])
        turns.append(f"{message['role']}: {text}")
    return " | ".join(turns)


def _listing(texts):
    return "\n".join(f"{index}. {text}" for index, text in enumerate(texts, 1))


def _hf_messages(item):
    return [{"role": message["role"],
             "content": [{"type": "image"} if part["type"] == "image" else
                         {"type": "text", "text": part["text"]} for part in message["parts"]]}
            for message in item["messages"]]


def _image_of(item):
    return next(part["image"] for message in item["messages"] for part in message["parts"]
                if part["type"] == "image")


def _record_inputs(files):
    record_evidence("inputs", {
        "images": [files[name] for name in sorted(files)],
        "prompt": _listing(_label(item) for item in REQUESTS),
        "requests": [dict(item) for item in REQUESTS],
    })


def _ned(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = current
    return row[-1] / max(len(a), len(b), 1)


def _record_comparisons(results, directory, tolerance):
    """One comparison per request: the checks the assertions below enforce."""
    for index, (row, item) in enumerate(zip(results, REQUESTS), 1):
        native, reference = directory / f"native-{index}.json", directory / f"reference-{index}.json"
        native.write_text(json.dumps(row["actual"]))
        reference.write_text(json.dumps(row["reference"]))
        gap = row["max_teacher_forced_gap"]
        decoding = _ned(row["actual"]["text"], row["reference"]["native_decoded"])
        count = len(row["actual"]["token_ids"])
        found = int(item["expect"] in row["actual"]["text"].lower())
        checks = [{"name": "max_teacher_forced_gap",
                   "label": "Largest FP32 logit gap below the argmax, native tokens forced",
                   "scope": "independent_reference", "actual": gap, "operator": "<=",
                   "expected": tolerance, "passed": gap <= tolerance},
                  {"name": "native_text_decoding",
                   "label": "Normalized edit distance to the reference decoding of the native tokens",
                   "scope": "independent_reference", "actual": decoding, "operator": "<=",
                   "expected": 0.0, "passed": decoding <= 0.0},
                  {"name": "expected_word", "label": f"Native answer contains {item['expect']!r}",
                   "scope": "contract", "actual": found, "operator": "==", "expected": 1,
                   "passed": found == 1},
                  {"name": "generated_tokens", "label": "Generated tokens, at least one",
                   "scope": "contract", "actual": count, "operator": ">=", "expected": 1,
                   "passed": count >= 1},
                  {"name": "max_new_tokens", "label": "Generated tokens, at most max_new_tokens",
                   "scope": "contract", "actual": count, "operator": "<=",
                   "expected": item["max_new_tokens"], "passed": count <= item["max_new_tokens"]}]
        record_evidence("reference_comparison", {
            "label": f"{index}. {_label(item)}", "scope": "independent_reference", "enforced": True,
            "native": native, "reference": reference, "checks": checks,
        })


def _native_requests(images, directory):
    specs = {}
    for name, pixels in images.items():
        path = directory / f"{name}.rgb"
        pixels.tofile(path)
        specs[name] = {"path": str(path), "height": pixels.shape[0], "width": pixels.shape[1]}
    requests = []
    for item in REQUESTS:
        messages = [{"role": message["role"],
                     "parts": [dict(specs[part["image"]], type="image") if part["type"] == "image"
                               else part for part in message["parts"]]}
                    for message in item["messages"]]
        requests.append({"messages": messages, "max_new_tokens": item["max_new_tokens"]})
    return requests, specs


def _reference(checkpoint, images, directory, native):
    """FP32 greedy results, the FP32 gaps of the native tokens, and the processor's inputs.

    The gaps come from generate() forced through the native tokens, so the
    cross-attention mask, positions and caches follow transformers' own decoding.
    """
    import torch
    from PIL import Image
    from transformers import (AutoProcessor, LogitsProcessor, LogitsProcessorList,
                              MllamaForConditionalGeneration)

    class Force(LogitsProcessor):
        def __init__(self, tokens):
            self.tokens, self.step = tokens, 0

        def __call__(self, input_ids, scores):
            forced = torch.full_like(scores, float("-inf"))
            forced[:, self.tokens[self.step]] = 0
            self.step += 1
            return forced

    # The slow processor resamples with Pillow, which the native preprocessing reproduces.
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = None
    try:
        model, info = MllamaForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
            output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys",
                                             "error_msgs")), info
        model = model.to("cuda").eval()
        results, processed = [], {}
        for index, request in enumerate(REQUESTS):
            name = _image_of(request)
            text = processor.apply_chat_template(_hf_messages(request), add_generation_prompt=True)
            inputs = processor(images=[Image.fromarray(images[name])], text=text,
                               add_special_tokens=False, return_tensors="pt")
            if name not in processed:
                path = directory / f"{name}.pixel_values.f32"
                inputs["pixel_values"][0, 0].numpy().astype("<f4").tofile(path)
                processed[name] = {"pixel_values": str(path),
                                   "aspect_ratio_id": int(inputs["aspect_ratio_ids"][0, 0]),
                                   "aspect_ratio_mask": inputs["aspect_ratio_mask"][0, 0].tolist()}
            inputs = inputs.to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False,
                                        max_new_tokens=request["max_new_tokens"])
            prompt = inputs["input_ids"][0].tolist()
            tokens = output[0, len(prompt):].cpu().tolist()
            result = {"input_ids": prompt, "token_ids": tokens,
                      "text": processor.decode(tokens, skip_special_tokens=True)}
            forced = native[index]["token_ids"]
            if forced:
                with torch.inference_mode():
                    scored = model.generate(**inputs, do_sample=False, max_new_tokens=len(forced),
                                            logits_processor=LogitsProcessorList([Force(forced)]),
                                            output_logits=True, return_dict_in_generate=True)
                logits = torch.stack(scored.logits)[:, 0].float()
                chosen = logits.gather(1, torch.tensor(forced, device=logits.device)[:, None])[:, 0]
                result["native_gaps"] = (logits.max(dim=1).values - chosen).tolist()
                result["native_decoded"] = processor.decode(forced, skip_special_tokens=True)
            results.append(result)
        return results, processed
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


@cache
def _native_build():
    root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    # CI builds only a family's CTest and SDK-consumer targets (tools/ci/e2e.py),
    # so the E2E builds the bundle input check it runs.
    subprocess.run(["cmake", "--build", str(root), "--parallel", "8", "--target",
                    "mllama_input_check"], check=True, timeout=900)
    return root


def _binary(name):
    candidate = _native_build() / name
    assert candidate.is_file(), f"build the {name} CMake target in TRTMC_NATIVE_BUILD_DIR"
    return candidate


def _run(command, runtime, tmp_path, stage):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["TMPDIR"] = str(tmp_path)
    completed = subprocess.run(command, env=env, text=True, capture_output=True, timeout=3600)
    record_evidence("commands", {"argv": command, "returncode": completed.returncode})
    record_evidence(stage, {"stdout": completed.stdout, "stderr": completed.stderr})
    return completed


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _selected(request.config, manifest, case)
    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "fp32"
    assert case["oracle"] == "teacher_forced_near_tie"
    assert manifest["trust_remote_code"] is False
    import torch
    assert torch.cuda.is_available(), "selected Mllama E2E requires CUDA"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    consumer = _binary("test_mllama_sdk_cpp")
    checker = _binary("mllama_input_check")
    checkpoint = _checkpoint(manifest)
    images, files = _images(tmp_path)
    _record_inputs(files)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=bundle, family=FAMILY,
                           task=manifest["task"], precision=manifest["precision"],
                           max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"]))
    requests, specs = _native_requests(images, tmp_path)
    source, destination = tmp_path / "requests.json", tmp_path / "outputs.json"
    source.write_text(json.dumps(requests))
    with evidence_stage("native"):
        completed = _run([str(consumer), str(bundle), str(runtime), str(source), str(destination)],
                         runtime, tmp_path, "native")
        assert completed.returncode == 0, completed.stdout + completed.stderr
    actual = json.loads(destination.read_text())
    record_evidence("native", {"text": _listing(row["text"] for row in actual), "results": actual})
    with evidence_stage("reference"):
        expected, processed = _reference(checkpoint, images, tmp_path, actual)
        record_evidence("reference", {"backend": "hf_transformers", "precision": "fp32",
                                      "text": _listing(row["text"] for row in expected),
                                      "results": expected})
    assert len(actual) == len(expected) == len(REQUESTS)

    cases = {
        "prompts": [{"messages": [{"role": message["role"],
                                   "parts": [{"type": "image"} if part["type"] == "image" else part
                                             for part in message["parts"]]}
                                  for message in item["messages"]],
                     "input_ids": reference["input_ids"]}
                    for item, reference in zip(REQUESTS, expected)],
        "decodes": [{"token_ids": reference["token_ids"], "text": reference["text"]}
                    for reference in expected],
        "images": [dict(processed[name], rgb=specs[name]["path"], height=specs[name]["height"],
                        width=specs[name]["width"]) for name in sorted(processed)],
    }
    (tmp_path / "input_cases.json").write_text(json.dumps(cases))
    with evidence_stage("inputs_check"):
        completed = _run([str(checker), str(bundle), str(tmp_path / "input_cases.json")],
                         runtime, tmp_path, "input_check")
        assert completed.returncode == 0, completed.stdout + completed.stderr

    tolerance = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
        "threshold_overrides"]["near_tie_logit_tolerance"]
    record_evidence("thresholds", {"near_tie_logit_tolerance": tolerance})
    results = [{"request": _label(item), "actual": a, "reference": b,
                "normalized_text_edit_distance": _ned(a["text"], b["text"]),
                "max_teacher_forced_gap": max(b.get("native_gaps") or [float("inf")])}
               for item, a, b in zip(REQUESTS, actual, expected)]
    record_evidence("metrics", {"cases": results, "oracle": case["oracle"]})
    _record_comparisons(results, tmp_path, tolerance)
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    for row, item in zip(results, REQUESTS):
        tokens = row["actual"]["token_ids"]
        assert 0 < len(tokens) <= item["max_new_tokens"], row
        assert row["max_teacher_forced_gap"] <= tolerance, row
        assert row["actual"]["text"] == row["reference"]["native_decoded"], row
        assert item["expect"] in row["actual"]["text"].lower(), row
        assert not eos.intersection(tokens[:-1]), row
        assert tokens[-1] in eos or len(tokens) == item["max_new_tokens"], row
