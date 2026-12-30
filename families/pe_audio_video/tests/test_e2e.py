# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned audiovisual and text embeddings through native Task and CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
MANIFEST = next(m for m in MANIFESTS if m["name"] == "pe-av-large")
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"pe_audio_video", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = (
            [] if selected else [pytest.mark.skip(reason="select PE audiovisual E2E explicitly")]
        )
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_PE_AUDIO_VIDEO_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    from PIL import Image

    data = Path(__file__).parent / "data"
    with wave.open(str(data / "speech_16k_mono.wav")) as source:
        assert (
            source.getframerate() == 16000
            and source.getnchannels() == 1
            and source.getsampwidth() == 2
        )
        original = np.frombuffer(source.readframes(source.getnframes()), "<i2").astype(
            np.float32
        ) / np.float32(32768)
    samples = MANIFEST["audio_samples"]
    speech = np.interp(
        np.arange(samples, dtype=np.float64) / 3, np.arange(len(original)), original
    ).astype(np.float32)
    time = np.arange(samples, dtype=np.float64) / MANIFEST["sample_rate"]
    tone = (0.15 * np.sin(2 * np.pi * (220 * time + 110 * time * time))).astype(np.float32)
    image = np.asarray(Image.open(data / "test_img.jpeg").convert("RGB").resize((336, 336))).copy()
    y, x = np.meshgrid(np.arange(336), np.arange(336), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    video = np.stack([image, image[:, ::-1]])
    return [speech, tone, np.zeros(samples, np.float32), speech.copy()], [
        video,
        video[::-1].copy(),
        np.stack([checker, checker[:, ::-1]]),
        video.copy(),
    ]


def check_inputs(root, native_build, tmp_path, processor, audios, videos):
    texts = [
        "",
        "a car",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "[CLS] test [SEP]",
        "[MASK]",
        "  [MASK]word",
        "a\u00a0\u2003[MASK] b",
        "|||IP_ADDRESS||| 127.0.0.1",
        "<|padding|> hello",
        "                        ",
        "ABC 123456?!",
    ]
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "pe_audio_video_tokenizer"), str(root / "tokenizer.json"), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(result.stdout) == [processor.tokenizer.encode(text) for text in texts]
    for i, video in enumerate(videos[:3]):
        expected = processor.video_processor(videos=video, return_tensors="np")[
            "pixel_values_videos"
        ]
        for kind in ("u8", "f32"):
            source, destination = tmp_path / f"pre-{i}.{kind}", tmp_path / f"pre-{i}-{kind}.out"
            (video if kind == "u8" else video.astype(np.float32) / np.float32(255)).tofile(source)
            subprocess.run(
                [
                    str(native_build / "pe_audio_video_preprocess"),
                    str(source),
                    kind,
                    str(destination),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            actual = np.fromfile(destination, np.float32).reshape(expected.shape)
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    for audio in audios[:3]:
        actual = processor.feature_extractor(
            audio, sampling_rate=MANIFEST["sample_rate"], return_tensors="np"
        )
        np.testing.assert_array_equal(actual["input_values"], audio[None, None])
        assert np.asarray(actual["padding_mask"]).all()


def load_reference(root):
    """Strict checkpoint loading with complete parameter and tied-alias coverage."""
    from collections import defaultdict
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, PeAudioVideoModel
    from transformers.initialization import no_init_weights

    config = AutoConfig.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    with no_init_weights():
        model = PeAudioVideoModel(config)
    model.tie_weights()
    model = model.float()
    weights = load_file(str(root / "model.safetensors"), device="cpu")
    expected = model.state_dict()
    aliases = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases[id(parameter)].append(name)
    expanded, used = {}, set()
    for names in aliases.values():
        sources = [name for name in names if name in weights]
        if not sources:
            raise AssertionError(f"checkpoint has no tensor for {names}")
        value = weights[sources[0]]
        for source in sources:
            if not torch.equal(value, weights[source]):
                raise AssertionError(f"checkpoint aliases differ for {sources}")
            used.add(source)
        for name in names:
            if expected[name].shape != value.shape or expected[name].dtype != value.dtype:
                raise AssertionError(f"shape or dtype mismatch for {name}")
            expanded[name] = value
    for name in expected.keys() - expanded.keys():
        if name not in weights:
            raise AssertionError(f"checkpoint is missing {name}")
        if expected[name].shape != weights[name].shape:
            raise AssertionError(f"shape mismatch for {name}")
        expanded[name] = weights[name]
        used.add(name)
    assert used == weights.keys()
    assert expanded.keys() == expected.keys()
    result = model.load_state_dict(expanded, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    return model


def reference(root, case, audios, videos, processor):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_reference(root)
    model = model.cuda().eval()
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for audio, video, text in zip(audios, videos, case["texts"]):
            a = processor.feature_extractor(
                audio, sampling_rate=MANIFEST["sample_rate"], return_tensors="pt"
            ).to("cuda")
            v = processor.video_processor(videos=video, return_tensors="pt").to("cuda")
            t = processor.tokenizer(
                text,
                padding="max_length",
                max_length=MANIFEST["max_sequence_length"],
                return_tensors="pt",
            ).to("cuda")
            media = model.get_audio_video_embeds(
                input_values=a["input_values"],
                padding_mask=a["padding_mask"],
                pixel_values_videos=v["pixel_values_videos"],
            ).audio_video_embeds
            words = model.get_text_audio_video_embeds(t["input_ids"], t["attention_mask"])
            results.append(
                dict(
                    media=media[0].cpu().tolist(),
                    text=words[0].cpu().tolist(),
                    media_dim=1024,
                    text_dim=1024,
                )
            )
    del model, a, v, t, media, words
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_embedding(observed, wanted, case, mode):
    """FP32 cases bound every value; reduced-precision cases bound the cosine similarity
    and the relative error of each embedding."""
    observed = np.asarray(observed, np.float64)
    wanted = np.asarray(wanted, np.float64)
    assert np.isfinite(observed).all()
    if "min_cosine" not in case:
        np.testing.assert_allclose(
            observed, wanted, atol=case["embedding_atol"], rtol=case["embedding_rtol"]
        )
        return
    cosine = observed @ wanted / (np.linalg.norm(observed) * np.linalg.norm(wanted))
    relative = np.linalg.norm(observed - wanted) / np.linalg.norm(wanted)
    record_evidence("accuracy", {f"{mode}_min_cosine": cosine, f"{mode}_relative": relative})
    assert cosine >= case["min_cosine"][mode], (mode, cosine)
    assert relative <= case["max_relative"][mode], (mode, relative)


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    import soundfile as sf
    from transformers import PeAudioVideoProcessor
    from families.pe_audio_video.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "pe_audio_video_e2e",
        "pe_audio_video_preprocess",
        "pe_audio_video_tokenizer",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == "pe_audio_video"
    assert (runtime / "libtrtmc_model_pe_audio_video.so").is_file()
    processor = PeAudioVideoProcessor.from_pretrained(root, trust_remote_code=False)
    audios, videos = fixtures()
    check_inputs(root, native_build, tmp_path, processor, audios, videos)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, case, audios, videos, processor)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                video_num_frames=manifest["video_num_frames"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, (audio, video, text) in enumerate(zip(audios, videos, case["texts"])):
        path = tmp_path / f"audio-{i}.f32"
        audio.tofile(path)
        files = []
        for f, frame in enumerate(video):
            image = tmp_path / f"frame-{i}-{f}.u8"
            frame.tofile(image)
            files.append(str(image))
        requests.append(
            dict(
                audio_file=str(path),
                frame_files=files,
                format=["u8", "f32", "mixed", "f32"][i],
                text=text,
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "pe_audio_video_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    for item, ref in zip(actual, expected):
        assert item["media_dim"] == item["text_dim"] == 1024
        for mode in ("media", "text"):
            assert len(item[mode]) == len(ref[mode]) == 1024
            check_embedding(item[mode], ref[mode], case, mode)
    assert actual[0] == actual[-1]
    with evidence_stage("cli"):
        audio = tmp_path / "audio.wav"
        sf.write(audio, audios[0], MANIFEST["sample_rate"], subtype="FLOAT")
        paths = []
        for f, frame in enumerate(videos[0]):
            path = tmp_path / f"cli-frame-{f}.png"
            Image.fromarray(frame).save(path)
            paths.extend(["--frame", str(path)])
        for mode, options in [
            ("media", ["--audio", str(audio), *paths]),
            ("text", ["--text", case["texts"][0]]),
        ]:
            command = [
                str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
                "embed-av",
                str(bundle),
                "--runtime-root",
                str(runtime),
                *options,
            ]
            result = subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=300
            )
            value = json.loads(result.stdout.strip().splitlines()[-1])
            assert value["dim"] == 1024
            check_embedding(value["values"], expected[0][mode], case, mode)
            record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
