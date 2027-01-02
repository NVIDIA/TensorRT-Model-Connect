# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

import trtmc_benchmark.worker as worker_module
from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.prepared_inputs import (
    apply_media_controls,
    audio_recipe,
    generated_input,
    is_recipe,
    materialize,
)
from trtmc_benchmark.task_adapters import resolve_task_case
from trtmc_benchmark.types import BenchmarkError

Image = pytest.importorskip("PIL.Image")
REPO = Path(__file__).resolve().parents[4]


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.astype("<i2").tobytes())
    return path


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path) as handle:
        return np.frombuffer(handle.readframes(handle.getnframes()), "<i2"), handle.getframerate()


def _image(path: Path, size: tuple[int, int]) -> Path:
    width, height = size
    pixels = np.zeros((height, width, 3), np.uint8)
    pixels[..., 0] = np.arange(width, dtype=np.uint8)[None, :]
    pixels[..., 1] = 200
    Image.fromarray(pixels).save(path)
    return path


def _tensor(**spec):
    return generated_input({"tensor": spec}, "values_path")


def test_tensor_fills_write_raw_little_endian_values(tmp_path):
    request = {
        "normal": _tensor(dtype="float32", shape=[2, 3], fill="normal", mean=1.0, std=0.5, seed=7),
        "codes": _tensor(dtype="int32", shape=[4, 5], fill="integers", low=0, high=9, seed=3),
        "count": _tensor(dtype="int64", shape=[2, 1], fill="constant", value=12),
        "poses": _tensor(dtype="float32", shape=[2, 2], fill="values", values=[1, 0]),
    }
    materialize(request, tmp_path)
    rng = np.random.default_rng(7)
    expected = rng.normal(1.0, 0.5, (2, 3)).astype("<f4")
    assert Path(request["normal"]).read_bytes() == expected.tobytes()
    codes = np.fromfile(request["codes"], "<i4")
    assert codes.shape == (20,) and codes.min() >= 0 and codes.max() < 9
    assert np.fromfile(request["count"], "<i8").tolist() == [12, 12]
    assert np.fromfile(request["poses"], "<f4").tolist() == [1, 0, 1, 0]
    # The same input on every run.
    again = {"codes": _tensor(dtype="int32", shape=[4, 5], fill="integers", low=0, high=9, seed=3)}
    (tmp_path / "again").mkdir()
    materialize(again, tmp_path / "again")
    assert Path(again["codes"]).read_bytes() == Path(request["codes"]).read_bytes()


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"dtype": "float16", "shape": [1], "fill": "constant", "value": 0}, "dtype"),
        ({"dtype": "float32", "shape": [0], "fill": "constant", "value": 0}, "shape"),
        ({"dtype": "float32", "shape": [2], "fill": "normal", "mean": 0, "std": 1}, "seed"),
        ({"dtype": "float32", "shape": [3], "fill": "values", "values": [1, 2]}, "tile"),
        ({"dtype": "int32", "shape": [2], "fill": "integers", "low": 3, "high": 3, "seed": 0}, "below"),
        ({"dtype": "int32", "shape": [2], "fill": "constant", "value": 1, "std": 1}, "takes"),
    ],
)
def test_invalid_tensor_specs_are_rejected_when_the_case_resolves(spec, message):
    with pytest.raises(BenchmarkError, match=message):
        generated_input({"tensor": spec}, "codes_path")


def test_a_generator_object_names_one_known_generator():
    with pytest.raises(BenchmarkError, match="one generator object"):
        generated_input({"random": {}}, "codes_path")


def test_json_document_tensor_leaves_become_nested_lists(tmp_path):
    request = {
        "document_path": generated_input(
            {
                "json": {
                    "format": "example-v1",
                    "latent": {"tensor": {"dtype": "float32", "shape": [2, 2], "fill": "constant", "value": 0.5}},
                    "ids": {"tensor": {"dtype": "int64", "shape": [3], "fill": "values", "values": [4, 5, 6]}},
                }
            },
            "document_path",
        )
    }
    materialize(request, tmp_path)
    document = json.loads(Path(request["document_path"]).read_text())
    assert document == {"format": "example-v1", "latent": [[0.5, 0.5], [0.5, 0.5]], "ids": [4, 5, 6]}


def test_noise_image_matches_numpy_default_rng_pixels(tmp_path):
    request = {"image_path": generated_input({"noise_image": {"size": [6, 4], "seed": 9}}, "image_path")}
    materialize(request, tmp_path)
    expected = np.random.default_rng(9).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    with Image.open(request["image_path"]) as image:
        assert np.array_equal(np.asarray(image.convert("RGB")), expected)


def test_image_generator_gives_each_image_input_its_own_controls(tmp_path):
    root = tmp_path / "family"
    (root / "data").mkdir(parents=True)
    _image(root / "data/photo.png", (64, 32))
    request = resolve_task_case(
        "images_to_keypoint_matches",
        {
            "name": "pair",
            "inputs": {
                "first_image_path": {"image": {"source": "photo.png", "crop": [0, 0, 32, 32], "mode": "gray", "size": [8, 6]}},
                "second_image_path": {"image": {"source": "photo.png", "crop": [32, 0, 64, 32], "mode": "gray", "size": [8, 6]}},
            },
        },
        root,
    ).request
    assert request["first_image_path"]["prepare"]["spec"]["source"] == str(root / "data/photo.png")
    materialize(request, tmp_path)
    with Image.open(root / "data/photo.png") as original:
        gray = original.convert("L").convert("RGB")
        for name, box in (("first_image_path", (0, 0, 32, 32)), ("second_image_path", (32, 0, 64, 32))):
            expected = gray.crop(box).resize((8, 6), Image.Resampling.BILINEAR)
            with Image.open(request[name]) as prepared:
                assert np.array_equal(np.asarray(prepared), np.asarray(expected))


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"crop": [0, 0, 2, 2]}, "source path"),
        ({"source": "a.png", "scale": 2}, "takes source"),
        ({"source": "a.png", "mode": "cmyk"}, "image_mode"),
    ],
)
def test_invalid_image_generator_specs_are_rejected(spec, message):
    with pytest.raises(BenchmarkError, match=message):
        generated_input({"image": spec}, "first_image_path")


def test_image_controls_crop_convert_and_resize_the_request_image(tmp_path):
    source = str(_image(tmp_path / "source.png", (64, 32)))
    request = {"image_path": source, "frame_paths": [source, source]}
    apply_media_controls(request, {"image_crop": [8, 0, 40, 32], "image_mode": "gray", "image_size": [16, 12]})
    assert is_recipe(request["image_path"]) and all(map(is_recipe, request["frame_paths"]))
    materialize(request, tmp_path)
    for path in [request["image_path"], *request["frame_paths"]]:
        with Image.open(path) as image:
            pixels = np.asarray(image)
        assert pixels.shape == (12, 16, 3)
        assert np.array_equal(pixels[..., 0], pixels[..., 2])


def test_cover_fit_center_crops_to_the_target_aspect(tmp_path):
    source = _image(tmp_path / "source.png", (64, 32))
    request = {"image_path": str(source)}
    apply_media_controls(request, {"image_fit": "cover", "image_size": [16, 16]})
    materialize(request, tmp_path)
    with Image.open(source) as original, Image.open(request["image_path"]) as fitted:
        expected = original.convert("RGB").crop((16, 0, 48, 32)).resize((16, 16), Image.Resampling.BILINEAR)
        assert np.array_equal(np.asarray(fitted), np.asarray(expected))


def test_a_crop_past_the_image_edge_pads_with_black(tmp_path):
    request = {"image_path": str(_image(tmp_path / "source.png", (8, 8)))}
    apply_media_controls(request, {"image_crop": [4, 4, 12, 12]})
    materialize(request, tmp_path)
    with Image.open(request["image_path"]) as image:
        pixels = np.asarray(image)
    assert pixels.shape == (8, 8, 3) and not pixels[4:, 4:].any() and pixels[:4, :4].any()


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        ({"image_size": [0, 4]}, "positive"),
        ({"image_fit": "cover"}, "needs image_size"),
        ({"image_crop": [4, 0, 2, 2]}, "image_crop"),
        ({"image_mode": "cmyk"}, "image_mode"),
    ],
)
def test_invalid_image_controls_are_rejected(controls, message):
    with pytest.raises(BenchmarkError, match=message):
        apply_media_controls({"image_path": "a.png"}, controls)


def test_media_controls_need_a_matching_input():
    with pytest.raises(BenchmarkError, match="needs an image input"):
        apply_media_controls({"prompt": "x"}, {"image_size": [2, 2]})
    with pytest.raises(BenchmarkError, match="needs an audio input"):
        apply_media_controls({"prompt": "x"}, {"audio_sample_rate": 16000})


def test_audio_is_resampled_linearly_from_an_offset(tmp_path):
    source = _write_wav(tmp_path / "source.wav", np.arange(0, 8000, 2, dtype=np.int16), 1000)
    request = {"audio_path": str(source)}
    apply_media_controls(
        request, {"audio_sample_rate": 2000, "audio_offset_s": 0.5, "audio_num_samples": 7}
    )
    materialize(request, tmp_path)
    samples, rate = _read_wav(request["audio_path"])
    voice = np.arange(0, 8000, 2) / 32768
    positions = (0.5 + np.arange(7) / 2000) * 1000
    expected = np.rint(np.interp(positions, np.arange(len(voice)), voice) * 32767)
    assert rate == 2000 and samples.tolist() == expected.astype(int).tolist()


def test_a_flac_clip_is_decoded_with_soundfile_into_wav(tmp_path, monkeypatch):
    import sys
    import types

    calls = []

    def read(path, dtype, always_2d):
        calls.append((path, dtype, always_2d))
        return np.array([[0.5, 0.5], [-0.25, -0.25], [0.0, 0.0]]), 8000

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(read=read))
    source = tmp_path / "speech.flac"
    source.write_bytes(b"fLaC")
    request = {"audio_path": str(source)}
    apply_media_controls(request, {"audio_sample_rate": 8000})
    materialize(request, tmp_path)
    samples, rate = _read_wav(request["audio_path"])
    assert calls == [(str(source), "float64", True)] and rate == 8000
    assert samples.tolist() == [16384, -8192, 0]
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(BenchmarkError, match="soundfile"):
        materialize({"audio_path": audio_recipe(str(source), {"audio_sample_rate": 8000})}, tmp_path)


def test_audio_clips_are_joined_with_silence_and_padded(tmp_path):
    first = _write_wav(tmp_path / "a.wav", np.full(3, 1000, np.int16), 4)
    second = _write_wav(tmp_path / "b.wav", np.full(2, -1000, np.int16), 4)
    request = {"audio_path": audio_recipe([str(first), str(second)], {"audio_join_silence_s": 0.5})}
    apply_media_controls(request, {"audio_num_samples": 9})
    materialize(request, tmp_path)
    samples, rate = _read_wav(request["audio_path"])
    assert rate == 4
    assert samples.tolist() == [1000, 1000, 1000, 0, 0, -1000, -1000, 0, 0]
    with pytest.raises(BenchmarkError, match="audio_join_silence_s"):
        audio_recipe([str(first), str(second)], {})


def test_audio_repeat_plays_the_fitted_clip_with_pauses(tmp_path):
    source = _write_wav(tmp_path / "a.wav", np.array([1000, 2000, 3000, 4000], np.int16), 2)
    request = {"audio_path": str(source)}
    apply_media_controls(
        request, {"audio_sample_rate": 4, "audio_repeat": 2, "audio_join_silence_s": 0.5}
    )
    materialize(request, tmp_path)
    samples, rate = _read_wav(request["audio_path"])
    clip = np.rint(np.interp(np.arange(8) / 2, np.arange(4), np.arange(1, 5) * 1000 / 32768, right=0.0) * 32767)
    assert rate == 4
    assert samples.tolist() == clip.tolist() + [0, 0] + clip.tolist()
    with pytest.raises(BenchmarkError, match="audio_repeat needs audio_join_silence_s"):
        apply_media_controls({"audio_path": str(source)}, {"audio_repeat": 2})
    with pytest.raises(BenchmarkError, match="audio_repeat must be a positive integer"):
        apply_media_controls({"audio_path": str(source)}, {"audio_repeat": 0})


def test_words_image_sets_the_ocr_words_unless_the_request_does(tmp_path):
    spec = {"words_image": {"size": [200, 60], "words": ["DATE:", "1/2/3"], "origin": [4, 10], "font_size": 20}}
    request = {"image_path": generated_input(spec, "image_path")}
    materialize(request, tmp_path)
    words = json.loads(request["ocr_words_json"])
    assert [word for word, _ in words] == ["DATE:", "1/2/3"]
    assert all(0 <= value <= 1000 for _, box in words for value in box)
    assert words[0][1][2] < words[1][1][0]
    (tmp_path / "explicit").mkdir()
    explicit = {"image_path": generated_input(spec, "image_path"), "ocr_words_json": "[]"}
    materialize(explicit, tmp_path / "explicit")
    assert explicit["ocr_words_json"] == "[]"


def test_resolver_records_generated_and_fitted_inputs_as_recipes(tmp_path):
    root = tmp_path / "family"
    (root / "data").mkdir(parents=True)
    _image(root / "data/photo.png", (32, 16))
    image = resolve_task_case(
        "image_to_spatial_features",
        {"name": "fit", "inputs": {"image_path": "photo.png", "image_size": [8, 8]}},
        root,
    ).request
    assert image["image_path"]["prepare"]["spec"] == {"source": str(root / "data/photo.png"), "size": [8, 8]}
    codes = resolve_task_case(
        "audio_codebook_tokens_to_audio",
        {
            "name": "codes",
            "inputs": {
                "codes_path": {"tensor": {"dtype": "int32", "shape": [2, 3], "fill": "integers", "low": 0, "high": 4, "seed": 0}},
                "codebooks": 2,
                "frames": 3,
            },
        },
        root,
    ).request
    assert is_recipe(codes["codes_path"]) and (codes["codebooks"], codes["frames"]) == (2, 3)
    with pytest.raises(BenchmarkError, match="frames must be a positive integer"):
        resolve_task_case(
            "spectrogram_to_audio",
            {"name": "bad", "inputs": {"spectrogram_path": "photo.png", "frames": 0}},
            root,
        )


@pytest.mark.parametrize(
    ("model", "case", "field"),
    [
        ("superpoint-dense-grayscale", "superpoint-dense-grayscale", "image_path"),
        ("univnet-dev", "univnet-dev-min-frames", "spectrogram_path"),
        ("voxtral-mini-3b-2507", "voxtral-mini-3b-2507-two-chunks", "audio_path"),
        ("rfd4-proteina-atom37-decoder", "rfd4-proteina-atom37-decoder", "document_path"),
    ],
)
def test_run_worker_writes_prepared_inputs_before_the_worker_starts(tmp_path, monkeypatch, model, case, field):
    descriptor = ManifestCatalog(REPO / "families").resolve(model)
    resolved = resolve_case(descriptor, tmp_path / "model.bundle", case_name=case).with_values(
        runtime_root=tmp_path
    )
    assert is_recipe(resolved.request[field])
    seen = {}

    def invoke(command, **_kwargs):
        request = json.loads(Path(command[command.index("--request") + 1]).read_text())["request"]
        seen["path"] = request[field]
        assert Path(request[field]).is_file() and Path(request[field]).parent == tmp_path
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(worker_module.subprocess, "run", invoke)
    with pytest.raises(BenchmarkError, match="timed out"):
        worker_module.run_worker(resolved, tmp_path, Path("unused-worker"))
    assert seen["path"]
