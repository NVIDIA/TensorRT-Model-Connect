# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs trtmc-bench makes from a testcase before the worker starts.

Some Tasks take an input that no repository file matches as is: an image of one
exact size, audio at one sample rate, or a tensor that the E2E test computes at
run time (a spectrogram, codec codes, a point cloud). A testcase states how to
make the input under its ``inputs`` object. The resolver records the recipe in
the request as ``{"prepare": {...}}``; :func:`materialize` writes the file into
the case directory before the worker starts, outside the timed calls, and puts
the file path in place of the recipe.

Testcase ``inputs`` spellings:

* Image controls, applied to the request image (``image_path`` and each of
  ``frame_paths``) in this order: ``image_crop`` [left, top, right, bottom]
  (a box past the edge pads with black, as Pillow crops), ``image_mode`` ("rgb" or "gray": gray keeps three equal channels),
  ``image_size`` [width, height] with ``image_fit`` ("stretch", the default, or
  "cover": center-crop to the aspect first). Resizing is bilinear.
* Audio controls, applied to ``audio_path``: a list of clips is joined with
  ``audio_join_silence_s`` seconds of silence; ``audio_sample_rate`` resamples
  linearly, ``audio_offset_s`` skips the start, ``audio_num_samples`` trims or
  pads with silence, and ``audio_repeat`` plays the result N times with
  ``audio_join_silence_s`` seconds of silence between. The result is 16-bit mono
  PCM WAV. A source other than WAV (FLAC) is decoded with soundfile.
* A file input may name a generator object in place of a path:
  ``{"tensor": {...}}`` writes a raw little-endian tensor (see :func:`_tensor`);
  ``{"json": value}`` writes a JSON document whose ``{"tensor": ...}`` leaves
  become nested lists; ``{"noise_image": {"size": [width, height], "seed": n}}``
  writes uniform random RGB pixels (numpy ``default_rng(n).integers(0, 256,
  (height, width, 3))``); ``{"image": {"source": path, "crop": ..., "mode": ...,
  "size": ..., "fit": ...}}`` applies the image controls above to one image file
  (for an input that the request-wide controls do not reach, or two images that
  each take their own crop); ``{"words_image": {...}}`` draws words on a white image
  and, unless the request sets it, sets ``ocr_words_json`` to each word with its
  box on a 0..1000 grid.
* A recorded camera clip becomes one still image: :func:`video_frame_recipe`
  decodes frame ``index`` (0 is the first) with PyAV and writes it as RGB PNG.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any, Mapping

from .types import BenchmarkError

PREPARE = "prepare"
_IMAGE_CONTROLS = ("image_crop", "image_fit", "image_mode", "image_size")
_AUDIO_CONTROLS = (
    "audio_join_silence_s",
    "audio_num_samples",
    "audio_offset_s",
    "audio_repeat",
    "audio_sample_rate",
)
_GENERATORS = ("tensor", "json", "noise_image", "image", "words_image")
_DTYPES = {"float32": "<f4", "int32": "<i4", "int64": "<i8"}
_FILLS = {
    "normal": ("mean", "std"),
    "uniform": ("low", "high"),
    "integers": ("low", "high"),
    "constant": ("value",),
    "values": ("values",),
}


def is_recipe(value: Any) -> bool:
    return isinstance(value, Mapping) and set(value) == {PREPARE}


def generated_input(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The recipe for a file input that a testcase names as a generator object."""
    if len(value) != 1 or next(iter(value)) not in _GENERATORS:
        raise BenchmarkError(
            f"{name} must be a path or one generator object: {', '.join(_GENERATORS)}"
        )
    kind, spec = next(iter(value.items()))
    if kind == "tensor":
        _tensor_spec(spec, name)
    elif kind == "json":
        _json_leaves(spec, name)
    elif kind == "noise_image":
        if not isinstance(spec, Mapping) or set(spec) != {"size", "seed"}:
            raise BenchmarkError(f"{name} noise_image takes size and seed")
        _positive_pair(spec["size"], f"{name} noise_image size")
        if type(spec["seed"]) is not int:
            raise BenchmarkError(f"{name} noise_image seed must be an integer")
    elif kind == "image":
        _image_spec(spec, name)
    else:
        _words_image_spec(spec, name)
    return {PREPARE: {"kind": kind, "spec": json.loads(json.dumps(spec))}}


def video_frame_recipe(source: str, index: int) -> dict[str, Any]:
    """The recipe for frame ``index`` of the video file ``source``, written as an RGB image."""
    if type(index) is not int or index < 0:
        raise BenchmarkError("video_frame must be a nonnegative integer")
    return {PREPARE: {"kind": "video_frame", "spec": {"source": source, "index": index}}}


def apply_media_controls(request: dict[str, Any], inputs: Mapping[str, Any]) -> None:
    """Turn the request image and audio into recipes when the testcase fits them."""
    image = {name: inputs[name] for name in _IMAGE_CONTROLS if name in inputs}
    if image:
        _image_controls(image)
        targets = [name for name in ("image_path", "frame_paths") if name in request]
        if not targets:
            raise BenchmarkError(f"{', '.join(sorted(image))} needs an image input")
        for name in targets:
            if name == "frame_paths":
                request[name] = [_image_recipe(path, image) for path in request[name]]
            else:
                request[name] = _image_recipe(request[name], image)
    audio = audio_controls(inputs)
    if audio:
        if "audio_path" not in request:
            raise BenchmarkError(f"{', '.join(sorted(audio))} needs an audio input")
        request["audio_path"] = audio_recipe(request["audio_path"], audio)


def audio_controls(inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {name: inputs[name] for name in _AUDIO_CONTROLS if name in inputs}


def audio_recipe(sources: Any, controls: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe for one audio file, a list of clips to join, or a recipe to extend."""
    if is_recipe(sources):
        spec = dict(sources[PREPARE]["spec"])
    elif isinstance(sources, str):
        spec = {"sources": [sources]}
    elif isinstance(sources, list) and sources and all(isinstance(s, str) for s in sources):
        spec = {"sources": list(sources)}
    else:
        raise BenchmarkError("audio controls need an audio file input")
    for name, value in controls.items():
        key = name.removeprefix("audio_")
        if key in ("sample_rate", "num_samples", "repeat"):
            if type(value) is not int or value <= 0:
                raise BenchmarkError(f"{name} must be a positive integer")
        elif not _number(value) or value < 0:
            raise BenchmarkError(f"{name} must be a nonnegative number")
        spec[key] = value
    if len(spec["sources"]) > 1 and "join_silence_s" not in spec:
        raise BenchmarkError("a list of audio clips needs audio_join_silence_s")
    if spec.get("repeat", 1) > 1 and "join_silence_s" not in spec:
        raise BenchmarkError("audio_repeat needs audio_join_silence_s")
    return {PREPARE: {"kind": "audio", "spec": spec}}


def materialize(request: dict[str, Any], case_dir: Path) -> None:
    """Write every recipe in the request to a file and put its path in its place."""
    counter = iter(range(1 << 30))
    effects: dict[str, Any] = {}

    def visit(value: Any, name: str) -> Any:
        if is_recipe(value):
            recipe = value[PREPARE]
            target = case_dir / f"input-{next(counter)}-{name}"
            return str(_WRITERS[recipe["kind"]](recipe["spec"], target, effects))
        if isinstance(value, Mapping):
            return {key: visit(item, key) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item, name) for item in value]
        return value

    for key in list(request):
        request[key] = visit(request[key], key)
    for key, value in effects.items():
        request.setdefault(key, value)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _positive_pair(value: Any, name: str) -> None:
    if not (isinstance(value, list) and len(value) == 2):
        raise BenchmarkError(f"{name} must be [width, height]")
    if not all(type(item) is int and item > 0 for item in value):
        raise BenchmarkError(f"{name} must hold positive integers")


def _image_controls(controls: Mapping[str, Any]) -> None:
    crop = controls.get("image_crop")
    if crop is not None and not (
        isinstance(crop, list)
        and len(crop) == 4
        and all(type(item) is int and item >= 0 for item in crop)
        and crop[0] < crop[2]
        and crop[1] < crop[3]
    ):
        raise BenchmarkError("image_crop must be [left, top, right, bottom] pixels")
    if "image_size" in controls:
        _positive_pair(controls["image_size"], "image_size")
    if controls.get("image_fit", "stretch") not in ("stretch", "cover"):
        raise BenchmarkError("image_fit must be stretch or cover")
    if "image_fit" in controls and "image_size" not in controls:
        raise BenchmarkError("image_fit needs image_size")
    if controls.get("image_mode", "rgb") not in ("rgb", "gray"):
        raise BenchmarkError("image_mode must be rgb or gray")


def _image_recipe(source: Any, controls: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(source, str):
        raise BenchmarkError("image controls need an image file input")
    spec = {"source": source, **{name.removeprefix("image_"): value for name, value in controls.items()}}
    return {PREPARE: {"kind": "image", "spec": spec}}


def _image_spec(spec: Any, name: str) -> None:
    if not isinstance(spec, Mapping):
        raise BenchmarkError(f"{name} image must be an object")
    controls = set(spec) - {"source"}
    if controls - {"crop", "fit", "mode", "size"}:
        raise BenchmarkError(f"{name} image takes source, crop, fit, mode and size")
    source = spec.get("source")
    if not isinstance(source, str) or not source or "\0" in source:
        raise BenchmarkError(f"{name} image needs a source path")
    _image_controls({f"image_{key}": spec[key] for key in controls})


def _tensor_spec(spec: Any, name: str) -> None:
    if not isinstance(spec, Mapping):
        raise BenchmarkError(f"{name} tensor must be an object")
    dtype, shape, fill = spec.get("dtype"), spec.get("shape"), spec.get("fill")
    if dtype not in _DTYPES:
        raise BenchmarkError(f"{name} tensor dtype must be one of {', '.join(_DTYPES)}")
    if not (
        isinstance(shape, list) and shape and all(type(n) is int and n > 0 for n in shape)
    ):
        raise BenchmarkError(f"{name} tensor shape must be a nonempty list of positive integers")
    if fill not in _FILLS:
        raise BenchmarkError(f"{name} tensor fill must be one of {', '.join(_FILLS)}")
    allowed = {"dtype", "shape", "fill", "seed", *_FILLS[fill]}
    unknown = set(spec) - allowed
    missing = set(_FILLS[fill]) - set(spec)
    if unknown or missing:
        raise BenchmarkError(
            f"{name} tensor fill {fill} takes {', '.join(sorted(allowed))}"
            + (f"; missing {', '.join(sorted(missing))}" if missing else "")
        )
    if fill in ("normal", "uniform", "integers") and type(spec.get("seed")) is not int:
        raise BenchmarkError(f"{name} random tensor needs an integer seed")
    if fill == "values":
        values = spec["values"]
        size = math.prod(shape)
        if not (isinstance(values, list) and values and all(_number(v) for v in values)):
            raise BenchmarkError(f"{name} tensor values must be a nonempty list of numbers")
        if size % len(values):
            raise BenchmarkError(f"{name} tensor values must tile its shape")
    elif not all(_number(spec[key]) for key in _FILLS[fill]):
        raise BenchmarkError(f"{name} tensor {', '.join(_FILLS[fill])} must be numbers")
    if fill in ("uniform", "integers") and not spec["low"] < spec["high"]:
        raise BenchmarkError(f"{name} tensor low must be below high")
    if fill == "normal" and spec["std"] < 0:
        raise BenchmarkError(f"{name} tensor std must be nonnegative")


def _json_leaves(value: Any, name: str) -> None:
    if isinstance(value, Mapping):
        if set(value) == {"tensor"}:
            _tensor_spec(value["tensor"], name)
            return
        for item in value.values():
            _json_leaves(item, name)
    elif isinstance(value, list):
        for item in value:
            _json_leaves(item, name)


def _words_image_spec(spec: Any, name: str) -> None:
    if not isinstance(spec, Mapping):
        raise BenchmarkError(f"{name} words_image must be an object")
    allowed = {"size", "words", "origin", "font_size", "gap"}
    if set(spec) - allowed or "size" not in spec or "words" not in spec:
        raise BenchmarkError(f"{name} words_image takes size, words, origin, font_size and gap")
    _positive_pair(spec["size"], f"{name} words_image size")
    words = spec["words"]
    if not (isinstance(words, list) and words and all(isinstance(w, str) and w for w in words)):
        raise BenchmarkError(f"{name} words_image words must be nonempty strings")
    origin = spec.get("origin", [0, 0])
    if not (isinstance(origin, list) and len(origin) == 2 and all(type(v) is int for v in origin)):
        raise BenchmarkError(f"{name} words_image origin must be [x, y]")
    for key in ("font_size", "gap"):
        if key in spec and (type(spec[key]) is not int or spec[key] < 0):
            raise BenchmarkError(f"{name} words_image {key} must be a nonnegative integer")


def _array(spec: Mapping[str, Any]):
    import numpy as np

    shape, fill, dtype = spec["shape"], spec["fill"], np.dtype(_DTYPES[spec["dtype"]])
    rng = np.random.default_rng(spec.get("seed", 0))
    if fill == "normal":
        values = rng.normal(spec["mean"], spec["std"], shape)
    elif fill == "uniform":
        values = rng.uniform(spec["low"], spec["high"], shape)
    elif fill == "integers":
        values = rng.integers(int(spec["low"]), int(spec["high"]), shape)
    elif fill == "constant":
        values = np.full(shape, spec["value"])
    else:
        values = np.resize(np.asarray(spec["values"]), shape)
    return np.ascontiguousarray(values.astype(dtype))


def _write_tensor(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    path = target.with_suffix(".bin")
    path.write_bytes(_array(spec).tobytes())
    return path


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if set(value) == {"tensor"}:
            return _array(value["tensor"]).tolist()
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return value


def _write_json(spec: Any, target: Path, effects: dict[str, Any]) -> Path:
    path = target.with_suffix(".json")
    path.write_text(json.dumps(_json_value(spec)), encoding="utf-8")
    return path


def _pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise BenchmarkError("preparing an image input requires Pillow") from error
    return Image, ImageDraw, ImageFont


def _write_image(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    Image, _, _ = _pillow()
    with Image.open(spec["source"]) as opened:
        image = opened.convert("RGB")
    if "crop" in spec:
        # As Pillow crops: a box past the image edge pads with black.
        image = image.crop(tuple(spec["crop"]))
    if spec.get("mode") == "gray":
        image = image.convert("L").convert("RGB")
    if "size" in spec:
        width, height = spec["size"]
        if spec.get("fit") == "cover":
            crop_width = min(image.width, round(image.height * width / height))
            crop_height = min(image.height, round(crop_width * height / width))
            left = (image.width - crop_width) // 2
            top = (image.height - crop_height) // 2
            image = image.crop((left, top, left + crop_width, top + crop_height))
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
    path = target.with_suffix(".png")
    image.save(path)
    return path


def _write_noise_image(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    import numpy as np

    Image, _, _ = _pillow()
    width, height = spec["size"]
    pixels = np.random.default_rng(spec["seed"]).integers(0, 256, (height, width, 3), dtype=np.uint8)
    path = target.with_suffix(".png")
    Image.fromarray(pixels).save(path)
    return path


def _write_words_image(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    Image, ImageDraw, ImageFont = _pillow()
    width, height = spec["size"]
    x, y = spec.get("origin", [0, 0])
    entries = []
    with Image.new("RGB", (width, height), "white") as image:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=spec.get("font_size", 26))
        for word in spec["words"]:
            left, top, right, bottom = draw.textbbox((x, y), word, font=font)
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise BenchmarkError(f"words_image word {word!r} does not fit the image")
            draw.text((x, y), word, font=font, fill="black")
            box = [
                left * 1000 // width,
                top * 1000 // height,
                right * 1000 // width,
                bottom * 1000 // height,
            ]
            entries.append([word, box])
            x = right + spec.get("gap", 14)
        path = target.with_suffix(".png")
        image.save(path)
    effects["ocr_words_json"] = json.dumps(entries)
    return path


def _write_video_frame(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    try:
        import av
    except ImportError as error:
        raise BenchmarkError("preparing a video frame input requires PyAV (the av package)") from error
    Image, _, _ = _pillow()
    with av.open(str(spec["source"])) as container:
        stream = container.streams.video[0]
        decoder = None
        if stream.codec_context.name == "av1":
            # As the family tests do: not every FFmpeg build has a native AV1 decoder.
            decoder = av.CodecContext.create("libdav1d", "r")
            decoder.extradata = stream.codec_context.extradata
        frames = (
            frame
            for packet in container.demux(stream)
            for frame in (decoder.decode(packet) if decoder is not None else packet.decode())
        )
        for position, frame in enumerate(frames):
            if position == spec["index"]:
                path = target.with_suffix(".png")
                Image.fromarray(frame.to_ndarray(format="rgb24")).save(path)
                return path
    raise BenchmarkError(f"video {spec['source']} has no frame {spec['index']}")


def _read_wav(path: Path):
    import numpy as np

    if path.suffix.lower() != ".wav":
        # A compressed clip (FLAC, as some E2E tests keep): decode it when soundfile is present.
        try:
            import soundfile
        except ImportError as error:
            raise BenchmarkError(f"audio controls need a WAV file or soundfile to decode {path}") from error
        samples, rate = soundfile.read(str(path), dtype="float64", always_2d=True)
        return samples.mean(axis=1), rate
    with wave.open(str(path)) as handle:
        if handle.getsampwidth() != 2:
            raise BenchmarkError(f"audio controls need 16-bit PCM WAV: {path}")
        channels, rate = handle.getnchannels(), handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    mono = samples.reshape(-1, channels).astype(np.float64).mean(axis=1) / 32768
    return mono, rate


def _write_audio(spec: Mapping[str, Any], target: Path, effects: dict[str, Any]) -> Path:
    import numpy as np

    pieces, rate = [], None
    for index, source in enumerate(spec["sources"]):
        samples, source_rate = _read_wav(Path(source))
        if rate is None:
            rate = source_rate
        elif source_rate != rate:
            raise BenchmarkError("joined audio clips must share one sample rate")
        if index:
            pieces.append(np.zeros(round(spec["join_silence_s"] * rate)))
        pieces.append(samples)
    audio = np.concatenate(pieces)
    output_rate = spec.get("sample_rate", rate)
    offset = spec.get("offset_s", 0)
    count = spec.get("num_samples")
    if count is None:
        count = max(0, math.floor((len(audio) / rate - offset) * output_rate))
    if output_rate != rate or offset:
        # Linear interpolation at the output sample times; past the end is silence.
        positions = (offset + np.arange(count, dtype=np.float64) / output_rate) * rate
        audio = np.interp(positions, np.arange(len(audio)), audio, right=0.0)
    else:
        audio = np.pad(audio[:count], (0, max(0, count - len(audio))))
    if not len(audio):
        raise BenchmarkError("prepared audio has no samples")
    repeat = spec.get("repeat", 1)
    if repeat > 1:
        pause = np.zeros(round(spec["join_silence_s"] * output_rate))
        audio = np.concatenate([np.concatenate([audio, pause])] * (repeat - 1) + [audio])
    path = target.with_suffix(".wav")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(output_rate)
        handle.writeframes(np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return path


_WRITERS = {
    "tensor": _write_tensor,
    "json": _write_json,
    "noise_image": _write_noise_image,
    "words_image": _write_words_image,
    "image": _write_image,
    "audio": _write_audio,
    "video_frame": _write_video_frame,
}
