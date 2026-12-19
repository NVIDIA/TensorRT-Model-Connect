# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native host pipeline against the release's own runner, without a GPU.

For every manifest record and a set of edge-case records, the native probe must produce the
release's token ids for every pass, its usage count and readout ids, and every image crop's
normalized patches bit for bit.
"""

import json
from pathlib import Path
import struct
import subprocess
import zlib

import numpy as np
import pytest

from families.d1.tests.media import stage_record
from families.d1.tests.reference import capture

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/d1-3b.json").read_text())

STATE = {"ticket": {"id": 1042, "amount": 12.5, "big": 1e16, "small": 0.0001, "tiny": 1.5e-07,
                    "negative": -0.0, "flags": [True, False, None], "empty": {}, "list": [],
                    "text": "Line one\nLine two \"quoted\" \\ tab\t end é中 \U0001F600",
                    "control": "\u0000\u0001\u001f"}, "count": 3, "huge": 18446744073709551615}
EDGE_RECORDS = {
    "native-letters": {"state": "  spaces around  \n", "questions": {"pick": {
        "type": "choice", "instructions": "Pick one.", "criteria": {"a": "first", "b": None, "c": ""}}}},
    "escaped-nul": {"state": "before\u0000after", "questions": {"ok": {"type": "noul", "instructions": "Ok?"}}},
    "many-options": {"state": STATE, "questions": {
        "many": {"instructions": "Which number?", "criteria": {f"n_{i}": None for i in range(30)}},
        "partial": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "It blocks work"}},
        "ten": {"type": "score", "instructions": "Rate it.", "criteria": [f"level {i}" for i in range(10)]},
        "letters": {"type": "choice", "instructions": "Which script?", "criteria": {"中": "Han", "é": "Latin"}}}},
    "number-state": {"state": 42.0, "questions": {"refund": {"type": "noul", "instructions": "Refund?"}}},
    "two-pictures": {"state": "two pictures", "images": ["shapes.png", "tiles.png"], "questions": {
        "count": {"type": "choice", "instructions": "How many pictures?", "criteria": {"one": None, "two": None}}}},
}


@pytest.fixture(scope="session", autouse=True)
def _d1_selected(request):
    """Runs without an E2E selection (as CI runs it); follows an explicit one like test_e2e.py.

    Session scope and autouse put this check before the checkpoint and the probe are resolved."""
    from families.d1.tests.test_e2e import _collected_cases, _selected_cases, _selection

    models, testcases = _selection(request.config)
    if (models or testcases) and not _selected_cases(models, testcases, _collected_cases(request.session.items)):
        pytest.skip("no d1 case is selected")


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def runtime_json(tmp_path_factory):
    from families.d1.contract import checkpoint_settings, runtime_config

    checkpoint = _checkpoint()
    text, vision, image, _, image_token = checkpoint_settings(checkpoint)
    path = tmp_path_factory.mktemp("d1-runtime") / "runtime.json"
    path.write_text(json.dumps(runtime_config(text, vision, image, image_token, MANIFEST["max_sequence_length"])))
    return checkpoint, path


def _records(tmp_path):
    for case in MANIFEST["testcases"]:
        yield case["name"], stage_record(ROOT / case["inputs"]["document_path"], tmp_path / case["name"])
    for name, record in EDGE_RECORDS.items():
        source = tmp_path / f"{name}-source" / f"{name}.json"
        source.parent.mkdir()
        source.write_text(json.dumps(record, ensure_ascii=False))
        yield name, stage_record(source, tmp_path / name)


def test_host_pipeline_matches_the_reference(runtime_json, d1_record_probe, tmp_path):
    """Compare native C++ host pipeline against upstream AutoTokenizer + Lfm2VlProcessor (trust_remote_code=False)."""
    checkpoint, runtime = runtime_json
    image_token_id = json.loads(runtime.read_text())["image_token_id"]
    checked = 0
    for name, record in _records(tmp_path):
        expected = capture(checkpoint, record)
        prefix = record.parent / "crop"
        completed = subprocess.run(
            [str(d1_record_probe), "plan", str(runtime), str(checkpoint / "tokenizer.json"), str(record), str(prefix)],
            capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr or completed.stdout
        native = json.loads(completed.stdout)
        assert native["input_tokens"] == expected["input_tokens"], name
        assert [p["ids"] for p in native["passes"]] == expected["chains"], name
        expected_positions = [i for i, tok in enumerate(expected["chains"][0]) if tok == image_token_id]
        assert native["image_positions"] == expected_positions, name
        assert [q["readout"] for q in native["questions"]] == expected["readout"], name
        assert [tuple(c) for c in native["crops"]] == [shape for shape, _ in expected["crops"]], name
        for index, (shape, pixels) in enumerate(expected["crops"]):
            actual = np.fromfile(f"{prefix}{index}.f32", dtype=np.float32).reshape(shape[0] * shape[1], -1)
            assert actual.shape == pixels.shape and np.array_equal(actual, pixels), (name, index)
        checked += 1
    assert checked == len(MANIFEST["testcases"]) + len(EDGE_RECORDS)


def _plan(probe, runtime, checkpoint, record):
    return subprocess.run(
        [str(probe), "plan", str(runtime), str(checkpoint / "tokenizer.json"), str(record)],
        capture_output=True, text=True)


@pytest.mark.parametrize(("change", "message"), [
    (lambda config: config["text"].update(rope_theta=1e-100), "rope_theta"),
    (lambda config: config["text"].update(rope_theta=1e300), "rope_theta"),
    (lambda config: config["image"]["grids"][0].__setitem__(0, (1 << 32) + 1), "grids"),
    (lambda config: config["image"]["grids"][0].__setitem__(0, (1 << 63) + 1), "grids"),
    (lambda config: config["image"].update(grids=[[1, 2], [1, 2]]), "grids"),
])
def test_runtime_refuses_unsafe_configuration(runtime_json, d1_record_probe, tmp_path, change, message):
    checkpoint, runtime = runtime_json
    config = json.loads(runtime.read_text())
    change(config)
    changed = tmp_path / "runtime.json"
    changed.write_text(json.dumps(config))
    record = stage_record(ROOT / "fixtures/card-triage.json", tmp_path / "record")
    result = _plan(d1_record_probe, changed, checkpoint, record)
    assert result.returncode != 0 and message in result.stderr, result.stderr


def test_prompt_budget_is_exact(runtime_json, d1_record_probe, tmp_path):
    checkpoint, runtime = runtime_json
    record = stage_record(ROOT / "fixtures/long-state.json", tmp_path / "record")
    plan = json.loads(_plan(d1_record_probe, runtime, checkpoint, record).stdout)
    longest = max(len(p["ids"]) for p in plan["passes"])
    config = json.loads(runtime.read_text())
    for capacity, accepted in ((longest, True), (longest - 1, False)):
        config["max_sequence_length"] = capacity
        changed = tmp_path / f"runtime-{capacity}.json"
        changed.write_text(json.dumps(config))
        result = _plan(d1_record_probe, changed, checkpoint, record)
        assert (result.returncode == 0) == accepted, result.stderr
        if not accepted:
            assert f"sequence capacity of {capacity} tokens" in result.stderr


def test_an_image_whose_crop_exceeds_the_patch_budget_is_refused(runtime_json, d1_record_probe, tmp_path):
    from PIL import Image

    checkpoint, runtime = runtime_json
    Image.new("RGB", (1048576, 1), (128, 64, 32)).save(tmp_path / "strip.png")
    record = tmp_path / "strip.json"
    record.write_text(json.dumps({"state": None, "images": ["strip.png"],
                                  "questions": {"q": {"type": "noul", "instructions": "Is it red?"}}}))
    result = _plan(d1_record_probe, runtime, checkpoint, record)
    assert result.returncode != 0 and "32 x 524288 pixels exceeds the vision tower's patch budget" in result.stderr


@pytest.mark.parametrize("extra", [0, 1])
def test_images_beyond_the_capacity_are_refused_before_they_are_prepared(runtime_json, d1_record_probe, tmp_path,
                                                                          extra):
    from PIL import Image

    checkpoint, runtime = runtime_json
    capacity = json.loads(runtime.read_text())["max_sequence_length"]
    # A 16 x 16 picture is resized up to the processor's minimum of 64 image tokens, plus its start and end
    # markers: as many as fit in the capacity leave no room for the text, one more cannot fit at all.
    Image.new("RGB", (16, 16), (200, 30, 30)).save(tmp_path / "dot.png")
    record = tmp_path / "dots.json"
    record.write_text(json.dumps({"state": "dots", "images": ["dot.png"] * (capacity // 66 + extra),
                                  "questions": {"q": {"type": "noul", "instructions": "Red?"}}}))
    result = _plan(d1_record_probe, runtime, checkpoint, record)
    assert result.returncode != 0, result.stdout[:200]
    images = f"the request's images need more tokens than the bundle's sequence capacity of {capacity} tokens"
    prompt = f"a question's prompt exceeds the bundle's sequence capacity of {capacity} tokens"
    assert (images if extra else prompt) in result.stderr, result.stderr


def test_repeated_keys_in_the_bundle_json_are_refused(runtime_json, d1_record_probe, tmp_path):
    checkpoint, runtime = runtime_json
    record = stage_record(ROOT / "fixtures/card-triage.json", tmp_path / "record")
    # The parsed object would keep only the later value, so the earlier one must not pass unseen.
    repeated = tmp_path / "runtime.json"
    repeated.write_text('{"max_sequence_length": 256, ' + runtime.read_text().lstrip()[1:])
    result = _plan(d1_record_probe, repeated, checkpoint, record)
    assert result.returncode != 0 and 'invalid runtime.json: duplicate key "max_sequence_length"' in result.stderr, \
        result.stderr
    tokenizer = tmp_path / "tokenizer" / "tokenizer.json"
    tokenizer.parent.mkdir()
    original = (checkpoint / "tokenizer.json").read_text(encoding="utf-8")
    tokenizer.write_text('{"truncation": null, ' + original.lstrip()[1:], encoding="utf-8")
    result = _plan(d1_record_probe, runtime, tokenizer.parent, record)
    assert result.returncode != 0 and 'invalid tokenizer.json: duplicate key "truncation"' in result.stderr, \
        result.stderr


def _header_only_png(path, height, width):
    """A PNG whose header (size) is readable but whose pixel data is not."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"\x00\x00\x00\x00"))


@pytest.mark.parametrize("extra", [0, 1])
def test_the_cli_reader_checks_image_sizes_before_decoding(runtime_json, d1_record_probe, tmp_path, extra):
    _, runtime = runtime_json
    capacity = json.loads(runtime.read_text())["max_sequence_length"]
    _header_only_png(tmp_path / "header.png", 16, 16)
    record = tmp_path / "header.json"
    record.write_text(json.dumps({"state": "s", "images": ["header.png"] * (capacity // 66 + extra),
                                  "questions": {"q": {"type": "noul", "instructions": "Red?"}}}))
    result = subprocess.run([str(d1_record_probe), "read", str(runtime), str(record)], capture_output=True, text=True)
    assert result.returncode != 0, result.stdout[:200]
    # Within the capacity the sizes pass and decoding fails; beyond it the sizes alone refuse the record.
    budget = f"the request's images need more tokens than the bundle's sequence capacity of {capacity} tokens"
    assert (budget if extra else "cannot decode d1 image (PNG or JPEG)") in result.stderr, result.stderr


def test_a_huge_text_is_refused_before_it_is_tokenized(runtime_json, d1_record_probe, tmp_path):
    import time

    checkpoint, runtime = runtime_json
    questions = {"q": {"type": "noul", "instructions": "Is it short?"}}

    def plan(state):
        record = tmp_path / f"state-{len(state)}.json"
        record.write_text(json.dumps({"state": state, "questions": questions}))
        start = time.monotonic()
        result = _plan(d1_record_probe, runtime, checkpoint, record)
        return time.monotonic() - start, result

    baseline, short = plan("a short state")
    assert short.returncode == 0, short.stderr
    elapsed, huge = plan("a" * 8_000_000)
    assert huge.returncode != 0 and "sequence capacity" in huge.stderr, huge.stderr
    # Refused from the text's length before scanning or BPE-merging the eight million bytes.
    assert elapsed < baseline + 2.0, (elapsed, baseline)


def test_raw_nul_after_json_is_refused(runtime_json, d1_record_probe, tmp_path):
    checkpoint, runtime = runtime_json
    record = stage_record(ROOT / "fixtures/card-triage.json", tmp_path / "record")
    trailing = b"\x00trailing"

    bad_record = tmp_path / "bad_record.json"
    bad_record.write_bytes(record.read_bytes() + trailing)
    for args in (
        [str(d1_record_probe), "plan", str(runtime), str(checkpoint / "tokenizer.json"), str(bad_record)],
        [str(d1_record_probe), "read", str(runtime), str(bad_record)],
    ):
        res = subprocess.run(args, capture_output=True, text=True)
        assert res.returncode != 0 and "raw NUL byte" in res.stderr, res.stderr

    bad_runtime = tmp_path / "bad_runtime.json"
    bad_runtime.write_bytes(runtime.read_bytes() + trailing)
    res = _plan(d1_record_probe, bad_runtime, checkpoint, record)
    assert res.returncode != 0 and "raw NUL byte" in res.stderr, res.stderr

    bad_tok_dir = tmp_path / "bad_tok"
    bad_tok_dir.mkdir()
    bad_tok = bad_tok_dir / "tokenizer.json"
    bad_tok.write_bytes((checkpoint / "tokenizer.json").read_bytes() + trailing)
    res = _plan(d1_record_probe, runtime, bad_tok_dir, record)
    assert res.returncode != 0 and "raw NUL byte" in res.stderr, res.stderr
    texts = tmp_path / "texts.json"
    texts.write_text('["hello"]')
    res = subprocess.run([str(d1_record_probe), "tokenize", str(bad_tok), str(texts)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "raw NUL byte" in res.stderr, res.stderr


def test_deep_nesting_and_rendered_state_budget_are_enforced(runtime_json, d1_record_probe, tmp_path):
    checkpoint, runtime = runtime_json
    questions = {"q": {"type": "noul", "instructions": "Ok?"}}

    # 65 nested arrays exceed kMaxJsonDepth = 64 during SAX validation before DOM construction.
    deep_state = "[" * 65 + "0" + "]" * 65
    deep_record = tmp_path / "deep.json"
    deep_record.write_text(f'{{"state": {deep_state}, "questions": {json.dumps(questions)}}}')
    res = _plan(d1_record_probe, runtime, checkpoint, deep_record)
    assert res.returncode != 0 and "nesting exceeds" in res.stderr, res.stderr

    # Test python_json's bounded renderer directly at its exact byte length and one byte below.
    sample = tmp_path / "sample.json"
    sample_state = {"nested": [1, 2, {"key": "value"}]}
    sample.write_text(json.dumps({"state": sample_state, "questions": questions}))
    rendered = json.dumps(sample_state, ensure_ascii=False, indent=2)
    ok = subprocess.run([str(d1_record_probe), "render", str(len(rendered)), str(sample)],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.rstrip("\n") == rendered, ok.stderr
    too_small = subprocess.run([str(d1_record_probe), "render", str(len(rendered) - 1), str(sample)],
                               capture_output=True, text=True)
    assert too_small.returncode != 0 and "rendered state exceeds" in too_small.stderr, too_small.stderr

    # Test suffix_text's bounded rendering directly at its exact byte length and one byte below,
    # and verify excess choice options (> 128) are rejected.
    choice_record = tmp_path / "choice.json"
    choice_record.write_text(json.dumps({
        "state": "s",
        "questions": {"q": {"type": "choice", "instructions": "Pick one.",
                            "criteria": {"a": "alpha", "b": "beta"}}},
    }))
    full_suffix = subprocess.run(
        [str(d1_record_probe), "suffix", str(runtime), str(checkpoint / "tokenizer.json"),
         str(choice_record), "4096"],
        capture_output=True, text=True,
    )
    assert full_suffix.returncode == 0, full_suffix.stderr
    exact_len = len(full_suffix.stdout) - 1  # strip trailing probe newline
    ok_suffix = subprocess.run(
        [str(d1_record_probe), "suffix", str(runtime), str(checkpoint / "tokenizer.json"),
         str(choice_record), str(exact_len)],
        capture_output=True, text=True,
    )
    assert ok_suffix.returncode == 0, ok_suffix.stderr
    short_suffix = subprocess.run(
        [str(d1_record_probe), "suffix", str(runtime), str(checkpoint / "tokenizer.json"),
         str(choice_record), str(exact_len - 1)],
        capture_output=True, text=True,
    )
    assert short_suffix.returncode != 0 and "byte budget" in short_suffix.stderr, short_suffix.stderr

    too_many = tmp_path / "too_many.json"
    too_many.write_text(json.dumps({
        "state": "s",
        "questions": {"q": {"type": "choice", "instructions": "Pick",
                            "criteria": {f"k{i}": None for i in range(129)}}},
    }))
    res = _plan(d1_record_probe, runtime, checkpoint, too_many)
    assert res.returncode != 0 and "more than 128 options" in res.stderr, res.stderr

    wide = tmp_path / "wide.json"
    wide.write_text(json.dumps({
        "state": {f"k{i}": i for i in range(4097)},
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }))
    res = _plan(d1_record_probe, runtime, checkpoint, wide)
    assert res.returncode != 0 and "4096 keys" in res.stderr, res.stderr


def test_tokenizer_enforces_limit_inside_encode_piece(runtime_json, d1_record_probe, tmp_path):
    checkpoint, _ = runtime_json
    # A single pre-token piece whose byte count passes the longest_token_bytes precheck yet whose
    # BPE output exceeds the limit by 1 token.
    piece = "Z" * 17 + "Q" * 17
    texts = tmp_path / "piece.json"
    texts.write_text(json.dumps([piece]))
    full = subprocess.run(
        [str(d1_record_probe), "tokenize", str(checkpoint / "tokenizer.json"), str(texts)],
        capture_output=True, text=True,
    )
    assert full.returncode == 0, full.stderr
    count = len(json.loads(full.stdout)[0])
    assert count >= 2
    exact = subprocess.run(
        [str(d1_record_probe), "tokenize", str(checkpoint / "tokenizer.json"), str(texts), str(count)],
        capture_output=True, text=True,
    )
    assert exact.returncode == 0, exact.stderr
    short = subprocess.run(
        [str(d1_record_probe), "tokenize", str(checkpoint / "tokenizer.json"), str(texts), str(count - 1)],
        capture_output=True, text=True,
    )
    assert short.returncode != 0 and "more tokens than allowed" in short.stderr, short.stderr


def test_16bit_grayscale_png_matches_pillow_reference(runtime_json, d1_record_probe, tmp_path):
    from PIL import Image

    checkpoint, runtime = runtime_json
    arr = np.tile(np.array([0, 1, 127, 255, 256, 512, 4096, 65535], dtype=np.uint16), (16, 2))
    Image.fromarray(arr).save(tmp_path / "gray16.png", format="PNG")
    record = tmp_path / "gray16.json"
    record.write_text(json.dumps({
        "state": "16-bit gray",
        "images": ["gray16.png"],
        "questions": {"ok": {"type": "noul", "instructions": "Bright?"}},
    }))
    expected = capture(checkpoint, record)
    prefix = tmp_path / "crop"
    completed = subprocess.run(
        [str(d1_record_probe), "plan", str(runtime), str(checkpoint / "tokenizer.json"),
         str(record), str(prefix)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    native = json.loads(completed.stdout)
    assert [tuple(c) for c in native["crops"]] == [shape for shape, _ in expected["crops"]]
    for index, (shape, pixels) in enumerate(expected["crops"]):
        actual = np.fromfile(f"{prefix}{index}.f32", dtype=np.float32).reshape(shape[0] * shape[1], -1)
        assert actual.shape == pixels.shape and np.array_equal(actual, pixels), index


@pytest.mark.parametrize(("count", "expect_budget"), [(2, False), (3, True)])
def test_the_cli_reader_enforces_a_cumulative_decoded_byte_budget(runtime_json, d1_record_probe, tmp_path,
                                                                  count, expect_budget):
    _, runtime = runtime_json
    # Each 4096 x 4096 RGB float image needs 192 MiB: 2 fit in 512 MiB (and fail decoding the
    # header-only PNG), while 3 need 576 MiB (still well under the 8192-token budget) and are
    # refused from headers before allocating pixel buffers.
    _header_only_png(tmp_path / "big.png", 4096, 4096)
    record = tmp_path / f"big-{count}.json"
    record.write_text(json.dumps({"state": "s", "images": ["big.png"] * count,
                                  "questions": {"q": {"type": "noul", "instructions": "Big?"}}}))
    result = subprocess.run([str(d1_record_probe), "read", str(runtime), str(record)],
                            capture_output=True, text=True)
    assert result.returncode != 0, result.stdout[:200]
    expected = "decoded-byte budget" if expect_budget else "cannot decode d1 image (PNG or JPEG)"
    assert expected in result.stderr, result.stderr


def test_native_tokenizer_refuses_mixed_merge_rules_and_incomplete_padding(runtime_json, d1_record_probe, tmp_path):
    checkpoint, _ = runtime_json
    tok = json.loads((checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    assert len(tok["model"]["merges"]) >= 2
    first = tok["model"]["merges"][0]
    tok["model"]["merges"][0] = f"{first[0]} {first[1]}" if isinstance(first, list) else first.split(" ")
    mixed = tmp_path / "mixed_tokenizer.json"
    mixed.write_text(json.dumps(tok), encoding="utf-8")
    texts = tmp_path / "texts.json"
    texts.write_text('["hello"]')
    res = subprocess.run([str(d1_record_probe), "tokenize", str(mixed), str(texts)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "mix string and array" in res.stderr, res.stderr

    bad_pad = json.loads((checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    del bad_pad["padding"]["direction"]
    bad_pad_path = tmp_path / "bad_pad_tokenizer.json"
    bad_pad_path.write_text(json.dumps(bad_pad), encoding="utf-8")
    res = subprocess.run([str(d1_record_probe), "tokenize", str(bad_pad_path), str(texts)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "padding" in res.stderr, res.stderr

    for name, mutate, match in [
        ("u32_pad_id", lambda t: t["padding"].update(pad_id=1 << 32), "padding"),
        ("bad_pre_bl", lambda t: t["pre_tokenizer"]["pretokenizers"][1].update(trim_offsets="yes"), "ByteLevel"),
        ("bad_post_bl", lambda t: t["post_processor"].update(trim_offsets=1), "post_processor"),
    ]:
        bad = json.loads((checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
        mutate(bad)
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        res = subprocess.run([str(d1_record_probe), "tokenize", str(p), str(texts)],
                             capture_output=True, text=True)
        assert res.returncode != 0 and match in res.stderr, res.stderr


def test_16bit_grayscale_png_with_trns_matches_pillow_and_png_idat_bomb_is_rejected(
    runtime_json, d1_record_probe, tmp_path
):
    import struct
    import zlib

    checkpoint, runtime = runtime_json

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    # 16-bit grayscale PNG with a tRNS transparency key: Pillow opens it as I;16 and clamps to [0, 255].
    values = [0, 1, 127, 255, 256, 512, 4096, 65535] * 2
    w, h = len(values), 16
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)
    row = b"\x00" + b"".join(struct.pack(">H", v) for v in values)
    trns_png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"tRNS", struct.pack(">H", 127))
        + chunk(b"IDAT", zlib.compress(row * h))
        + chunk(b"IEND", b"")
    )
    (tmp_path / "gray16_trns.png").write_bytes(trns_png)
    record = tmp_path / "gray16_trns.json"
    record.write_text(json.dumps({
        "state": "16-bit gray with tRNS",
        "images": ["gray16_trns.png"],
        "questions": {"ok": {"type": "noul", "instructions": "Bright?"}},
    }))
    expected = capture(checkpoint, record)
    prefix = tmp_path / "trns_crop"
    completed = subprocess.run(
        [str(d1_record_probe), "plan", str(runtime), str(checkpoint / "tokenizer.json"),
         str(record), str(prefix)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    native = json.loads(completed.stdout)
    assert [tuple(c) for c in native["crops"]] == [shape for shape, _ in expected["crops"]]
    for index, (shape, pixels) in enumerate(expected["crops"]):
        actual = np.fromfile(f"{prefix}{index}.f32", dtype=np.float32).reshape(shape[0] * shape[1], -1)
        assert actual.shape == pixels.shape and np.array_equal(actual, pixels), index

    # 1x1 RGB PNG whose IDAT inflates to 2 MiB (declared scanline size is only 4 bytes).
    bomb = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00" * (2 << 20)))
        + chunk(b"IEND", b"")
    )
    (tmp_path / "bomb.png").write_bytes(bomb)
    bomb_record = tmp_path / "bomb.json"
    bomb_record.write_text(json.dumps({
        "state": "bomb", "images": ["bomb.png"],
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }))
    res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(bomb_record)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "IDAT exceeds" in res.stderr, res.stderr


def test_runtime_rejects_subset_and_reordered_grids_and_added_token_at_exact_limit(
    runtime_json, d1_record_probe, tmp_path
):
    checkpoint, runtime = runtime_json
    base = json.loads(runtime.read_text())
    record = tmp_path / "ok.json"
    record.write_text(json.dumps({"state": "s", "questions": {"q": {"type": "noul", "instructions": "Ok?"}}}))

    for name, grids in [
        ("subset", base["image"]["grids"][:-1]),
        ("reordered", [base["image"]["grids"][1], base["image"]["grids"][0], *base["image"]["grids"][2:]]),
    ]:
        bad = json.loads(runtime.read_text())
        bad["image"]["grids"] = grids
        bad_rt = tmp_path / f"rt_{name}.json"
        bad_rt.write_text(json.dumps(bad))
        res = _plan(d1_record_probe, bad_rt, checkpoint, record)
        assert res.returncode != 0 and "grids" in res.stderr, res.stderr

    # Added token immediately after an exactly full plain prefix must be rejected at capacity.
    prefix_text = tmp_path / "added_limit.json"
    prefix_text.write_text(json.dumps(["hello<|im_end|>"]))
    full = subprocess.run(
        [str(d1_record_probe), "tokenize", str(checkpoint / "tokenizer.json"), str(prefix_text)],
        capture_output=True, text=True,
    )
    assert full.returncode == 0, full.stderr
    n = len(json.loads(full.stdout)[0])
    assert n >= 2
    exact_minus_one = subprocess.run(
        [str(d1_record_probe), "tokenize", str(checkpoint / "tokenizer.json"), str(prefix_text), str(n - 1)],
        capture_output=True, text=True,
    )
    assert exact_minus_one.returncode != 0 and "more tokens than allowed" in exact_minus_one.stderr, (
        exact_minus_one.stderr
    )


def test_oversized_record_document_is_rejected_before_parsing(runtime_json, d1_record_probe, tmp_path):
    _, runtime = runtime_json
    big = tmp_path / "oversized_record.json"
    # 32 MiB + 1 byte of spaces: rejected by read_bounded_document before JSON parsing.
    with open(big, "wb") as f:
        f.seek(32 << 20)
        f.write(b" ")
    res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(big)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "document limit" in res.stderr, res.stderr


def test_record_image_paths_cannot_escape_record_directory(runtime_json, d1_record_probe, tmp_path):
    from PIL import Image

    from families.d1.tests import reference

    _, runtime = runtime_json
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(outside)
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "escape.png").symlink_to(outside)
    (rec_dir / "subdir").mkdir()

    for label, image_ref, expected_err in (
        ("absolute", str(outside), "must be relative to the record directory"),
        ("parent", "../outside.png", "must stay inside the record directory"),
        ("symlink_escape", "escape.png", "cannot open d1 image inside record directory"),
        ("directory", "subdir", "must refer to a regular file inside the record directory"),
    ):
        rec = rec_dir / f"{label}.json"
        rec.write_text(json.dumps({
            "state": label, "images": [image_ref],
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
        }))
        res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(rec)],
                             capture_output=True, text=True)
        assert res.returncode != 0 and expected_err in res.stderr, (label, res.stdout, res.stderr)
        with pytest.raises((OSError, ValueError)):
            reference.read_record(rec)

    outside_rec = tmp_path / "outside_record.json"
    outside_rec.write_text(json.dumps({
        "state": "outside",
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }))
    symlink_rec = rec_dir / "linked_record.json"
    symlink_rec.symlink_to(outside_rec)
    res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(symlink_rec)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "cannot read d1 record" in res.stderr, ("symlink_record", res.stdout, res.stderr)
    with pytest.raises((OSError, ValueError)):
        reference.read_record(symlink_rec)

    # A PNG carrying an Apple CgBI chunk (which triggers raw DEFLATE in stb_image) is rejected.
    def _png_chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    cgbi_png = rec_dir / "cgbi.png"
    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + b"\x00" * 12 for _ in range(4))
    cgbi_png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"CgBI", b"\x00\x00\x00\x00")
        + _png_chunk(b"IDAT", zlib.compress(raw_scanlines))
        + _png_chunk(b"IEND", b"")
    )
    cgbi_rec = rec_dir / "cgbi.json"
    cgbi_rec.write_text(json.dumps({
        "state": "cgbi", "images": ["cgbi.png"],
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }))
    res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(cgbi_rec)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "CgBI" in res.stderr, (res.stdout, res.stderr)

    # An oversized image list is rejected before opening any referenced image paths.
    many_rec = rec_dir / "many.json"
    many_rec.write_text(json.dumps({
        "state": "many", "images": ["nonexistent.png"] * 600,
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }))
    res = subprocess.run([str(d1_record_probe), "read", str(runtime), str(many_rec)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "512" in res.stderr, (res.stdout, res.stderr)


def test_plugin_contract_on_cpu(runtime_json, d1_plugin_test, tmp_path):
    from tensorrt_model_connect.bundle_writer import BundleWriter

    checkpoint, runtime_path = runtime_json
    cfg = json.loads(runtime_path.read_text())
    # Keep host tables tiny so the synthetic CPU test bundle builds in milliseconds; keep
    # hidden_size != 64 so a transposed 64-token vision output shape is distinct.
    cfg["text"]["hidden_size"] = 32
    cfg["text"]["num_attention_heads"] = 2
    cfg["vision"]["hidden_size"] = 16
    cfg["vision"]["position_side"] = 2
    vocab_size = cfg["text"]["vocab_size"]

    def write_bundle(path, emb_len, pos_len):
        writer = BundleWriter(path)
        writer.set_header(family="d1", task="structured_decision", backend="trt")
        writer.add_json("runtime.json", cfg)
        writer.add_bytes("tokenizer.json", (checkpoint / "tokenizer.json").read_bytes())
        writer.add_bytes("positions.bin", bytes(pos_len))
        writer.add_bytes("vision.plan", b"vision")
        writer.add_bytes("backbone.plan", b"backbone")
        writer.add_bytes("embedding.bin", bytes(emb_len))
        writer.finish()

    bundle = tmp_path / "synthetic.bundle"
    write_bundle(bundle, vocab_size * 32 * 2, 2 * 2 * 16 * 2)
    bad_emb = tmp_path / "bad_emb.bundle"
    write_bundle(bad_emb, vocab_size * 32 * 2 + 2, 2 * 2 * 16 * 2)
    res = subprocess.run([str(d1_plugin_test), str(bundle), str(bad_emb)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout
