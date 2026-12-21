# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.ace_step_1_5.model import (
    _DIT_CONFIG,
    _TEXT_CONFIG,
    _TEXT_DEFAULTS,
    _VAE_CONFIG,
    _validate_snapshot,
)
from families.ace_step_1_5.tests.test_support import FILES


@pytest.fixture
def snapshot(tmp_path):
    for name in FILES:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    for name, config in {
        "config.json": _DIT_CONFIG,
        "acestep-v15-turbo/config.json": _DIT_CONFIG,
        "Qwen3-Embedding-0.6B/config.json": _TEXT_CONFIG,
        "vae/config.json": _VAE_CONFIG,
    }.items():
        (tmp_path / name).write_text(json.dumps(config), encoding="utf-8")
    _validate_snapshot(tmp_path)
    return tmp_path


@pytest.mark.parametrize("malformed", ['"num_hidden_layers": true', '"num_hidden_layers": 32,'])
def test_dit_metadata_rejects_wrong_types_and_duplicates(snapshot, malformed):
    config_path = snapshot / "acestep-v15-turbo/config.json"
    contents = config_path.read_text(encoding="utf-8")
    if malformed.endswith(","):
        contents = "{" + malformed + contents[1:]
    else:
        contents = contents.replace('"num_hidden_layers": 24', malformed)
    config_path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="num_hidden_layers"):
        _validate_snapshot(snapshot)


@pytest.mark.parametrize(
    ("key", "unsupported"),
    [
        ("hidden_act", "gelu"),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
        ("use_sliding_window", True),
        ("max_window_layers", 27),
        ("layer_types", ["sliding_attention"] * 28),
    ],
)
def test_text_settings_accept_reference_defaults_only(snapshot, key, unsupported):
    path = snapshot / "Qwen3-Embedding-0.6B/config.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    _validate_snapshot(snapshot)
    path.write_text(json.dumps(dict(baseline, **{key: _TEXT_DEFAULTS[key]})), encoding="utf-8")
    _validate_snapshot(snapshot)
    path.write_text(json.dumps(dict(baseline, **{key: unsupported})), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        _validate_snapshot(snapshot)


def test_text_and_dit_reject_scaled_rope_parameters(snapshot):
    for rel in ("Qwen3-Embedding-0.6B/config.json", "acestep-v15-turbo/config.json"):
        path = snapshot / rel
        config = json.loads(path.read_text(encoding="utf-8"))
        for rope in (None, {"rope_type": "default", "rope_theta": 1000000}):
            path.write_text(json.dumps(dict(config, rope_parameters=rope)), encoding="utf-8")
            _validate_snapshot(snapshot)
        for rope in (
            {"rope_type": "yarn", "rope_theta": 1000000, "factor": 2.0},
            {"rope_type": "default", "rope_theta": 10000},
        ):
            path.write_text(json.dumps(dict(config, rope_parameters=rope)), encoding="utf-8")
            with pytest.raises(ValueError, match="rope_parameters"):
                _validate_snapshot(snapshot)
        path.write_text(json.dumps(config), encoding="utf-8")

    vae_path = snapshot / "vae/config.json"
    vae_cfg = json.loads(vae_path.read_text(encoding="utf-8"))
    for key, bad in (
        ("downsampling_ratios", [2.0, 4, 4, 6, 10]),
        ("channel_multiples", [1, True, 4, 8, 16]),
    ):
        vae_path.write_text(json.dumps(dict(vae_cfg, **{key: bad})), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            _validate_snapshot(snapshot)
    vae_path.write_text(json.dumps(vae_cfg), encoding="utf-8")


def test_tokenizer_helper_uses_native_directory(monkeypatch, tmp_path):
    from families.ace_step_1_5.tests.test_e2e import _tokenizer_helper

    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(tmp_path / "build"))
    assert _tokenizer_helper() == tmp_path / "build/test_ace_step_1_5_tokenizer"
    monkeypatch.delenv("TRTMC_NATIVE_BUILD_DIR")
    assert _tokenizer_helper() == tmp_path / "runtime/test_ace_step_1_5_tokenizer"


def _added_token(content: str, token_id: int, *, special: bool = False):
    return {
        "id": token_id,
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": special,
    }


def _byte_level():
    return {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }


def _tokenizer_fixture(eos_id: int = 257):
    from families.ace_step_1_5.tokenizer_layout import _SPLIT

    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    symbols = sorted(
        {chr(value) for value in visible} | {chr(256 + i) for i in range(256 - len(visible))}
    )
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": {"type": "NFC"},
        "decoder": _byte_level(),
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _SPLIT},
                    "behavior": "Isolated",
                    "invert": False,
                },
                _byte_level(),
            ],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                _byte_level(),
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    ],
                    "pair": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"Sequence": {"id": "B", "type_id": 0}},
                        {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    ],
                    "special_tokens": {
                        "<|endoftext|>": {
                            "id": "<|endoftext|>",
                            "ids": [eos_id],
                            "tokens": ["<|endoftext|>"],
                        }
                    },
                },
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {symbol: i for i, symbol in enumerate(symbols)},
            "merges": [],
        },
        "added_tokens": [
            _added_token("<test>", 256),
            _added_token("<|endoftext|>", eos_id, special=True),
        ],
    }


def test_tokenizer_rejects_invalid_layout_and_duplicate_records():
    from families.ace_step_1_5.tokenizer_layout import validate_layout

    layout = _tokenizer_fixture()
    token, eos = layout["added_tokens"]
    validate_layout(layout)
    with pytest.raises(ValueError, match="decoder"):
        validate_layout(dict(layout, decoder=None))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[dict(token, single_word=True), eos]))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[token, token, eos]))
    with pytest.raises(ValueError, match="added token"):
        validate_layout(dict(layout, added_tokens=[dict(token, id=257), eos]))
    with pytest.raises(ValueError, match="end-of-text"):
        validate_layout(dict(layout, added_tokens=[token, dict(eos, special=False)]))
    model = layout["model"]
    vocab_only_eos = dict(model["vocab"], **{"<test>": 256, "<|endoftext|>": 257})
    with pytest.raises(ValueError, match="end-of-text"):
        validate_layout(dict(layout, model=dict(model, vocab=vocab_only_eos), added_tokens=[token]))
    base_vocab = dict(model["vocab"], **{"<base>": 256})
    with pytest.raises(ValueError, match="added token"):
        validate_layout(
            dict(
                layout,
                model=dict(model, vocab=base_vocab),
                added_tokens=[_added_token("<base>", 257), eos],
            )
        )
    del base_vocab[next(iter(model["vocab"]))]
    with pytest.raises(ValueError, match="vocabulary IDs"):
        validate_layout(dict(layout, model=dict(model, vocab=base_vocab)))


def test_tokenizer_schema_mutations_match_reference_loader():
    from families.ace_step_1_5.tokenizer_layout import validate_layout

    tokenizers = pytest.importorskip("tokenizers")
    baseline = _tokenizer_fixture()
    validate_layout(baseline)
    tokenizers.Tokenizer.from_str(json.dumps(baseline))

    def mutate(fn):
        copy = json.loads(json.dumps(baseline))
        fn(copy)
        return copy

    mutations = (
        ("Split", lambda d: d["pre_tokenizer"]["pretokenizers"][0].pop("invert")),
        ("Split", lambda d: d["pre_tokenizer"]["pretokenizers"][0].__setitem__("invert", None)),
        (
            "template",
            lambda d: d["post_processor"]["processors"][1]["special_tokens"]["<|endoftext|>"].pop(
                "id"
            ),
        ),
        (
            "template",
            lambda d: d["post_processor"]["processors"][1]["special_tokens"]["<|endoftext|>"].pop(
                "tokens"
            ),
        ),
        ("Split", lambda d: d["pre_tokenizer"]["pretokenizers"][1].pop("trim_offsets")),
        ("decoder", lambda d: d["decoder"].pop("trim_offsets")),
        ("added token", lambda d: d["added_tokens"][0].pop("special")),
        ("added token", lambda d: d["added_tokens"][0].__setitem__("single_word", None)),
    )
    for pattern, mutator in mutations:
        mutated = mutate(mutator)
        with pytest.raises(ValueError, match=pattern):
            validate_layout(mutated)
        with pytest.raises(Exception):
            tokenizers.Tokenizer.from_str(json.dumps(mutated))


def test_weight_header_validation_rejects_narrowed_swiglu_and_wrong_dtype(tmp_path):
    import math
    import struct

    from families.ace_step_1_5.model import _MAX_HEADER_BYTES, validate_weight_headers

    def write_safetensors(path, specs):
        header = {}
        offset = 0
        for name, (dtype, shape) in specs.items():
            elem_bytes = 2 if dtype == "BF16" else 4
            end = offset + math.prod(shape) * elem_bytes
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
            offset = end
        raw_header = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"\x00" * offset)

    path = tmp_path / "weights.safetensors"
    expected = {
        "layers.0.mlp.gate_proj.weight": (3072, 1024),
        "layers.0.mlp.up_proj.weight": (3072, 1024),
        "layers.0.mlp.down_proj.weight": (1024, 3072),
    }
    good = {k: ("BF16", shape) for k, shape in expected.items()}
    write_safetensors(path, good)
    validate_weight_headers(path, expected)

    narrowed = {
        "layers.0.mlp.gate_proj.weight": ("BF16", (1536, 1024)),
        "layers.0.mlp.up_proj.weight": ("BF16", (1536, 1024)),
        "layers.0.mlp.down_proj.weight": ("BF16", (1024, 1536)),
    }
    write_safetensors(path, narrowed)
    with pytest.raises(ValueError, match="has shape"):
        validate_weight_headers(path, expected)

    bad_dtype = dict(good)
    bad_dtype["layers.0.mlp.gate_proj.weight"] = ("F32", (3072, 1024))
    write_safetensors(path, bad_dtype)
    with pytest.raises(ValueError, match="must be BF16"):
        validate_weight_headers(path, expected)

    missing = {k: v for k, v in good.items() if k != "layers.0.mlp.down_proj.weight"}
    write_safetensors(path, missing)
    with pytest.raises(ValueError, match="missing ACE-Step 1.5 checkpoint tensor"):
        validate_weight_headers(path, expected)

    oversized = tmp_path / "oversized.safetensors"
    with oversized.open("wb") as handle:
        handle.write(struct.pack("<Q", _MAX_HEADER_BYTES + 1))
        handle.truncate(8 + _MAX_HEADER_BYTES + 1)
    with pytest.raises(ValueError, match="header length"):
        validate_weight_headers(oversized, expected)

    # Boolean and float dimensions must fail strict integer shape validation.
    for bad_dim in (True, 1.0):
        tiny = tmp_path / "bad_dim.safetensors"
        hdr = json.dumps(
            {"w": {"dtype": "BF16", "shape": [bad_dim], "data_offsets": [0, 2]}}
        ).encode("utf-8")
        tiny.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x00")
        with pytest.raises(ValueError, match="has shape"):
            validate_weight_headers(tiny, {"w": (1,)})


def test_e2e_selector_and_per_channel_attenuation_controls(monkeypatch):
    import numpy as np

    from families.ace_step_1_5.tests.test_e2e import (
        _caption_token_differences,
        _compare_waveforms,
        _require_selected,
    )

    class _Cfg:
        def __init__(self, models=(), cases=()):
            self._opts = {
                "--e2e-model": list(models),
                "--e2e-testcase": list(cases),
                "--e2e-models-file": None,
            }

        def getoption(self, name, default=None):
            return self._opts.get(name, default)

    class _Item:
        def __init__(self, case_id: str, param=None):
            self.originalname = "test_e2e"
            params = {} if param is None else {"case_name": param}
            self.callspec = type("_CS", (), {"id": case_id, "params": params})()

    class _Req:
        def __init__(self, models=(), cases=(), items=()):
            self.config = _Cfg(models, cases)
            self.session = type(
                "_S",
                (),
                {
                    "items": [
                        item if isinstance(item, _Item) else _Item(item, item) for item in items
                    ]
                },
            )()

    monkeypatch.delenv("TRTMC_E2E", raising=False)
    both = ("acestep-1-5-turbo-jazz", "acestep-1-5-turbo-synthwave")
    for case in both:
        with pytest.raises(pytest.fail.Exception):
            _require_selected(
                case,
                _Req(
                    models=("acestep-1-5-turbo-jazz",),
                    cases=("acestep-1-5-turbo-synthwave",),
                    items=both,
                ),
            )
    # Deselected by -k synthwave while --e2e-model selects jazz must fail, not skip all.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            "acestep-1-5-turbo-synthwave",
            _Req(models=("acestep-1-5-turbo-jazz",), items=("acestep-1-5-turbo-synthwave",)),
        )
    # Unknown testcase must fail even if another family registers a display-only placeholder ID.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            "acestep-1-5-turbo-jazz",
            _Req(
                cases=("other-family-selection",),
                items=(*both, _Item("other-family-selection", param=None)),
            ),
        )
    # Display ID differing from concrete case_name must not match as a testcase name.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            "acestep-1-5-turbo-jazz",
            _Req(
                cases=("display-alias",),
                items=(*both, _Item("display-alias", param="real-case")),
            ),
        )
    # Explicit ACE-Step testcase with misspelled or unrelated model selector must fail, not skip.
    for case in both:
        with pytest.raises(pytest.fail.Exception):
            _require_selected(
                case,
                _Req(
                    models=("ace_step_1_5_typo",),
                    cases=("acestep-1-5-turbo-jazz",),
                    items=both,
                ),
            )
    # Valid ACE-Step testcase paired with an unknown testcase must fail instead of dropping the typo.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            "acestep-1-5-turbo-jazz",
            _Req(
                models=("ace_step_1_5",),
                cases=("acestep-1-5-turbo-jazz", "typo-case"),
                items=both,
            ),
        )
    # Selecting one case via --e2e-model while requesting both via --e2e-testcase must fail, not skip the excluded one.
    for case in both:
        with pytest.raises(pytest.fail.Exception):
            _require_selected(
                case,
                _Req(
                    models=("acestep-1-5-turbo-jazz",),
                    cases=both,
                    items=both,
                ),
            )
    # Valid mixed multi-family selection runs the matched ACE-Step case and skips the other.
    _require_selected(
        "acestep-1-5-turbo-jazz",
        _Req(
            models=("ace_step_1_5", "zamba2"),
            cases=("acestep-1-5-turbo-jazz", "zamba2-7b-instruct"),
            items=(*both, "zamba2-7b-instruct"),
        ),
    )
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            "acestep-1-5-turbo-synthwave",
            _Req(
                models=("ace_step_1_5", "zamba2"),
                cases=("acestep-1-5-turbo-jazz", "zamba2-7b-instruct"),
                items=(*both, "zamba2-7b-instruct"),
            ),
        )
    # Another family's model and testcase only must skip cleanly.
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            "acestep-1-5-turbo-jazz",
            _Req(
                models=("zamba2",),
                cases=("zamba2-7b-instruct",),
                items=(*both, "zamba2-7b-instruct"),
            ),
        )
    # Testcase owned by another collected family must skip cleanly.
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            "acestep-1-5-turbo-jazz",
            _Req(cases=("zamba2-7b-instruct",), items=(*both, "zamba2-7b-instruct")),
        )

    # Truncated mask, fractional/boolean types, or out-of-range prompt_length must fail.
    ref_ids = [10, 20, 151643]
    good_contract = {
        "prompt_length": 3,
        "prompt_ids": ref_ids + [151643] * 253,
        "condition_mask": [0] * 15 + [-1] * 253,
    }
    _, diffs, pad_ok, mask_ok = _caption_token_differences(good_contract, ref_ids)
    assert diffs == 0 and pad_ok and mask_ok
    for bad_contract in (
        dict(good_contract, condition_mask=good_contract["condition_mask"][:-5]),
        dict(good_contract, prompt_length=257),
        dict(good_contract, prompt_length=3.5),
        dict(good_contract, prompt_length=True),
        dict(good_contract, prompt_ids=[10.5, *good_contract["prompt_ids"][1:]]),
    ):
        with pytest.raises(ValueError, match="tokenizer contract"):
            _caption_token_differences(bad_contract, ref_ids)

    rng = np.random.default_rng(11)
    ref = (rng.standard_normal((16000, 2)) * 0.25).astype(np.float32)
    attenuated = ref.copy()
    attenuated[:, 1] *= 0.5
    limits = {
        "waveform_cosine_min": 0.90,
        "waveform_relative_l2_max": 0.45,
        "waveform_rms_min": 0.01,
    }
    checks = {
        name: passed
        for name, _, _, _, passed, _ in _compare_waveforms(
            attenuated, ref, 48000, 0, limits, expected_frames=16000
        )
    }
    assert checks["cosine"] and checks["relative_l2"]
    assert not checks["right_relative_l2"]

    # Highly correlated stereo with unequal gains must pass when routed right and fail when swapped.
    common = rng.standard_normal(16000) * 0.25
    stereo_ref = np.stack(
        [
            common + rng.standard_normal(16000) * 0.04,
            1.04 * common + rng.standard_normal(16000) * 0.04,
        ],
        axis=1,
    ).astype(np.float32)
    gained_native = np.stack([stereo_ref[:, 0] * 1.05, stereo_ref[:, 1] * 0.96], axis=1).astype(
        np.float32
    )
    normal_checks = {
        name: passed
        for name, _, _, _, passed, _ in _compare_waveforms(
            gained_native, stereo_ref, 48000, 0, limits, expected_frames=16000
        )
    }
    assert all(normal_checks.values())
    swapped_checks = {
        name: passed
        for name, _, _, _, passed, _ in _compare_waveforms(
            stereo_ref[:, [1, 0]], stereo_ref, 48000, 0, limits, expected_frames=16000
        )
    }
    assert (
        swapped_checks["cosine"]
        and swapped_checks["left_cosine"]
        and swapped_checks["right_cosine"]
    )
    assert swapped_checks["left_relative_l2"] and swapped_checks["right_relative_l2"]
    assert not swapped_checks["left_channel_cosine_margin"]
    assert not swapped_checks["right_channel_cosine_margin"]
    assert not swapped_checks["stereo_swap_l2_margin"]


@pytest.mark.trt
def test_native_tokenizer_validates_added_token_ids(tmp_path):
    import subprocess

    from families.ace_step_1_5.tests.test_e2e import _tokenizer_helper

    layout = _tokenizer_fixture(eos_id=258)
    vocab = layout["model"]["vocab"]
    vocab["<base>"] = 256
    base = _added_token("<base>", 256)
    added = _added_token("<test>", 257)
    eos = _added_token("<|endoftext|>", 258, special=True)
    caption = tmp_path / "caption.txt"
    caption.write_text("Jazz with <base> and <test>.", encoding="utf-8")
    path = tmp_path / "tokenizer.json"

    def run_bytes(raw: bytes, extra=()):
        path.write_bytes(raw)
        return subprocess.run(
            [_tokenizer_helper(), path, caption, *extra],
            text=True,
            capture_output=True,
            timeout=30,
        )

    def run(records):
        return run_bytes(json.dumps(dict(layout, added_tokens=records)).encode("utf-8"))

    valid_records = [base, added, eos]
    success = run(valid_records)
    assert success.returncode == 0, success.stderr
    ids = [int(token) for token in success.stdout.splitlines()]
    assert [token for token in ids if token in (256, 257)] == [256, 257]
    assert ids[-1] == 258
    for records, error in (
        ([base, added, added, eos], "duplicate ACE-Step 1.5 added token"),
        ([base, dict(added, id=258), eos], "reference assigns it 257"),
        ([dict(base, id=257), eos], "reference assigns it 256"),
        ([base, {k: v for k, v in added.items() if k != "special"}, eos], "added token special"),
        ([base, dict(added, single_word=None), eos], "added token option"),
        ([base, added, dict(eos, special=False)], "end-of-text"),
        ([base, added], "end-of-text"),
    ):
        failure = run(records)
        assert failure.returncode != 0
        assert error in failure.stderr

    # Vocab-only <|endoftext|> (contiguous 0..258) without special added_tokens entry must fail.
    vocab_only = json.loads(json.dumps(dict(layout, added_tokens=[base, added])))
    vocab_only["model"]["vocab"]["<test>"] = 257
    vocab_only["model"]["vocab"]["<|endoftext|>"] = 258
    vocab_only_failure = run_bytes(json.dumps(vocab_only).encode("utf-8"))
    assert vocab_only_failure.returncode != 0
    assert "end-of-text" in vocab_only_failure.stderr

    # Float type_id (0.0) in TemplateProcessing must fail in both Python and native validators.
    float_type_id = json.loads(json.dumps(dict(layout, added_tokens=valid_records)))
    float_type_id["post_processor"]["processors"][1]["single"][0]["Sequence"]["type_id"] = 0.0
    from families.ace_step_1_5.tokenizer_layout import validate_layout

    with pytest.raises(ValueError, match="template"):
        validate_layout(float_type_id)
    float_tid_failure = run_bytes(json.dumps(float_type_id).encode("utf-8"))
    assert float_tid_failure.returncode != 0
    assert "post_processor" in float_tid_failure.stderr

    # Exact ASCII overhead measurement: "a" encodes as 1 token (empty merges), then test 255/256/257.
    caption.write_text("a", encoding="utf-8")
    probe = json.loads(
        run_bytes(
            json.dumps(dict(layout, added_tokens=valid_records)).encode("utf-8"), ("--contract",)
        ).stdout
    )
    assert len(probe["prompt_ids"]) == 256 and len(probe["condition_mask"]) == 268
    overhead = probe["prompt_length"] - 1  # template tokens + trailing EOS
    for total_tokens in (255, 256):
        caption.write_text("a" * (total_tokens - overhead), encoding="utf-8")
        res = run_bytes(
            json.dumps(dict(layout, added_tokens=valid_records)).encode("utf-8"), ("--contract",)
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        assert payload["prompt_length"] == total_tokens
        assert len(payload["prompt_ids"]) == 256
        assert payload["prompt_ids"][total_tokens - 1] == 258
        expected_mask = [0] * (12 + total_tokens) + [-1] * (256 - total_tokens)
        assert payload["condition_mask"] == expected_mask
    caption.write_text("a" * (257 - overhead), encoding="utf-8")
    over_budget = run_bytes(
        json.dumps(dict(layout, added_tokens=valid_records)).encode("utf-8"), ("--contract",)
    )
    assert over_budget.returncode != 0
    assert "exceeded the prompt budget" in over_budget.stderr
    # Probe must encode the exact caption file bytes verbatim without ad-hoc newline stripping.
    from tokenizers import Tokenizer

    from families.ace_step_1_5.tests.test_e2e import _format_caption

    ref_tok = Tokenizer.from_str(json.dumps(dict(layout, added_tokens=valid_records)))
    for raw in (b"Jazz", b"Jazz\n", b"Jazz\r\n"):
        caption.write_bytes(raw)
        probe_res = run(valid_records)
        assert probe_res.returncode == 0, probe_res.stderr
        actual_ids = [int(token) for token in probe_res.stdout.splitlines()]
        expected_ids = ref_tok.encode(_format_caption(raw.decode("utf-8"))).ids
        assert actual_ids == expected_ids
    caption.write_text("Jazz with <base> and <test>.", encoding="utf-8")

    nul_failure = run_bytes(
        json.dumps(dict(layout, added_tokens=valid_records)).encode("utf-8") + b"\x00trailing"
    )
    assert nul_failure.returncode != 0
    assert "NUL" in nul_failure.stderr

    for label, mutator, expected_err in (
        (
            "missing invert",
            lambda d: d["pre_tokenizer"]["pretokenizers"][0].pop("invert"),
            "pre_tokenizer",
        ),
        (
            "null invert",
            lambda d: d["pre_tokenizer"]["pretokenizers"][0].__setitem__("invert", None),
            "pre_tokenizer",
        ),
        (
            "missing template id",
            lambda d: d["post_processor"]["processors"][1]["special_tokens"]["<|endoftext|>"].pop(
                "id"
            ),
            "post_processor",
        ),
        (
            "missing template tokens",
            lambda d: d["post_processor"]["processors"][1]["special_tokens"]["<|endoftext|>"].pop(
                "tokens"
            ),
            "post_processor",
        ),
        (
            "missing decoder trim_offsets",
            lambda d: d["decoder"].pop("trim_offsets"),
            "decoder",
        ),
    ):
        bad_layout = json.loads(json.dumps(dict(layout, added_tokens=valid_records)))
        mutator(bad_layout)
        failure = run_bytes(json.dumps(bad_layout).encode("utf-8"))
        assert failure.returncode != 0, label
        assert expected_err in failure.stderr, (label, failure.stderr)


def test_vendored_reference_ignores_snapshot_python_files(tmp_path, monkeypatch):
    import ast
    from pathlib import Path

    tests_dir = Path(__file__).parent
    for rel in (
        "reference/configuration_acestep_v15.py",
        "reference/modeling_acestep_v15_turbo.py",
    ):
        ast.parse((tests_dir / rel).read_text(encoding="utf-8"), filename=rel)
    e2e_source = (tests_dir / "test_e2e.py").read_text(encoding="utf-8")
    assert "trust_remote_code" not in e2e_source
    assert "exec_module" not in e2e_source

    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("einops")
    import torch

    from families.ace_step_1_5.tests.reference.configuration_acestep_v15 import AceStepConfig
    from families.ace_step_1_5.tests.reference.modeling_acestep_v15_turbo import (
        AceStepConditionGenerationModel,
        ResidualFSQ,
    )
    from families.ace_step_1_5.tests.test_e2e import _load_reference_dit

    seen: list[tuple[Path, AceStepConfig, dict]] = []

    class _FakeModel:
        def modules(self):
            return ()

    def _fake_from_pretrained(path, *, config, **kwargs):
        seen.append((Path(path), config, kwargs))
        return _FakeModel()

    monkeypatch.setattr(
        AceStepConditionGenerationModel,
        "from_pretrained",
        staticmethod(_fake_from_pretrained),
    )

    expected_rope = {"rope_type": "default", "rope_theta": _DIT_CONFIG["rope_theta"]}
    for idx, rope_value in enumerate((None, expected_rope)):
        dit_dir = tmp_path / f"acestep-v15-turbo-{idx}"
        dit_dir.mkdir()
        (dit_dir / "config.json").write_text(
            json.dumps(
                dict(
                    _DIT_CONFIG,
                    rope_parameters=rope_value,
                    auto_map={"AutoConfig": "poison.Boom", "AutoModel": "poison.Boom"},
                )
            ),
            encoding="utf-8",
        )
        (dit_dir / "poison.py").write_text(
            "raise AssertionError('must not execute')\n", encoding="utf-8"
        )
        loaded_model = _load_reference_dit(dit_dir, torch.bfloat16)
        assert isinstance(loaded_model, _FakeModel)
        loaded_path, loaded_cfg, loaded_kw = seen[-1]
        assert loaded_path == dit_dir
        assert isinstance(loaded_cfg, AceStepConfig)
        assert loaded_cfg.hidden_size == _DIT_CONFIG["hidden_size"]
        assert loaded_cfg.rope_parameters == expected_rope
        assert loaded_kw["local_files_only"] is True
        assert loaded_kw["dtype"] is torch.bfloat16
        assert loaded_kw["attn_implementation"] == "sdpa"

    assert AceStepConditionGenerationModel.config_class is AceStepConfig
    stub = ResidualFSQ(dim=8, levels=[2, 2])
    with pytest.raises(RuntimeError, match="ResidualFSQ"):
        stub(None)
