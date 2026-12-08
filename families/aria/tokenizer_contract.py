# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time validation of Aria's tokenizer.json and chat_template.json contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import load_strict_json, parse_strict_json_bytes

_EXPECTED_NORMALIZER = {
    "type": "Sequence",
    "normalizers": [
        {"type": "Prepend", "prepend": "\u2581"},
        {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
    ],
}
_EXPECTED_DECODER = {
    "type": "Sequence",
    "decoders": [
        {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 0},
    ],
}
_EXPECTED_SINGLE_POST = [{"Sequence": {"id": "A", "type_id": 0}}]
_EXPECTED_CHAT_TEMPLATE = (
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% elif message['content'] is iterable %}{% for item in message['content'] %}"
    "{% if item['type'] == 'text' %}{{ item['text'] }}"
    "{% elif item['type'] == 'image' %}<fim_prefix><|img|><fim_suffix>"
    "{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


_MAX_VOCAB_SIZE = 512000
_MAX_MERGES = 1000000


def _exact_json_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON structures while distinguishing ints from bools and floats."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _exact_json_equal(actual[k], expected[k]) for k in expected
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _exact_json_equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def _check_merges(merges: Any, vocab: dict[str, int]) -> None:
    if not isinstance(merges, list) or len(merges) > _MAX_MERGES:
        raise ValueError(f"aria tokenizer.json model.merges must be a list of <= {_MAX_MERGES} entries")
    kind: type | None = None
    seen_pairs: set[tuple[str, str]] = set()
    for index, entry in enumerate(merges):
        if isinstance(entry, str) and index == 0 and entry.startswith("#version"):
            continue
        if isinstance(entry, list):
            if kind is None:
                kind = list
            elif kind is not list:
                raise ValueError("aria tokenizer.json mixes string and pair merges")
            if len(entry) != 2 or not all(isinstance(part, str) and part for part in entry):
                raise ValueError(f"aria tokenizer.json has malformed merge at {index}")
            left, right = entry[0], entry[1]
        elif isinstance(entry, str):
            if kind is None:
                kind = str
            elif kind is not str:
                raise ValueError("aria tokenizer.json mixes string and pair merges")
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"aria tokenizer.json has malformed merge at {index}")
            left, right = parts[0], parts[1]
        else:
            raise ValueError(f"aria tokenizer.json has unsupported merge entry at {index}")
        if (left, right) in seen_pairs:
            raise ValueError(f"aria tokenizer.json contains duplicate merge {left!r} + {right!r}")
        seen_pairs.add((left, right))
        merged = left + right
        if left not in vocab or right not in vocab or merged not in vocab:
            raise ValueError(f"aria tokenizer.json merge {left!r} + {right!r} is missing from vocab")


def check_tokenizer_contract(
    model_dir: str | Path,
    vocab_size: int,
    image_token_index: int,
    eos_token_ids: tuple[int, ...] = (),
    raw_bytes: bytes | None = None,
) -> dict[str, int]:
    """Validate tokenizer.json and chat_template.json match the C++ runtime contract."""
    root = Path(model_dir)
    raw = (
        load_strict_json(root / "tokenizer.json")
        if raw_bytes is None
        else parse_strict_json_bytes(raw_bytes, "tokenizer.json")
    )
    if raw.get("version") != "1.0":
        raise ValueError(f"aria requires tokenizer.json version '1.0', got {raw.get('version')!r}")
    if raw.get("truncation") is not None:
        raise ValueError("aria does not implement tokenizer truncation")
    if raw.get("padding") is not None:
        raise ValueError("aria does not implement tokenizer padding")
    if "pre_tokenizer" not in raw or raw["pre_tokenizer"] is not None:
        raise ValueError("aria requires tokenizer.json pre_tokenizer=null")
    if not _exact_json_equal(raw.get("normalizer"), _EXPECTED_NORMALIZER):
        raise ValueError("aria tokenizer.json normalizer does not match SentencePiece Prepend/Replace")
    if not _exact_json_equal(raw.get("decoder"), _EXPECTED_DECODER):
        raise ValueError("aria tokenizer.json decoder does not match SentencePiece ByteFallback/Strip")
    post = raw.get("post_processor")
    if (
        not isinstance(post, dict)
        or post.get("type") != "TemplateProcessing"
        or not _exact_json_equal(post.get("single"), _EXPECTED_SINGLE_POST)
    ):
        raise ValueError("aria tokenizer.json post_processor must be identity TemplateProcessing")

    model = raw.get("model")
    if not isinstance(model, dict):
        raise ValueError("aria tokenizer.json must contain a model object")
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") != "<unk>"
        or model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
        or model.get("byte_fallback") is not True
        or model.get("ignore_merges", False) is not False
        or type(model.get("fuse_unk", False)) is not bool
    ):
        raise ValueError("aria tokenizer.json model settings do not match supported BPE contract")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab or len(vocab) > _MAX_VOCAB_SIZE:
        raise ValueError(f"aria tokenizer.json model.vocab must have 1..{_MAX_VOCAB_SIZE} entries")
    if len(vocab) > vocab_size:
        raise ValueError(
            f"aria tokenizer base vocab size {len(vocab)} exceeds embedding rows {vocab_size}"
        )
    seen_ids: set[int] = set()
    for token, token_id in vocab.items():
        if not isinstance(token, str) or not token:
            raise ValueError("aria tokenizer.json vocab contains empty or non-string token")
        if type(token_id) is not int or not 0 <= token_id < len(vocab):
            raise ValueError(f"aria tokenizer.json vocab id {token_id!r} out of contiguous range")
        if token_id in seen_ids:
            raise ValueError(f"aria tokenizer.json vocab contains duplicate id {token_id}")
        seen_ids.add(token_id)
    if "\u2581" not in vocab:
        raise ValueError("aria tokenizer.json vocab is missing whitespace symbol U+2581")
    if "<unk>" not in vocab:
        raise ValueError("aria tokenizer.json vocab is missing <unk>")

    added_tokens = raw.get("added_tokens")
    if not isinstance(added_tokens, list):
        raise ValueError("aria tokenizer.json added_tokens must be a list")
    special_ids: set[int] = set()
    added_by_content: dict[str, int] = {}
    id_to_content: dict[int, str] = {v: k for k, v in vocab.items()}
    for entry in added_tokens:
        if not isinstance(entry, dict):
            raise ValueError("aria tokenizer.json added_tokens entries must be objects")
        content = entry.get("content")
        token_id = entry.get("id")
        if not isinstance(content, str) or not content:
            raise ValueError("aria tokenizer.json added token must have non-empty string content")
        if type(token_id) is not int or not 0 <= token_id < _MAX_VOCAB_SIZE:
            raise ValueError(f"aria tokenizer.json added token {content!r} has invalid id {token_id!r}")
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if entry.get(flag) is not False:
                raise ValueError(
                    f"aria tokenizer.json added token {content!r} sets unsupported {flag}={entry.get(flag)!r}"
                )
        special = entry.get("special")
        if type(special) is not bool:
            raise ValueError(f"aria tokenizer.json added token {content!r} missing boolean 'special'")
        if content in added_by_content:
            raise ValueError(f"aria tokenizer.json duplicates added token {content!r}")
        if content in vocab and vocab[content] != token_id:
            raise ValueError(
                f"aria tokenizer.json added token {content!r} id {token_id} disagrees with vocab {vocab[content]}"
            )
        if token_id in id_to_content and id_to_content[token_id] != content:
            raise ValueError(
                f"aria tokenizer.json added token id {token_id} collides with {id_to_content[token_id]!r}"
            )
        added_by_content[content] = token_id
        id_to_content[token_id] = content
        if special:
            special_ids.add(token_id)

    # Extra added tokens beyond base vocab must be contiguous from len(vocab).
    extra_ids = sorted(tid for tid in id_to_content if tid >= len(vocab))
    if extra_ids != list(range(len(vocab), len(vocab) + len(extra_ids))):
        raise ValueError("aria tokenizer.json added token ids above base vocab are not contiguous")

    for byte in range(256):
        symbol = f"<0x{byte:02X}>"
        if symbol not in vocab or vocab[symbol] in special_ids:
            raise ValueError(f"aria tokenizer.json is missing non-special byte token {symbol}")
    if vocab["\u2581"] in special_ids:
        raise ValueError("aria tokenizer.json whitespace symbol U+2581 must not be special")

    _check_merges(model.get("merges"), vocab)

    img_id = added_by_content.get("<|img|>")
    if img_id != image_token_index:
        raise ValueError(
            f"aria tokenizer <|img|> id {img_id!r} disagrees with config image_token_index={image_token_index}"
        )
    if img_id not in special_ids:
        raise ValueError("aria tokenizer <|img|> must be a special added token")
    decodable_limit = min(vocab_size, len(id_to_content))
    for eos_id in eos_token_ids:
        if not 0 <= eos_id < decodable_limit:
            raise ValueError(
                f"aria eos_token_id {eos_id} is outside decodable vocabulary [0, {decodable_limit})"
            )

    fim_ids: dict[str, int] = {}
    for key, required in (("fim_prefix_id", "<fim_prefix>"), ("fim_suffix_id", "<fim_suffix>")):
        tid = added_by_content[required] if required in added_by_content else vocab.get(required)
        if tid is None or not 0 <= tid < vocab_size:
            raise ValueError(f"aria tokenizer is missing valid token {required!r}")
        fim_ids[key] = tid

    def _token_content(val: Any) -> str | None:
        if isinstance(val, str):
            return val
        if isinstance(val, dict) and isinstance(val.get("content"), str):
            return val["content"]
        return None

    def _require_special_wrapper_token(val: Any, context: str) -> None:
        if val is None:
            return
        sym = _token_content(val)
        if sym is None or added_by_content.get(sym) not in special_ids:
            raise ValueError(f"aria {context}={val!r} is not a special added token in tokenizer.json")
        if isinstance(val, dict):
            for flag in ("single_word", "lstrip", "rstrip", "normalized"):
                if flag in val and val[flag] is not False:
                    raise ValueError(f"aria {context} sets unsupported {flag}={val[flag]!r}")
            if "special" in val and val["special"] is not True:
                raise ValueError(f"aria {context} must have special=True")

    tok_cfg_path = root / "tokenizer_config.json"
    tok_cfg_template = None
    if tok_cfg_path.is_file():
        tok_cfg = load_strict_json(tok_cfg_path)
        for flag in (
            "add_bos_token",
            "add_eos_token",
            "clean_up_tokenization_spaces",
            "split_special_tokens",
        ):
            if flag in tok_cfg and tok_cfg[flag] is not False:
                raise ValueError(
                    f"aria tokenizer_config.json sets unsupported {flag}={tok_cfg[flag]!r}"
                )
        for flag in ("legacy", "add_prefix_space"):
            if tok_cfg.get(flag) is not True:
                raise ValueError(
                    f"aria tokenizer_config.json requires {flag}=True, got {tok_cfg.get(flag)!r}"
                )
        if "image_token" in tok_cfg and _token_content(tok_cfg["image_token"]) != "<|img|>":
            raise ValueError(
                f"aria tokenizer_config.json image_token={tok_cfg['image_token']!r} must be '<|img|>'"
            )
        if "unk_token" in tok_cfg and tok_cfg["unk_token"] is not None:
            if _token_content(tok_cfg["unk_token"]) != "<unk>":
                raise ValueError(
                    f"aria tokenizer_config.json unk_token={tok_cfg['unk_token']!r} must be '<unk>'"
                )
        for sp_key in ("bos_token", "eos_token", "pad_token", "unk_token", "image_token", "sep_token", "cls_token", "mask_token"):
            if sp_key in tok_cfg:
                _require_special_wrapper_token(tok_cfg[sp_key], f"tokenizer_config.json {sp_key}")
        extra_sp = tok_cfg.get("extra_special_tokens")
        if extra_sp is not None:
            if isinstance(extra_sp, dict):
                if "image_token" in extra_sp and _token_content(extra_sp["image_token"]) != "<|img|>":
                    raise ValueError("aria tokenizer_config.json extra_special_tokens.image_token disagrees")
                for ek, ev in extra_sp.items():
                    _require_special_wrapper_token(ev, f"tokenizer_config.json extra_special_tokens.{ek}")
            elif isinstance(extra_sp, list):
                for item in extra_sp:
                    _require_special_wrapper_token(item, "tokenizer_config.json extra_special_tokens")
            else:
                raise ValueError("aria tokenizer_config.json extra_special_tokens has unsupported type")
        decoder_added = tok_cfg.get("added_tokens_decoder")
        if decoder_added is not None:
            if not isinstance(decoder_added, dict):
                raise ValueError("aria tokenizer_config.json added_tokens_decoder must be an object")
            seen_decoder_ids: set[int] = set()
            for key, spec in decoder_added.items():
                if (
                    not isinstance(key, str)
                    or not key.isascii()
                    or not key.isdigit()
                    or (len(key) > 1 and key.startswith("0"))
                    or not isinstance(spec, dict)
                ):
                    raise ValueError(f"aria tokenizer_config.json malformed added_tokens_decoder[{key!r}]")
                tid = int(key)
                if tid in seen_decoder_ids:
                    raise ValueError(f"aria tokenizer_config.json duplicate added_tokens_decoder id {tid}")
                seen_decoder_ids.add(tid)
                content = spec.get("content")
                if added_by_content.get(content) != tid:
                    raise ValueError(
                        f"aria tokenizer_config.json added_tokens_decoder[{key!r}] disagrees with tokenizer.json"
                    )
                for flag in ("single_word", "lstrip", "rstrip", "normalized"):
                    if spec.get(flag) is not False:
                        raise ValueError(
                            f"aria tokenizer_config.json added_tokens_decoder[{key!r}] sets unsupported {flag}"
                        )
                if spec.get("special") is not (tid in special_ids):
                    raise ValueError(
                        f"aria tokenizer_config.json added_tokens_decoder[{key!r}] special flag disagrees"
                    )
        tok_cfg_template = tok_cfg.get("chat_template")

    sp_map_path = root / "special_tokens_map.json"
    if sp_map_path.is_file():
        sp_map = load_strict_json(sp_map_path)
        if "image_token" in sp_map and _token_content(sp_map["image_token"]) != "<|img|>":
            raise ValueError("aria special_tokens_map.json image_token must be '<|img|>'")
        if "unk_token" in sp_map and _token_content(sp_map["unk_token"]) != "<unk>":
            raise ValueError("aria special_tokens_map.json unk_token must be '<unk>'")
        for sp_key, sp_val in sp_map.items():
            if sp_key == "additional_special_tokens":
                if not isinstance(sp_val, list):
                    raise ValueError("aria special_tokens_map.json additional_special_tokens must be a list")
                for item in sp_val:
                    _require_special_wrapper_token(item, "special_tokens_map.json additional_special_tokens")
            else:
                _require_special_wrapper_token(sp_val, f"special_tokens_map.json {sp_key}")

    chat_path = root / "chat_template.json"
    if chat_path.is_file():
        chat = load_strict_json(chat_path)
        template = chat.get("chat_template")
        if template != _EXPECTED_CHAT_TEMPLATE:
            raise ValueError("aria chat_template.json does not match the supported Aria template")
    elif tok_cfg_template is not None and tok_cfg_template != _EXPECTED_CHAT_TEMPLATE:
        raise ValueError("aria tokenizer_config.json chat_template does not match the supported Aria template")

    return {
        "image_token_id": img_id,
        "fim_prefix_id": fim_ids["fim_prefix_id"],
        "fim_suffix_id": fim_ids["fim_suffix_id"],
    }
