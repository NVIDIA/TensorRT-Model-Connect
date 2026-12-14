# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from sentencepiece.sentencepiece_model_pb2 import ModelProto

from families.ernie4_5_vl_moe.tokenizer import export_tokenizer


def test_export_requires_complete_byte_piece_types(tmp_path):
    proto = ModelProto()
    proto.trainer_spec.model_type = proto.trainer_spec.BPE
    proto.trainer_spec.byte_fallback = True
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.add_dummy_prefix = False
    proto.normalizer_spec.remove_extra_whitespaces = False
    special = {
        0: "<unk>",
        1: "<s>",
        2: "</s>",
        100272: "<|end_of_sentence|>",
        100273: "<|begin_of_sentence|>",
        100281: "<think>",
        100282: "</think>",
    }
    for index in range(100295):
        text = special.get(index, f"piece{index}")
        kind = 1
        if 3 <= index < 259:
            text = f"<0x{index - 3:02X}>"
            kind = 6
        proto.pieces.add(piece=text, type=kind)
    added = {f"added{index}": index for index in range(100295, 101310)}
    for index, token in enumerate(("IMAGE_START", "IMAGE_END", "VIDEO_START", "VIDEO_END"), 101304):
        del added[f"added{index}"]
        added[f"<|{token}|>"] = index
    (tmp_path / "added_tokens.json").write_text(json.dumps(added))
    model = tmp_path / "tokenizer.model"
    model.write_bytes(proto.SerializeToString())
    assert export_tokenizer(tmp_path)["pieces"][3 + 0xF4] == ("<0xF4>", 0.0, 6)
    original = json.dumps(added)
    (tmp_path / "added_tokens.json").write_text('{"added100295": 0, ' + original[1:])
    with pytest.raises(ValueError, match="Duplicate ERNIE VL added token"):
        export_tokenizer(tmp_path)
    (tmp_path / "added_tokens.json").write_text(original)
    proto.pieces[3 + 0xF4].type = 1
    model.write_bytes(proto.SerializeToString())
    with pytest.raises(ValueError, match="byte fallback"):
        export_tokenizer(tmp_path)
