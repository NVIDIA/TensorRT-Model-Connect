# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the published T5 Unigram normalizer and vocabulary for native use."""

import base64
import json
from sentencepiece import sentencepiece_model_pb2


def t5_model(root):
    description = json.loads((root / "t5_tokenizer/tokenizer.json").read_text())
    backend = description["model"]
    if backend["type"] != "Unigram" or backend["unk_id"] != 2 or backend["byte_fallback"]:
        raise ValueError("anima requires the published T5 Unigram tokenizer")
    if description["normalizer"]["type"] != "Precompiled":
        raise ValueError("anima requires the published T5 normalization table")
    model = sentencepiece_model_pb2.ModelProto()
    model.trainer_spec.model_type = sentencepiece_model_pb2.TrainerSpec.UNIGRAM
    model.trainer_spec.vocab_size = len(backend["vocab"])
    model.trainer_spec.unk_id = 2
    model.trainer_spec.bos_id = -1
    model.trainer_spec.eos_id = 1
    model.trainer_spec.pad_id = 0
    model.trainer_spec.unk_piece = "<unk>"
    model.trainer_spec.eos_piece = "</s>"
    model.trainer_spec.pad_piece = "<pad>"
    model.normalizer_spec.name = "nmt_nfkc"
    model.normalizer_spec.precompiled_charsmap = base64.b64decode(
        description["normalizer"]["precompiled_charsmap"], validate=True
    )
    model.normalizer_spec.add_dummy_prefix = True
    model.normalizer_spec.remove_extra_whitespaces = True
    model.normalizer_spec.escape_whitespaces = True
    for i, (piece, score) in enumerate(backend["vocab"]):
        value = model.pieces.add()
        value.piece, value.score = piece, score
        value.type = (
            sentencepiece_model_pb2.ModelProto.SentencePiece.UNKNOWN
            if i == 2
            else sentencepiece_model_pb2.ModelProto.SentencePiece.CONTROL
            if i in (0, 1)
            else sentencepiece_model_pb2.ModelProto.SentencePiece.NORMAL
        )
    return model.SerializeToString()
