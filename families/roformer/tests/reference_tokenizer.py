# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed reference SMILES Pair Encoding tokenizer adapter from AaronFeller/PeptideCLM.

Adapted from AaronFeller/PeptideCLM@91f82e9715eabd185e59d80cabb47e2fb650d90f
(`tokenizer/my_tokenizers.py`, `SMILES_SPE_Tokenizer`); Copyright (c) 2024 Aaron Feller,
used under the MIT License (see `families/roformer/NOTICE`).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from SmilesPE.tokenizer import SPE_Tokenizer
from transformers import PreTrainedTokenizer


def _load_vocab(vocab_file: str | Path) -> OrderedDict[str, int]:
    vocab: OrderedDict[str, int] = OrderedDict()
    with Path(vocab_file).open("r", encoding="utf-8", newline="\n") as reader:
        for index, raw_token in enumerate(reader.readlines()):
            vocab[raw_token.rstrip("\n")] = index
    return vocab


class SMILES_SPE_Tokenizer(PreTrainedTokenizer):
    """Reference PeptideCLM SMILES Pair Encoding tokenizer."""

    def __init__(
        self,
        vocab_file: str | Path,
        spe_file: str | Path,
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
        **kwargs,
    ) -> None:
        vocab_path = Path(vocab_file)
        spe_path = Path(spe_file)
        if not vocab_path.is_file():
            raise ValueError(f"Vocabulary file not found: {vocab_path}")
        if not spe_path.is_file():
            raise ValueError(f"SPE merge file not found: {spe_path}")

        self.vocab = _load_vocab(vocab_path)
        self.ids_to_tokens = OrderedDict((idx, tok) for tok, idx in self.vocab.items())
        with spe_path.open("r", encoding="utf-8", newline="\n") as spe_handle:
            self.spe_tokenizer = SPE_Tokenizer(spe_handle)

        super().__init__(
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            cls_token=cls_token,
            mask_token=mask_token,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> dict[str, int]:
        return {**self.vocab, **self.added_tokens_encoder}

    def _tokenize(self, text: str) -> list[str]:
        return self.spe_tokenizer.tokenize(text).split(" ")

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self.ids_to_tokens.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return " ".join(tokens).replace(" ##", "").strip()

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        if token_ids_1 is None:
            return [self.cls_token_id, *token_ids_0, self.sep_token_id]
        return [self.cls_token_id, *token_ids_0, self.sep_token_id, *token_ids_1, self.sep_token_id]
