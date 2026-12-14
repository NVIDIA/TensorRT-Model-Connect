# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.nanbeige import support as nanbeige_support
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_nanbeige_support_resolves_model_type_and_architecture() -> None:
    family, descriptor = resolve_family(
        ModelMetadata(
            {
                "model_type": "nanbeige",
                "architectures": ["NanbeigeForCausalLM"],
            },
            {},
        )
    )
    assert family == "nanbeige"
    assert descriptor.default_task == "text_continuation"
    assert descriptor.default_precision == "bf16"
    assert descriptor.tasks == ("text_continuation",)


def test_nanbeige_support_resolves_by_architecture_alone() -> None:
    family, _ = resolve_family(ModelMetadata({"architectures": ["NanbeigeForCausalLM"]}, {}))
    assert family == "nanbeige"


def test_nanbeige_support_does_not_claim_llama_or_qwen() -> None:
    assert (
        nanbeige_support.describe(
            ModelMetadata({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, {})
        )
        is None
    )
    assert (
        nanbeige_support.describe(
            ModelMetadata({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}, {})
        )
        is None
    )


def test_e2e_require_selected_checks_model_and_testcase_intersection() -> None:
    from pathlib import Path
    from types import SimpleNamespace

    import pytest

    from families.nanbeige.tests import test_e2e

    def _item(family: str, case_name: str, manifest_name: str | None = None):
        manifest = {"family": family, "name": manifest_name or case_name}
        return SimpleNamespace(
            originalname="test_nanbeige_e2e" if family == "nanbeige" else f"test_{family}_e2e",
            callspec=SimpleNamespace(params={"case_name": case_name}),
            path=Path(f"families/{family}/tests/test_e2e.py"),
            module=SimpleNamespace(MANIFEST=manifest),
        )

    def _request(models: tuple[str, ...], testcases: tuple[str, ...], items: list):
        options = {
            "--e2e-model": models,
            "--e2e-testcase": testcases,
            "--e2e-models-file": None,
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda key: options[key]),
            session=SimpleNamespace(items=items),
        )

    bigbird_item = SimpleNamespace(
        originalname="test_bigbird_e2e",
        callspec=SimpleNamespace(params={"case_name": "bigbird-roberta-base-short"}),
        path=Path("families/bigbird/tests/test_e2e.py"),
        module=SimpleNamespace(
            MANIFESTS=[
                {
                    "family": "bigbird",
                    "name": "bigbird-roberta-base",
                    "testcases": [{"name": "bigbird-roberta-base-short"}],
                }
            ]
        ),
    )
    bert_case_index_item = SimpleNamespace(
        originalname="test_bert_e2e",
        callspec=SimpleNamespace(params={"case_name": "multilingual-e5-small-query-en"}),
        path=Path("families/bert/tests/test_e2e.py"),
        module=SimpleNamespace(
            CASES={
                "multilingual-e5-small-query-en": (
                    Path("families/bert/tests/manifests/multilingual-e5-small.json"),
                    {"family": "bert", "name": "multilingual-e5-small"},
                    {"name": "multilingual-e5-small-query-en"},
                )
            }
        ),
    )
    items = [
        _item("nanbeige", "nanbeige4.3-3b", "nanbeige4.3-3b"),
        _item("llama", "llama3-case", "llama3"),
        _item("qwen", "qwen-case", "qwen"),
        bigbird_item,
        bert_case_index_item,
    ]

    # Excluded family's testcase must FAIL even when multiple --e2e-model values are given.
    with pytest.raises(pytest.fail.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,llama",), ("qwen-case",), items),
        )

    # Testcase belonging to another INCLUDED family skips cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,llama",), ("llama3-case",), items),
        )

    # Testcase selected via a distinct MANIFESTS alias in another family skips cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,bigbird-roberta-base",), ("bigbird-roberta-base-short",), items),
        )

    # Testcase selected via a BERT-style CASES case-index alias skips cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(
                ("nanbeige,multilingual-e5-small",),
                ("multilingual-e5-small-query-en",),
                items,
            ),
        )

    # Matching model and testcase passes without skipping or failing.
    test_e2e._require_selected(
        "nanbeige4.3-3b",
        _request(("nanbeige,llama",), ("nanbeige4.3-3b",), items),
    )


def test_reference_padding_logits_mask_excludes_unused_rows() -> None:
    import numpy as np

    from families.nanbeige.tests import test_e2e

    scores = np.array([[1.0, 4.5, 2.0, 999.0, 1000.0]], dtype=np.float32)
    masked = test_e2e._mask_padding_logits(scores.copy(), tokenizer_vocab_size=3)
    assert int(np.argmax(masked[0])) == 1
    assert masked[0, 3] == float("-inf")
    assert masked[0, 4] == float("-inf")
