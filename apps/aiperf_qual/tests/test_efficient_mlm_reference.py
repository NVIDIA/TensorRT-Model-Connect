"""Qualification contracts for the efficient-mlm-m040-fp32 native reference."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model
from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference import _family_adapter
from trtmc_perf_serving.backends.reference.common import NativeHost, ReferenceSpec, write_artifacts

REPO = Path(__file__).resolve().parents[3]
ADAPTER = "families/roberta_prelayernorm/reference/adapter.py"


def test_profile_uses_all_declared_masked_requests_and_unchanged_gate():
    model = resolve_model("efficient-mlm-m040-fp32", Environment({"repo": str(REPO)}))
    assert model["reference"]["backend"] == "reference"
    assert model["reference"]["adapter"] == ADAPTER
    assert model["reference"]["requirements"] == "families/roberta_prelayernorm/requirements.txt"
    assert model["reference"]["precision"] == "fp32"
    assert model["reference"]["mode"] == "compile"
    assert model["candidate"]["max_sequence_length"] == 64
    benchmark = model["absolute"][0]
    assert benchmark["metric"] == "vector_parity"
    assert benchmark["gate"] == {"field": "logits", "min_cosine": 0.999, "max_relative_l2": 0.02}
    assert benchmark["truncate_tokens"] is None
    suite = benchmark["suite_definition"]
    assert suite["source"] == {"kind": "catalog_testcase", "profile": "efficient-mlm-m040-fp32", "all_testcases": True}
    assert suite["selection"] == {"method": "first", "count": 2}
    assert model["performance"]["suite"]["source"] == suite["source"]

    from trtmc_aiperf_qual.suites import build_suite

    samples = build_suite(suite, Environment({"repo": str(REPO), "serve_python": sys.executable})).samples
    assert [sample["request"]["prompt"] for sample in samples] == [
        "The capital of France is <mask>.",
        "A <mask> in Montréal serves <mask>. ا، שלום! \u2003a",
    ]


@pytest.fixture
def native_adapter(monkeypatch):
    import transformers

    calls = {}
    ids = [0, 7, 4, 8, 4, 2]
    logits = torch.arange(36, dtype=torch.float32).reshape(1, 6, 6)

    class Tokenizer:
        mask_token_id = 4

        def __call__(self, prompt, **kwargs):
            calls["tokenize"] = (prompt, kwargs)
            return BatchEncoding({"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, 6, dtype=torch.long)})

    class Model:
        def to(self, *args):
            calls["to"] = args
            return self

        def eval(self):
            calls["eval"] = True
            return self

        def __call__(self, **kwargs):
            calls["inputs"] = kwargs
            calls["inference_mode"] = torch.is_inference_mode_enabled()
            return SimpleNamespace(logits=logits)

    def load_tokenizer(model, **kwargs):
        calls["tokenizer_load"] = (model, kwargs)
        return Tokenizer()

    def load_model(model, **kwargs):
        calls["model_load"] = (model, kwargs)
        return Model()

    def compile_model(model, spec):
        calls["compile_mode"] = spec.mode
        return model

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(transformers.AutoModelForMaskedLM, "from_pretrained", load_model)
    monkeypatch.setattr(NativeHost, "maybe_compile", staticmethod(compile_model))
    spec = ReferenceSpec(operation="token_scores", model="native-model", revision="pinned-revision",
                         precision="fp32", device="cpu", mode="compile")
    adapter = _family_adapter(str(REPO / ADAPTER))(spec, NativeHost())
    return adapter, calls, ids, logits


@pytest.mark.parametrize("raw", [False, True])
def test_reference_preserves_native_defaults_and_mask_order(native_adapter, tmp_path, raw):
    adapter, calls, ids, logits = native_adapter
    prompt = "A <mask> in Montréal serves <mask>. ا، שלום! \u2003a"
    request = {"token_ids": ids} if raw else {"prompt": prompt}
    numerics = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    result = adapter.invoke(request, tmp_path / "reference")
    observation = write_artifacts(result.observation)
    assert calls["tokenizer_load"] == ("native-model", {"trust_remote_code": False, "revision": "pinned-revision"})
    assert calls["model_load"] == ("native-model", {"trust_remote_code": False, "revision": "pinned-revision", "dtype": torch.float32})
    assert calls["to"] == ("cpu", torch.float32)
    assert calls["eval"] and calls["inference_mode"]
    assert calls["compile_mode"] == "compile"
    assert numerics == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    assert calls["inputs"]["input_ids"].tolist() == [ids]
    if raw:
        assert "tokenize" not in calls
        assert set(calls["inputs"]) == {"input_ids"}
    else:
        assert calls["tokenize"] == (prompt, {"return_tensors": "pt"})
        assert set(calls["inputs"]) == {"input_ids", "attention_mask"}
    assert observation["scored_sequences"] == 1
    assert observation["logits_shape"] == [2, 6]
    assert observation["positions"] == [{"token_index": 2}, {"token_index": 4}]
    np.testing.assert_array_equal(observation["logits"], logits[0, [2, 4]].numpy().reshape(-1))
    assert result.model_call_ms >= 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("token_ids", [[], [True, 4], [1.5, 4], [-1, 4], "4"])
def test_reference_rejects_invalid_token_ids_before_model_call(native_adapter, tmp_path, token_ids):
    adapter, calls, _, _ = native_adapter
    with pytest.raises(BackendError, match="nonempty array of nonnegative integers"):
        adapter.invoke({"token_ids": token_ids}, tmp_path / "reference")
    assert "inputs" not in calls


def test_reference_requires_masks_without_scoring_other_positions(native_adapter, tmp_path):
    adapter, calls, _, _ = native_adapter
    with pytest.raises(BackendError, match="at least one mask token"):
        adapter.invoke({"token_ids": [0, 7, 2]}, tmp_path / "reference")
    assert "inputs" not in calls
