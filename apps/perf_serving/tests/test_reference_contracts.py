# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for generic adapter registry, text-source/422 request contracts, and chat_template fallbacks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from trtmc_perf_serving import openai
from trtmc_perf_serving.backends.base import BackendError, Invocation
from trtmc_perf_serving.backends.reference import (
    ADAPTER_CAPABILITIES,
    NO_GENERIC_TASKS,
    generic_adapter_registry,
    supported_operations,
    supports_generic_reference,
)
from trtmc_perf_serving.backends.reference.text import (
    TextEncoder,
    TextGeneration,
    _tokenize_chat_prompt,
    render_chat_prompt,
)


def test_generic_adapter_registry_is_consistent_and_authoritative():
    ops = set(supported_operations())
    registry = generic_adapter_registry()
    assert set(registry) == ops
    assert set(ADAPTER_CAPABILITIES) == ops
    assert registry["generate_audio"]["text_sources"] == ("prompt",)
    assert registry["embed"]["text_sources"] == ("prompt",)
    assert registry["encode"]["text_sources"] == ("prompt", "token_ids")
    assert supports_generic_reference("generate", "text_generation") is True
    assert supports_generic_reference("embed", "text_to_embedding") is True
    for excluded in NO_GENERIC_TASKS:
        assert supports_generic_reference("generate", excluded) is False
        assert supports_generic_reference("generate_image", excluded) is False
    for multimodal_task in (
        "audio_text_to_text",
        "video_text_to_text",
        "audio_video_text_to_text",
        "video_text_to_video_edit",
        "masked_video_text_to_video",
    ):
        assert multimodal_task in NO_GENERIC_TASKS
    assert supports_generic_reference("nonexistent_op", "text_generation") is False


@pytest.mark.parametrize("operation", ["encode", "head_scores", "generate", "token_scores"])
@pytest.mark.parametrize("base,override,expected", [
    ({"token_ids": [1, 2, 3]}, {"prompt": "hello"}, {"prompt": "hello"}),
    ({"prompt": "default"}, {"token_ids": [4, 5]}, {"token_ids": [4, 5]}),
    ({"prompt": "default"}, {"prompt": None, "token_ids": [4, 5]}, {"token_ids": [4, 5]}),
    ({"token_ids": [1, 2, 3]}, {"prompt": "hello", "token_ids": None}, {"prompt": "hello"}),
    ({"prompt": "default", "temperature": 0.7, "frequency": 1}, {"prompt": "new", "temperature": None, "frequency": None}, {"prompt": "new"}),
])
def test_merge_task_request_replaces_text_sources_and_drops_null_overrides(operation, base, override, expected):
    assert openai.merge_task_request(operation, base, override) == expected


@pytest.mark.parametrize("operation", ["encode", "head_scores", "generate", "token_scores"])
def test_merge_task_request_rejects_simultaneous_prompt_and_token_ids(operation):
    with pytest.raises(openai.RequestError, match="not both"):
        openai.merge_task_request(operation, {"prompt": "default"}, {"prompt": "a", "token_ids": [1, 2]})


def test_merge_task_request_rejects_token_ids_for_embed():
    assert openai.merge_task_request("embed", {"prompt": "old"}, {"prompt": "new"}) == {"prompt": "new"}
    with pytest.raises(openai.RequestError, match="prompt text, not token_ids"):
        openai.merge_task_request("embed", {"prompt": "old"}, {"token_ids": [1, 2]})


@pytest.mark.parametrize("operation", ["encode", "head_scores", "generate", "token_scores"])
@pytest.mark.parametrize("base,override,expected", [
    ({"token_ids": [1, 2, 3]}, {"prompt": "hello"}, {"prompt": "hello"}),
    ({"prompt": "default"}, {"token_ids": [4, 5]}, {"token_ids": [4, 5]}),
    ({"prompt": "default", "temperature": 0.7, "frequency": 1}, {"prompt": "new", "temperature": None, "frequency": None}, {"prompt": "new"}),
])
def test_task_route_merges_text_sources_and_drops_null_overrides(tmp_path, operation, base, override, expected):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trtmc_perf_serving.app import ServingConfig, create_app

    seen = []

    class _RecordingBackend:
        def __init__(self):
            self.operation = operation

        def describe(self):
            return {"backend": "fake", "operation": operation}

        def invoke(self, request, artifact_base):
            seen.append(dict(request))
            return Invocation({"text": "ok", "values": [1.0]}, 1.0)

        def close(self):
            pass

    config = ServingConfig(base_request=base, records=tmp_path / "records.jsonl", scratch=tmp_path / "scratch")
    client = TestClient(create_app(_RecordingBackend(), config))
    response = client.post(f"/v1/tasks/{operation}", json={"request": override})
    assert response.status_code == 200
    assert seen == [expected]


def test_task_route_rejects_ambiguous_sources_and_invalid_token_limits_before_dispatch(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trtmc_perf_serving.app import ServingConfig, create_app

    calls = []

    class _StrictBackend:
        def __init__(self):
            self.operation = "generate"

        def describe(self):
            return {"backend": "reference", "operation": "generate", "mode": "compile"}

        def invoke(self, request, artifact_base):
            calls.append(dict(request))
            return Invocation({"text": "ok", "output_tokens": 1, "token_ids": [1]}, 1.0)

        def close(self):
            pass

    config = ServingConfig(base_request={"prompt": "base"}, records=tmp_path / "records.jsonl", scratch=tmp_path / "scratch")
    client = TestClient(create_app(_StrictBackend(), config))

    # Simultaneous prompt and token_ids are rejected with HTTP 400 before reaching any adapter (including family adapters).
    bad_task = client.post("/v1/tasks/generate", json={"request": {"prompt": "hi", "token_ids": [1, 2]}})
    assert bad_task.status_code == 400
    assert calls == []

    # Invalid token limits return HTTP 400 without dispatching or poisoning compiled serving readiness.
    for field in ("max_output_tokens", "max_tokens", "max_completion_tokens"):
        for bad_value in (0, -5, "bad", True, 1.5):
            r1 = client.post("/v1/completions", json={"prompt": "hi", field: bad_value})
            assert r1.status_code == 400, (field, bad_value, r1.status_code)
            r2 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], field: bad_value},
            )
            assert r2.status_code == 400, (field, bad_value, r2.status_code)
    assert calls == []
    assert client.get("/health/ready").status_code == 200
    ok = client.post("/v1/completions", json={"prompt": "hi", "max_output_tokens": 4})
    assert ok.status_code == 200
    assert len(calls) == 1 and calls[0]["max_new_tokens"] == 4


def test_openai_mappers_drop_inherited_token_ids_and_map_max_output_tokens():
    base = {"token_ids": [101, 202], "seed": 7}
    comp = openai.completion({"prompt": "hi", "max_output_tokens": 16}, base)
    assert comp == {"prompt": "hi", "seed": 7, "max_new_tokens": 16, "use_chat_template": False}
    chat_req = openai.chat({"messages": [{"role": "user", "content": "hi"}], "max_output_tokens": 32}, base)
    assert "token_ids" not in chat_req and chat_req["max_new_tokens"] == 32
    emb = openai.embeddings({"input": "embed me"}, base)
    assert emb == {"prompt": "embed me", "seed": 7}


def test_render_chat_prompt_and_tokenize_chat_prompt_fallbacks():
    class _NoTemplateTokenizer:
        chat_template = None
        eos_token_id = 2
        eos_token = "</s>"

        def __call__(self, prompt, return_tensors="pt", add_special_tokens=True):
            return {"input_ids": torch.tensor([[1, 5, 2]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    tok = _NoTemplateTokenizer()
    assert render_chat_prompt(tok, [{"role": "user", "content": "hello"}]) == "hello"
    # Causal LM strips appended EOS when falling back to plain text.
    out = _tokenize_chat_prompt(tok, "hello", enable_thinking=True, encoder_decoder=False)
    assert out["input_ids"].tolist() == [[1, 5]]

    class _NoEnableThinkingTokenizer:
        chat_template = "{{ messages }}"
        eos_token_id = None
        eos_token = None

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, return_tensors=None, return_dict=False):
            # Explicitly rejects enable_thinking kwarg.
            if not tokenize:
                return f"USER: {messages[0]['content']}"
            return torch.tensor([[10, 20]])

        def __call__(self, text, return_tensors="pt", add_special_tokens=True):
            return {"input_ids": torch.tensor([[10, 20]]), "attention_mask": torch.tensor([[1, 1]])}

    tok2 = _NoEnableThinkingTokenizer()
    assert render_chat_prompt(tok2, [{"role": "user", "content": "hi"}], enable_thinking=True) == "USER: hi"
    out2 = _tokenize_chat_prompt(tok2, "hi", enable_thinking=True)
    assert out2["input_ids"].tolist() == [[10, 20]]

    # Multi-message or non-user conversations without a chat_template must not silently drop roles.
    with pytest.raises(ValueError, match="chat_template"):
        render_chat_prompt(tok, [{"role": "system", "content": "rules"}, {"role": "user", "content": "input"}])
    with pytest.raises(ValueError, match="chat_template"):
        render_chat_prompt(tok, [{"role": "system", "content": "rules"}])

    # Ambiguous or empty chat_template mappings must propagate template errors instead of falling back.
    class _AmbiguousTemplateTokenizer:
        chat_template = {"tool_use": "{{ messages }}", "rag": "{{ messages }}"}

        def apply_chat_template(self, messages, **_kwargs):
            raise ValueError("Multiple chat templates found; please specify chat_template name")

    ambiguous = _AmbiguousTemplateTokenizer()
    with pytest.raises(ValueError, match="Multiple chat templates"):
        render_chat_prompt(ambiguous, [{"role": "system", "content": "rules"}, {"role": "user", "content": "input"}])
    with pytest.raises(ValueError, match="Multiple chat templates"):
        _tokenize_chat_prompt(ambiguous, "hello")

    for empty_template in ([], {}):
        class _EmptyTemplateTokenizer:
            chat_template = empty_template

            def apply_chat_template(self, messages, **_kwargs):
                raise ValueError("Could not find a default chat template")

        empty_tok = _EmptyTemplateTokenizer()
        with pytest.raises(ValueError, match="default chat template"):
            render_chat_prompt(empty_tok, [{"role": "user", "content": "hello"}])
        with pytest.raises(ValueError, match="default chat template"):
            _tokenize_chat_prompt(empty_tok, "hello")


def test_text_generation_rejects_ambiguous_prompt_and_token_ids_over_http(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trtmc_perf_serving.app import ServingConfig, create_app

    gen = object.__new__(TextGeneration)
    gen.processor = None
    gen.tokenizer = SimpleNamespace(
        chat_template=None,
        eos_token_id=None,
        eos_token=None,
        __call__=lambda text, return_tensors="pt": {"input_ids": torch.tensor([[1, 2]])},
    )
    gen.encoder_decoder = False

    with pytest.raises(BackendError, match="not both"):
        gen._inputs({"prompt": "hi", "token_ids": [1, 2]})

    class _ValidatingGenerateBackend:
        operation = "generate"

        def describe(self):
            return {"backend": "reference", "operation": "generate"}

        def invoke(self, request, artifact_base):
            gen._inputs(request)
            return Invocation({"text": "ok", "output_tokens": 1}, 1.0)

        def close(self):
            pass

    config = ServingConfig(base_request={"prompt": "default"}, records=tmp_path / "rec.jsonl", scratch=tmp_path / "scratch")
    client = TestClient(create_app(_ValidatingGenerateBackend(), config))
    bad = client.post("/v1/tasks/generate", json={"request": {"prompt": "a", "token_ids": [1, 2]}})
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "backend_rejected_request"


def test_chat_renderer_passes_trust_remote_code_explicitly(monkeypatch):
    import transformers

    from trtmc_perf_serving import cli as serving_cli

    seen = []

    def _fake_from_pretrained(model_id, **kwargs):
        seen.append((model_id, dict(kwargs)))
        return SimpleNamespace(chat_template="{{ messages }}", apply_chat_template=lambda msgs, **_kw: "rendered")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)
    profile = SimpleNamespace(model=SimpleNamespace(hf_id="org/custom-model"))

    r_false = serving_cli._chat_renderer(profile, "rev1", trust_remote_code=False)
    r_true = serving_cli._chat_renderer(profile, "rev1", trust_remote_code=True)
    assert callable(r_false) and callable(r_true)
    assert seen == [
        ("org/custom-model", {"revision": "rev1"}),
        ("org/custom-model", {"revision": "rev1", "trust_remote_code": True}),
    ]

    # An empty configured template mapping ([]) must not be collapsed to None.
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_a, **_kw: SimpleNamespace(
            chat_template=[],
            apply_chat_template=lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("No default chat template")),
        ),
    )
    r_empty = serving_cli._chat_renderer(profile, "rev1")
    assert callable(r_empty)
    with pytest.raises(ValueError, match="No default chat template"):
        r_empty([{"role": "user", "content": "hi"}], False)


def test_text_generation_vlm_falls_back_when_processor_lacks_chat_template(tmp_path):
    from PIL import Image

    image_file = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_file)
    called = {}

    class _NoTemplateProcessor:
        chat_template = None

        def __call__(self, *, text, images, return_tensors="pt"):
            called["text"] = text
            called["size"] = images.size
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    gen = object.__new__(TextGeneration)
    gen.processor = _NoTemplateProcessor()
    gen.tokenizer = SimpleNamespace(chat_template=None)
    gen.encoder_decoder = False
    result = gen._inputs({"prompt": "describe", "image_path": str(image_file)})
    assert called == {"text": "describe", "size": (8, 8)}
    assert result["input_ids"].tolist() == [[1, 2]]

    # Empty configured template mapping on VLM processor must invoke apply_chat_template and propagate errors.
    class _EmptyTemplateProcessor:
        chat_template: list = []

        def apply_chat_template(self, *_args, **_kwargs):
            raise ValueError("Could not find a default chat template")

        def __call__(self, **_kwargs):
            raise AssertionError("plain-text fallback must not run when chat_template is []")

    gen_empty = object.__new__(TextGeneration)
    gen_empty.processor = _EmptyTemplateProcessor()
    gen_empty.tokenizer = SimpleNamespace(chat_template=None)
    gen_empty.encoder_decoder = False
    with pytest.raises(ValueError, match="default chat template"):
        gen_empty._inputs({"prompt": "describe", "image_path": str(image_file)})


def test_text_encoder_accepts_token_ids_and_rejects_ambiguous_or_oob_inputs(tmp_path):
    enc = object.__new__(TextEncoder)
    enc.spec = SimpleNamespace(operation="encode", device="cpu", options={})
    enc.max_length = 4
    enc.vocab_size = 64
    enc.forward_kwargs = {}
    seen = {}

    class _FakeModel:
        def get_input_embeddings(self):
            return SimpleNamespace(num_embeddings=64)

        def __call__(self, **batch):
            seen["input_ids"] = batch["input_ids"].tolist()
            seen["attention_mask"] = batch["attention_mask"].tolist()
            hidden = torch.ones((1, batch["input_ids"].shape[1], 3), dtype=torch.float32)
            return SimpleNamespace(last_hidden_state=hidden)

    enc.model = _FakeModel()
    enc.tokenizer = None

    inv = enc.invoke({"token_ids": [10, 20, 30, 63, 50]}, tmp_path / "art")
    assert seen["input_ids"] == [[10, 20, 30, 63]]
    assert seen["attention_mask"] == [[1, 1, 1, 1]]
    assert inv.observation["dim"] == 3
    assert inv.observation["feature_kind"] == "token"

    with pytest.raises(BackendError, match="not both"):
        enc.invoke({"prompt": "hi", "token_ids": [10, 20]}, tmp_path / "art")
    with pytest.raises(BackendError, match="non-empty list of integers"):
        enc.invoke({"token_ids": [True, 2]}, tmp_path / "art")
    with pytest.raises(BackendError, match="out of range"):
        enc.invoke({"token_ids": [-1, 2]}, tmp_path / "art")
    with pytest.raises(BackendError, match="out of range"):
        enc.invoke({"token_ids": [0, 64]}, tmp_path / "art")
    # Subsequent valid request continues to succeed cleanly after rejected OOB requests.
    inv_after = enc.invoke({"token_ids": [0, 63]}, tmp_path / "art2")
    assert inv_after.observation["dim"] == 3

    # Embedding-less architectures (e.g. CANINE with no embedding table or config.vocab_size) fail closed on raw token_ids.
    unbounded = object.__new__(TextEncoder)
    unbounded.spec = SimpleNamespace(operation="encode", device="cpu", options={"all_tokens": True})
    unbounded.max_length = 2048
    unbounded.vocab_size = None
    unbounded.forward_kwargs = {}
    unbounded.model = SimpleNamespace(get_input_embeddings=lambda: None, config=SimpleNamespace())
    unbounded.tokenizer = None
    for bad_ids in ([65, 66, 67, 1114112], [65]):
        with pytest.raises(BackendError, match="explicit embedding vocabulary bound"):
            unbounded.invoke({"token_ids": bad_ids}, tmp_path / "unbounded")

    # embed operation aligns with native TextToEmbedding and rejects raw token_ids.
    emb = object.__new__(TextEncoder)
    emb.spec = SimpleNamespace(operation="embed", device="cpu", options={})
    emb.max_length = 4
    emb.vocab_size = 64
    emb.forward_kwargs = {}
    emb.model = _FakeModel()
    emb.tokenizer = None
    with pytest.raises(BackendError, match="embed requires prompt text, not token_ids"):
        emb.invoke({"token_ids": [1, 2]}, tmp_path / "embed")


def test_chat_template_internal_type_error_propagates_without_dropping_enable_thinking():
    class _ThinkingBugTokenizer:
        chat_template = "{% if enable_thinking %}{{ 1 + 'bad' }}{% endif %}"

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True,
                                return_tensors=None, return_dict=False, **template_kwargs):
            if template_kwargs.get("enable_thinking"):
                raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")
            return "FALLBACK_NO_THINKING"

    tok = _ThinkingBugTokenizer()
    with pytest.raises(TypeError, match="unsupported operand"):
        render_chat_prompt(tok, [{"role": "user", "content": "hi"}], enable_thinking=True)
    with pytest.raises(TypeError, match="unsupported operand"):
        _tokenize_chat_prompt(tok, "hi", enable_thinking=True)
