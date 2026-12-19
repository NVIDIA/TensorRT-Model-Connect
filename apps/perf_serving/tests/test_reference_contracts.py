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


def test_text_generation_rejects_ambiguous_prompt_and_token_ids_directly():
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
    with pytest.raises(BackendError, match="default chat template"):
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

    inv = enc.invoke({"token_ids": [10, 20, 30, 63]}, tmp_path / "art")
    assert seen["input_ids"] == [[10, 20, 30, 63]]
    assert seen["attention_mask"] == [[1, 1, 1, 1]]
    assert inv.observation["dim"] == 3
    assert inv.observation["feature_kind"] == "token"

    with pytest.raises(BackendError, match="exceeds model sequence limit"):
        enc.invoke({"token_ids": [10, 20, 30, 63, 50]}, tmp_path / "art")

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


def test_raw_generate_budget_validation_keeps_compiled_serving_ready_and_preserves_native_zero(tmp_path):
    """Sol P1-1: Invalid raw max_new_tokens returns 422 (BackendError) without retiring compiled serving,
    while native /v1/tasks/generate still receives max_new_tokens=0."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trtmc_perf_serving.app import ServingConfig, create_app
    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec
    from trtmc_perf_serving.backends.reference.text import _generation_kwargs

    for bad in ("bad", -1, True, 1.5, None):
        with pytest.raises(BackendError, match="max_new_tokens"):
            _generation_kwargs({"max_new_tokens": bad})
    assert _generation_kwargs({"max_new_tokens": 0})["max_new_tokens"] == 0

    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="tiny", mode="compile", device="cpu", task="text_continuation")
    gen.processor = None
    gen.config = SimpleNamespace(vocab_size=32, max_position_embeddings=16)
    gen.tokenizer = SimpleNamespace(
        chat_template=None,
        eos_token_id=None,
        eos_token=None,
        model_max_length=16,
        __call__=lambda text, return_tensors="pt": {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])},
        decode=lambda ids, skip_special_tokens=True: "hello",
    )
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.max_length = 16
    gen.vocab_size = 32
    gen.model = SimpleNamespace(
        generate=lambda **kw: torch.tensor([[1, 2, 3]]),
        get_input_embeddings=lambda: SimpleNamespace(num_embeddings=32),
        config=gen.config,
    )

    backend = object.__new__(ReferenceBackend)
    backend.operation = "generate"
    backend._spec = gen.spec
    backend._numerics = {"deterministic": False}
    backend._adapter = gen

    config = ServingConfig(
        base_request={"prompt": "hi"},
        records=tmp_path / "rec.jsonl",
        scratch=tmp_path / "scratch",
        task="text_continuation",
    )
    client = TestClient(create_app(backend, config))
    bad_resp = client.post("/v1/tasks/generate", json={"request": {"max_new_tokens": "bad"}})
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "backend_rejected_request"
    assert client.get("/health/ready").status_code == 200

    # Native backend preserves zero-token semantics on /v1/tasks/generate.
    seen_native: list[dict] = []

    class _NativeBackend:
        operation = "generate"

        def describe(self):
            return {"backend": "trtmc", "operation": "generate"}

        def invoke(self, request, artifact_base):
            seen_native.append(dict(request))
            return Invocation({"text": "", "output_tokens": 0, "token_ids": []}, 1.0)

        def close(self):
            pass

    native_client = TestClient(create_app(_NativeBackend(), config))
    zero_resp = native_client.post("/v1/tasks/generate", json={"request": {"max_new_tokens": 0}})
    assert zero_resp.status_code == 200
    assert seen_native[0]["max_new_tokens"] == 0


def test_roberta_raw_token_ids_respect_padding_shifted_position_limit(tmp_path):
    """Sol P1-2: Real RoBERTa with max_position_embeddings=6 and pad_token_id=1 has 4 usable slots."""
    from transformers import RobertaConfig, RobertaModel

    from trtmc_perf_serving.backends.reference.common import ReferenceSpec
    from trtmc_perf_serving.backends.reference.text import encoder_input_limit

    cfg = RobertaConfig(
        vocab_size=32,
        max_position_embeddings=6,
        pad_token_id=1,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    model = RobertaModel(cfg).eval()
    unbounded_tok = SimpleNamespace(model_max_length=int(1e30))
    assert encoder_input_limit(unbounded_tok, cfg, model=model) == 4

    enc = object.__new__(TextEncoder)
    enc.spec = ReferenceSpec(operation="encode", model="roberta-tiny", mode="compile", device="cpu", task="text_to_token_features")
    enc.tokenizer = unbounded_tok
    enc.config = cfg
    enc.model = model
    enc.max_length = encoder_input_limit(unbounded_tok, cfg, model=model)
    enc.vocab_size = cfg.vocab_size
    enc.forward_kwargs = {}

    # 5 valid token IDs overflow position index 6 and must be rejected as BackendError.
    with pytest.raises(BackendError, match="exceeds model sequence limit \\(4\\)"):
        enc.invoke({"token_ids": [3, 4, 5, 6, 7]}, tmp_path / "overflow")
    # 4 valid token IDs fit cleanly in positions 2..5 and run through real RobertaModel.
    ok = enc.invoke({"token_ids": [3, 4, 5, 6]}, tmp_path / "ok")
    assert ok.observation["dim"] == 16

    # Model with no verifiable sequence length limit fails closed on raw token_ids.
    no_limit = object.__new__(TextEncoder)
    no_limit.spec = enc.spec
    no_limit.tokenizer = unbounded_tok
    no_limit.config = SimpleNamespace()
    no_limit.model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(num_embeddings=32), config=SimpleNamespace())
    no_limit.max_length = None
    no_limit.vocab_size = 32
    no_limit.forward_kwargs = {}
    with pytest.raises(BackendError, match="verified model sequence length limit"):
        no_limit.invoke({"token_ids": [3, 4]}, tmp_path / "nolimit")


def test_raw_generate_token_ids_align_with_task_contract_on_opt_and_reject_non_textsource(tmp_path):
    """Sol P1-3: Tasks accepting TextSource (text_continuation) support bounded raw token_ids in both
    /v1/tasks/generate and generic TextGeneration; non-TextSource generate tasks reject token_ids."""
    from transformers import OPTConfig, OPTForCausalLM

    from trtmc_perf_serving.backends.reference.common import ReferenceSpec

    cfg = OPTConfig(
        vocab_size=32,
        max_position_embeddings=10,
        hidden_size=16,
        ffn_dim=32,
        word_embed_proj_dim=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        eos_token_id=2,
        pad_token_id=1,
    )
    opt = OPTForCausalLM(cfg).eval()
    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="opt-tiny", device="cpu", task="text_continuation")
    gen.processor = None
    gen.config = cfg
    gen.tokenizer = SimpleNamespace(
        chat_template=None,
        model_max_length=int(1e30),
        decode=lambda ids, skip_special_tokens=True: f"decoded:{ids}",
    )
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.model = opt
    gen.max_length = 10
    gen.vocab_size = 32

    merged = openai.merge_task_request("generate", {"prompt": "base"}, {"token_ids": [3, 4, 5]}, task="text_continuation")
    assert merged == {"token_ids": [3, 4, 5]}
    inv = gen.invoke({**merged, "max_new_tokens": 2}, tmp_path / "opt")
    assert inv.observation["output_tokens"] >= 1
    assert inv.extra["prompt_tokens"] == 3

    # Out-of-bounds token ID or length+budget exceeding learned position table fails with BackendError.
    with pytest.raises(BackendError, match="out of range"):
        gen.invoke({"token_ids": [3, 99], "max_new_tokens": 1}, tmp_path / "oob")
    with pytest.raises(BackendError, match="position embedding limit"):
        gen.invoke({"token_ids": [3, 4, 5, 6, 7], "max_new_tokens": 7}, tmp_path / "pos")

    # Non-TextSource generate Tasks (images_text_to_text, text_generation) reject token_ids centrally and in adapter.
    for non_ts_task in ("images_text_to_text", "text_generation"):
        with pytest.raises(openai.RequestError, match="requires prompt text, not token_ids"):
            openai.merge_task_request("generate", {"prompt": "base"}, {"token_ids": [3, 4]}, task=non_ts_task)
        gen.spec = ReferenceSpec(operation="generate", model="opt-tiny", device="cpu", task=non_ts_task)
        with pytest.raises(BackendError, match="requires prompt text, not token_ids"):
            gen._inputs({"token_ids": [3, 4]})


def test_reference_backend_enforces_registry_task_restrictions():
    """Sol P1-4: ReferenceBackend rejects excluded Tasks (video_text_to_text, text_to_audio_video, etc.)
    unless an explicit family --reference-adapter is supplied."""
    from pathlib import Path

    from trtmc_perf_serving.backends.base import BackendUnavailable
    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec
    from trtmc_perf_serving.profiles import resolve_profile

    families = Path(__file__).resolve().parents[3] / "families"
    llava = resolve_profile("llava-next-video-7b", manifest_root=families, request_optional=True)
    assert llava.task == "video_text_to_text"
    kandinsky = resolve_profile("kandinsky6-lite-distill-5s", manifest_root=families, request_optional=True)
    assert kandinsky.task == "text_to_audio_video"
    assert supports_generic_reference("generate_image", "text_to_audio_video") is False
    assert supports_generic_reference("generate", "image_video_text_to_text") is False

    for operation, task in (
        ("generate", "video_text_to_text"),
        ("generate", "image_video_text_to_text"),
        ("generate_image", "text_to_audio_video"),
        ("generate_image", "world_model_generation"),
    ):
        with pytest.raises(BackendUnavailable, match="family reference adapter"):
            ReferenceBackend(ReferenceSpec(operation=operation, model="unused", device="cpu", task=task))

    from trtmc_perf_serving.backends.reference.media import Diffusion

    with pytest.raises(BackendUnavailable, match="family reference adapter"):
        TextGeneration(ReferenceSpec(operation="generate", model="unused", device="cpu", task="video_text_to_text"))
    with pytest.raises(BackendUnavailable, match="family reference adapter"):
        Diffusion(ReferenceSpec(operation="generate_image", model="unused", device="cpu", task="text_to_audio_video"))


def test_empty_chat_template_and_blank_rendered_prompt_rejected_before_dispatch(monkeypatch):
    """Sol P2-5: Empty chat_template='' and blank rendered chat prompts never dispatch prompt=''."""
    import transformers

    from trtmc_perf_serving import cli as serving_cli

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_a, **_kw: SimpleNamespace(chat_template=""),
    )
    profile = SimpleNamespace(model=SimpleNamespace(hf_id="org/blank-template"))
    assert serving_cli._chat_renderer(profile, None) is None

    blank_tok = SimpleNamespace(chat_template="", apply_chat_template=lambda *_a, **_kw: "")
    with pytest.raises(ValueError, match="empty"):
        render_chat_prompt(blank_tok, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    with pytest.raises(ValueError, match="empty"):
        _tokenize_chat_prompt(blank_tok, "u")

    # Even if a custom renderer returns whitespace/empty, openai.chat rejects it before dispatch.
    with pytest.raises(openai.RequestError, match="empty prompt"):
        openai.chat(
            {"messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "hello"}]},
            {"prompt": "base"},
            renderer=lambda _msgs, _think: "   ",
        )


def test_vlm_image_chat_passes_tokenizer_template_explicitly_to_processor(tmp_path):
    """Sol P2-6: When only tokenizer defines chat_template, pass it explicitly to ProcessorMixin.apply_chat_template."""
    from PIL import Image

    image_file = tmp_path / "img.png"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(image_file)
    received: dict[str, object] = {}

    class _TokenizerOnlyTemplateProcessor:
        chat_template = None

        def apply_chat_template(self, messages, chat_template=None, **kwargs):
            if chat_template is None:
                raise ValueError("Cannot use apply_chat_template because this processor does not have a chat template.")
            received["chat_template"] = chat_template
            received["kwargs"] = kwargs
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    gen = object.__new__(TextGeneration)
    gen.processor = _TokenizerOnlyTemplateProcessor()
    gen.tokenizer = SimpleNamespace(chat_template="{% for m in messages %}{{ m.role }}{% endfor %}")
    gen.encoder_decoder = False
    out = gen._inputs({"prompt": "describe", "image_path": str(image_file)})
    assert out["input_ids"].tolist() == [[1, 2, 3]]
    assert received["chat_template"] == gen.tokenizer.chat_template


def test_sol_r2_p1_1_overflowing_numbers_and_seeds_return_422_without_retiring_compiled_serving(tmp_path):
    """Sol R2 P1-1: Overflowing floats (10**309) and seeds (2**64) return 422 and keep compiled serving ready."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trtmc_perf_serving.app import ServingConfig, create_app
    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec, parse_float, parse_seed

    with pytest.raises(BackendError, match="finite number"):
        parse_float("temperature", 10**309)
    with pytest.raises(BackendError, match="seed"):
        parse_seed("seed", 2**64)
    with pytest.raises(BackendError, match="seed"):
        parse_seed("seed", -(2**63) - 1)
    assert parse_seed("seed", 2**64 - 1) == 2**64 - 1

    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="tiny", mode="compile", device="cpu", task="text_continuation")
    gen.processor = None
    gen.config = SimpleNamespace(vocab_size=32, max_position_embeddings=16)
    gen.tokenizer = SimpleNamespace(
        chat_template=None,
        eos_token_id=None,
        eos_token=None,
        model_max_length=16,
        __call__=lambda text, return_tensors="pt": {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])},
        decode=lambda ids, skip_special_tokens=True: "hello",
    )
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.max_length = 16
    gen.vocab_size = 32
    gen.model = SimpleNamespace(
        generate=lambda **kw: torch.tensor([[1, 2, 3]]),
        get_input_embeddings=lambda: SimpleNamespace(num_embeddings=32),
        config=gen.config,
    )
    backend = object.__new__(ReferenceBackend)
    backend.operation = "generate"
    backend._spec = gen.spec
    backend._numerics = {"deterministic": False}
    backend._adapter = gen

    config = ServingConfig(
        base_request={"prompt": "hi"},
        records=tmp_path / "rec.jsonl",
        scratch=tmp_path / "scratch",
        task="text_continuation",
    )
    client = TestClient(create_app(backend, config))
    for bad_req in ({"seed": 2**64}, {"temperature": 10**309}, {"repetition_penalty": 10**309}):
        resp = client.post("/v1/tasks/generate", json={"request": bad_req})
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "backend_rejected_request"
        assert client.get("/health/ready").status_code == 200


def test_sol_r2_p1_2_llava_position_check_ignores_clip_vision_table(tmp_path):
    """Sol R2 P1-2: Position-limit inspection uses language_model, never the vision tower's patch table."""
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    from trtmc_perf_serving.backends.reference.common import ReferenceSpec
    from trtmc_perf_serving.backends.reference.text import _position_embedding_limit, encoder_input_limit

    vision_cfg = CLIPVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, image_size=8, patch_size=4,  # 2x2 + 1 CLS = 5 vision positions
    )
    text_cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=32,
    )
    cfg = LlavaConfig(vision_config=vision_cfg, text_config=text_cfg, image_token_index=60)
    model = LlavaForConditionalGeneration(cfg).eval()
    unbounded_tok = SimpleNamespace(model_max_length=int(1e30))

    # Vision table has 5 slots; language model uses RoPE (no learned position table), text_config limit is 32.
    assert _position_embedding_limit(model, scope="text") is None
    assert encoder_input_limit(unbounded_tok, cfg, model=model) == 32

    class _FakeLlavaProcessor:
        chat_template = None

        def __call__(self, text, images, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[1, 2, 60, 60, 60, 60, 3]], dtype=torch.long),
                "attention_mask": torch.ones((1, 7), dtype=torch.long),
                "pixel_values": torch.zeros((1, 3, 8, 8), dtype=torch.float32),
            }

    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="llava-tiny", device="cpu", task="images_text_to_text")
    gen.processor = _FakeLlavaProcessor()
    gen.tokenizer = SimpleNamespace(chat_template=None, decode=lambda ids, skip_special_tokens=True: "ok")
    gen.config = cfg
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.model = model
    gen.max_length = 32
    gen.vocab_size = 64

    from PIL import Image

    img_path = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_path)
    inv = gen.invoke({"prompt": "describe", "image_path": str(img_path), "max_new_tokens": 2}, tmp_path / "out")
    assert inv.observation["output_tokens"] >= 1


def test_sol_r2_p1_3_bart_encoder_decoder_rejects_decoder_position_overflow(tmp_path):
    """Sol R2 P1-3: Encoder-decoder enforces both encoder and decoder position limits before generate()."""
    from transformers import BartConfig, BartForConditionalGeneration

    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec

    cfg = BartConfig(
        vocab_size=32, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=6,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2,
    )
    bart = BartForConditionalGeneration(cfg).eval()
    bart.generation_config.eos_token_id = None

    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="bart-tiny", mode="compile", device="cpu", task="conditional_text_generation")
    gen.processor = None
    gen.config = cfg
    gen.tokenizer = SimpleNamespace(
        chat_template=None, model_max_length=int(1e30),
        decode=lambda ids, skip_special_tokens=True: "ok",
    )
    gen.encoder_decoder = True
    gen.static_cache = False
    gen.model = bart
    gen.max_length = 6
    gen.vocab_size = 32

    backend = object.__new__(ReferenceBackend)
    backend.operation = "generate"
    backend._spec = gen.spec
    backend._numerics = {"deterministic": False}
    backend._adapter = gen

    # max_new_tokens=7 overflows the 6-position decoder and must raise BackendError (422), NOT BackendUnavailable (503).
    with pytest.raises(BackendError, match="decoder position embedding limit \\(6\\)"):
        backend.invoke({"token_ids": [3, 4], "max_new_tokens": 7}, tmp_path / "dec_overflow")
    # Input length 7 overflows the 6-position encoder as well (both raw token_ids and tokenized prompt paths).
    with pytest.raises(BackendError, match="exceeds model sequence limit \\(6\\)"):
        backend.invoke({"token_ids": [3, 4, 5, 6, 7, 8, 9], "max_new_tokens": 2}, tmp_path / "enc_overflow")
    class _LongTok:
        chat_template = None
        model_max_length = int(1e30)
        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 7), dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return "ok"
    gen.tokenizer = _LongTok()
    with pytest.raises(BackendError, match="encoder position embedding limit \\(6\\)"):
        backend.invoke({"prompt": "too long", "max_new_tokens": 2}, tmp_path / "enc_prompt_overflow")
    # max_new_tokens=6 fits cleanly on real BartForConditionalGeneration.
    inv = gen.invoke({"token_ids": [3, 4], "max_new_tokens": 6}, tmp_path / "dec_ok")
    assert inv.observation["output_tokens"] == 6


def test_sol_r2_p1_4_batch_diffusion_excluded_and_direct_constructor_cannot_bypass_with_adapter():
    """Sol R2 P1-4: image_generation_batch is excluded from generic registry and spec.adapter cannot bypass direct guard."""
    from pathlib import Path

    from trtmc_perf_serving.backends.base import BackendUnavailable
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec, require_generic_support
    from trtmc_perf_serving.backends.reference.media import Diffusion
    from trtmc_perf_serving.backends.reference.registry import supports_generic_reference

    assert supports_generic_reference("generate_image", "image_generation_batch") is False
    with pytest.raises(BackendUnavailable, match="requires a family reference adapter"):
        require_generic_support(
            ReferenceSpec(operation="generate", model="unused", task="image_video_text_to_text", adapter="nonexistent.py")
        )
    with pytest.raises(BackendUnavailable, match="requires a family reference adapter"):
        Diffusion(ReferenceSpec(operation="generate_image", model="unused", task="image_generation_batch"))

    # Even if Diffusion is constructed without task, a list prompt raises BackendError instead of stringifying.
    diff = object.__new__(Diffusion)
    diff.spec = ReferenceSpec(operation="generate_image", model="unused", device="cpu")
    diff.parameters = set()
    with pytest.raises(BackendError, match="prompt must be a string"):
        diff.invoke({"prompt": ["p1", "p2"]}, Path("/tmp/unused"))


def test_sol_r2_p2_5_empty_prefix_and_zero_budget_match_native_opt_even_in_compile_mode(tmp_path):
    """Sol R2 P2-5: token_ids=[] and max_new_tokens=0 return empty continuations without tripping compile 503."""
    from transformers import OPTConfig, OPTForCausalLM

    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec

    cfg = OPTConfig(
        vocab_size=32, max_position_embeddings=10, hidden_size=16, ffn_dim=32,
        word_embed_proj_dim=16, num_hidden_layers=1, num_attention_heads=2, eos_token_id=2, pad_token_id=1,
    )
    opt = OPTForCausalLM(cfg).eval()
    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="opt-tiny", mode="compile", device="cpu", task="text_continuation")
    gen.processor = None
    gen.config = cfg
    gen.tokenizer = SimpleNamespace(chat_template=None, model_max_length=10, decode=lambda ids, skip_special_tokens=True: "")
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.model = opt
    gen.max_length = 10
    gen.vocab_size = 32

    backend = object.__new__(ReferenceBackend)
    backend.operation = "generate"
    backend._spec = gen.spec
    backend._numerics = {"deterministic": False}
    backend._adapter = gen

    empty_prefix = backend.invoke({"token_ids": [], "max_new_tokens": 4}, tmp_path / "empty_prefix")
    assert empty_prefix.observation == {"output_tokens": 0, "token_ids": [], "text": ""}
    zero_budget = backend.invoke({"token_ids": [3, 4], "max_new_tokens": 0}, tmp_path / "zero_budget")
    assert zero_budget.observation == {"output_tokens": 0, "token_ids": [], "text": ""}


def test_sol_r2_p2_6_single_message_whitespace_bytelevel_and_empty_template_reject_422_not_503(tmp_path):
    """Sol R2 P2-6: ByteLevel whitespace-only templates are rejected before tokenization; empty templates return 422 not 503."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    from trtmc_perf_serving.app import ServingConfig, create_app
    from trtmc_perf_serving.backends.reference import ReferenceBackend
    from trtmc_perf_serving.backends.reference.common import ReferenceSpec

    tok_obj = Tokenizer(BPE({"a": 0, "\u0120": 1}, []))
    tok_obj.pre_tokenizer = ByteLevel(add_prefix_space=False)
    ws_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj)
    ws_tok.chat_template = "   "

    # Real ByteLevel tokenizer would tokenize "   " into valid non-empty IDs; single-message chat must reject first.
    with pytest.raises(ValueError, match="empty"):
        _tokenize_chat_prompt(ws_tok, "hello")

    # Single-message openai.chat with a blank-rendering renderer rejects with RequestError before dispatch.
    with pytest.raises(openai.RequestError, match="empty prompt"):
        openai.chat(
            {"messages": [{"role": "user", "content": "hello"}]},
            {"prompt": "base"},
            renderer=lambda _msgs, _think: "   ",
        )

    # Empty template on compiled FastAPI serving must return 422 and keep /health/ready == 200 (never 503).
    empty_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj)
    empty_tok.chat_template = ""
    gen = object.__new__(TextGeneration)
    gen.spec = ReferenceSpec(operation="generate", model="tiny", mode="compile", device="cpu", task="text_continuation")
    gen.processor = None
    gen.config = SimpleNamespace(vocab_size=2, max_position_embeddings=16)
    gen.tokenizer = empty_tok
    gen.encoder_decoder = False
    gen.static_cache = False
    gen.max_length = 16
    gen.vocab_size = 2
    gen.model = SimpleNamespace(
        generate=lambda **kw: torch.tensor([[0, 1]]),
        get_input_embeddings=lambda: SimpleNamespace(num_embeddings=2),
        config=gen.config,
    )
    backend = object.__new__(ReferenceBackend)
    backend.operation = "generate"
    backend._spec = gen.spec
    backend._numerics = {"deterministic": False}
    backend._adapter = gen

    config = ServingConfig(
        base_request={"prompt": "hi"},
        records=tmp_path / "rec.jsonl",
        scratch=tmp_path / "scratch",
        task="text_continuation",
    )
    client = TestClient(create_app(backend, config))
    resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "backend_rejected_request"
    assert client.get("/health/ready").status_code == 200
