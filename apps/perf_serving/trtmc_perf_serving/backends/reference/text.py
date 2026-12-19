# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face text references: generate, translate, encode, embed, rerank."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Mapping

import torch

from ..base import BackendError, Invocation
from .common import (
    ReferenceSpec,
    invocation,
    load_image,
    maybe_compile,
    parse_float,
    parse_int,
    require_generic_support,
    required,
    tensor_observation,
    timed,
)
from .registry import accepts_token_ids


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """True when ``fn`` can accept keyword argument ``name`` by signature (explicitly or via ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _plain_chat_text(messages: list[Mapping[str, Any]]) -> str:
    """Deterministic plain-text fallback when a tokenizer has no ``chat_template``."""
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.append("".join(str(item.get("text", "")) for item in content if isinstance(item, Mapping) and item.get("type") == "text"))
    return "\n\n".join(part for part in parts if part)


def _is_single_user_message(messages: list[Mapping[str, Any]]) -> bool:
    return len(messages) == 1 and str(messages[0].get("role", "")) == "user"


def _resolve_chat_template_value(template: Any, *, source: str) -> str:
    """Resolve a tokenizer/processor ``chat_template`` attribute to a non-empty Jinja template string."""
    if isinstance(template, str):
        if not template.strip():
            raise ValueError(f"{source} chat_template is empty")
        return template
    if isinstance(template, Mapping):
        if "default" in template:
            return _resolve_chat_template_value(template["default"], source=source)
        raise ValueError(f"Could not find a default chat template in {source} chat_template mapping")
    if isinstance(template, list):
        for entry in template:
            if isinstance(entry, Mapping) and entry.get("name") == "default" and "template" in entry:
                return _resolve_chat_template_value(entry["template"], source=source)
        raise ValueError(f"Could not find a default chat template in {source} chat_template list")
    raise ValueError(f"{source} chat_template has unsupported type {type(template).__name__}")


def render_chat_prompt(tokenizer: Any, messages: list[dict[str, Any]], *, enable_thinking: bool = False) -> str:
    """Render ``messages`` to a string with ``tokenizer.apply_chat_template``, omitting ``enable_thinking``
    only when the tokenizer's ``apply_chat_template`` signature does not accept it. Falls back to plain text
    only for a single user message when the tokenizer defines no ``chat_template``; configuration/template
    errors and multi-message requests without a template raise rather than dropping conversation roles."""
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        if _is_single_user_message(messages):
            return _plain_chat_text(messages)
        raise ValueError("tokenizer has no chat_template; cannot render multi-message or non-user conversation")
    if isinstance(template, str) and not template.strip():
        raise ValueError("tokenizer chat_template is empty")
    apply_fn = tokenizer.apply_chat_template
    kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
    if _accepts_kwarg(apply_fn, "enable_thinking"):
        kwargs["enable_thinking"] = enable_thinking
    rendered = str(apply_fn(messages, **kwargs))
    if not rendered.strip():
        raise ValueError("chat template rendered an empty prompt")
    return rendered


def _tokenize_chat_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    enable_thinking: bool = False,
    encoder_decoder: bool = False,
) -> dict[str, torch.Tensor]:
    """Apply the tokenizer's chat template when present, falling back to plain-text tokenization only
    when no ``chat_template`` is defined on the tokenizer."""
    messages = [{"role": "user", "content": prompt}]
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        inputs = tokenizer(prompt, return_tensors="pt")
        return inputs if encoder_decoder else _without_appended_eos(inputs, tokenizer, prompt)
    if isinstance(template, str) and not template.strip():
        raise ValueError("tokenizer chat_template is empty")
    apply_fn = tokenizer.apply_chat_template
    if not (_accepts_kwarg(apply_fn, "return_tensors") and _accepts_kwarg(apply_fn, "return_dict")):
        text = render_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
        return tokenizer(text, return_tensors="pt", add_special_tokens=False)
    kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    if _accepts_kwarg(apply_fn, "enable_thinking"):
        kwargs["enable_thinking"] = enable_thinking
    rendered = apply_fn(messages, **kwargs)
    if isinstance(rendered, str):
        if not rendered.strip():
            raise ValueError("chat template rendered an empty prompt")
        return tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    if isinstance(rendered, list):
        ids = torch.tensor(rendered if (rendered and isinstance(rendered[0], list)) else [rendered], dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError("chat template rendered an empty prompt")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    if isinstance(rendered, torch.Tensor):
        ids = rendered.unsqueeze(0) if rendered.ndim == 1 else rendered
        if ids.numel() == 0:
            raise ValueError("chat template rendered an empty prompt")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    if isinstance(rendered, Mapping) and "input_ids" in rendered and rendered["input_ids"].numel() == 0:
        raise ValueError("chat template rendered an empty prompt")
    return rendered


def _generation_kwargs(request: Mapping[str, Any]) -> dict[str, Any]:
    # One beam unless the request asks for more: a checkpoint's generation config may default to beam
    # search (Marian: four), while TRTMC decodes greedily.
    kwargs: dict[str, Any] = {
        "max_new_tokens": parse_int("max_new_tokens", request.get("max_new_tokens", 64), minimum=1),
        "num_beams": parse_int("num_beams", request.get("num_beams", 1), minimum=1),
    }
    rep_penalty = parse_float("repetition_penalty", request.get("repetition_penalty", 1.0),
                              minimum=0.0, exclusive_min=True)
    if rep_penalty != 1.0:
        kwargs["repetition_penalty"] = rep_penalty
    temperature = parse_float("temperature", request.get("temperature", 0.0), minimum=0.0)
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature)
        if request.get("top_k") is not None:
            kwargs["top_k"] = parse_int("top_k", request["top_k"], minimum=0)
        if request.get("top_p") is not None:
            kwargs["top_p"] = parse_float("top_p", request["top_p"], minimum=0.0, exclusive_min=True, maximum=1.0)
        if request.get("min_p") is not None:
            kwargs["min_p"] = parse_float("min_p", request["min_p"], minimum=0.0, maximum=1.0)
    else:
        kwargs["do_sample"] = False
    seed = parse_int("seed", request.get("seed", -1))
    if seed >= 0:
        torch.manual_seed(seed)
    return kwargs


def _language_controls(tokenizer: Any, request: Mapping[str, Any]) -> tuple[dict[str, int], int | None]:
    """NLLB/M2M-style translation controls of a request, applied as the family reference applies them:
    the tokenizer's source language (else the source token replacing the final unknown token), and the
    target language as the forced first decoder token. Returns (generate kwargs, manual source id)."""
    def explicit(name: str) -> int | None:
        value = request.get(name)
        if value is None:
            return None
        parsed = parse_int(name, value)
        return None if parsed < 0 else parsed

    source, target = request.get("source_language"), request.get("target_language")
    source_id, target_id = explicit("source_language_token_id"), explicit("forced_bos_token_id")
    manual = None
    if source_id is not None and source is None:
        source = tokenizer.convert_ids_to_tokens(source_id)
    if source is not None:
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = source
        elif source_id is not None and request.get("source_language_placement") == "replace-final-unk":
            manual = source_id
    if target is not None and hasattr(tokenizer, "src_lang"):
        resolved = tokenizer.convert_tokens_to_ids(target)
        if target_id is not None and target_id != resolved:
            raise BackendError("target_language disagrees with forced_bos_token_id")
        target_id = resolved
    return ({"forced_bos_token_id": target_id} if target_id is not None else {}), manual


def _without_appended_eos(inputs: Any, tokenizer: Any, prompt: str) -> Any:
    """A causal LM's plain prompt without the end-of-sequence token its tokenizer appends (OLMo, XGLM): the model
    continues the prompt instead of starting a new document. An encoder's input keeps it."""
    eos = tokenizer.eos_token_id
    ids = inputs["input_ids"]
    if eos is None or ids.shape[1] < 2 or int(ids[0, -1]) != eos or prompt.endswith(str(tokenizer.eos_token)):
        return inputs
    for key in list(inputs.keys()):
        inputs[key] = inputs[key][:, :-1]
    return inputs


def _place_source_language(inputs: Mapping[str, torch.Tensor], token_id: int | None, tokenizer: Any) -> None:
    if token_id is None:
        return
    ids, mask = inputs["input_ids"], inputs.get("attention_mask")
    for row in range(int(ids.shape[0])):
        index = int(ids.shape[1]) - 1 if mask is None else int(mask[row].nonzero()[-1].item())
        if int(ids[row, index]) not in (token_id, getattr(tokenizer, "unk_token_id", None)):
            raise BackendError("the tokenizer did not emit a source-language placeholder")
        ids[row, index] = token_id


class TextGeneration:
    """``generate`` for causal LMs, encoder-decoders, and image-text-to-text models.

    ``model_only_ms`` is ``model.generate`` after tokenization/image preprocessing; torch.compile
    references of causal LMs generate with a static KV cache when the architecture supports one.
    """

    def __init__(self, spec: ReferenceSpec) -> None:
        require_generic_support(spec)
        import transformers

        self.spec = spec
        config = transformers.AutoConfig.from_pretrained(spec.model, **spec.pretrained_kwargs())
        kwargs = spec.model_kwargs()
        if hasattr(config, "vision_config"):
            # processor_kwargs (for example max_pixels) must match the candidate's declared image budget.
            self.processor = transformers.AutoProcessor.from_pretrained(
                spec.model, **spec.pretrained_kwargs(), **dict(spec.options.get("processor_kwargs", {})))
            self.tokenizer = self.processor.tokenizer
            model_cls = transformers.AutoModelForImageTextToText
        else:
            self.processor = None
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
            model_cls = (transformers.AutoModelForSeq2SeqLM if config.is_encoder_decoder
                         else transformers.AutoModelForCausalLM)
        self.config = config
        self.encoder_decoder = bool(config.is_encoder_decoder)
        raw_model = model_cls.from_pretrained(spec.model, **kwargs, device_map=spec.device_map).eval()
        self.max_length = encoder_input_limit(self.tokenizer, config, model=raw_model)
        self.vocab_size = _embedding_vocab_size(raw_model, getattr(config, "vocab_size", None))
        self.model = maybe_compile(raw_model, spec)
        # The strong compiled baseline for causal LMs: a static KV cache (fixed shapes the compiled
        # forward reuses); models that cannot use one fall back to the dynamic cache.
        self.static_cache = spec.mode == "compile" and not self.encoder_decoder and self.processor is None

    def _inputs(self, request: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if request.get("prompt") is not None and request.get("token_ids") is not None:
            raise BackendError("specify either prompt or token_ids, not both")
        if request.get("token_ids") is not None:
            task = getattr(getattr(self, "spec", None), "task", None)
            if task is not None and not accepts_token_ids("generate", task):
                raise BackendError(f"task {task!r} requires prompt text, not token_ids")
            if request.get("image_path"):
                raise BackendError("token_ids cannot be combined with image_path")
            if request.get("use_chat_template"):
                raise BackendError("token_ids cannot be combined with use_chat_template")
            raw_ids = _validate_raw_token_ids(
                request["token_ids"],
                model=getattr(self, "model", None),
                tokenizer=getattr(self, "tokenizer", None),
                config=getattr(self, "config", None),
                vocab_size=getattr(self, "vocab_size", None),
                declared_limit=getattr(self, "max_length", None),
            )
            input_ids = torch.tensor([raw_ids], dtype=torch.long)
            return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        prompt = str(required(request, "prompt"))
        image_path = request.get("image_path")
        # Vision-capable checkpoints (a vision_config) still take text-only requests as plain text:
        # the chat template applies only with an image or when the request asks for it.
        if self.processor is not None and image_path:
            # An empty prompt is the image alone (OCR models that read a page without an instruction).
            image = load_image(image_path)
            content: list[dict[str, Any]] = [{"type": "image", "image": image}]
            if prompt:
                content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            proc_template = getattr(self.processor, "chat_template", None)
            tok_template = getattr(self.tokenizer, "chat_template", None)
            has_template = proc_template is not None or tok_template is not None
            if has_template and hasattr(self.processor, "apply_chat_template"):
                template_kwargs: dict[str, Any] = {
                    "add_generation_prompt": True,
                    "tokenize": True,
                    "return_dict": True,
                    "return_tensors": "pt",
                }
                if proc_template is None and tok_template is not None:
                    template_kwargs["chat_template"] = _resolve_chat_template_value(tok_template, source="tokenizer")
                elif isinstance(proc_template, str) and not proc_template.strip():
                    raise ValueError("processor chat_template is empty")
                return self.processor.apply_chat_template(messages, **template_kwargs)
            return self.processor(text=prompt, images=image, return_tensors="pt")
        if image_path:
            raise BackendError("image_path requires an image-text-to-text model")
        if request.get("use_chat_template"):
            return _tokenize_chat_prompt(
                self.tokenizer,
                prompt,
                enable_thinking=bool(request.get("enable_thinking", False)),
                encoder_decoder=self.encoder_decoder,
            )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        return inputs if self.encoder_decoder else _without_appended_eos(inputs, self.tokenizer, prompt)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        # Validate generation budgets before model invocation so malformed raw inputs raise BackendError (422)
        # instead of tripping compile-mode BackendUnavailable (503).
        gen_kwargs = _generation_kwargs(request)
        language, manual_source = (_language_controls(self.tokenizer, request) if self.encoder_decoder
                                   else ({}, None))
        inputs = self._inputs(request)
        _place_source_language(inputs, manual_source, self.tokenizer)
        if not self.encoder_decoder:
            pos_limit = _position_embedding_limit(getattr(self, "model", None))
            prompt_len = int(inputs["input_ids"].shape[1])
            if pos_limit is not None and prompt_len + gen_kwargs["max_new_tokens"] - 1 > pos_limit:
                raise BackendError(
                    f"input length ({prompt_len}) + max_new_tokens ({gen_kwargs['max_new_tokens']}) "
                    f"exceeds model position embedding limit ({pos_limit})"
                )
        inputs = (
            inputs.to(self.spec.device)
            if hasattr(inputs, "to")
            else {k: v.to(self.spec.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        )
        # max_new_tokens excludes the decoder start token, as TRTMC's budget does: the same work.
        kwargs = {**gen_kwargs, **language}
        if self.static_cache:
            try:
                output, model_ms = timed(lambda: self.model.generate(**inputs, **kwargs, cache_implementation="static"))
            except Exception:  # noqa: BLE001 - this architecture has no static cache: keep the dynamic one
                self.static_cache = False
        if not self.static_cache:
            output, model_ms = timed(lambda: self.model.generate(**inputs, **kwargs))
        prompt_tokens = 0 if self.encoder_decoder else int(inputs["input_ids"].shape[1])
        token_ids = output[0, prompt_tokens:].tolist()
        if self.encoder_decoder:
            token_ids = self._strip_start_and_eos(token_ids)
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return invocation({"output_tokens": len(token_ids), "token_ids": token_ids, "text": text},
                          model_ms, prompt_tokens=int(inputs["input_ids"].shape[1]),
                          kv_cache="static" if self.static_cache else "dynamic")


    def _strip_start_and_eos(self, token_ids: list[int]) -> list[int]:
        """Encoder-decoder output as TRTMC reports it: no decoder start token, no trailing EOS/pad
        (the release baseline's ``strip-start-and-eos`` policy)."""
        config = self.model.generation_config
        if token_ids and token_ids[0] == getattr(config, "decoder_start_token_id", None):
            token_ids = token_ids[1:]
        eos = getattr(config, "eos_token_id", None)
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {getattr(config, "pad_token_id", None)}
        while token_ids and token_ids[-1] in stops:
            token_ids = token_ids[:-1]
        return token_ids


class Translation(TextGeneration):
    """``translate``: ``source_text`` into ``target_language`` (NLLB-style language tokens)."""

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        if "source_language" in request and hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = request["source_language"]
        inputs = self.tokenizer(str(required(request, "source_text")), return_tensors="pt").to(self.spec.device)
        kwargs = _generation_kwargs(request)
        if "target_language" in request:
            kwargs["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids(request["target_language"])
        output, model_ms = timed(lambda: self.model.generate(**inputs, **kwargs))
        token_ids = output[0].tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return invocation({"output_tokens": len(token_ids), "token_ids": token_ids, "text": text}, model_ms)


_PADDING_SHIFTED_POSITION_MODELS = frozenset({
    "roberta",
    "xlm-roberta",
    "xlm-roberta-xl",
    "camembert",
    "mpnet",
    "longformer",
    "bartpho",
    "roberta-prelayernorm",
})


def _unwrap_compiled_model(model: Any) -> Any:
    return getattr(model, "_orig_mod", model)


def _position_embedding_limit(model: Any) -> int | None:
    """Effective maximum sequence length imposed by learned position-embedding tables on ``model``."""
    base = _unwrap_compiled_model(model)
    named_modules = getattr(base, "named_modules", None)
    if not callable(named_modules):
        return None
    limit: int | None = None
    for name, module in named_modules():
        if not isinstance(module, torch.nn.Embedding):
            continue
        lname = name.lower()
        if "relative" in lname or "bias" in lname:
            continue
        if not (
            "position_embedding" in lname
            or "embed_positions" in lname
            or "pos_embed" in lname
            or lname.endswith("wpe")
        ):
            continue
        num = getattr(module, "num_embeddings", None)
        if not isinstance(num, int) or num <= 0:
            continue
        padding_idx = getattr(module, "padding_idx", None)
        offset = getattr(module, "offset", None)
        if isinstance(padding_idx, int) and not isinstance(padding_idx, bool) and padding_idx >= 0:
            usable = max(num - padding_idx - 1, 0)
        elif isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0:
            usable = max(num - offset, 0)
        else:
            usable = num
        limit = usable if limit is None else min(limit, usable)
    return limit


def _config_position_limit(config: Any) -> int | None:
    if config is None:
        return None
    for attr in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"):
        positions = getattr(config, attr, None)
        if isinstance(positions, int) and not isinstance(positions, bool) and positions > 0:
            model_type = str(getattr(config, "model_type", "") or "").lower()
            pad_id = getattr(config, "pad_token_id", None)
            if (
                model_type in _PADDING_SHIFTED_POSITION_MODELS
                and isinstance(pad_id, int)
                and not isinstance(pad_id, bool)
                and pad_id >= 0
            ):
                return max(positions - pad_id - 1, 0)
            return int(positions)
    return None


def encoder_input_limit(tokenizer: Any, config: Any, model: Any = None) -> int | None:
    """Effective tokens an encoder/model accepts: the tightest verified limit across tokenizer, position tables,
    and model config (accounting for reserved padding/offset positions)."""
    candidates: list[int] = []
    declared = getattr(tokenizer, "model_max_length", None)
    if isinstance(declared, int) and not isinstance(declared, bool) and 0 < declared < 1_000_000:
        candidates.append(declared)
    table_limit = _position_embedding_limit(model) if model is not None else None
    if table_limit is not None:
        candidates.append(table_limit)
    cfg_limit = _config_position_limit(config)
    if cfg_limit is not None:
        candidates.append(cfg_limit)
    return min(candidates) if candidates else None


def _embedding_vocab_size(model: Any, fallback: int | None = None) -> int | None:
    base = _unwrap_compiled_model(model)
    getter = getattr(base, "get_input_embeddings", None)
    if callable(getter):
        try:
            embeddings = getter()
        except Exception:  # noqa: BLE001
            embeddings = None
        num_embeddings = getattr(embeddings, "num_embeddings", None)
        if isinstance(num_embeddings, int) and num_embeddings > 0:
            return num_embeddings
        weight = getattr(embeddings, "weight", None)
        shape = getattr(weight, "shape", None)
        if shape and isinstance(shape[0], int) and shape[0] > 0:
            return int(shape[0])
    config_vocab = getattr(getattr(base, "config", None), "vocab_size", None)
    if isinstance(config_vocab, int) and config_vocab > 0:
        return config_vocab
    return fallback if isinstance(fallback, int) and fallback > 0 else None


def _validate_raw_token_ids(
    raw_ids: Any,
    *,
    model: Any,
    tokenizer: Any = None,
    config: Any = None,
    vocab_size: int | None = None,
    declared_limit: int | None = None,
) -> list[int]:
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or not all(isinstance(t, int) and not isinstance(t, bool) for t in raw_ids)
    ):
        raise BackendError("token_ids must be a non-empty list of integers")
    bound_vocab = _embedding_vocab_size(model, vocab_size)
    if bound_vocab is None:
        raise BackendError(
            "raw token_ids require a model with an explicit embedding vocabulary bound; send prompt instead"
        )
    for token_id in raw_ids:
        if token_id < 0 or token_id >= bound_vocab:
            raise BackendError(f"token_id {token_id} out of range for model embeddings ([0, {bound_vocab}))")
    model_config = config if config is not None else getattr(_unwrap_compiled_model(model), "config", None)
    derived_limit = encoder_input_limit(tokenizer, model_config, model=model)
    table_limit = _position_embedding_limit(model)
    limits = [
        value for value in (declared_limit, derived_limit, table_limit)
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    effective_limit = min(limits) if limits else None
    if effective_limit is None or effective_limit <= 0:
        raise BackendError(
            "raw token_ids require a verified model sequence length limit; send prompt instead"
        )
    if len(raw_ids) > effective_limit:
        raise BackendError(
            f"token_ids length {len(raw_ids)} exceeds model sequence limit ({effective_limit})"
        )
    return list(raw_ids)


class TextEncoder:
    """``encode`` (first-token hidden state, TRTMC ``feature_kind: token``; every token's with the
    ``all_tokens`` option, as ``text_to_token_features`` returns them) and ``embed`` (attention-mask mean pool,
    L2-normalized, ``feature_kind: pooled``); both report ``values``."""

    def __init__(self, spec: ReferenceSpec) -> None:
        import transformers

        require_generic_support(spec)
        self.spec = spec
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        config = transformers.AutoConfig.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.config = config
        model_cls = transformers.AutoModel
        if config.model_type == "dpr" and config.architectures:
            # AutoModel maps every DPR checkpoint to the question encoder; use the declared encoder.
            model_cls = getattr(transformers, config.architectures[0])
        model = model_cls.from_pretrained(spec.model, **spec.model_kwargs(), device_map=spec.device_map)
        self.max_length = encoder_input_limit(self.tokenizer, config, model=model)
        self.vocab_size = _embedding_vocab_size(model, getattr(config, "vocab_size", None))
        self.model = maybe_compile(model.eval(), spec)
        # Remote-code embedding models may return a causal-LM output; they need hidden states requested.
        self.forward_kwargs: dict[str, Any] = {}

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        if request.get("prompt") is not None and request.get("token_ids") is not None:
            raise BackendError("specify either prompt or token_ids, not both")
        pooled = self.spec.operation == "embed"
        if request.get("token_ids") is not None:
            if pooled:
                raise BackendError("embed requires prompt text, not token_ids")
            task = getattr(getattr(self, "spec", None), "task", None)
            if task is not None and not accepts_token_ids("encode", task):
                raise BackendError(f"task {task!r} requires prompt text, not token_ids")
            raw_ids = _validate_raw_token_ids(
                request["token_ids"],
                model=self.model,
                tokenizer=getattr(self, "tokenizer", None),
                config=getattr(self, "config", None),
                vocab_size=getattr(self, "vocab_size", None),
                declared_limit=getattr(self, "max_length", None),
            )
            input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
            batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        else:
            batch = self.tokenizer(str(required(request, "prompt")), return_tensors="pt", truncation=self.max_length is not None,
                                   max_length=self.max_length).to(self.spec.device)
        all_tokens = not pooled and bool(self.spec.options.get("all_tokens"))

        def run() -> torch.Tensor:
            outputs = self.model(**batch, **self.forward_kwargs)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None and not all_tokens and getattr(outputs, "pooler_output", None) is not None:
                return outputs.pooler_output  # DPR encoders return only the pooled first-token representation
            if hidden is None:
                if getattr(outputs, "hidden_states", None) is None:
                    self.forward_kwargs = {"output_hidden_states": True}
                    outputs = self.model(**batch, **self.forward_kwargs)
                if getattr(outputs, "hidden_states", None) is None:
                    raise BackendError(f"{type(outputs).__name__} exposes no hidden states to pool")
                hidden = outputs.hidden_states[-1]
            if all_tokens:
                return hidden[0]
            if not pooled:
                return hidden[:, 0]
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            return torch.nn.functional.normalize(((hidden * mask).sum(1) / mask.sum(1)).float(), dim=-1)

        output, model_ms = timed(run)
        observation = tensor_observation(output, artifact_base)
        # Same fields the TRTMC worker reports for TextToEmbedding / pooled or token features.
        # Every token's features are row-major [tokens, dim], as TRTMC returns them.
        values = output.float().flatten() if all_tokens else output[0].float()
        observation.update(dim=int(output.shape[-1]), values=values.tolist(), feature_kind="pooled" if pooled else "token")
        return invocation(observation, model_ms)


class Reranker:
    """``rerank``: cross-encoder logits for ``query`` against ``documents`` (input order)."""

    def __init__(self, spec: ReferenceSpec) -> None:
        import transformers

        require_generic_support(spec)
        self.spec = spec
        kwargs = spec.pretrained_kwargs()
        self.processor = transformers.AutoProcessor.from_pretrained(
            spec.model, **kwargs, **dict(spec.options.get("processor_kwargs", {})))
        self.model = maybe_compile(transformers.AutoModelForSequenceClassification.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        query = str(required(request, "query"))
        documents = [str(document) for document in required(request, "documents")]
        if hasattr(self.processor, "process_queries_documents_crossencoder"):
            batch = self.processor.process_queries_documents_crossencoder(
                [{"question": query, "doc_text": document, "doc_image": ""} for document in documents])
        else:
            batch = self.processor([query] * len(documents), documents, padding=True, truncation=True,
                                   return_tensors="pt")
        batch = {key: value.to(self.spec.device) if hasattr(value, "to") else value for key, value in batch.items()}
        logits, model_ms = timed(lambda: self.model(**batch).logits.float().view(-1))
        scores = logits.cpu().tolist()
        return invocation({"documents": len(documents), "scores": scores, "order": "input_documents"}, model_ms)
