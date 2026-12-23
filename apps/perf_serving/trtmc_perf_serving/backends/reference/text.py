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
    parse_seed,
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
            parts.append(
                "".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, Mapping) and item.get("type") == "text"
                )
            )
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
        raise ValueError(
            f"Could not find a default chat template in {source} chat_template mapping"
        )
    if isinstance(template, list):
        for entry in template:
            if (
                isinstance(entry, Mapping)
                and entry.get("name") == "default"
                and "template" in entry
            ):
                return _resolve_chat_template_value(entry["template"], source=source)
        raise ValueError(f"Could not find a default chat template in {source} chat_template list")
    raise ValueError(f"{source} chat_template has unsupported type {type(template).__name__}")


def render_chat_prompt(
    tokenizer: Any, messages: list[dict[str, Any]], *, enable_thinking: bool = False
) -> str:
    """Render ``messages`` to a string with ``tokenizer.apply_chat_template``, omitting ``enable_thinking``
    only when the tokenizer's ``apply_chat_template`` signature does not accept it. Falls back to plain text
    only for a single user message when the tokenizer defines no ``chat_template``; configuration/template
    errors and multi-message requests without a template raise rather than dropping conversation roles."""
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        if _is_single_user_message(messages):
            return _plain_chat_text(messages)
        raise ValueError(
            "tokenizer has no chat_template; cannot render multi-message or non-user conversation"
        )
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
    # Render to string first whenever the tokenizer supports tokenize=False so whitespace-only templates
    # are rejected before tokenization (ByteLevel tokenizers otherwise encode spaces into valid token IDs).
    if _accepts_kwarg(apply_fn, "tokenize") or not (
        _accepts_kwarg(apply_fn, "return_tensors") and _accepts_kwarg(apply_fn, "return_dict")
    ):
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
        ids = torch.tensor(
            rendered if (rendered and isinstance(rendered[0], list)) else [rendered],
            dtype=torch.long,
        )
        if ids.numel() == 0:
            raise ValueError("chat template rendered an empty prompt")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    if isinstance(rendered, torch.Tensor):
        ids = rendered.unsqueeze(0) if rendered.ndim == 1 else rendered
        if ids.numel() == 0:
            raise ValueError("chat template rendered an empty prompt")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    if (
        isinstance(rendered, Mapping)
        and "input_ids" in rendered
        and rendered["input_ids"].numel() == 0
    ):
        raise ValueError("chat template rendered an empty prompt")
    return rendered


def _generation_kwargs(request: Mapping[str, Any]) -> dict[str, Any]:
    # One beam unless the request asks for more: a checkpoint's generation config may default to beam
    # search (Marian: four), while TRTMC decodes greedily.
    kwargs: dict[str, Any] = {
        "max_new_tokens": parse_int("max_new_tokens", request.get("max_new_tokens", 64), minimum=0),
        "num_beams": parse_int("num_beams", request.get("num_beams", 1), minimum=1),
    }
    rep_penalty = parse_float(
        "repetition_penalty",
        request.get("repetition_penalty", 1.0),
        minimum=0.0,
        exclusive_min=True,
    )
    if rep_penalty != 1.0:
        kwargs["repetition_penalty"] = rep_penalty
    temperature = parse_float("temperature", request.get("temperature", 0.0), minimum=0.0)
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature)
        if request.get("top_k") is not None:
            kwargs["top_k"] = parse_int("top_k", request["top_k"], minimum=0)
        if request.get("top_p") is not None:
            kwargs["top_p"] = parse_float(
                "top_p", request["top_p"], minimum=0.0, exclusive_min=True, maximum=1.0
            )
        if request.get("min_p") is not None:
            kwargs["min_p"] = parse_float("min_p", request["min_p"], minimum=0.0, maximum=1.0)
    else:
        kwargs["do_sample"] = False
    seed = parse_seed("seed", request.get("seed", -1))
    if seed >= 0:
        torch.manual_seed(seed)
    return kwargs


def _language_controls(
    tokenizer: Any, request: Mapping[str, Any]
) -> tuple[dict[str, int], int | None]:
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
        elif (
            source_id is not None
            and request.get("source_language_placement") == "replace-final-unk"
        ):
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
    if (
        eos is None
        or ids.shape[1] < 2
        or int(ids[0, -1]) != eos
        or prompt.endswith(str(tokenizer.eos_token))
    ):
        return inputs
    for key in list(inputs.keys()):
        inputs[key] = inputs[key][:, :-1]
    return inputs


def _place_source_language(
    inputs: Mapping[str, torch.Tensor], token_id: int | None, tokenizer: Any
) -> None:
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
        image_text_mapping = getattr(
            getattr(transformers, "AutoModelForImageTextToText", None), "_model_mapping", ()
        )
        if hasattr(config, "vision_config") or type(config) in image_text_mapping:
            # processor_kwargs (for example max_pixels) must match the candidate's declared image budget.
            self.processor = transformers.AutoProcessor.from_pretrained(
                spec.model,
                **spec.pretrained_kwargs(),
                **dict(spec.options.get("processor_kwargs", {})),
            )
            self.tokenizer = self.processor.tokenizer
            model_cls = transformers.AutoModelForImageTextToText
        else:
            self.processor = None
            try:
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    spec.model, **spec.pretrained_kwargs()
                )
            except Exception:
                entry = transformers.TOKENIZER_MAPPING.get(type(config), None)
                cls = (entry[0] or entry[1]) if isinstance(entry, tuple) else entry
                if cls is None:
                    raise
                self.tokenizer = cls.from_pretrained(spec.model, **spec.pretrained_kwargs())
            model_cls = (
                transformers.AutoModelForSeq2SeqLM
                if config.is_encoder_decoder
                else transformers.AutoModelForCausalLM
            )
        self.config = config
        self.encoder_decoder = bool(config.is_encoder_decoder)
        raw_model = model_cls.from_pretrained(
            spec.model, **kwargs, device_map=spec.device_map
        ).eval()
        self.max_length = encoder_input_limit(self.tokenizer, config, model=raw_model)
        self.vocab_size = _embedding_vocab_size(raw_model, getattr(config, "vocab_size", None))
        self.model = maybe_compile(raw_model, spec)
        # The strong compiled baseline for causal LMs: a static KV cache (fixed shapes the compiled
        # forward reuses); models that cannot use one fall back to the dynamic cache.
        self.static_cache = (
            spec.mode == "compile" and not self.encoder_decoder and self.processor is None
        )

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
                allow_empty=True,
            )
            if not raw_ids:
                empty = torch.empty((1, 0), dtype=torch.long)
                return {"input_ids": empty, "attention_mask": torch.empty((1, 0), dtype=torch.long)}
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
            if (
                request.get("use_chat_template") is not False
                and has_template
                and hasattr(self.processor, "apply_chat_template")
            ):
                template_kwargs: dict[str, Any] = {
                    "add_generation_prompt": True,
                    "tokenize": True,
                    "return_dict": True,
                    "return_tensors": "pt",
                }
                try:
                    if proc_template is None and tok_template is not None:
                        template_kwargs["chat_template"] = _resolve_chat_template_value(
                            tok_template, source="tokenizer"
                        )
                    elif isinstance(proc_template, str) and not proc_template.strip():
                        raise ValueError("processor chat_template is empty")
                    return self.processor.apply_chat_template(messages, **template_kwargs)
                except ValueError as error:
                    raise BackendError(str(error)) from error
            image_token = getattr(self.processor, "image_token", None)
            try:
                try:
                    inputs = self.processor(text=prompt, images=image, return_tensors="pt")
                except ValueError:
                    if isinstance(image_token, str) and image_token and image_token not in prompt:
                        inputs = self.processor(
                            text=f"{image_token}{prompt}", images=image, return_tensors="pt"
                        )
                    else:
                        raise
                cfg = getattr(self, "config", None)
                image_token_id = getattr(cfg, "image_token_index", None)
                if image_token_id is None:
                    image_token_id = getattr(cfg, "image_token_id", None)
                # Only inject image_token when the processor itself emitted zero image tokens (avoids changing PaliGemma's prefix).
                if (
                    isinstance(image_token, str)
                    and image_token
                    and image_token not in prompt
                    and isinstance(image_token_id, int)
                    and not isinstance(image_token_id, bool)
                    and "input_ids" in inputs
                    and not bool((inputs["input_ids"] == image_token_id).any().item())
                ):
                    processor_text = f"{image_token}\n{prompt}" if prompt else image_token
                    inputs = self.processor(text=processor_text, images=image, return_tensors="pt")
            except ValueError as error:
                raise BackendError(str(error)) from error
            return inputs
        if image_path:
            raise BackendError("image_path requires an image-text-to-text model")
        if request.get("use_chat_template"):
            try:
                return _tokenize_chat_prompt(
                    self.tokenizer,
                    prompt,
                    enable_thinking=bool(request.get("enable_thinking", False)),
                    encoder_decoder=self.encoder_decoder,
                )
            except ValueError as error:
                raise BackendError(str(error)) from error
        inputs = self.tokenizer(prompt, return_tensors="pt")
        return (
            inputs
            if self.encoder_decoder
            else _without_appended_eos(inputs, self.tokenizer, prompt)
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        # Validate generation budgets before model invocation so malformed raw inputs raise BackendError (422)
        # instead of tripping compile-mode BackendUnavailable (503).
        gen_kwargs = _generation_kwargs(request)
        language, manual_source = (
            _language_controls(self.tokenizer, request) if self.encoder_decoder else ({}, None)
        )
        inputs = self._inputs(request)
        prompt_len = int(inputs["input_ids"].shape[1])
        if prompt_len > 0:
            if manual_source is not None:
                bound_vocab = _embedding_vocab_size(
                    getattr(self, "model", None), getattr(self, "vocab_size", None)
                )
                if bound_vocab is not None and (manual_source < 0 or manual_source >= bound_vocab):
                    raise BackendError(
                        f"source_language_token_id {manual_source} out of range for model embeddings ([0, {bound_vocab}))"
                    )
            _place_source_language(inputs, manual_source, self.tokenizer)
        max_new = gen_kwargs["max_new_tokens"]
        if self.encoder_decoder:
            enc_limit = _position_embedding_limit(getattr(self, "model", None), scope="encoder")
            if enc_limit is not None and prompt_len > enc_limit:
                raise BackendError(
                    f"input length ({prompt_len}) exceeds encoder position embedding limit ({enc_limit})"
                )
            dec_limit = _position_embedding_limit(getattr(self, "model", None), scope="decoder")
            if dec_limit is not None and max_new > dec_limit:
                raise BackendError(
                    f"max_new_tokens ({max_new}) exceeds decoder position embedding limit ({dec_limit})"
                )
        else:
            pos_limit = _position_embedding_limit(getattr(self, "model", None), scope="text")
            needed = prompt_len if max_new == 0 else prompt_len + max_new - 1
            if pos_limit is not None and needed > pos_limit:
                raise BackendError(
                    f"input length ({prompt_len}) + max_new_tokens ({max_new}) "
                    f"exceeds model position embedding limit ({pos_limit})"
                )
        if max_new == 0 or prompt_len == 0:
            return invocation(
                {"output_tokens": 0, "token_ids": [], "text": ""},
                0.0,
                prompt_tokens=prompt_len,
                kv_cache="static" if self.static_cache else "dynamic",
                _no_model_call=True,
            )
        inputs = (
            inputs.to(self.spec.device)
            if hasattr(inputs, "to")
            else {k: v.to(self.spec.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        )
        # max_new_tokens excludes the decoder start token, as TRTMC's budget does: the same work.
        kwargs = {**gen_kwargs, **language}
        gen_cfg = getattr(self.model, "generation_config", None)
        if getattr(gen_cfg, "stop_strings", None) and "tokenizer" not in kwargs:
            kwargs["tokenizer"] = self.tokenizer
        if self.static_cache:
            try:
                output, model_ms = timed(
                    lambda: self.model.generate(**inputs, **kwargs, cache_implementation="static")
                )
            except Exception:  # noqa: BLE001 - this architecture has no static cache: keep the dynamic one
                self.static_cache = False
        if not self.static_cache:
            output, model_ms = timed(lambda: self.model.generate(**inputs, **kwargs))
        prompt_tokens = 0 if self.encoder_decoder else int(inputs["input_ids"].shape[1])
        token_ids = output[0, prompt_tokens:].tolist()
        if self.encoder_decoder:
            token_ids = self._strip_start_and_eos(token_ids)
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return invocation(
            {"output_tokens": len(token_ids), "token_ids": token_ids, "text": text},
            model_ms,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            kv_cache="static" if self.static_cache else "dynamic",
        )

    def _strip_start_and_eos(self, token_ids: list[int]) -> list[int]:
        """Encoder-decoder output as TRTMC reports it: no decoder start token, no trailing EOS/pad
        (the release baseline's ``strip-start-and-eos`` policy)."""
        config = self.model.generation_config
        if token_ids and token_ids[0] == getattr(config, "decoder_start_token_id", None):
            token_ids = token_ids[1:]
        eos = getattr(config, "eos_token_id", None)
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {
            getattr(config, "pad_token_id", None)
        }
        while token_ids and token_ids[-1] in stops:
            token_ids = token_ids[:-1]
        return token_ids


class Translation(TextGeneration):
    """``translate``: ``source_text`` into ``target_language`` (NLLB-style language tokens)."""

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        kwargs = _generation_kwargs(request)
        if "source_language" in request and hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = request["source_language"]
        inputs = self.tokenizer(str(required(request, "source_text")), return_tensors="pt")
        prompt_len = int(inputs["input_ids"].shape[1])
        enc_limit = _position_embedding_limit(getattr(self, "model", None), scope="encoder")
        if enc_limit is not None and prompt_len > enc_limit:
            raise BackendError(
                f"input length ({prompt_len}) exceeds encoder position embedding limit ({enc_limit})"
            )
        dec_limit = _position_embedding_limit(getattr(self, "model", None), scope="decoder")
        if dec_limit is not None and kwargs["max_new_tokens"] > dec_limit:
            raise BackendError(
                f"max_new_tokens ({kwargs['max_new_tokens']}) exceeds decoder position embedding limit ({dec_limit})"
            )
        if kwargs["max_new_tokens"] == 0 or prompt_len == 0:
            return invocation(
                {"output_tokens": 0, "token_ids": [], "text": ""}, 0.0, _no_model_call=True
            )
        inputs = inputs.to(self.spec.device)
        if "target_language" in request:
            kwargs["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids(
                request["target_language"]
            )
        output, model_ms = timed(lambda: self.model.generate(**inputs, **kwargs))
        token_ids = output[0].tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return invocation(
            {"output_tokens": len(token_ids), "token_ids": token_ids, "text": text}, model_ms
        )


_NON_TEXT_PATH_TOKENS = frozenset(
    {
        "vision",
        "visual",
        "image",
        "audio",
        "speech",
        "patch",
        "projector",
        "connector",
    }
)


def _unwrap_compiled_model(model: Any) -> Any:
    return getattr(model, "_orig_mod", model)


def _is_non_text_module_path(name: str) -> bool:
    for part in name.lower().split("."):
        if any(token in part for token in _NON_TEXT_PATH_TOKENS):
            return True
    return False


def _position_embedding_roots(base: Any, *, scope: str) -> tuple[Any, str]:
    if scope == "encoder":
        getter = getattr(base, "get_encoder", None)
        if callable(getter):
            try:
                enc = getter()
            except Exception:  # noqa: BLE001
                enc = None
            if enc is not None and hasattr(enc, "named_modules"):
                return enc, "all"
        inner = getattr(base, "model", base)
        enc = getattr(inner, "encoder", None)
        if enc is not None and hasattr(enc, "named_modules"):
            return enc, "all"
        return base, "encoder"
    if scope == "decoder":
        getter = getattr(base, "get_decoder", None)
        if callable(getter):
            try:
                dec = getter()
            except Exception:  # noqa: BLE001
                dec = None
            if dec is not None and hasattr(dec, "named_modules"):
                return dec, "all"
        inner = getattr(base, "model", base)
        dec = getattr(inner, "decoder", None)
        if dec is not None and hasattr(dec, "named_modules"):
            return dec, "all"
        return base, "decoder"
    # Multimodal wrappers expose the language stack separately from vision/audio towers.
    for container in (base, getattr(base, "model", None)):
        if container is None:
            continue
        for attr in ("language_model", "text_model"):
            sub = getattr(container, attr, None)
            if sub is not None and hasattr(sub, "named_modules"):
                return sub, "text"
    return base, "text"


def _position_embedding_limit(model: Any, *, scope: str = "text") -> int | None:
    """Effective maximum sequence length imposed by learned position-embedding tables on ``model``."""
    base = _unwrap_compiled_model(model)
    root, path_filter = _position_embedding_roots(base, scope=scope)
    named_modules = getattr(root, "named_modules", None)
    if not callable(named_modules):
        return None
    limit: int | None = None
    for name, module in named_modules():
        if not isinstance(module, torch.nn.Embedding):
            continue
        lname = name.lower()
        if _is_non_text_module_path(lname):
            continue
        if path_filter == "encoder" and ("encoder" not in lname or "decoder" in lname):
            continue
        if path_filter == "decoder" and ("decoder" not in lname or "encoder" in lname):
            continue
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
    text_cfg = getattr(config, "text_config", None)
    target = text_cfg if text_cfg is not None else config
    for attr in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"):
        positions = getattr(target, attr, None)
        if isinstance(positions, int) and not isinstance(positions, bool) and positions > 0:
            return int(positions)
    return None


def encoder_input_limit(tokenizer: Any, config: Any, model: Any = None) -> int | None:
    """Effective tokens an encoder/model accepts: the tightest verified limit across tokenizer, position tables,
    and model config (accounting for reserved padding/offset positions)."""
    candidates: list[int] = []
    declared = getattr(tokenizer, "model_max_length", None)
    if isinstance(declared, int) and not isinstance(declared, bool) and 0 < declared < 1_000_000:
        candidates.append(declared)
    scope = "encoder" if getattr(config, "is_encoder_decoder", False) else "text"
    table_limit = _position_embedding_limit(model, scope=scope) if model is not None else None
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
    cfg = getattr(base, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    for source in (text_cfg, cfg):
        config_vocab = getattr(source, "vocab_size", None)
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
    allow_empty: bool = False,
) -> list[int]:
    if (
        not isinstance(raw_ids, list)
        or (not allow_empty and not raw_ids)
        or not all(isinstance(t, int) and not isinstance(t, bool) for t in raw_ids)
    ):
        kind = "a list of integers" if allow_empty else "a non-empty list of integers"
        raise BackendError(f"token_ids must be {kind}")
    if not raw_ids:
        return []
    bound_vocab = _embedding_vocab_size(model, vocab_size)
    if bound_vocab is None:
        raise BackendError(
            "raw token_ids require a model with an explicit embedding vocabulary bound; send prompt instead"
        )
    for token_id in raw_ids:
        if token_id < 0 or token_id >= bound_vocab:
            raise BackendError(
                f"token_id {token_id} out of range for model embeddings ([0, {bound_vocab}))"
            )
    model_config = (
        config if config is not None else getattr(_unwrap_compiled_model(model), "config", None)
    )
    scope = "encoder" if getattr(model_config, "is_encoder_decoder", False) else "text"
    derived_limit = encoder_input_limit(tokenizer, model_config, model=model)
    table_limit = _position_embedding_limit(model, scope=scope)
    limits = [
        value
        for value in (declared_limit, derived_limit, table_limit)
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
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            spec.model, **spec.pretrained_kwargs()
        )
        config = transformers.AutoConfig.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.config = config
        model_cls = transformers.AutoModel
        if config.model_type == "dpr" and config.architectures:
            # AutoModel maps every DPR checkpoint to the question encoder; use the declared encoder.
            model_cls = getattr(transformers, config.architectures[0])
        model = model_cls.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map
        )
        if getattr(config, "is_encoder_decoder", False) and hasattr(model, "get_encoder"):
            # Encoder-decoder checkpoints expect decoder_input_ids on full forward; text encoding benchmarks the encoder.
            model = model.get_encoder()
        elif hasattr(model, "text_model"):
            # Dual-tower vision-text checkpoints (e.g. GroupViT) require pixel_values on full forward; run text_model.
            model = model.text_model
        if hasattr(model, "set_default_language"):
            languages = getattr(config, "languages", None) or ()
            default_lang = getattr(config, "default_language", None) or (
                "en_XX" if "en_XX" in languages else (languages[0] if languages else None)
            )
            if default_lang:
                model.set_default_language(default_lang)
        self.max_length = encoder_input_limit(self.tokenizer, config, model=model)
        if self.max_length is None and spec.options.get("max_sequence_length"):
            self.max_length = parse_int(
                "max_sequence_length", spec.options["max_sequence_length"], minimum=1
            )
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
            batch = self.tokenizer(
                str(required(request, "prompt")),
                return_tensors="pt",
                truncation=self.max_length is not None,
                max_length=self.max_length,
            ).to(self.spec.device)
        all_tokens = not pooled and bool(self.spec.options.get("all_tokens"))

        def run() -> torch.Tensor:
            outputs = self.model(**batch, **self.forward_kwargs)
            hidden = getattr(outputs, "last_hidden_state", None)
            if (
                hidden is None
                and not all_tokens
                and getattr(outputs, "pooler_output", None) is not None
            ):
                return (
                    outputs.pooler_output
                )  # DPR encoders return only the pooled first-token representation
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
            return torch.nn.functional.normalize(
                ((hidden * mask).sum(1) / mask.sum(1)).float(), dim=-1
            )

        output, model_ms = timed(run)
        observation = tensor_observation(output, artifact_base)
        # Same fields the TRTMC worker reports for TextToEmbedding / pooled or token features.
        # Every token's features are row-major [tokens, dim], as TRTMC returns them.
        values = output.float().flatten() if all_tokens else output[0].float()
        observation.update(
            dim=int(output.shape[-1]),
            values=values.tolist(),
            feature_kind="pooled" if pooled else "token",
        )
        return invocation(observation, model_ms)


class Reranker:
    """``rerank``: cross-encoder logits for ``query`` against ``documents`` (input order)."""

    def __init__(self, spec: ReferenceSpec) -> None:
        import transformers

        require_generic_support(spec)
        self.spec = spec
        kwargs = spec.pretrained_kwargs()
        self.processor = transformers.AutoProcessor.from_pretrained(
            spec.model, **kwargs, **dict(spec.options.get("processor_kwargs", {}))
        )
        self.model = maybe_compile(
            transformers.AutoModelForSequenceClassification.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        query = str(required(request, "query"))
        documents = [str(document) for document in required(request, "documents")]
        if hasattr(self.processor, "process_queries_documents_crossencoder"):
            batch = self.processor.process_queries_documents_crossencoder(
                [
                    {"question": query, "doc_text": document, "doc_image": ""}
                    for document in documents
                ]
            )
        else:
            batch = self.processor(
                [query] * len(documents),
                documents,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
        batch = {
            key: value.to(self.spec.device) if hasattr(value, "to") else value
            for key, value in batch.items()
        }
        logits, model_ms = timed(lambda: self.model(**batch).logits.float().view(-1))
        scores = logits.cpu().tolist()
        return invocation(
            {"documents": len(documents), "scores": scores, "order": "input_documents"}, model_ms
        )
