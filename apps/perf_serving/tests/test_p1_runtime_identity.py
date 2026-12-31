# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P1 runtime identity (TF32 numerics and tokenizer/processor metadata)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from trtmc_perf_serving import platform
from trtmc_perf_serving.backends import reference as reference_mod


class _FakeNormalizer:
    def __getstate__(self) -> bytes:
        return b'{"type":"BertNormalizer","lowercase":false,"strip_accents":null}'


class _FakeTokenizer:
    def __init__(self) -> None:
        self.name_or_path = "squeezebert/squeezebert-uncased"
        self.is_fast = False
        self.vocab_size = 30528
        self.do_lower_case = False
        self.bos_token_id = 101
        self.eos_token_id = 102
        self.unk_token_id = 100
        self.init_kwargs = {"do_lower_case": False, "strip_accents": None, "use_fast": False}
        self.backend_tokenizer = SimpleNamespace(normalizer=_FakeNormalizer())
        self.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"


class _FakeProcessor:
    def __init__(self) -> None:
        self.name_or_path = "org/vlm"
        self.tokenizer = _FakeTokenizer()
        self.image_processor = SimpleNamespace(
            do_resize=True,
            size={"height": 384, "width": 384},
            do_normalize=True,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            use_fast=True,
        )
        self.feature_extractor = SimpleNamespace(
            sampling_rate=16000,
            feature_size=80,
            do_normalize=True,
        )
        self.chat_template = None


def test_preprocessing_identity_captures_tokenizer_normalizer_and_processor() -> None:
    adapter = SimpleNamespace(processor=_FakeProcessor())
    identity = reference_mod._preprocessing_identity(adapter)
    assert identity["tokenizer"]["class"] == "_FakeTokenizer"
    assert identity["tokenizer"]["do_lower_case"] is False
    assert identity["tokenizer"]["is_fast"] is False
    assert identity["tokenizer"]["unk_token_id"] == 100
    assert identity["tokenizer"]["normalizer"]["class"] == "_FakeNormalizer"
    assert "BertNormalizer" in identity["tokenizer"]["normalizer"]["config"]
    assert identity["tokenizer"]["has_chat_template"] is True
    assert len(identity["tokenizer"]["chat_template_sha256"]) == 16

    assert identity["processor"]["class"] == "_FakeProcessor"
    assert identity["processor"]["image_processor"]["size"] == {"height": 384, "width": 384}
    assert identity["processor"]["image_processor"]["use_fast"] is True
    assert identity["processor"]["feature_extractor"]["sampling_rate"] == 16000


def test_runtime_numerics_reads_effective_torch_tf32_and_determinism_flags(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=False, deterministic=False, benchmark=True),
        ),
        get_float32_matmul_precision=lambda: "high",
        are_deterministic_algorithms_enabled=lambda: False,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    numerics = platform.runtime_numerics()
    assert numerics == {
        "tf32": True,
        "matmul_allow_tf32": True,
        "cudnn_allow_tf32": False,
        "cudnn_deterministic": False,
        "cudnn_benchmark": True,
        "float32_matmul_precision": "high",
        "deterministic_algorithms_enabled": False,
    }


def test_reference_backend_samples_runtime_numerics_after_adapter_init(monkeypatch) -> None:
    """Adapter __init__ mutations to TF32 flags MUST be reflected in describe()['numerics']."""
    state = {"tf32": False}

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False, deterministic=False, benchmark=False),
        ),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: False,
    )

    class _MutatingAdapter:
        def __init__(self, spec) -> None:
            self.spec = spec
            self.model = None
            state["tf32"] = True
            fake_torch.backends.cuda.matmul.allow_tf32 = True
            fake_torch.backends.cudnn.allow_tf32 = True

        def describe(self) -> dict:
            return {"adapter": "mutating"}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(reference_mod, "supports_generic_reference", lambda op, task: True)
    monkeypatch.setattr(reference_mod, "_ADAPTERS", {"text_generation": ("_fake_mod", "_MutatingAdapter")})
    monkeypatch.setitem(
        sys.modules,
        f"{reference_mod.__name__}._fake_mod",
        SimpleNamespace(_MutatingAdapter=_MutatingAdapter),
    )
    spec = reference_mod.ReferenceSpec(
        operation="text_generation",
        model="org/fake",
        revision="main",
        precision="bf16",
        mode="eager",
        device="cpu",
        deterministic=False,
        task="text_generation",
    )
    backend = reference_mod.ReferenceBackend(spec)
    desc = backend.describe()
    assert state["tf32"] is True
    assert desc["numerics"]["tf32"] is True
    assert desc["numerics"]["matmul_allow_tf32"] is True
    assert desc["numerics"]["requested_before_adapter_init"]["tf32"] is False


def test_runtime_numerics_isolates_mixed_cudnn_fp32_precision_getter_error(monkeypatch) -> None:
    """PyTorch 2.12+ raises RuntimeError from cudnn.allow_tf32 when conv/rnn fp32_precision differ;
    runtime_numerics() and ReferenceBackend startup MUST isolate that getter and record per-op settings."""

    class _MixedCudnn:
        deterministic = False
        benchmark = False
        conv = SimpleNamespace(fp32_precision="ieee")
        rnn = SimpleNamespace(fp32_precision="tf32")

        @property
        def allow_tf32(self) -> bool:
            raise RuntimeError("mixed per-operator cuDNN fp32_precision")

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False, fp32_precision="ieee")),
            cudnn=_MixedCudnn(),
        ),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: False,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    numerics = platform.runtime_numerics()
    assert numerics["tf32"] is True
    assert numerics["cudnn_allow_tf32"] is None
    assert "RuntimeError" in numerics["cudnn_allow_tf32_error"]
    assert numerics["cudnn_conv_fp32_precision"] == "ieee"
    assert numerics["cudnn_rnn_fp32_precision"] == "tf32"
    assert numerics["matmul_fp32_precision"] == "ieee"

    class _OkAdapter:
        def __init__(self, spec) -> None:
            self.spec = spec
            self.model = None

        def describe(self) -> dict:
            return {"adapter": "ok"}

    monkeypatch.setattr(reference_mod, "supports_generic_reference", lambda op, task: True)
    monkeypatch.setattr(reference_mod, "_ADAPTERS", {"text_generation": ("_fake_mixed", "_OkAdapter")})
    monkeypatch.setitem(
        sys.modules,
        f"{reference_mod.__name__}._fake_mixed",
        SimpleNamespace(_OkAdapter=_OkAdapter),
    )
    spec = reference_mod.ReferenceSpec(
        operation="text_generation",
        model="org/fake",
        revision="main",
        precision="fp32",
        mode="eager",
        device="cpu",
        deterministic=False,
        task="text_generation",
    )
    backend = reference_mod.ReferenceBackend(spec)
    desc = backend.describe()
    assert desc["numerics"]["cudnn_conv_fp32_precision"] == "ieee"
    assert desc["numerics"]["cudnn_rnn_fp32_precision"] == "tf32"
    assert desc["numerics"]["tf32"] is True
