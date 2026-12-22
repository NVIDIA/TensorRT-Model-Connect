# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest

from families.pocket_tts.model import _tokenizer_bytes, _unique_object, build
from .test_e2e import RELATIVE_L2_MAX, waveform_error


@pytest.mark.parametrize(
    "option,exception,reason",
    [
        ({"precision": "bf16"}, ValueError, "requires text_to_speech, the trt backend and FP32"),
        ({"max_batch_size": 2}, ValueError, "requires batch-one"),
        ({"max_sequence_length": 128}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"max_sequence_length": 163}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"max_sequence_length": 1025}, ValueError, r"sequence length.*\[164, 1024\]"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "does not support dynamic_kv_cache"),
        ({"fp32_layers": (0,)}, ValueError, "does not support precision overrides"),
        ({"graph_transform": lambda graph: graph}, ValueError, "unsupported build option"),
    ],
)
def test_build_rejects_unimplemented_options(tmp_path, option, exception, reason):
    options = {"precision": "fp32", **option}
    request = BuildRequest(tmp_path, tmp_path / "unused", "pocket_tts", "text_to_speech", **options)
    with pytest.raises(exception, match=reason):
        build(request, None)


@pytest.mark.parametrize("maximum", [164, 1024])
def test_build_accepts_sequence_boundaries(tmp_path, maximum):
    request = BuildRequest(
        tmp_path,
        tmp_path / "unused",
        "pocket_tts",
        "text_to_speech",
        precision="fp32",
        max_sequence_length=maximum,
    )
    with pytest.raises(FileNotFoundError, match="config.json"):
        build(request, None)


def test_duplicate_checkpoint_configuration_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate.*channels"):
        _unique_object([("channels", 1), ("channels", 2)])


def test_pcm_metric_rejects_shifted_and_silent_audio():
    reference = (np.sin(np.arange(1920) / 17.0) * 0.08).astype(np.float32)
    assert waveform_error(reference, reference) == 0
    assert waveform_error(np.roll(reference, 12), reference) > RELATIVE_L2_MAX
    assert waveform_error(np.zeros_like(reference), reference) > RELATIVE_L2_MAX
    with pytest.raises(AssertionError):
        waveform_error(reference, reference[:-1])


def test_runner_stages_the_pinned_tokenizer(tmp_path, monkeypatch):
    from tools.community_gpu_ci import family_plan
    from huggingface_hub import hf_hub_download
    from families.pocket_tts.support import TOKENIZER_ID, TOKENIZER_REVISION
    from .test_e2e import _staged_tokenizer_cache

    plan = family_plan(Path(__file__).resolve().parents[3], "pocket_tts")
    assert (
        "tokenizer.model",
        "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/"
        "d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3/tokenizer.model",
    ) in plan.external_files

    assets = tmp_path / "assets"
    assets.mkdir()
    staged = assets / "tokenizer.model"
    staged.write_bytes(b"staged tokenizer")
    monkeypatch.setenv("TRTMC_POCKET_TTS_MODEL_DIR", str(assets))
    cache = _staged_tokenizer_cache(tmp_path)
    result = hf_hub_download(
        TOKENIZER_ID,
        "tokenizer.model",
        revision=TOKENIZER_REVISION,
        cache_dir=cache,
        local_files_only=True,
    )
    assert Path(result).read_bytes() == staged.read_bytes()


def test_well_formed_local_tokenizer_must_match_pinned_bytes(tmp_path, monkeypatch):
    local = tmp_path / "tokenizer.model"
    local.write_bytes(b"different 4000-piece tokenizer")
    pinned = tmp_path / "pinned.model"
    pinned.write_bytes(b"pinned tokenizer")

    def download(repo, name, *, revision, local_files_only):
        from families.pocket_tts.support import TOKENIZER_ID, TOKENIZER_REVISION

        assert (repo, name, revision) == (TOKENIZER_ID, "tokenizer.model", TOKENIZER_REVISION)
        assert local_files_only
        return str(pinned)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(
        "sentencepiece.SentencePieceProcessor",
        lambda **kwargs: SimpleNamespace(vocab_size=lambda: 4000),
    )
    with pytest.raises(ValueError, match="does not match the pinned tokenizer"):
        _tokenizer_bytes(tmp_path)
    local.write_bytes(pinned.read_bytes())
    assert _tokenizer_bytes(tmp_path) == pinned.read_bytes()


def test_malformed_staged_tokenizer_has_no_network_fallback(tmp_path, monkeypatch):
    pinned = tmp_path / "pinned.model"
    pinned.write_bytes(b"malformed tokenizer")

    def download(repo, name, *, revision, local_files_only):
        assert local_files_only
        return str(pinned)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(ValueError, match="tokenizer is malformed"):
        _tokenizer_bytes(tmp_path)


def test_malformed_local_tokenizer_rejects_before_cache_miss(tmp_path, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    (tmp_path / "tokenizer.model").write_bytes(b"malformed local tokenizer")
    calls = []

    def download(*args, **kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError("simulated empty cache")
        pytest.fail("malformed local input must be rejected before a network fallback")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(ValueError, match="tokenizer is malformed"):
        _tokenizer_bytes(tmp_path)
    assert calls == []


def test_staged_local_tokenizer_with_matching_sha256_works_offline(tmp_path, monkeypatch):
    import hashlib
    from huggingface_hub.errors import LocalEntryNotFoundError
    import families.pocket_tts.model as pocket_model

    payload = b"verified staged pocket-tts tokenizer"
    (tmp_path / "tokenizer.model").write_bytes(payload)
    monkeypatch.setattr(pocket_model, "_TOKENIZER_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(
        "sentencepiece.SentencePieceProcessor",
        lambda **kwargs: SimpleNamespace(vocab_size=lambda: 4000),
    )

    def download(*args, **kwargs):
        if kwargs.get("local_files_only"):
            raise LocalEntryNotFoundError("offline cache miss")
        pytest.fail("verified local staged tokenizer must not trigger a network download")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    assert _tokenizer_bytes(tmp_path) == payload


def test_reference_runs_with_current_environment_offline(tmp_path, monkeypatch):
    from .test_e2e import _run_reference

    monkeypatch.delenv("TRTMC_POCKET_TTS_REFERENCE_PYTHON", raising=False)
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", run)
    prompt, output = tmp_path / "prompt.txt", tmp_path / "reference.npy"
    _run_reference(tmp_path, prompt, output, tmp_path / "tokenizer-hub")
    [(args, kwargs)] = calls
    assert args[0][0] == sys.executable
    assert args[0][2:] == [tmp_path, prompt, output]
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1" and kwargs["capture_output"]
    assert kwargs["env"]["HF_HUB_CACHE"] == str(tmp_path / "tokenizer-hub")


def test_reference_failure_preserves_child_diagnostics(tmp_path, monkeypatch):
    from .test_e2e import _run_reference

    def run(*args, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="invalid voice conditioning")

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(RuntimeError, match="invalid voice conditioning"):
        _run_reference(tmp_path, tmp_path / "prompt.txt", tmp_path / "reference.npy")
