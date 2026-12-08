# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host tokenization against the pinned Hugging Face tokenizer."""

import json
import os
from pathlib import Path
import subprocess

import pytest


def _cached_tokenizer():
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    manifest = json.loads(
        (Path(__file__).parent / "manifests/llava-next-mistral-7b.json").read_text()
    )
    try:
        return Path(
            hub.hf_hub_download(
                repo_id=manifest["hf_id"],
                filename="tokenizer.json",
                revision=manifest["hf_revision"],
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        pytest.skip("Pinned tokenizer is unavailable in the offline cache")


def _input_probe():
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not build_dir:
        pytest.skip("Tokenizer parity requires the native input probe build")
    directory = Path(build_dir).resolve()
    probe = directory / "test_llava_next_input_probe"
    subprocess.run(
        ["cmake", "--build", str(directory), "--parallel", "2", "--target", probe.name],
        check=True,
        timeout=600,
    )
    return probe


def test_native_tokenizer_matches_pinned_reference():
    tokenizers = pytest.importorskip("tokenizers")
    path = _cached_tokenizer()
    probe = _input_probe()
    reference = tokenizers.Tokenizer.from_file(str(path))
    texts = [
        "",
        "What is shown?",
        "é  世界 🟣 𐍈",
        "   several spaces",
        "[INST] <image>Bonjour",
        "<image><image>cat",
        "x<odd-tag>y",
        "a<s>b</s>c",
        "ababaca " * 600,
    ]
    byte_ids = [reference.token_to_id(f"<0x{byte:02X}>") for byte in (0xC3, 0x41, 0xFF)]
    assert all(index is not None for index in byte_ids)
    decode_ids = [byte_ids, byte_ids[:2], [1, *byte_ids, 2]]
    result = subprocess.run(
        [str(probe)],
        input=json.dumps({"tokenizer": str(path), "texts": texts, "decode_ids": decode_ids}),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    output = json.loads(result.stdout)
    expected_ids = [reference.encode(text).ids for text in texts]
    assert output["encodings"] == [
        {"ids": ids, "text": reference.decode(ids, skip_special_tokens=True)}
        for ids in expected_ids
    ]
    assert output["decodings"] == [
        reference.decode(ids, skip_special_tokens=True) for ids in decode_ids
    ]


def test_builder_rejects_special_byte_fallback():
    from families.llava_next.model import check_tokenizer

    payload = json.loads(_cached_tokenizer().read_text())
    check_tokenizer(payload, 32064, 32000, 2)
    token = "<0xC3>"
    payload["added_tokens"].append(
        dict(payload["added_tokens"][0], content=token, id=payload["model"]["vocab"][token])
    )
    with pytest.raises(ValueError, match="Incomplete LLaVA-NeXT tokenizer vocabulary"):
        check_tokenizer(payload, 32064, 32000, 2)


def test_parity_skips_partial_snapshot_without_tokenizer(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path))
    manifest = json.loads(
        (Path(__file__).parent / "manifests/llava-next-mistral-7b.json").read_text()
    )
    repo = "models--" + manifest["hf_id"].replace("/", "--")
    snapshot = tmp_path / repo / "snapshots" / manifest["hf_revision"]
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    with pytest.raises(pytest.skip.Exception, match="Pinned tokenizer is unavailable"):
        _cached_tokenizer()


def test_probe_path_is_absolute_for_relative_build_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", ".")

    def check_build(command, **_kwargs):
        assert command[:3] == ["cmake", "--build", str(tmp_path)]

    monkeypatch.setattr(subprocess, "run", check_build)
    assert _input_probe() == tmp_path / "test_llava_next_input_probe"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("decoder", "decoders", 3, "start"), True),
        (("decoder", "decoders", 3, "start"), 1.0),
        (("post_processor", "single", 1, "Sequence", "type_id"), 0.0),
        (("post_processor", "special_tokens", "<s>", "ids", 0), True),
    ],
)
def test_builder_rejects_noninteger_tokenizer_schema_fields(path, value):
    from families.llava_next.model import check_tokenizer

    payload = json.loads(_cached_tokenizer().read_text())
    section = payload
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    with pytest.raises(ValueError, match="Unsupported LLaVA-NeXT tokenizer configuration"):
        check_tokenizer(payload, 32064, 32000, 2)
