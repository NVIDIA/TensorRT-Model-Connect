# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the FLUX-owned plan layout through the family builder and actual bundle writer."""

import errno
import json
import struct
import sys
import tempfile
from types import SimpleNamespace

import pytest

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC, BundleWriter


@pytest.mark.parametrize(("tp", "fail_on"), [(1, 1), (1, 2), (2, 2)])
def test_partial_compiler_spill_is_cleaned(tmp_path, monkeypatch, tp, fail_on):
    from families.flux import model

    # Exercise the real spill and cleanup path with generated plan bytes. No graph is compiled.
    def stub_builder(name, **functions):
        monkeypatch.setitem(sys.modules, f"families.flux.{name}", SimpleNamespace(**functions))

    stub_builder(
        "flux2_dit_builder",
        load_flux2_dit_weights=lambda *args, **kwargs: {},
        build_flux2_dit_engine=lambda *args, **kwargs: b"plan",
    )
    stub_builder("flux2_dit_tp_builder", build_flux2_dit_engine=lambda *args, **kwargs: b"rank")
    stub_builder(
        "mistral_encoder_builder",
        load_mistral_encoder_weights=lambda *args, **kwargs: {},
        build_mistral_encoder_engine=lambda *args, **kwargs: b"text",
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    unrelated = tmp_path / "other-build.plan"
    unrelated.write_bytes(b"keep")
    failure = OSError(errno.ENOSPC, "partial compiler spill")
    spills = []
    named_file = tempfile.NamedTemporaryFile

    def fail_one_write(**kwargs):
        spill = named_file(**kwargs)
        spills.append(spill)
        if len(spills) == fail_on:
            write = spill.write

            def partial_write(plan):
                assert write(plan[:1]) == 1
                spill.flush()
                raise failure

            spill.write = partial_write
        return spill

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_one_write)
    weights = {
        "_transformer_config": {"_class_name": "Flux2Transformer2DModel"},
        "_transformer_dir": tmp_path,
        "_vae_dir": tmp_path,
        "_text_encoder_dir": tmp_path,
    }
    with pytest.raises(OSError) as raised:
        model._FluxModel().build_components(
            str(tmp_path),
            model.ModelConfig(model_type="flux", raw={}),
            weights,
            parallel_config=model.ParallelConfig(tp_size=tp),
        )
    assert raised.value is failure
    assert list(tmp_path.iterdir()) == [unrelated]
    assert unrelated.read_bytes() == b"keep"
    assert all(spill.closed for spill in spills)


def _export(tmp_path, monkeypatch, *, flux2=True, task="text_to_image", tp=1, cp=1, part_bytes=8):
    from families.flux import model

    assert model._PLAN_PART_BYTES == 64 * 1024 * 1024
    monkeypatch.setattr(model, "_PLAN_PART_BYTES", part_bytes)
    (tmp_path / "model_index.json").write_text("{}")
    (tmp_path / "transformer").mkdir()
    class_name = "Flux2Transformer2DModel" if flux2 else "FluxTransformer2DModel"
    (tmp_path / "transformer/config.json").write_text(json.dumps({"_class_name": class_name}))
    for tokenizer in ("tokenizer", "tokenizer_2"):
        (tmp_path / tokenizer).mkdir()
        (tmp_path / tokenizer / "tokenizer.json").write_bytes(b"{}")

    text_plan, denoiser, vae = bytes(range(16)), bytes(range(25)), bytes(range(9))
    weights = b"unchunked preprocessor"
    components = {
        "text_encoders": [("text", text_plan)],
        "vae_decoder": vae,
        "denoiser": denoiser,
        "denoiser_ranks": {rank: denoiser for rank in range(tp)},
        "preprocessor_weights": weights,
    }
    monkeypatch.setattr(model._FluxModel, "build_components", lambda *args, **kwargs: components)
    request = BuildRequest(
        tmp_path,
        tmp_path / "output.bundle",
        "flux",
        task,
        "fp32",
        tensor_parallel_size=tp,
        context_parallel_size=cp,
        max_batch_size=2 if task in {"batch_text_to_image", "image_generation_batch"} else 1,
    )
    writer = BundleWriter(request.output_path)
    model.build(request, writer)
    writer.finish()

    data = request.output_path.read_bytes()
    assert data.startswith(BUNDLE_MAGIC)
    offset = len(BUNDLE_MAGIC) + 8
    end = offset + struct.unpack_from("<Q", data, len(BUNDLE_MAGIC))[0]
    header = json.loads(data[offset:end])
    assert header["family"] == "flux" and header["task"] == task
    sections = {
        name: data[end + loc["offset"] : end + loc["offset"] + loc["length"]]
        for name, loc in header["sections"].items()
    }
    assert sections["preprocessor.weights"] == weights
    expected = {"text_encoder.0.plan": text_plan, "vae.plan": vae}
    if tp > 1:
        expected.update({f"denoiser.rank{rank}.plan": denoiser for rank in range(tp)})
    else:
        expected["denoiser.cp.plan" if cp > 1 else "denoiser.plan"] = denoiser
    return sections, expected


@pytest.mark.parametrize("part_bytes", [8, 16])
def test_single_device_flux2_semantic_plan_parts(tmp_path, monkeypatch, part_bytes):
    sections, plans = _export(tmp_path, monkeypatch, part_bytes=part_bytes)
    assert json.loads(sections["runtime.json"])["plan_chunks_v1"] == {
        "part_bytes": part_bytes,
        "lengths": {name: len(plan) for name, plan in plans.items() if len(plan) > part_bytes},
    }
    for name, plan in plans.items():
        if len(plan) <= part_bytes:
            assert sections[name] == plan
            continue
        assert name not in sections
        parts = [
            sections[f"{name}.part.{idx}"]
            for idx in range((len(plan) + part_bytes - 1) // part_bytes)
        ]
        assert all(len(part) == part_bytes for part in parts[:-1])
        assert parts[-1] == plan[(len(parts) - 1) * part_bytes :]
        assert b"".join(parts) == plan


@pytest.mark.parametrize(("part_bytes", "max_parts"), [(5, 5), (8, 3), (4, 2)])
def test_part_count_limit_applies_per_plan(tmp_path, monkeypatch, part_bytes, max_parts):
    from families.flux import model

    assert model._MAX_PLAN_PARTS == 4096
    monkeypatch.setattr(model, "_MAX_PLAN_PARTS", max_parts)
    sections, plans = _export(tmp_path, monkeypatch, part_bytes=part_bytes)
    # The 25-byte denoiser fits exactly in five 5-byte parts and exceeds three 8-byte parts by one byte.
    chunked = {}
    for name, plan in plans.items():
        count = (len(plan) + part_bytes - 1) // part_bytes
        if count > max_parts:
            assert sections[name] == plan
            assert not any(key.startswith(name + ".part.") for key in sections)
        else:
            assert name not in sections
            assert b"".join(sections[f"{name}.part.{index}"] for index in range(count)) == plan
            chunked[name] = len(plan)
    descriptor = json.loads(sections["runtime.json"]).get("plan_chunks_v1")
    assert descriptor == ({"part_bytes": part_bytes, "lengths": chunked} if chunked else None)


@pytest.mark.parametrize(
    ("flux2", "task", "tp", "cp", "part_bytes"),
    [
        (True, "text_to_image", 1, 1, 25),  # exactly at the limit stays monolithic
        (True, "image_generation", 1, 1, 8),
        (True, "image_generation_batch", 1, 1, 8),
        (True, "text_to_image", 2, 1, 8),
        (False, "text_to_image", 1, 1, 8),
        (False, "batch_text_to_image", 1, 1, 8),
        (False, "text_to_image", 1, 2, 8),
    ],
)
def test_other_plan_layouts_keep_original_sections(
    tmp_path, monkeypatch, flux2, task, tp, cp, part_bytes
):
    sections, plans = _export(
        tmp_path, monkeypatch, flux2=flux2, task=task, tp=tp, cp=cp, part_bytes=part_bytes
    )
    assert "plan_chunks_v1" not in json.loads(sections["runtime.json"])
    assert not any(".part." in name for name in sections)
    assert {name: sections[name] for name in plans} == plans
