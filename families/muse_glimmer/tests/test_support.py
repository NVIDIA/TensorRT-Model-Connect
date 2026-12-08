# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer identity and family-owned Edge route tests."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.muse_glimmer.edge_llm import builder, dispatch


def raw_config():
    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "quantization_config": {"quant_algo": "MIXED_PRECISION"},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 202048,
            "max_position_embeddings": 131072,
        },
    }


def quant_config():
    return {
        "quantization": {
            "quantized_layers": {
                "model.layers.0.self_attn.q_proj": {"quant_algo": "NVFP4", "group_size": 16},
                "model.layers.0.mlp.down_proj": {"quant_algo": "MXFP8"},
            }
        }
    }


def test_support_identity():
    family, support = resolve_family(ModelMetadata(raw_config(), {}))
    assert family == "muse_glimmer"
    assert support.default_task == "text_generation"
    assert support.default_precision == "fp16"


@pytest.fixture
def request_and_route(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(raw_config()))
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(quant_config()))
    request = BuildRequest(
        tmp_path,
        tmp_path / "model.bundle",
        "muse_glimmer",
        "text_generation",
        "fp16",
        max_sequence_length=1024,
        quantization="nvfp4",
    )
    target = {
        "os": "linux",
        "arch": "x86_64",
        "sm": 120,
        "cuda_version": "13.3",
        "tensorrt_version": "11.1.0.106",
    }
    monkeypatch.setattr(dispatch.sys, "platform", "linux")
    monkeypatch.setattr(builder, "package_present", lambda: True)
    monkeypatch.setattr(builder, "local_target", lambda: target)
    monkeypatch.setattr(builder, "installed_package", lambda _: {"version": "0.11.0"})
    return request, target


def test_documented_mixed_checkpoint_is_candidate(request_and_route):
    request, _ = request_and_route
    assert dispatch.candidate(request, raw_config())
    assert builder.request_weight_format(request, raw_config()) == "nvfp4"
    # Same text topology, but original floating weights must not be relabeled
    # as NVFP4 or require the prepared checkpoint's quantization sidecar.
    source = request.model_dir
    (source / "hf_quant_config.json").unlink()
    original = raw_config()
    original.pop("quantization_config")
    original["dtype"] = "bfloat16"
    weights = {"model.language_model.embed_tokens.weight": "first.safetensors",
               "lm_head.weight": "last.safetensors"}
    index = source / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weights}))
    assert builder.request_weight_format(replace(request,quantization=None), original) == "floating"
    with pytest.raises(ValueError, match="does not match"):
        builder.request_weight_format(request, original)
    index.write_text(json.dumps({"weight_map": {**weights,"lm_head.weight_scale_inv":"last.safetensors"}}))
    with pytest.raises(ValueError, match="undeclared packed"):
        builder.request_weight_format(replace(request,quantization=None), original)



@pytest.mark.parametrize(
    "field,value",
    [
        ("precision", "fp32"),
        ("tensor_parallel_size", 2),
        ("dynamic_kv_cache", True),
        ("quantization", "fp8"),
    ],
)
def test_non_candidate_uses_native_without_probe(request_and_route, monkeypatch, field, value):
    request, _ = request_and_route
    request = replace(request, **{field: value})
    monkeypatch.setattr(builder, "local_target", lambda: pytest.fail("unexpected GPU probe"))
    calls = []
    dispatch.build(request, object(), lambda *args: calls.append(args[0]))
    assert calls == [request]


def test_edge_failure_retries_unchanged_native_once(request_and_route, monkeypatch, caplog):
    request, _ = request_and_route
    writer = object()
    calls = []

    def failed(*args):
        raise RuntimeError("upstream builder error")

    monkeypatch.setattr(builder, "prepare", failed)
    dispatch.build(request, writer, lambda r, w: calls.append((r, w)))
    assert calls == [(request, writer)]
    assert "Retrying native once" in caplog.text


@pytest.mark.parametrize(
    "release,variant,fail_publish,expect_warning",
    [
        ("0.11.0", "autoregressive", True, False),
        ("0.12.1", "dflash_tree", True, False),
        ("0.12.1", "dflash_tree", False, True),
        ("0.12.1", "dflash", False, False),
        ("0.12.0", "dflash_tree", False, False),
    ],
)
def test_edge_publication_does_not_retry_native(
    request_and_route, monkeypatch, caplog, release, variant, fail_publish, expect_warning
):
    request, _ = request_and_route
    from families.muse_glimmer.build_request import coerce_request

    companion = None if variant == "autoregressive" else request.model_dir / "draft"
    request = replace(coerce_request(request), execution_variant=variant, companion=companion)
    marker = {"execution_variant": variant}
    published = []
    monkeypatch.setattr(builder, "installed_package", lambda _: {"version": release})
    monkeypatch.setattr(builder, "prepare", lambda *args: ({}, marker))

    def publish(_request, _writer, _files, actual_marker):
        if fail_publish:
            raise OSError("publish")
        published.append(actual_marker)

    monkeypatch.setattr(builder, "publish", publish)

    def native(*args):
        pytest.fail("must not retry native after publication")

    if fail_publish:
        with pytest.raises(OSError, match="publish"):
            dispatch.build(request, object(), native)
        assert not published
    else:
        dispatch.build(request, object(), native)
        assert published == [marker]
    assert ("NVFP4 DDTree bundle is runnable" in caplog.text) == expect_warning


def test_compatible_wheel_selected_and_sdk_python_is_fallback(monkeypatch):
    commands = []

    def probe(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=json.dumps(["0.11.0", "11.1.0.106"]))

    monkeypatch.setattr(builder.subprocess, "run", probe)
    package = {"python": "/sdk/python", "version": "0.11.0"}
    assert (
        builder.exporter_python(package, {"tensorrt_version": "11.1.0.106"})
        == builder.sys.executable
    )
    assert "import tensorrt_edgellm.scripts.export" in commands[0][-1]
    assert builder.exporter_python(package, {"tensorrt_version": "11.0.0.0"}) == package["python"]


@pytest.mark.parametrize("release", ["0.11.0", "0.12.0", "0.12.1"])
def test_prepare_maps_to_wheel_exporter_and_native_onnx_builder(
    request_and_route, tmp_path, monkeypatch, release
):
    request, target = request_and_route
    prefix = tmp_path / "prefix"
    paths = {
        "python": prefix / "bin/python",
        "plugin": prefix / "lib/plugin.so",
        "onnx_builder": prefix / "bin/onnx-build",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    package = {name: str(path) for name, path in paths.items()}
    package.update(version=release, release_revision=builder.RELEASE_REVISIONS.get(release))
    module = "tensorrt_edgellm.onnx.cli" if release in {"0.12.0", "0.12.1"} else "tensorrt_edgellm.scripts.export"
    monkeypatch.setattr(builder, "installed_package", lambda target: package)
    monkeypatch.setattr(builder, "exporter_python", lambda package, target, requested: package["python"])
    seen = []

    def run(command, **kwargs):
        seen.append((command, kwargs.get("env")))
        if module in command:
            out = Path(command[command.index(module) + 2]) / "llm"
            out.mkdir(parents=True)
        else:
            out = Path(next(x.split("=", 1)[1] for x in command if x.startswith("--engineDir=")))
            out.mkdir(parents=True)
            for name in (
                "llm.engine",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "embedding.safetensors",
            ):
                (out / name).write_text("x")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, "run", run)
    staging = tmp_path / "staging"
    staging.mkdir()
    log = tmp_path / "build.log"
    files, marker = builder.prepare(request, raw_config(), target, staging, log)
    assert seen[0][0][2:4] == ["-m", module]
    assert seen[1][0][0] == package["onnx_builder"]
    assert seen[1][1]["EDGELLM_PLUGIN_PATH"] == package["plugin"]
    if release in {"0.12.0", "0.12.1"}:
        assert marker["edge_release"] == release and marker["builder_flow"] == "onnx"
    assert marker["weight_format"] == "nvfp4"
    assert "edge_llm/engine/llm.engine" in files

    # Exercise both documented companions through the same owning build mapper.
    from families.muse_glimmer.build_request import coerce_request
    from families.muse_glimmer.edge_llm.paired import companion_version

    legacy = coerce_request(request)
    assert legacy.execution_variant == "autoregressive" and legacy.companion is None
    with pytest.raises(NotImplementedError, match="mtp_seq_len"):
        coerce_request(replace(request, mtp_seq_len=2))
    with pytest.raises(ValueError, match="requires exactly one companion"):
        replace(legacy, execution_variant="dflash")

    for version, architecture in ((1, "MuseGlimmerAssistantModel"), (2, "DFlash2DraftModel")):
        draft = tmp_path / f"draft-{version}"
        draft.mkdir()
        policy = {"block_size": 16, "mask_token_id": 201818,
                  "target_layer_ids": [1, 13, 25, 37, 49]}
        if version == 2:
            policy.update(selector_top_k=16, selector_rank=256)
        draft_config = {"architectures": [architecture], "num_hidden_layers": 5,
                        "hidden_size": 6656, "intermediate_size": 19968,
                        "num_attention_heads": 32, "num_key_value_heads": 8,
                        "head_dim": 128}
        draft_config.update(policy if version == 1 else {"dflash_config": policy})
        (draft / "config.json").write_text(json.dumps(draft_config))
        (draft / "model.safetensors").write_bytes(b"fixture")
        assert companion_version(draft) == version
        paired_request = replace(legacy, execution_variant="dflash", companion=draft)
        paired_commands = []
        include_selector = True

        def run_pair(command, **kwargs):
            paired_commands.append(command)
            if module in command:
                output = Path(command[command.index(module) + 2])
                output.mkdir()
                assert command[-2:] == ["--dflash-draft-dir", str(draft)]
            else:
                output = Path(command[command.index("--engineDir") + 1])
                output.mkdir(exist_ok=True, parents=True)
                role = "base" if "--specBase" in command else "draft"
                (output / f"spec_{role}.engine").write_bytes(b"engine")
                config = {"spec_decode_type": "dflash",
                          "dflash_config": {**policy, "version": version}}
                if version == 2 and role == "draft":
                    config["dflash_config"]["selector_file"] = "dflash2_selector.safetensors"
                    if include_selector:
                        (output / "dflash2_selector.safetensors").write_bytes(b"fixture")
                (output / f"{role}_config.json").write_text(json.dumps(config))
                for name in ("embedding.safetensors", "tokenizer.json",
                             "tokenizer_config.json", "chat_template.jinja"):
                    (output / name).write_bytes(b"fixture")
                assert kwargs["env"]["EDGELLM_PLUGIN_PATH"] == package["plugin"]
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(builder.subprocess, "run", run_pair)
        destination = tmp_path / f"paired-{version}"
        destination.mkdir()
        pair_files, pair_marker = builder.prepare(
            paired_request, raw_config(), target, destination, log
        )
        assert len(paired_commands) == 4
        assert pair_marker["execution_variant"] == "dflash"
        assert pair_marker["dflash_version"] == version
        assert pair_marker["dflash_block_size"] == 16
        assert "edge_llm/engine/spec_base.engine" in pair_files
        assert "edge_llm/engine/spec_draft.engine" in pair_files
        assert "edge_llm/engine/llm.engine" not in pair_files
        tree_request = replace(paired_request, execution_variant="dflash_tree")
        paired_commands.clear()
        tree_destination = tmp_path / f"tree-{version}"
        tree_destination.mkdir()
        if release == "0.11.0" or version != 2:
            reason = "0.12 Edge SDK" if release == "0.11.0" else "V2 selector"
            with pytest.raises(ValueError, match=reason):
                builder.prepare(tree_request, raw_config(), target, tree_destination, log)
            assert not paired_commands
        else:
            _, tree_marker = builder.prepare(tree_request, raw_config(), target, tree_destination, log)
            assert tree_marker["execution_variant"] == "dflash_tree"
            assert (tree_marker["dflash_top_k"], tree_marker["dflash_verify"]) == (4, 32)
            assert len(paired_commands) == 4
            base, draft_build = paired_commands[1], paired_commands[3]
            assert base[base.index("--maxSpecVerifyTokens") + 1] == "32"
            assert draft_build[draft_build.index("--maxSpecDraftTokens") + 1] == "16"
        if version == 2:
            assert "edge_llm/engine/dflash2_selector.safetensors" in pair_files
            include_selector = False
            missing_selector = tmp_path / "missing-selector"
            missing_selector.mkdir()
            with pytest.raises(ValueError, match="paired artifact missing: dflash2_selector"):
                builder.prepare(paired_request, raw_config(), target, missing_selector, log)
        policy["target_layer_ids"] = [52]
        draft_config.update(policy if version == 1 else {"dflash_config": policy})
        (draft / "config.json").write_text(json.dumps(draft_config))
        with pytest.raises(ValueError, match="matched block-16"):
            companion_version(draft)


def test_native_bundle_header_has_one_owner(request_and_route, monkeypatch):
    """The public family entrypoint owns the header, including native fallback."""
    pytest.importorskip("tensorrt")
    from contextlib import nullcontext
    from families.muse_glimmer import native_model
    from families.muse_glimmer.cli import build_bundle

    request, _ = request_and_route
    raw = raw_config()
    raw["text_config"].update(
        sliding_window=2048,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0] * 13,
        rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404, final_logit_softcapping=20.0,
        bos_token_id=200000, eos_token_id=200001,
    )
    (request.model_dir / "config.json").write_text(json.dumps(raw))
    (request.model_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [200001, 200008]})
    )
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (request.model_dir / name).write_text("fixture")
    monkeypatch.setattr(builder, "package_present", lambda: False)
    def reader(path, *, source_format):
        assert path == request.model_dir and source_format == "nvfp4"
        return nullcontext(object())

    monkeypatch.setattr(native_model, "Checkpoint", reader)
    calls = []

    def engine(config, weights, capacity, **kwargs):
        calls.append((config.hidden_size, capacity, config.eos_token_ids))
        return b"native-engine-fixture"

    monkeypatch.setattr(native_model, "build_target", engine)
    build_bundle(request, request.output_path)
    assert calls == [(6656, 1024, (200001, 200008))]
    assert request.output_path.is_file()
    data = request.output_path.read_bytes()
    assert data[:8] == b"BUNDLE\x01\x00"
    header_size = struct.unpack("<Q", data[8:16])[0]

    def unique_keys(pairs):
        assert len(dict(pairs)) == len(pairs), "duplicate bundle header key"
        return dict(pairs)

    header = json.loads(data[16:16 + header_size], object_pairs_hook=unique_keys)
    assert {key: header[key] for key in ("format", "family", "task", "backend")} == {
        "format": 1, "family": "muse_glimmer", "task": "text_generation", "backend": "trt",
    }
    sections = header["sections"]
    assert len(data) == 16 + header_size + sum(item["length"] for item in sections.values())
    engine_section = sections["engine.plan"]
    start = 16 + header_size + engine_section["offset"]
    assert data[start:start + engine_section["length"]] == b"native-engine-fixture"


@pytest.mark.parametrize("prefix", ["", "model.", "language_model.", "model.language_model."])
@pytest.mark.parametrize("gate", ["gate_proj", "output_gate_proj"])
@pytest.mark.parametrize("source_format", ["nvfp4", "floating"])
def test_native_checkpoint_uses_canonical_tensor_names(tmp_path, prefix, gate, source_format):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from families.muse_glimmer.checkpoint import Checkpoint

    name = f"{prefix}layers.0.self_attn.{gate}.weight"
    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    save_file({name: value}, tmp_path / "weights.safetensors")
    if source_format == "nvfp4":
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(quant_config()))
    weight_map = {name: "weights.safetensors"}
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    with Checkpoint(tmp_path, source_format=source_format) as checkpoint:
        for requested in ("layers.0.self_attn.gate_proj.weight", name):
            assert torch.equal(checkpoint.tensor(requested), value)
        projection = checkpoint.projection(f"{prefix}layers.0.self_attn.{gate}", 2, 2)
        assert projection.algorithm == "dense"
        assert (projection.weight == value.numpy()).all()
    duplicate = ("model." if not prefix else "") + "layers.0.self_attn.gate_proj.weight"
    weight_map[duplicate] = "weights.safetensors"
    index.write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises(ValueError, match="Duplicate canonical Muse tensor"):
        Checkpoint(tmp_path, source_format=source_format)

@pytest.mark.parametrize("release,revision", [
    ("0.12.0", "513dcd18291e587c80928911a480761352f3c2d8"),
    ("0.12.1", "23aa9e4da4a549f15cf0357e0ab1b1d26071132e"),
    ("0.12.1", None),
])
def test_sdk_release_and_revision_must_match(tmp_path, monkeypatch, release, revision):
    target = {"arch": "x86_64", "sm": 120, "cuda_version": "13.4", "tensorrt_version": "11.4.0.106"}
    data = {**target, "version": release, "release_revision": revision, "schema_version": 2,
            "architectures": [120], "onnx": True, "all_native_kernels": True,
            "plugin": "lib/edge.so", "onnx_builder": "bin/llm_build"}
    for key in ("plugin", "onnx_builder"):
        path = tmp_path / data[key]
        path.parent.mkdir()
        path.touch()
    receipt = tmp_path / "share/trtmc/edge-llm.json"
    receipt.parent.mkdir(parents=True)
    monkeypatch.setattr(builder, "_sdk_prefixes", lambda: [tmp_path])
    receipt.write_text(json.dumps(data))
    package = builder.installed_package(target)
    assert builder.release_marker(package) == {
        "edge_release": release, "edge_revision": revision, "builder_flow": "onnx",
    }
    wrong = "0.12.0" if release == "0.12.1" else "0.12.1"
    receipt.write_text(json.dumps({**data, "release_revision": builder.RELEASE_REVISIONS[wrong]}))
    with pytest.raises(ValueError, match="revision/schema"):
        builder.installed_package(target)


def test_sdk_is_paired_with_active_runner(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from families.muse_glimmer.edge_llm import builder

    native = tmp_path / "wheel"
    runner = native / "bin/trtmc"
    runner.parent.mkdir(parents=True)
    runner.touch()
    standalone = tmp_path / "source"
    relative = "share/trtmc/edge-llm.json"
    outside = standalone / relative
    outside.parent.mkdir(parents=True)
    outside.write_text("{}")
    monkeypatch.setattr(builder, "cmake_prefixes", lambda: [standalone])
    monkeypatch.setattr(builder, "distribution", lambda _: SimpleNamespace(locate_file=lambda _: native))
    assert not builder.package_present()
    assert builder._sdk_prefixes() == [native]

    inside = native / relative
    inside.parent.mkdir(parents=True)
    inside.symlink_to(native / "missing")
    assert builder.package_present() and builder._sdk_prefixes() == [native]
    inside.unlink()
    inside.write_text("{}")
    assert builder.package_present() and builder._sdk_prefixes() == [native]
    runner.unlink()
    assert builder.package_present() and builder._sdk_prefixes() == [standalone]
