# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hunyuan identity, mathematical config and Edge/native transition contracts."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.hunyuan import model
from families.hunyuan.config import ModelConfig
from families.hunyuan.edge_llm import builder, dispatch


def raw_config():
    return {
        "model_type": "hunyuan_v1_dense",
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
        "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128167,
        "max_position_embeddings": 262144, "rms_norm_eps": 1e-5,
        "use_qk_norm": True, "use_cla": False,
        "rope_theta": 10000, "rope_scaling": {"type": "dynamic", "alpha": 1000, "factor": 1},
        "bos_token_id": 127958, "eos_token_id": 127960, "pad_token_id": 127961,
    }


def test_support_identity():
    family, support = resolve_family(ModelMetadata(raw_config(), {}))
    assert family == "hunyuan"
    assert support.default_task == "text_continuation"
    assert "text_generation" in support.tasks


def test_dynamic_ntk_alpha_is_fixed_not_length_dependent():
    config = ModelConfig.from_json(json.dumps(raw_config()))
    assert config.rope_theta == pytest.approx(10000 * 1000 ** (128 / 126))
    assert config.head_dim == 128
    assert config.num_key_value_heads == 8


@pytest.mark.parametrize("field,value", [
    ("use_cla", True), ("use_qk_norm", False), ("hidden_act", "gelu"),
    ("attention_bias", True), ("num_key_value_heads", 7), ("head_dim", 2),
    ("rope_scaling", {"type": "dynamic", "factor": 2}),
])
def test_unsupported_math_rejected(field, value):
    raw = raw_config()
    raw[field] = value
    with pytest.raises(ValueError):
        ModelConfig.from_json(json.dumps(raw))


@pytest.fixture
def request_and_route(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(raw_config()))
    request = BuildRequest(tmp_path, tmp_path / "model.bundle", "hunyuan",
                           "text_generation", "fp16", max_sequence_length=1024)
    target = {"os": "linux", "arch": "x86_64", "sm": 80}
    monkeypatch.setattr(dispatch.sys, "platform", "linux")
    monkeypatch.setattr(builder, "package_present", lambda: True)
    monkeypatch.setattr(builder, "local_target", lambda: target)
    return request, target


def test_edge_failure_retries_unchanged_native_once(request_and_route, monkeypatch, caplog):
    request, _ = request_and_route
    writer = object()
    calls = []
    def failed(*args):
        raise RuntimeError("upstream builder error")
    monkeypatch.setitem(dispatch.EDGE_DISPATCH, ("linux", "x86_64", 80, "fp16"), failed)
    dispatch.build(request, writer, lambda r, w: calls.append((r, w)))
    assert calls == [(request, writer)]
    assert "Retrying native once" in caplog.text
    assert len(list(request.output_path.parent.glob(".*.edge-*.log"))) == 1


def test_publication_failure_does_not_retry_native(request_and_route, monkeypatch):
    request, _ = request_and_route
    monkeypatch.setitem(dispatch.EDGE_DISPATCH, ("linux", "x86_64", 80, "fp16"),
                        lambda *args: ({}, {}))
    def fail(*args):
        raise OSError("publication failure")
    monkeypatch.setattr(builder, "publish", fail)
    with pytest.raises(OSError, match="publication"):
        dispatch.build(request, object(), lambda *args: pytest.fail("must not retry"))


def test_cancellation_does_not_retry_native(request_and_route, monkeypatch):
    request, _ = request_and_route
    def cancel(*args):
        raise KeyboardInterrupt()
    monkeypatch.setitem(dispatch.EDGE_DISPATCH, ("linux", "x86_64", 80, "fp16"), cancel)
    with pytest.raises(KeyboardInterrupt):
        dispatch.build(request, object(), lambda *args: pytest.fail("must not retry"))
    assert not list(request.output_path.parent.glob(".*.edge-*.log"))


@pytest.mark.parametrize("field,value", [("precision", "fp32"), ("tensor_parallel_size", 2),
                                         ("dynamic_kv_cache", True)])
def test_non_candidate_uses_native_without_probe(request_and_route, monkeypatch, field, value):
    request, _ = request_and_route
    request = replace(request, **{field: value})
    monkeypatch.setattr(builder, "local_target", lambda: pytest.fail("unexpected GPU probe"))
    calls = []
    dispatch.build(request, object(), lambda *args: calls.append(args[0]))
    assert calls == [request]


def test_shared_mtp_request_is_rejected_by_family(request_and_route):
    request, _ = request_and_route
    request = replace(request, mtp_seq_len=2)
    with pytest.raises(NotImplementedError, match="does not support MTP"):
        model.build(request, object())


@pytest.mark.parametrize(("release", "entrypoint"), [
    ("0.11.0", "experimental.builder.cli"),
    ("0.12.0", "tensorrt_edgellm.builder.cli"),
    ("0.12.1", "tensorrt_edgellm.builder.cli"),
])
def test_compatible_wheel_selected_and_source_python_is_fallback(monkeypatch, release, entrypoint):
    def probe(*args, **kwargs):
        command = args[0]
        assert "-I" in command
        assert f"from {entrypoint} import main" in command[-1]
        return SimpleNamespace(stdout=json.dumps([release, "11.1.0.106"]))

    monkeypatch.setattr(builder.subprocess, "run", probe)
    package = {"version": release}
    if release == "0.11.0":
        package["python"] = "/sdk/private/python"
    target = {"tensorrt_version": "11.1.0.106"}
    assert builder.builder_python(package, target) == builder.sys.executable
    target["tensorrt_version"] = "11.0.0.0"
    if release == "0.11.0":
        assert builder.builder_python(package, target) == package["python"]
    else:
        with pytest.raises(ValueError, match="matching the selected Edge SDK"):
            builder.builder_python(package, target)
    # An explicitly chosen interpreter must never silently select another one.
    with pytest.raises(ValueError, match="matching the selected Edge SDK"):
        builder.builder_python(package, target, builder.sys.executable)


@pytest.mark.parametrize("revision", [None, "23aa9e4da4a549f15cf0357e0ab1b1d26071132e"])
def test_patch_receipt_is_preserved_in_published_marker(request_and_route, tmp_path,
                                                        monkeypatch, revision):
    request, target = request_and_route
    target.update(cuda_version="13.3", tensorrt_version="11.4.0.106")
    prefix = tmp_path / "sdk"
    receipt = prefix / "share/trtmc/edge-llm.json"
    receipt.parent.mkdir(parents=True)
    (prefix / "plugin.so").touch()
    package = dict(version="0.12.1", schema_version=2, release_revision=revision,
                   arch=target["arch"], architectures=[target["sm"]], cuda_version="13.3",
                   tensorrt_version=target["tensorrt_version"], plugin="plugin.so")
    monkeypatch.setattr(builder, "_package_prefixes", lambda **kwargs: [prefix])
    receipt.write_text(json.dumps({**package, "release_revision": "wrong-revision"}))
    with pytest.raises(ValueError, match="source revision"):
        builder.installed_package(target)
    receipt.write_text(json.dumps(package))
    (request.model_dir / "model.safetensors").touch()
    monkeypatch.setattr(builder, "builder_python", lambda *args: builder.sys.executable)

    def build_engine(command, **kwargs):
        engine = Path(command[command.index("--engine-dir") + 1])
        engine.mkdir(parents=True)
        for name in ("llm.engine", "config.json", "tokenizer.json", "tokenizer_config.json",
                     "chat_template.jinja"):
            (engine / name).write_bytes(b"fixture")

    monkeypatch.setattr(builder.subprocess, "run", build_engine)
    files, marker = builder.prepare(request, raw_config(), target, tmp_path / "staging",
                                    tmp_path / "build.log")
    assert "edge_llm/engine/llm.engine" in files
    assert marker["edge_release"] == "0.12.1"
    assert marker["edge_revision"] == revision


def test_reference_interpreter_is_explicit_and_data_only(tmp_path, monkeypatch):
    import os
    from families.hunyuan.tests import hf_reference

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    original_environment = os.environ.copy()
    expected_threads = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "2",
                        "OPENBLAS_NUM_THREADS": "1"}

    python = tmp_path / "python"
    python.write_text("placeholder; process execution is mocked")
    monkeypatch.setenv("TRTMC_HUNYUAN_REFERENCE_PYTHON", str(python))
    seen = []
    def run(command, **kwargs):
        from pathlib import Path
        assert command[0] == str(python)
        assert command[1] == "-I"
        assert kwargs["timeout"] == 600
        assert kwargs["check"] is False
        for variable, value in expected_threads.items():
            assert kwargs["env"][variable] == value
        seen.append(json.loads(kwargs["input"]))
        Path(command[-1]).write_text(json.dumps({"reference_ids": [1, 2]}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(hf_reference.subprocess, "run", run)
    request = {"mode": "tiny", "model_dir": str(tmp_path)}
    assert hf_reference.run_reference(request) == {"reference_ids": [1, 2]}
    assert seen == [request]
    for variable in expected_threads:
        assert os.environ.get(variable) == original_environment.get(variable)


def test_reference_rejects_implicit_relative_executable(monkeypatch):
    from families.hunyuan.tests.hf_reference import run_reference

    monkeypatch.setenv("TRTMC_HUNYUAN_REFERENCE_PYTHON", "python")
    with pytest.raises(ValueError, match="absolute"):
        run_reference({"mode": "tiny"})


def test_reference_source_uses_existing_family_ci_contract(tmp_path, monkeypatch):
    from families.hunyuan.tests.hf_reference import _reference_source

    source = tmp_path / "src" / "transformers"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("# official source fixture")
    monkeypatch.setenv("TRTMC_REFERENCE_SOURCE_DIR", str(tmp_path))
    assert _reference_source() == tmp_path / "src"
    monkeypatch.delenv("TRTMC_REFERENCE_SOURCE_DIR")
    assert _reference_source() is None


@pytest.mark.parametrize("source", ["relative/source", ""])
def test_reference_source_rejects_invalid_checkout(source, monkeypatch):
    from families.hunyuan.tests.hf_reference import _reference_source

    monkeypatch.setenv("TRTMC_REFERENCE_SOURCE_DIR", source)
    with pytest.raises(ValueError, match="absolute Transformers source"):
        _reference_source()

@pytest.mark.parametrize("tied", [False, True])
def test_native_weights_require_norm_and_respect_tied_head(tmp_path, tied):
    import numpy as np
    from safetensors.numpy import save_file
    from families.hunyuan.checkpoint_mapper import load_standard_weights

    config = ModelConfig.from_json(json.dumps(raw_config()))
    config = replace(config, hidden_size=2, vocab_size=3, num_hidden_layers=0,
                     tie_word_embeddings=tied)
    tensors = {"model.embed_tokens.weight": np.arange(6, dtype=np.float32).reshape(3, 2)}
    checkpoint = tmp_path / "model.safetensors"
    save_file(tensors, checkpoint)
    with pytest.raises(ValueError, match="final normalization"):
        load_standard_weights(tmp_path, config)
    tensors["model.norm.weight"] = np.ones(2, dtype=np.float32)
    save_file(tensors, checkpoint)
    if tied:
        weights = load_standard_weights(tmp_path, config)
        np.testing.assert_array_equal(weights["w_out"], tensors["model.embed_tokens.weight"].T)
    else:
        with pytest.raises(ValueError, match="untied language-model head"):
            load_standard_weights(tmp_path, config)
    tensors["lm_head.weight"] = np.full((3, 2), 2, dtype=np.float32)
    save_file(tensors, checkpoint)
    np.testing.assert_array_equal(
        load_standard_weights(tmp_path, config)["w_out"], tensors["lm_head.weight"].T
    )


@pytest.mark.parametrize("manifest_name", ["hy-mt1.5-7b", "hy-mt2-1.8b", "hy-mt2-7b"])
@pytest.mark.parametrize("selection", ["exact", "idiom", "both", "manifest", "family", "enabled", "disabled"])
def test_e2e_selection_keeps_exact_cases_separate(manifest_name, selection, monkeypatch):
    from families.hunyuan.tests import test_e2e

    monkeypatch.delenv("TRTMC_E2E", raising=False)
    names = {manifest_name, manifest_name + "-idiom"}
    options = {}
    expected = names
    if selection in {"exact", "idiom", "both"}:
        expected = ({manifest_name} if selection == "exact" else
                    {manifest_name + "-idiom"} if selection == "idiom" else names)
        options["--e2e-testcase"] = [",".join(sorted(expected))]
    elif selection in {"manifest", "family"}:
        options["--e2e-model"] = [manifest_name if selection == "manifest" else "hunyuan"]
    elif selection == "enabled":
        monkeypatch.setenv("TRTMC_E2E", "1")
    else:
        expected = set()
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    executed = set()
    for name in sorted(test_e2e._CASES):
        manifest, _ = test_e2e._CASES[name]
        if name in expected or selection in {"family", "enabled"}:
            test_e2e._require_selected(name, manifest, config)
            executed.add(name)
        else:
            with pytest.raises(pytest.skip.Exception):
                test_e2e._require_selected(name, manifest, config)
    assert executed == (set(test_e2e._CASES) if selection in {"family", "enabled"} else expected)
