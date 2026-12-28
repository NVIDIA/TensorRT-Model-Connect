# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_model_connect import build_cli
from tensorrt_model_connect.model_support import (
    AmbiguousFamilyError,
    FamilyResolutionError,
    FamilySupport,
)

from . import block_huggingface_hub, make_external_family, make_external_model


def test_build_command_forwards_only_direct_inputs(monkeypatch, tmp_path: Path) -> None:
    captured = []
    monkeypatch.setattr(build_cli, "build", captured.append)
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: (
        "example_owner", FamilySupport(("owner_default", "explicit_task"), "owner_default")
    ))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    output = tmp_path / "model.bundle"

    assert (
        build_cli.main(
            [
                "build",
                str(model),
                "--output",
                str(output),
                "--task",
                "explicit_task",
                "--precision",
                "fp16",
                "--backend",
                "trt_rtx",
                "--max-sequence-length",
                "1024",
                "--image-height",
                "512",
                "--image-width",
                "768",
                "--video-num-frames",
                "17",
                "--max-batch-size",
                "3",
                "--tensor-parallel-size",
                "2",
                "--context-parallel-size",
                "4",
                "--quantization",
                "fp8",
                "--fp32-layer",
                "2",
                "--fp32-layer",
                "5",
                "--dynamic-kv-cache",
                "--verbose",
            ]
        )
        == 0
    )
    request = captured[0]
    assert request.model_dir == model
    assert request.output_path == output
    assert request.family == "example_owner"
    assert request.task == "explicit_task"
    assert request.precision == "fp16"
    assert request.backend == "trt_rtx"
    assert request.max_sequence_length == 1024
    assert request.image_height == 512
    assert request.image_width == 768
    assert request.video_num_frames == 17
    assert request.max_batch_size == 3
    assert request.tensor_parallel_size == 2
    assert request.context_parallel_size == 4
    assert request.quantization == "fp8"
    assert request.fp32_layers == (2, 5)
    assert request.dynamic_kv_cache is True
    assert request.verbose is True


def test_build_command_uses_the_family_owned_default_task(monkeypatch, tmp_path: Path) -> None:
    captured = []
    monkeypatch.setattr(build_cli, "build", captured.append)
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: (
        "example_owner", FamilySupport(("owner_default", "explicit_task"), "owner_default")
    ))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")

    assert build_cli.main(["build", str(model), "--output", str(tmp_path / "out.bundle")]) == 0

    assert captured[0].family == "example_owner"
    assert captured[0].task == "owner_default"
    assert captured[0].precision == "fp32"


def test_build_command_uses_an_explicit_compatible_family(monkeypatch, tmp_path: Path) -> None:
    captured_requests = []
    captured_resolution = []
    monkeypatch.setattr(build_cli, "build", captured_requests.append)

    def resolve(metadata, requested_family=None):
        captured_resolution.append(requested_family)
        return requested_family, FamilySupport(("generation",), "generation")

    monkeypatch.setattr(build_cli, "resolve_family", resolve)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"shared"}', encoding="utf-8")

    assert build_cli.main([
        "build", str(model), "--output", str(tmp_path / "out.bundle"),
        "--family", "specialized",
    ]) == 0

    assert captured_resolution == ["specialized"]
    assert captured_requests[0].family == "specialized"


def test_build_command_reports_ambiguous_family_choices(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"shared"}', encoding="utf-8")
    matches = (
        ("general", FamilySupport(("generation",), "generation")),
        ("specialized", FamilySupport(("generation", "editing"), "editing")),
    )
    monkeypatch.setattr(
        build_cli,
        "resolve_family",
        lambda metadata: (_ for _ in ()).throw(AmbiguousFamilyError(matches)),
    )
    monkeypatch.setattr(
        build_cli, "build", lambda request: pytest.fail("ambiguous model reached build")
    )
    arguments = ["build", str(model), "--output", str(tmp_path / "out.bundle")]

    assert build_cli.main(arguments) == 2

    error = capsys.readouterr().err
    assert "multiple families support this model: general, specialized" in error
    assert "general (Tasks: generation)" in error
    assert "specialized (Tasks: generation, editing)" in error
    assert f"trtmc {' '.join(arguments)} --family general" in error
    assert f"trtmc {' '.join(arguments)} --family specialized" in error


def test_build_command_reports_an_invalid_explicit_family(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"shared"}', encoding="utf-8")

    def reject(metadata, requested_family=None):
        assert requested_family == "wrong"
        raise FamilyResolutionError(
            "family 'wrong' does not support this model; "
            "omit --family to discover compatible families"
        )

    monkeypatch.setattr(build_cli, "resolve_family", reject)
    monkeypatch.setattr(
        build_cli, "build", lambda request: pytest.fail("invalid family reached build")
    )

    assert build_cli.main([
        "build", str(model), "--output", str(tmp_path / "out.bundle"),
        "--family", "wrong",
    ]) == 2
    assert "omit --family to discover compatible families" in capsys.readouterr().err


def test_console_build_reuses_the_existing_builder(monkeypatch) -> None:
    from tensorrt_model_connect import __main__ as launcher

    calls = []
    monkeypatch.setattr(build_cli, "main", lambda arguments: calls.append(arguments) or 7)
    monkeypatch.setattr(launcher.os, "execv", lambda *args: pytest.fail("build invoked runtime"))
    arguments = ["build", "example/model", "-o", "model.bundle"]
    assert launcher.main(arguments) == 7
    assert calls == [arguments]


@pytest.mark.parametrize(
    ("arguments", "diagnostic"),
    [
        (["example/model", "-o", "out.bundle", "--max-sequnce-length", "128"], "unrecognized arguments"),
        (["--max-sequnce-length", "128", "example/model", "-o", "out.bundle"], "unrecognized arguments"),
        (["example/model", "-o", "out.bundle", "unexpected"], "unrecognized arguments"),
        (["example/model", "-o", "out.bundle", "--precision", "fp8"], "invalid choice"),
        (["example/model", "--output"], "expected one argument"),
    ],
)
def test_console_build_rejects_invalid_arguments_before_model_resolution(
    monkeypatch, capsys, arguments: list[str], diagnostic: str
) -> None:
    from tensorrt_model_connect import __main__ as launcher

    monkeypatch.setattr(
        build_cli, "_resolve_model",
        lambda *_: pytest.fail("invalid build arguments reached model resolution"),
    )

    with pytest.raises(SystemExit) as error:
        launcher.main(["build", *arguments])

    assert error.value.code == 2
    assert diagnostic in capsys.readouterr().err


def test_console_build_resolves_a_valid_remote_model(monkeypatch, tmp_path: Path) -> None:
    from tensorrt_model_connect import __main__ as launcher

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    downloads = []
    requests = []

    def snapshot_download(**kwargs):
        downloads.append(kwargs)
        return str(model)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)
    )
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: (
        "example_owner", FamilySupport(("owner_default",), "owner_default")
    ))
    monkeypatch.setattr(build_cli, "build", requests.append)
    output = tmp_path / "out.bundle"

    assert launcher.main([
        "build", "example/model", "--revision", "revision-1", "-o", str(output)
    ]) == 0

    assert downloads == [{
        "repo_id": "example/model", "revision": "revision-1",
        "ignore_patterns": ["*flax_model*", "*tf_model*"],
    }]
    assert len(requests) == 1
    assert requests[0].model_dir == model
    assert requests[0].output_path == output


def test_console_prepare_reuses_the_existing_builder(monkeypatch) -> None:
    from tensorrt_model_connect import __main__ as launcher

    calls = []
    monkeypatch.setattr(build_cli, "main", lambda arguments: calls.append(arguments) or 7)
    monkeypatch.setattr(launcher.os, "execv", lambda *args: pytest.fail("preparation invoked runtime"))
    arguments = ["prepare-structure", "model", "--input", "request.yaml", "-o", "request.b2rq"]
    original = list(arguments)
    assert launcher.main(arguments) == 7
    assert calls == [original]
    assert arguments == original


def test_console_prepare_help_uses_the_existing_parser(monkeypatch, capsys) -> None:
    from tensorrt_model_connect import __main__ as launcher

    monkeypatch.setattr(launcher.os, "execv", lambda *args: pytest.fail("preparation invoked runtime"))
    with pytest.raises(SystemExit) as error:
        launcher.main(["prepare-structure", "--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "trtmc prepare-structure" in output
    assert "--input" in output and "--output" in output and "--cache-dir" in output


def test_console_prepare_calls_the_semantic_family_hook(monkeypatch, tmp_path, capsys) -> None:
    from tensorrt_model_connect import __main__ as launcher

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    support = FamilySupport(("molecular_document_to_structure",), "molecular_document_to_structure")
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: ("example_owner", support))
    monkeypatch.setattr(build_cli, "build", lambda request: pytest.fail("preparation invoked build"))
    monkeypatch.setattr(launcher.os, "execv", lambda *args: pytest.fail("preparation invoked runtime"))
    request = tmp_path / "request.yaml"
    request.write_text("version: 1\n", encoding="utf-8")
    output = tmp_path / "request.b2rq"
    cache = tmp_path / "cache"
    calls = []

    def prepare(model_dir, input_path, output_path, *, cache_dir):
        calls.append((model_dir, input_path, output_path, cache_dir))
        output_path.write_bytes(input_path.read_bytes())
        return {"family": "example_owner", "output": str(output_path)}

    def load_family(family):
        assert family == "example_owner"
        return SimpleNamespace(prepare_structure_request=prepare)

    monkeypatch.setattr(build_cli, "_load_family", load_family)
    assert launcher.main([
        "prepare-structure", str(model), "--input", str(request), "-o", str(output),
        "--cache-dir", str(cache),
    ]) == 0
    assert calls == [(model, request, output, cache)]
    assert output.read_bytes() == request.read_bytes()
    assert json.loads(capsys.readouterr().out) == {
        "family": "example_owner", "output": str(output),
    }


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "model.bundle", "--prompt", "Hello"],
        ["run", "model.bundle", "--runtime-root", "/explicit/runtime", "--prompt", ""],
        ["inspect", "model.bundle"],
        ["version"],
    ],
)
def test_console_runtime_executes_only_the_packaged_native_binary(
    monkeypatch, tmp_path: Path, arguments: list[str]
) -> None:
    from tensorrt_model_connect import __main__ as launcher

    monkeypatch.setattr(launcher, "__file__", str(tmp_path / "package" / "__main__.py"))
    calls = []

    class Replaced(BaseException):
        pass

    def execute(path, argv):
        calls.append((path, argv))
        raise Replaced

    monkeypatch.setattr(launcher.os, "execv", execute)
    original = list(arguments)
    with pytest.raises(Replaced):
        launcher.main(arguments)
    native = tmp_path / "package" / "bin" / "trtmc"
    expected = list(arguments)
    if arguments[0] == "run" and "--runtime-root" not in arguments:
        expected += ["--runtime-root", str(native.parent)]
    assert calls == [(str(native), [str(native), *expected])]
    assert arguments == original


def test_console_missing_native_binary_fails_without_path_fallback(monkeypatch, capsys) -> None:
    from tensorrt_model_connect import __main__ as launcher

    calls = []

    def missing(path, argv):
        calls.append(path)
        raise FileNotFoundError("packaged binary is missing")

    monkeypatch.setattr(launcher.os, "execv", missing)
    assert launcher.main(["version"]) == 1
    assert len(calls) == 1
    assert "cannot execute packaged trtmc" in capsys.readouterr().err


def test_console_help_includes_build_and_delegates_native_help(monkeypatch, capsys) -> None:
    from tensorrt_model_connect import __main__ as launcher

    class Replaced(BaseException):
        pass

    def execute(path, argv):
        assert argv == [path, "help"]
        raise Replaced

    monkeypatch.setattr(launcher.os, "execv", execute)
    with pytest.raises(Replaced):
        launcher.main(["--help"])
    assert "trtmc build MODEL -o model.bundle" in capsys.readouterr().out


def test_hugging_face_model_id_resolves_to_a_local_snapshot(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )

    assert build_cli._resolve_model("openai-community/gpt2", "revision-1") == tmp_path
    assert calls == [
        {
            "repo_id": "openai-community/gpt2",
            "revision": "revision-1",
            "ignore_patterns": ["*flax_model*", "*tf_model*"],
        }
    ]


def test_offline_hugging_face_model_id_reads_only_the_cache(monkeypatch, tmp_path: Path) -> None:
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    assert build_cli._resolve_model("openai-community/gpt2", "revision-1") == tmp_path
    assert calls[0]["local_files_only"] is True


def test_build_command_rejects_a_task_the_family_does_not_own(monkeypatch, tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: (
        "example_owner", FamilySupport(("owner_default", "explicit_task"), "owner_default")
    ))
    monkeypatch.setattr(build_cli, "build", lambda request: pytest.fail("unsupported task reached build"))

    with pytest.raises(ValueError, match="does not support task 'unowned_task'"):
        build_cli.main(
            [
                "build",
                str(model),
                "--output",
                str(tmp_path / "out.bundle"),
                "--task",
                "unowned_task",
            ]
        )


def test_prepare_structure_dispatches_to_the_resolved_family(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"boltz2"}', encoding="utf-8")
    request = tmp_path / "request.yaml"
    request.write_text("version: 1\n", encoding="utf-8")
    output = tmp_path / "request.b2rq"
    cache = tmp_path / "cache"
    calls = []

    def prepare(*args, **kwargs):
        calls.append((args, kwargs))
        return {"family": "boltz2", "cache_hit": False}

    def add_arguments(parser):
        parser.add_argument("--num-steps", type=int, default=200)
        parser.add_argument("--num-samples", type=int, default=1)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--affinity-num-steps", type=int, default=200)
        parser.add_argument("--affinity-num-samples", type=int, default=5)

    def cli_options(args):
        return {
            "sampling_steps": args.num_steps,
            "diffusion_samples": args.num_samples,
            "seed": args.seed,
            "affinity_sampling_steps": args.affinity_num_steps,
            "affinity_diffusion_samples": args.affinity_num_samples,
        }

    monkeypatch.setattr(
        build_cli,
        "_load_family",
        lambda family: SimpleNamespace(
            add_prepare_structure_arguments=add_arguments,
            prepare_structure_cli_options=cli_options,
            prepare_structure_request=prepare,
        ),
    )

    assert (
        build_cli.main(
            [
                "prepare-structure",
                str(model),
                "--input",
                str(request),
                "--output",
                str(output),
                "--cache-dir",
                str(cache),
                "--num-steps",
                "300",
                "--num-samples",
                "4",
                "--seed",
                "7",
                "--affinity-num-steps",
                "400",
                "--affinity-num-samples",
                "3",
            ]
        )
        == 0
    )
    assert calls == [
        (
            (model, request, output),
            {
                "cache_dir": cache,
                "sampling_steps": 300,
                "diffusion_samples": 4,
                "seed": 7,
                "affinity_sampling_steps": 400,
                "affinity_diffusion_samples": 3,
            },
        )
    ]
    assert json.loads(capsys.readouterr().out) == {
        "cache_hit": False,
        "family": "boltz2",
    }


def test_prepare_structure_requires_model_before_family_options(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        build_cli,
        "_resolve_model",
        lambda *_: pytest.fail("ambiguous family option value reached model resolution"),
    )

    with pytest.raises(SystemExit) as error:
        build_cli.main(
            [
                "prepare-structure",
                "--num-steps",
                "300",
                "model",
                "--input",
                "request.yaml",
                "--output",
                "request.b2rq",
            ]
        )

    assert error.value.code == 2
    assert "MODEL must immediately follow prepare-structure" in capsys.readouterr().err


def test_prepare_structure_uses_the_family_hook_after_task_migration(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    support = FamilySupport(
        ("molecular_document_to_structure",), "molecular_document_to_structure"
    )
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: ("example_owner", support))
    monkeypatch.setattr(build_cli, "build", lambda request: pytest.fail("preparation invoked build"))
    request = tmp_path / "request.yaml"
    request.write_text("version: 1\n", encoding="utf-8")
    output = tmp_path / "prepared.request"
    calls = []

    def prepare(model_dir, input_path, output_path, *, cache_dir):
        calls.append((model_dir, input_path, output_path, cache_dir))
        output_path.write_bytes(input_path.read_bytes())
        return {"family": "example_owner", "output": str(output_path)}

    def load_family(family):
        assert family == "example_owner"
        return SimpleNamespace(prepare_structure_request=prepare)

    monkeypatch.setattr(build_cli, "_load_family", load_family)

    assert build_cli.main([
        "prepare-structure", str(model), "--input", str(request), "-o", str(output)
    ]) == 0
    assert calls == [(model, request, output, None)]
    assert output.read_bytes() == request.read_bytes()
    assert json.loads(capsys.readouterr().out) == {
        "family": "example_owner", "output": str(output)
    }


@pytest.mark.parametrize("hook", ["absent", None, "not callable"])
def test_prepare_structure_requires_a_callable_family_hook(
    monkeypatch, tmp_path: Path, hook
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"example_model"}', encoding="utf-8")
    support = FamilySupport(
        ("molecular_document_to_structure",), "molecular_document_to_structure"
    )
    monkeypatch.setattr(build_cli, "resolve_family", lambda metadata: ("example_owner", support))
    module = SimpleNamespace()
    if hook != "absent":
        module.prepare_structure_request = hook
    monkeypatch.setattr(build_cli, "_load_family", lambda family: module)
    monkeypatch.setattr(build_cli, "build", lambda request: pytest.fail("preparation invoked build"))
    output = tmp_path / "prepared.request"

    with pytest.raises(ValueError, match="family 'example_owner' does not support request preparation"):
        build_cli.main([
            "prepare-structure", str(model), "--input", str(tmp_path / "request.yaml"),
            "-o", str(output),
        ])
    assert not output.exists()


@pytest.mark.parametrize(
    ("extra_flag", "expected_error"),
    [
        (["--family", "private_forecast"], "cannot be combined with --family"),
        (["--revision", "main"], "cannot be combined with --revision"),
    ],
)
def test_build_cli_family_dir_mutex_exits_2_before_importing_external_code(
    monkeypatch, tmp_path: Path, capsys, extra_flag: list[str], expected_error: str
) -> None:
    model_dir = make_external_model(tmp_path)
    sentinel = tmp_path / "external_ran.txt"
    sentinel_code = f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n"
    family_dir = make_external_family(
        tmp_path / "ext", support_code=sentinel_code, model_code=sentinel_code
    )
    monkeypatch.setattr(
        build_cli,
        "_resolve_model",
        lambda *_a, **_k: pytest.fail("_resolve_model must not be called for --family-dir mutex"),
    )

    rc = build_cli.main(
        ["build", str(model_dir), "--family-dir", str(family_dir), *extra_flag, "-o", str(tmp_path / "out.bundle")]
    )
    assert rc == 2
    assert expected_error in capsys.readouterr().err
    assert not sentinel.exists()


@pytest.mark.parametrize(
    ("config_text", "extra_args", "expected_error"),
    [
        (None, [], "empty"),
        ('{"model_type":"other"}', [], "does not support model"),
        ('{"model_type":"my_private"}', ["--task", "text_generation"], "does not support task"),
        ('{"model_type":"my_private"}', ["--task", ""], "does not support task ''"),
        ("{bad json", [], "config.json"),
        ("[1, 2, 3]", [], "JSON object"),
    ],
)
def test_build_cli_family_dir_preflight_errors_return_exit_2(
    tmp_path: Path,
    capsys,
    config_text: str | None,
    extra_args: list[str],
    expected_error: str,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    if config_text is not None:
        (model_dir / "config.json").write_text(config_text, encoding="utf-8")
    family_dir = make_external_family(tmp_path / "ext")
    rc = build_cli.main(
        ["build", str(model_dir), "--family-dir", str(family_dir), *extra_args, "-o", str(tmp_path / "out.bundle")]
    )
    assert rc == 2
    assert expected_error in capsys.readouterr().err


def test_build_cli_family_dir_offline_and_oserror_preflight_exit_2(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    sentinel = tmp_path / "external_ran.txt"
    sentinel_code = f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n"
    family_dir = make_external_family(
        tmp_path / "ext", support_code=sentinel_code, model_code=sentinel_code
    )
    model_dir = make_external_model(tmp_path)
    with block_huggingface_hub():
        rc = build_cli.main(
            ["build", "org/nonexistent-private-model", "--family-dir", str(family_dir), "-o", str(tmp_path / "out.bundle")]
        )
        assert rc == 2
        assert "does not exist" in capsys.readouterr().err
        assert not sentinel.exists()

        # Oversized path component triggers ENAMETOOLONG (OSError) -> normalized to CLI exit 2.
        rc = build_cli.main(
            ["build", str(tmp_path / ("a" * 512)), "--family-dir", str(family_dir), "-o", str(tmp_path / "out.bundle")]
        )
        assert rc == 2
        assert capsys.readouterr().err
        assert not sentinel.exists()

        # Unreadable model.py triggers PermissionError during preflight -> exit 2 before support runs.
        orig_open = Path.open

        def deny_model_py(self: Path, *args, **kwargs):
            if self.name == "model.py":
                raise PermissionError(f"permission denied: {self}")
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", deny_model_py)
        rc = build_cli.main(
            ["build", str(model_dir), "--family-dir", str(family_dir), "-o", str(tmp_path / "out.bundle")]
        )
        assert rc == 2
        assert "permission denied" in capsys.readouterr().err
        assert not sentinel.exists()


def test_build_cli_default_rejects_unknown_external_family(tmp_path: Path, capsys) -> None:
    ckpt = make_external_model(tmp_path, "synthetic_ckpt", model_type="synthetic_private_model")
    rc = build_cli.main(["build", str(ckpt), "-o", str(tmp_path / "out.bundle")])
    assert rc == 2
    assert "no family supports model" in capsys.readouterr().err


def test_build_cli_family_dir_builds_once_without_reexecuting_support(
    monkeypatch, tmp_path: Path
) -> None:
    model_dir = make_external_model(tmp_path)
    counter = tmp_path / "support_calls.txt"
    top_level_counter = tmp_path / "support_toplevel.txt"
    family_dir = make_external_family(
        tmp_path / "ext",
        support_code=(
            f"with open({str(top_level_counter)!r}, 'a', encoding='utf-8') as f: f.write('1\\n')\n"
            "from tensorrt_model_connect import FamilySupport\n"
            "TAG = b'external-plan'\n"
            "def describe(metadata):\n"
            f"    with open({str(counter)!r}, 'a', encoding='utf-8') as f: f.write('1\\n')\n"
            "    if metadata.model_type == 'my_private':\n"
            "        return FamilySupport(('series_to_point_forecast',), 'series_to_point_forecast', 'fp32')\n"
            "    return None\n"
        ),
        model_code=(
            "from .support import TAG\n"
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('engine.plan', TAG)\n"
        ),
    )
    output = tmp_path / "private.bundle"
    monkeypatch.setattr(
        importlib.import_module("tensorrt_model_connect.build"), "_select_backend", lambda _b: None
    )
    monkeypatch.setattr(
        importlib.import_module("tensorrt_model_connect.device_memory"),
        "use_full_size_memory_pool",
        lambda: None,
    )

    with block_huggingface_hub():
        rc = build_cli.main(
            ["build", str(model_dir), "--family-dir", str(family_dir), "-o", str(output)]
        )
        assert rc == 0
        assert output.is_file()
        assert b"external-plan" in output.read_bytes()
        assert counter.read_text(encoding="utf-8").splitlines() == ["1"]
        assert top_level_counter.read_text(encoding="utf-8").splitlines() == ["1"]


def test_prepare_structure_rejects_family_dir(monkeypatch, tmp_path: Path, capsys) -> None:
    model_dir = make_external_model(tmp_path, model_type="example_model")
    support = FamilySupport(
        ("molecular_document_to_structure",), "molecular_document_to_structure"
    )
    monkeypatch.setattr(build_cli, "resolve_family", lambda _m: ("example_owner", support))
    monkeypatch.setattr(
        build_cli,
        "_load_family",
        lambda _f: SimpleNamespace(prepare_structure_request=lambda *a, **k: {}),
    )
    with pytest.raises(SystemExit) as error:
        build_cli.main(
            [
                "prepare-structure",
                str(model_dir),
                "--family-dir",
                str(tmp_path),
                "--input",
                str(tmp_path / "in.yaml"),
                "-o",
                str(tmp_path / "out.req"),
            ]
        )
    assert error.value.code == 2
    assert "unrecognized arguments: --family-dir" in capsys.readouterr().err
