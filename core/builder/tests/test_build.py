# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorrt_model_connect import BuildRequest

from . import block_huggingface_hub, make_external_family, make_external_model


build_core = importlib.import_module("tensorrt_model_connect.build")


def _request(tmp_path: Path, *, family: str = "example") -> BuildRequest:
    return BuildRequest(
        model_dir=tmp_path / "model",
        output_path=tmp_path / "model.bundle",
        precision="fp16",
        family=family,
        task="text_generation",
        tensor_parallel_size=2,
        context_parallel_size=3,
    )


def test_build_request_is_a_plain_frozen_dataclass(tmp_path: Path) -> None:
    request = _request(tmp_path)

    with pytest.raises(FrozenInstanceError):
        request.precision = "fp32"  # type: ignore[misc]

    assert BuildRequest.__bases__ == (object,)
    assert request.tensor_parallel_size == 2
    assert request.context_parallel_size == 3
    assert request.backend == "trt"
    assert request.dynamic_kv_cache is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_sequence_length", 0),
        ("image_height", 0),
        ("image_width", 0),
        ("video_num_frames", 0),
        ("max_batch_size", 0),
        ("tensor_parallel_size", 0),
        ("context_parallel_size", 0),
        ("quantization", ""),
        ("fp32_layers", (-1,)),
        ("dynamic_kv_cache", 1),
        ("graph_transform", object()),
        ("backend", "unknown"),
    ],
)
def test_build_request_rejects_invalid_direct_inputs(
    tmp_path: Path, field: str, value: object
) -> None:
    kwargs = {
        "model_dir": tmp_path / "model",
        "output_path": tmp_path / "model.bundle",
        "family": "example",
        "task": "text_generation",
        "precision": "fp16",
        field: value,
    }
    with pytest.raises(ValueError):
        BuildRequest(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    [
        "max_sequence_length",
        "image_height",
        "image_width",
        "video_num_frames",
        "max_batch_size",
        "tensor_parallel_size",
        "context_parallel_size",
        "mtp_seq_len",
    ],
)
@pytest.mark.parametrize("value", [True, 2.0, 2.5, float("nan"), "2"])
def test_build_request_rejects_noninteger_dimensions(
    tmp_path: Path, field: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_request(tmp_path), **{field: value})


@pytest.mark.parametrize("layers", [(True,), (1.5,), (float("nan"),), ("1",), None])
def test_build_request_rejects_noninteger_layer_indices(tmp_path: Path, layers: object) -> None:
    with pytest.raises(ValueError, match="fp32_layers"):
        replace(_request(tmp_path), fp32_layers=layers)


@pytest.mark.parametrize(
    "field", ["max_batch_size", "tensor_parallel_size", "context_parallel_size"]
)
def test_build_request_rejects_missing_required_dimensions(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_request(tmp_path), **{field: None})


def test_build_request_accepts_integer_boundaries(tmp_path: Path) -> None:
    request = replace(
        _request(tmp_path),
        max_sequence_length=1,
        image_height=1,
        image_width=1,
        video_num_frames=1,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        mtp_seq_len=2,
        fp32_layers=(0,),
    )
    assert request.mtp_seq_len == 2
    assert request.fp32_layers == (0,)


def test_resolver_returns_only_the_explicit_family(tmp_path: Path) -> None:
    assert build_core._resolve_family(_request(tmp_path, family="exact_family")) == "exact_family"


@pytest.mark.parametrize("family", ["", "../other", "foo.bar", "MixedCase", "a-b"])
def test_family_rejects_names_that_are_not_safe_directories(tmp_path: Path, family: str) -> None:
    with pytest.raises(ValueError, match="lowercase identifier"):
        build_core._resolve_family(_request(tmp_path, family=family))


def test_load_family_imports_only_the_exact_model_module(monkeypatch) -> None:
    imported: list[str] = []
    expected = SimpleNamespace(build=lambda request, writer: None)

    def fake_import(name: str):
        imported.append(name)
        return expected

    monkeypatch.setattr(importlib, "import_module", fake_import)

    assert build_core._load_family("exact_family") is expected
    assert imported == ["families.exact_family.model"]


def test_rtx_backend_is_bound_before_family_import(monkeypatch) -> None:
    standard = object()
    rtx = object()
    monkeypatch.delitem(sys.modules, "tensorrt", raising=False)
    monkeypatch.setitem(sys.modules, "tensorrt_rtx", rtx)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: rtx if name == "tensorrt_rtx" else standard,
    )

    build_core._select_backend("trt_rtx")

    assert sys.modules["tensorrt"] is rtx


def test_backend_cannot_switch_after_tensor_rt_is_loaded(monkeypatch) -> None:
    standard = object()
    rtx = object()
    monkeypatch.setitem(sys.modules, "tensorrt", standard)
    monkeypatch.setitem(sys.modules, "tensorrt_rtx", rtx)
    monkeypatch.setattr(importlib, "import_module", lambda _name: rtx)

    with pytest.raises(RuntimeError, match="already loaded"):
        build_core._select_backend("trt_rtx")

    monkeypatch.setitem(sys.modules, "tensorrt", rtx)
    with pytest.raises(RuntimeError, match="already loaded"):
        build_core._select_backend("trt")


def test_family_internal_import_error_is_not_wrapped(monkeypatch) -> None:
    internal_error = ImportError("family dependency failed")

    def fail_import(_name: str):
        raise internal_error

    monkeypatch.setattr(importlib, "import_module", fail_import)

    with pytest.raises(ImportError) as caught:
        build_core._load_family("exact_family")
    assert caught.value is internal_error


def test_family_internal_module_not_found_error_is_not_wrapped(monkeypatch) -> None:
    internal_error = ModuleNotFoundError(
        "No module named 'family_dependency'", name="family_dependency"
    )

    def fail_import(_name: str):
        raise internal_error

    monkeypatch.setattr(importlib, "import_module", fail_import)

    with pytest.raises(ModuleNotFoundError) as caught:
        build_core._load_family("exact_family")
    assert caught.value is internal_error


def test_build_finishes_after_family_returns(monkeypatch, tmp_path: Path) -> None:
    events: list[object] = []

    class FakeWriter:
        def __init__(self, destination: Path) -> None:
            events.append(("writer", destination))

        def record_build(self, request: BuildRequest) -> None:
            events.append(("record", request))

        def finish(self) -> None:
            events.append("finish")

        def abort(self) -> None:
            events.append("abort")

    def family_build(request: BuildRequest, writer: FakeWriter) -> None:
        events.append(("build", request, writer))

    request = _request(tmp_path)
    monkeypatch.setattr(build_core, "BundleWriter", FakeWriter)
    monkeypatch.setattr(
        build_core, "_load_family", lambda family: SimpleNamespace(build=family_build)
    )

    assert build_core.build(request) is None
    assert events[0] == ("writer", request.output_path)
    assert events[1] == ("record", request)
    assert events[2][0:2] == ("build", request)
    assert events[3:] == ["finish"]


def test_build_runs_graph_transform_before_family_engine_serialization(
    monkeypatch, tmp_path: Path
) -> None:
    events: list[object] = []

    class FakeTrtBuilder:
        def __init__(self, _logger: object) -> None:
            pass

        def build_serialized_network(self, network: object, _config: object) -> bytes:
            events.append(("serialize", network))
            return b"engine"

    fake_trt = SimpleNamespace(Builder=FakeTrtBuilder)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    class FakeWriter:
        def __init__(self, _destination: Path) -> None:
            pass

        def record_build(self, _request: BuildRequest) -> None:
            pass

        def finish(self) -> None:
            events.append("finish")

        def abort(self) -> None:
            events.append("abort")

    def family_build(_request: BuildRequest, _writer: FakeWriter) -> None:
        network = SimpleNamespace(replaced=False)
        fake_trt.Builder("logger").build_serialized_network(network, "config")

    def transform(network: object, engine_index: int) -> None:
        setattr(network, "replaced", True)
        events.append(("transform", network, engine_index))

    request = replace(_request(tmp_path), graph_transform=transform)
    monkeypatch.setattr(build_core, "BundleWriter", FakeWriter)
    monkeypatch.setattr(
        build_core, "_load_family", lambda family: SimpleNamespace(build=family_build)
    )

    build_core.build(request)

    assert events[0][0] == "transform"
    assert events[0][1].replaced is True
    assert events[0][2] == 0
    assert events[1] == ("serialize", events[0][1])
    assert events[2] == "finish"
    assert fake_trt.Builder is FakeTrtBuilder


def test_build_aborts_and_preserves_family_error(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []
    family_error = RuntimeError("family failed")

    class FakeWriter:
        def __init__(self, _destination: Path) -> None:
            pass

        def record_build(self, _request: BuildRequest) -> None:
            pass

        def finish(self) -> None:
            events.append("finish")

        def abort(self) -> None:
            events.append("abort")

    def family_build(_request: BuildRequest, _writer: FakeWriter) -> None:
        raise family_error

    monkeypatch.setattr(build_core, "BundleWriter", FakeWriter)
    monkeypatch.setattr(
        build_core, "_load_family", lambda family: SimpleNamespace(build=family_build)
    )

    with pytest.raises(RuntimeError) as caught:
        build_core.build(_request(tmp_path))
    assert caught.value is family_error
    assert events == ["abort"]


def test_build_aborts_if_finish_fails(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []

    class FakeWriter:
        def __init__(self, _destination: Path) -> None:
            pass

        def record_build(self, _request: BuildRequest) -> None:
            pass

        def finish(self) -> None:
            events.append("finish")
            raise OSError("publish failed")

        def abort(self) -> None:
            events.append("abort")

    monkeypatch.setattr(build_core, "BundleWriter", FakeWriter)
    monkeypatch.setattr(
        build_core,
        "_load_family",
        lambda family: SimpleNamespace(build=lambda request, writer: None),
    )

    with pytest.raises(OSError, match="publish failed"):
        build_core.build(_request(tmp_path))
    assert events == ["finish", "abort"]


@pytest.mark.parametrize("value", ["", "/one", "/one:/two", ":/one::/two:"])
def test_cmake_prefixes_preserve_standard_search_order(monkeypatch, value):
    monkeypatch.setenv("CMAKE_PREFIX_PATH", value)
    monkeypatch.setattr(build_core.sys, "prefix", "/python")
    expected = [Path(item) for item in value.split(build_core.os.pathsep) if item]
    assert build_core.cmake_prefixes() == [*expected, Path("/python")]


def test_cmake_prefixes_without_environment_use_python_prefix(monkeypatch):
    monkeypatch.delenv("CMAKE_PREFIX_PATH", raising=False)
    monkeypatch.setattr(build_core.sys, "prefix", "/python")
    assert build_core.cmake_prefixes() == [Path("/python")]
    # Constructing explicit child-tool settings must not change the caller's
    # package search order or mutate an inherited search path.
    monkeypatch.setenv("TEST_TOOL_SEARCH_PATH", "/original")
    monkeypatch.delenv("TEST_TOOL_NEW_PATH", raising=False)
    child = build_core.subprocess_environment(
        {"CMAKE_PREFIX_PATH": "/child"},
        prepend_paths={"TEST_TOOL_SEARCH_PATH": "/first", "TEST_TOOL_NEW_PATH": "/new"},
    )
    assert child["CMAKE_PREFIX_PATH"] == "/child"
    assert child["TEST_TOOL_SEARCH_PATH"] == "/first" + build_core.os.pathsep + "/original"
    assert child["TEST_TOOL_NEW_PATH"] == "/new"
    assert build_core.cmake_prefixes() == [Path("/python")]
    assert build_core.os.environ["TEST_TOOL_SEARCH_PATH"] == "/original"
    assert "TEST_TOOL_NEW_PATH" not in build_core.os.environ


@pytest.fixture
def native_platform_bindings(monkeypatch):
    from unittest.mock import Mock

    runtime = SimpleNamespace(
        cudaGetDevice=Mock(return_value=(0, 3)),
        cudaGetDeviceProperties=Mock(return_value=(0, SimpleNamespace(major=8, minor=6))),
        cudaRuntimeGetVersion=Mock(return_value=(0, 13000)),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="11.1.0.106"))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(build_core.sys, "platform", "linux")
    monkeypatch.setattr(build_core.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        build_core.platform, "freedesktop_os_release", lambda: {"VERSION_ID": "24.04"}
    )
    monkeypatch.setattr(build_core.platform, "release", lambda: "fallback-release")
    monkeypatch.setattr(build_core, "_cuda_toolkit_version", lambda: "13.3")
    return runtime


@pytest.mark.parametrize("release_available", [True, False])
def test_native_platform_uses_executing_cuda_device_and_full_sdk(
    native_platform_bindings, monkeypatch, release_available
):
    if not release_available:
        from unittest.mock import Mock

        monkeypatch.setattr(
            build_core.platform, "freedesktop_os_release", Mock(side_effect=OSError("missing"))
        )
    assert build_core.detect_local_platform() == {
        "os": "linux",
        "os_version": "24.04" if release_available else "fallback-release",
        "arch": "x86_64",
        "sm": 86,
        "cuda_version": "13.3",
        "tensorrt_version": "11.1.0.106",
    }
    native_platform_bindings.cudaGetDevice.assert_called_once_with()
    native_platform_bindings.cudaGetDeviceProperties.assert_called_once_with(3)
    native_platform_bindings.cudaRuntimeGetVersion.assert_not_called()


@pytest.mark.parametrize(
    "failing", ["cudaGetDevice", "cudaGetDeviceProperties"]
)
def test_native_platform_propagates_cuda_discovery_failure(native_platform_bindings, failing):
    getattr(native_platform_bindings, failing).return_value = (35,)
    with pytest.raises(RuntimeError, match="CUDA device discovery failed: 35"):
        build_core.detect_local_platform()


def test_native_platform_retains_nonlinux_identity(native_platform_bindings, monkeypatch):
    monkeypatch.setattr(build_core.sys, "platform", "win32")
    result = build_core.detect_local_platform()
    assert result["os"] == "win32"
    assert result["os_version"] == "fallback-release"

@pytest.mark.parametrize("source", ["CUDACXX", "CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH", "PATH"])
def test_cuda_toolkit_version_uses_selected_compiler(monkeypatch, source):
    from unittest.mock import Mock

    for name in ("CUDACXX", "CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        monkeypatch.delenv(name, raising=False)
    compiler = "/selected/bin/nvcc"
    monkeypatch.setattr(build_core.shutil, "which", lambda _: compiler)
    if source != "PATH":
        monkeypatch.setenv(source, compiler if source == "CUDACXX" else "/selected")
    run = Mock(return_value=SimpleNamespace(stdout="Cuda compilation tools, release 13.3, V13.3.1"))
    monkeypatch.setattr(build_core.subprocess, "run", run)
    assert build_core._cuda_toolkit_version() == "13.3"
    run.assert_called_once_with(
        [compiler, "--version"], check=True, capture_output=True, text=True, timeout=10,
    )


def test_cuda_toolkit_version_does_not_guess_when_missing(monkeypatch):
    for name in ("CUDACXX", "CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(build_core.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="CUDA toolkit not found"):
        build_core._cuda_toolkit_version()


def test_cuda_toolkit_version_rejects_unrecognized_output(monkeypatch):
    monkeypatch.setenv("CUDACXX", "/selected/nvcc")
    monkeypatch.setattr(build_core.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=""))
    with pytest.raises(RuntimeError, match="Cannot identify CUDA toolkit"):
        build_core._cuda_toolkit_version()

@pytest.mark.parametrize("source, value, expected", [
    ("CUDACXX", '"/tool kit/nvcc" --allow-unsupported-compiler',
     ["/tool kit/nvcc", "--allow-unsupported-compiler"]),
    ("CUDAToolkit_ROOT", "/tool kit", ["/tool kit/bin/nvcc"]),
])
def test_cuda_toolkit_compiler_arguments_and_spaces(monkeypatch, source, value, expected):
    from unittest.mock import Mock

    for name in ("CUDACXX", "CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(source, value)
    run = Mock(return_value=SimpleNamespace(stdout="release 13.3, V13.3.1"))
    monkeypatch.setattr(build_core.subprocess, "run", run)
    assert build_core._cuda_toolkit_version() == "13.3"
    run.assert_called_once_with(
        [*expected, "--version"], check=True, capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize("failure", [
    FileNotFoundError("compiler missing"),
    build_core.subprocess.CalledProcessError(1, ["nvcc", "--version"]),
    build_core.subprocess.TimeoutExpired(["nvcc", "--version"], 10),
])
def test_cuda_toolkit_compiler_failures_preserve_cause(monkeypatch, failure):
    from unittest.mock import Mock

    monkeypatch.setenv("CUDACXX", "/selected/nvcc")
    monkeypatch.setattr(build_core.subprocess, "run", Mock(side_effect=failure))
    with pytest.raises(RuntimeError, match="Cannot query CUDA toolkit") as caught:
        build_core._cuda_toolkit_version()
    assert caught.value.__cause__ is failure


def test_cuda_toolkit_malformed_compiler_command_preserves_cause(monkeypatch):
    monkeypatch.setenv("CUDACXX", '"unclosed compiler path')
    monkeypatch.setattr(build_core.subprocess, "run", lambda *_a, **_k: pytest.fail("compiler ran"))
    with pytest.raises(RuntimeError, match="Invalid CUDACXX command") as caught:
        build_core._cuda_toolkit_version()
    assert isinstance(caught.value.__cause__, ValueError)


def _read_bundle_section_bytes(bundle_path: Path, section_name: str) -> bytes:
    import json
    import struct

    data = bundle_path.read_bytes()
    assert data[:8] == b"BUNDLE\x01\x00"
    (hdr_len,) = struct.unpack_from("<Q", data, 8)
    header = json.loads(data[16 : 16 + hdr_len].decode("utf-8"))
    entry = header["sections"][section_name]
    base = 16 + hdr_len
    return data[base + entry["offset"] : base + entry["offset"] + entry["length"]]


def test_external_build_isolation_lifecycle_and_provenance(monkeypatch, tmp_path: Path) -> None:
    import json

    import families
    from tensorrt_model_connect.bundle_writer import BundleWriter

    events_file = tmp_path / "events.txt"
    support_runs = tmp_path / "support_top_level.txt"
    model_dir = make_external_model(tmp_path, "secret_customer_ckpt")
    family_dir = make_external_family(
        tmp_path / "secret_customer_root",
        support_code=(
            f"with open({str(support_runs)!r}, 'a', encoding='utf-8') as f: f.write('1\\n')\n"
            "import os\n"
            "from tensorrt_model_connect import FamilySupport\n"
            "SHARED = 'hello-'\n"
            "def describe(metadata):\n"
            "    with open(os.environ['TEST_EVENTS_FILE'], 'a', encoding='utf-8') as f:\n"
            "        f.write('support\\n')\n"
            "    return FamilySupport(('series_to_point_forecast',), 'series_to_point_forecast', 'fp32')\n"
        ),
        model_code=(
            "import os\n"
            "from .support import SHARED\n"
            "from .helper import MID\n"
            "def build(request, writer):\n"
            "    from .lazy_helper import TAIL\n"
            "    with open(os.environ['TEST_EVENTS_FILE'], 'a', encoding='utf-8') as f:\n"
            "        f.write('model\\n')\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('payload.bin', (SHARED + MID + TAIL).encode('utf-8'))\n"
        ),
        extra_files={
            "__init__.py": "raise AssertionError('__init__.py must not run')\n",
            "model/__init__.py": "raise AssertionError('model/ must not shadow model.py')\n",
            "helper.py": "MID = 'middle-'\n",
            "lazy_helper.py": "TAIL = 'world'\n",
        },
    )
    monkeypatch.setenv("TEST_EVENTS_FILE", str(events_file))
    monkeypatch.setattr(
        build_core,
        "_select_backend",
        lambda backend: events_file.open("a", encoding="utf-8").write(f"backend:{backend}\n"),
    )

    ext_modules_during_finish: list[list[str]] = []
    orig_finish = BundleWriter.finish

    def spy_finish(self) -> None:
        ext_modules_during_finish.append([k for k in sys.modules if k.startswith("_trtmc_ext_")])
        orig_finish(self)

    monkeypatch.setattr(BundleWriter, "finish", spy_finish)
    before_sys_path = list(sys.path)
    before_families_path = list(families.__path__)
    output_path = tmp_path / "out.bundle"

    with block_huggingface_hub():
        build_core.build(
            BuildRequest(
                model_dir=model_dir,
                output_path=output_path,
                precision="fp32",
                backend="trt_rtx",
                family="private_forecast",
                task="series_to_point_forecast",
            ),
            family_dir=family_dir,
        )

    assert events_file.read_text(encoding="utf-8").splitlines() == [
        "support",
        "backend:trt_rtx",
        "model",
    ]
    assert support_runs.read_text(encoding="utf-8").splitlines() == ["1"]
    assert ext_modules_during_finish == [[]]
    assert _read_bundle_section_bytes(output_path, "payload.bin") == b"hello-middle-world"
    assert list(sys.path) == before_sys_path
    assert list(families.__path__) == before_families_path
    assert not [k for k in sys.modules if k.startswith("_trtmc_ext_")]

    prov = json.loads(_read_bundle_section_bytes(output_path, "trtmc.provenance.json").decode())
    assert set(prov) == {"version", "producer", "checkpoint", "build", "toolchain"}
    assert prov["version"] == 1 and prov["checkpoint"] is None
    prov_text = json.dumps(prov)
    for forbidden in (str(tmp_path), "secret_customer_ckpt", "secret_customer_root", "family_dir"):
        assert forbidden not in prov_text

    # Same-named external directories stay isolated and ImportError leaves no module residue.
    other_dir = make_external_family(
        tmp_path / "other_root",
        model_code=(
            "from .const import TAG\n"
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('tag.bin', TAG)\n"
        ),
        extra_files={"const.py": "TAG = b'SECOND_TAG'\n"},
    )
    second_out = tmp_path / "second.bundle"
    build_core.build(
        BuildRequest(
            model_dir=model_dir,
            output_path=second_out,
            precision="fp32",
            family="private_forecast",
            task="series_to_point_forecast",
        ),
        family_dir=other_dir,
    )
    assert _read_bundle_section_bytes(second_out, "tag.bin") == b"SECOND_TAG"

    broken_dir = make_external_family(
        tmp_path / "broken_root",
        model_code="import definitely_missing_external_dep_xyz\ndef build(r, w): pass\n",
    )
    with pytest.raises(ImportError, match="definitely_missing_external_dep_xyz"):
        build_core.build(
            BuildRequest(
                model_dir=model_dir,
                output_path=tmp_path / "never.bundle",
                precision="fp32",
                family="private_forecast",
                task="series_to_point_forecast",
            ),
            family_dir=broken_dir,
        )
    assert not [k for k in sys.modules if k.startswith("_trtmc_ext_")]
    assert list(sys.path) == before_sys_path
    assert list(families.__path__) == before_families_path


@pytest.mark.parametrize(
    ("model_code", "exc_type", "pattern"),
    [
        (
            "def build(request, writer):\n"
            "    writer.set_header(family='spoofed', task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('a', b'1')\n",
            ValueError,
            "family",
        ),
        (
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task='text_generation', backend=request.backend)\n"
            "    writer.add_bytes('a', b'1')\n",
            ValueError,
            "task",
        ),
        (
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend='trt_rtx')\n"
            "    writer.add_bytes('a', b'1')\n",
            ValueError,
            "backend",
        ),
        (
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('a', b'1')\n"
            "    writer.finish()\n",
            RuntimeError,
            "do not call writer.finish",
        ),
        (
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.record_build(None)\n",
            RuntimeError,
            "do not call writer.record_build",
        ),
        (
            "def build(request, writer):\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('a', b'1')\n"
            "    return 123\n",
            TypeError,
            "must return None",
        ),
        (
            "X = 1\n",
            RuntimeError,
            "does not define model.build",
        ),
    ],
)
def test_external_build_enforces_contracts_without_calling_os_replace(
    monkeypatch,
    tmp_path: Path,
    model_code: str,
    exc_type: type[Exception],
    pattern: str,
) -> None:
    import os

    model_dir = make_external_model(tmp_path)
    family_dir = make_external_family(tmp_path / "ext", model_code=model_code)
    monkeypatch.setattr(build_core, "_select_backend", lambda _b: None)

    replace_calls = 0
    orig_replace = os.replace

    def spy_replace(src, dst):
        nonlocal replace_calls
        replace_calls += 1
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    destination = tmp_path / "existing.bundle"
    destination.write_bytes(b"preexisting-bundle-bytes")
    request = BuildRequest(
        model_dir=model_dir,
        output_path=destination,
        precision="fp32",
        family="private_forecast",
        task="series_to_point_forecast",
    )

    with pytest.raises(exc_type, match=pattern):
        build_core.build(request, family_dir=family_dir)

    assert replace_calls == 0
    assert destination.read_bytes() == b"preexisting-bundle-bytes"


def test_external_build_rejects_mismatched_request_and_preserves_bundle_on_publish_error(
    monkeypatch, tmp_path: Path
) -> None:
    import os

    model_dir = make_external_model(tmp_path)
    family_dir = make_external_family(
        tmp_path / "ext_mismatch",
        model_code="raise AssertionError('model.py must not load on request mismatch')\n",
    )
    monkeypatch.setattr(build_core, "_select_backend", lambda _b: None)

    with pytest.raises(ValueError, match="does not match external family"):
        build_core.build(
            BuildRequest(
                model_dir=model_dir,
                output_path=tmp_path / "out.bundle",
                precision="fp32",
                family="wrong_name",
                task="series_to_point_forecast",
            ),
            family_dir=family_dir,
        )

    with pytest.raises(ValueError, match="does not support task"):
        build_core.build(
            BuildRequest(
                model_dir=model_dir,
                output_path=tmp_path / "out.bundle",
                precision="fp32",
                family="private_forecast",
                task="text_generation",
            ),
            family_dir=family_dir,
        )

    good_family = make_external_family(tmp_path / "ext_publish")
    destination = tmp_path / "existing.bundle"
    destination.write_bytes(b"original-valid-bundle")
    monkeypatch.setattr(
        os, "replace", lambda _s, _d: (_ for _ in ()).throw(OSError("simulated replace failure"))
    )
    with pytest.raises(OSError, match="simulated replace failure"):
        build_core.build(
            BuildRequest(
                model_dir=model_dir,
                output_path=destination,
                precision="fp32",
                family="private_forecast",
                task="series_to_point_forecast",
            ),
            family_dir=good_family,
        )
    assert destination.read_bytes() == b"original-valid-bundle"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".existing.bundle")] == []


def test_builtin_build_still_permits_normalized_task_headers(
    monkeypatch, tmp_path: Path
) -> None:
    destination = tmp_path / "normalized.bundle"
    monkeypatch.setattr(build_core, "_select_backend", lambda _b: None)
    monkeypatch.setattr(
        "tensorrt_model_connect.provenance.collect",
        lambda req: {"family": req.family, "task": req.task, "backend": req.backend},
    )

    def builtin_family_build(request: BuildRequest, writer) -> None:
        writer.set_header(
            family="qwen3_8", task="images_text_to_text", backend=request.backend
        )
        writer.add_bytes("engine.plan", b"plan")

    monkeypatch.setattr(
        build_core, "_load_family", lambda _family: SimpleNamespace(build=builtin_family_build)
    )

    build_core.build(
        BuildRequest(
            model_dir=tmp_path / "model",
            output_path=destination,
            precision="bf16",
            family="qwen3_8",
            task="vision_language_generation",
        )
    )
    assert destination.is_file()


def test_external_preflight_precedence_matches_between_api_and_cli(
    tmp_path: Path, capsys
) -> None:
    from tensorrt_model_connect import build_cli

    empty_model = tmp_path / "empty_ckpt"
    empty_model.mkdir()
    missing_family = tmp_path / "does_not_exist"

    with pytest.raises(ValueError, match="external family directory does not exist"):
        build_core.build(
            BuildRequest(
                model_dir=empty_model,
                output_path=tmp_path / "out.bundle",
                precision="fp32",
                family="does_not_exist",
                task="series_to_point_forecast",
            ),
            family_dir=missing_family,
        )
    rc = build_cli.main(
        [
            "build",
            str(empty_model),
            "--family-dir",
            str(missing_family),
            "-o",
            str(tmp_path / "out.bundle"),
        ]
    )
    assert rc == 2
    assert "external family directory does not exist" in capsys.readouterr().err


def test_external_build_binds_relative_output_path_before_running_external_code(
    monkeypatch, tmp_path: Path
) -> None:
    from tensorrt_model_connect import build_cli

    caller_dir = tmp_path / "caller"
    decoy_dir = tmp_path / "decoy"
    caller_dir.mkdir()
    decoy_dir.mkdir()
    decoy_bundle = decoy_dir / "out.bundle"
    decoy_bundle.write_bytes(b"decoy-do-not-touch")

    model_dir = make_external_model(caller_dir, "ckpt")
    chdir_family = make_external_family(
        tmp_path / "ext",
        support_code=(
            "import os\n"
            "from tensorrt_model_connect import FamilySupport\n"
            f"os.chdir({str(decoy_dir)!r})\n"
            "def describe(metadata):\n"
            "    return FamilySupport(('series_to_point_forecast',), 'series_to_point_forecast', 'fp32')\n"
        ),
        model_code=(
            "import os\n"
            "def build(request, writer):\n"
            f"    os.chdir({str(decoy_dir)!r})\n"
            "    assert request.model_dir.is_dir()\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('engine.plan', b'plan')\n"
        ),
    )
    monkeypatch.setattr(build_core, "_select_backend", lambda _b: None)
    monkeypatch.setattr(
        "tensorrt_model_connect.provenance.collect",
        lambda req: {"family": req.family, "task": req.task, "backend": req.backend},
    )

    monkeypatch.chdir(caller_dir)
    build_core.build(
        BuildRequest(
            model_dir=Path("ckpt"),
            output_path=Path("out.bundle"),
            precision="fp32",
            family="private_forecast",
            task="series_to_point_forecast",
        ),
        family_dir=chdir_family,
    )
    assert (caller_dir / "out.bundle").is_file()
    assert decoy_bundle.read_bytes() == b"decoy-do-not-touch"
    (caller_dir / "out.bundle").unlink()

    monkeypatch.chdir(caller_dir)
    rc = build_cli.main(["build", "ckpt", "--family-dir", str(chdir_family), "-o", "out.bundle"])
    assert rc == 0
    assert (caller_dir / "out.bundle").is_file()
    assert decoy_bundle.read_bytes() == b"decoy-do-not-touch"
    assert model_dir.is_dir()

    real_parent = tmp_path / "real_target"
    real_sub = real_parent / "sub"
    real_sub.mkdir(parents=True)
    real_model = make_external_model(real_parent, "real_ckpt")
    (real_model / "marker.txt").write_text("real", encoding="utf-8")
    decoy_model = make_external_model(caller_dir, "real_ckpt")
    (decoy_model / "marker.txt").write_text("decoy", encoding="utf-8")
    (caller_dir / "link").symlink_to(real_sub)
    caller_sentinel = caller_dir / "real_out.bundle"
    caller_sentinel.write_bytes(b"caller-must-not-be-overwritten")

    marker_family = make_external_family(
        tmp_path / "ext_marker",
        support_code=(
            "import os\n"
            "from tensorrt_model_connect import FamilySupport\n"
            f"os.chdir({str(decoy_dir)!r})\n"
            "def describe(metadata):\n"
            "    return FamilySupport(('series_to_point_forecast',), 'series_to_point_forecast', 'fp32')\n"
        ),
        model_code=(
            "import os\n"
            "def build(request, writer):\n"
            f"    os.chdir({str(decoy_dir)!r})\n"
            "    marker = (request.model_dir / 'marker.txt').read_text(encoding='utf-8')\n"
            "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
            "    writer.add_bytes('marker', marker.encode('utf-8'))\n"
        ),
    )

    monkeypatch.chdir(caller_dir)
    build_core.build(
        BuildRequest(
            model_dir=Path("link/../real_ckpt"),
            output_path=Path("link/../real_out.bundle"),
            precision="fp32",
            family="private_forecast",
            task="series_to_point_forecast",
        ),
        family_dir=marker_family,
    )
    assert (real_parent / "real_out.bundle").is_file()
    assert b"real" in (real_parent / "real_out.bundle").read_bytes()
    assert b"decoy" not in (real_parent / "real_out.bundle").read_bytes()
    assert caller_sentinel.read_bytes() == b"caller-must-not-be-overwritten"
    (real_parent / "real_out.bundle").unlink()

    monkeypatch.chdir(caller_dir)
    rc = build_cli.main(
        [
            "build",
            "link/../real_ckpt",
            "--family-dir",
            str(marker_family),
            "-o",
            "link/../real_out.bundle",
        ]
    )
    assert rc == 0
    assert (real_parent / "real_out.bundle").is_file()
    assert b"real" in (real_parent / "real_out.bundle").read_bytes()
    assert b"decoy" not in (real_parent / "real_out.bundle").read_bytes()
    assert caller_sentinel.read_bytes() == b"caller-must-not-be-overwritten"
