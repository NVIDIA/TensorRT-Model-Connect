# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start and stop the candidate/reference HTTP servers (trtmc-perf-serve, later trtmc-server)."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from . import cancel
from .config import Environment


class ServiceError(RuntimeError):
    pass


class GpuStateError(BaseException):
    """The GPU is left in a state that no measurement may follow (an MPS daemon that would not stop). A
    BaseException, so no phase, precision fallback, or per-model handler swallows it: the run stops."""


# Copy i > 0 of a backend listens on <its port> + offset + i: the two backends' copies never share a port (both
# sides' copies run at once with acc_overlap), for up to MAX_COPIES copies a side.
REPLICA_PORT_OFFSETS = {"trtmc": 20, "reference": 50}
MAX_COPIES = 16
REPLICA_HEADROOM_MIB = 24 * 1024  # GPU memory left free next to the replicas
REPLICA_GROWTH = 1.5  # a replica's peak over its memory once loaded (activations, KV cache)


def _serve_env(environment: Environment) -> dict[str, str]:
    repo = environment.path("repo")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": f"{repo}/apps/perf_serving:{repo}/apps/benchmark:{repo}/core/builder:{repo}"}
    if environment.values.get("hf_hub_cache"):  # the cache that checkpoint retention manages
        env["HF_HUB_CACHE"] = str(environment["hf_hub_cache"])
        # Remote-code modules are generated Python, separate from immutable checkpoint snapshots.
        env.setdefault("HF_MODULES_CACHE", str(Path(environment["hf_hub_cache"]).parent / "hf-modules"))
    # The machine's own additions, for example the cuDNN a Jetson Thor's serving interpreter must load.
    env.update({key: str(value) for key, value in (environment.values.get("serve_env") or {}).items()})
    return env


def build_env(environment: Environment) -> dict[str, str]:
    """Environment of bundle builds and checkpoint downloads (online, plus the environment's build_env). The
    runtime's build directory leads CMAKE_PREFIX_PATH: a family build that loads its own native library (BLIP's
    FP32 kernels) finds the one the worker serves with, since the source-tree build installs no native package."""
    env = {**_serve_env(environment), **{key: str(value) for key, value in
                                         (environment.values.get("build_env") or {}).items()}}
    env.pop("HF_HUB_OFFLINE", None)
    if environment.values.get("runtime_root"):
        prefixes = [str(environment["runtime_root"]), *env.get("CMAKE_PREFIX_PATH", "").split(os.pathsep)]
        env["CMAKE_PREFIX_PATH"] = os.pathsep.join(dict.fromkeys(prefix for prefix in prefixes if prefix))
    return env


@contextmanager
def gpu_exclusive(environment: Environment) -> Iterator[None]:
    """Hold the host's GPU lock (``gpu_lock`` in the environment): bundle builds and timing phases take it,
    so no measurement overlaps a build on the same GPU. Acc phases run without it."""
    path = environment.values.get("gpu_lock")
    if not path:
        yield
        return
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _required_prepared_paths(model: Mapping[str, Any]) -> list[str]:
    """Relative paths inside a model's reference environment that must exist for reuse/preflight/build.

    Directory requirements end with ``/``; all other entries must be regular files (or symlinks to files).
    """
    paths: list[str] = []
    candidate = model.get("candidate") or {}
    reference = model.get("reference") or {}
    cand_dir = candidate.get("model_directory")
    if isinstance(cand_dir, str) and cand_dir:
        paths.append(cand_dir.rstrip("/") + "/")
        for rel in candidate.get("required_files") or ():
            if isinstance(rel, str) and rel:
                paths.append(str(Path(cand_dir) / rel))
    ref_dir = reference.get("model_directory")
    if isinstance(ref_dir, str) and ref_dir:
        paths.append(ref_dir.rstrip("/") + "/")
        for rel in reference.get("required_files") or ():
            if isinstance(rel, str) and rel:
                paths.append(str(Path(ref_dir) / rel))
    for rel in reference.get("prepare_outputs") or ():
        if isinstance(rel, str) and rel:
            paths.append(rel)
    options = reference.get("options") or {}
    if isinstance(options, Mapping):
        for val in options.values():
            if isinstance(val, str) and val.startswith("trtmc-reference/"):
                paths.append(val)
    seen: list[str] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def _reference_env_command(environment: Environment, model: Mapping[str, Any], *, check_only: bool = False) -> list[str]:
    reference = model.get("reference") or {}
    command = [str(environment["serve_python"]), "-m", "trtmc_perf_serving", "reference-env",
               "--root", str(environment.path("reference_env_root"))]
    if reference.get("requirements"):
        command += ["--requirements", str(environment.path("repo") / reference["requirements"])]
    if reference.get("build_isolation") is False:
        command.append("--no-build-isolation")
    if reference.get("prepare"):
        command += ["--prepare", str(environment.path("repo") / reference["prepare"])]
    for path in reference.get("prepare_inputs") or ():  # what the preparation reads besides itself
        command += ["--prepare-input", str(environment.path("repo") / path)]
    for rel in _required_prepared_paths(model):
        command += ["--require-path", rel]
    if check_only:
        command.append("--check-only")
    return command


def cached_reference_python(environment: Environment, model: Mapping[str, Any]) -> str | None:
    """Return an existing validated cached reference interpreter without creating or modifying anything."""
    reference = model.get("reference") or {}
    if not reference.get("requirements") and not reference.get("prepare"):
        serve = str(environment.values.get("serve_python") or "")
        return serve if serve and Path(serve).is_file() else None
    if not environment.values.get("reference_env_root") or not environment.values.get("serve_python"):
        return None
    if not environment.values.get("repo"):
        return None
    ref_root = environment.path("reference_env_root")
    if not ref_root.is_dir():
        return None
    completed = subprocess.run(
        _reference_env_command(environment, model, check_only=True),
        capture_output=True, text=True, env=build_env(environment),
        cwd=environment.path("repo"), timeout=300,
    )
    if completed.returncode != 0:
        return None
    lines = completed.stdout.strip().splitlines()
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except ValueError:
        return None
    py = parsed.get("python") if isinstance(parsed, dict) else None
    return str(py) if isinstance(py, str) and py else None


def reference_python(environment: Environment, model: Mapping[str, Any]) -> str:
    """The native reference's interpreter: the serving one, or an environment that layers the model's
    ``reference.requirements`` (a file relative to the repository) on it, created once and cached."""
    reference = model.get("reference") or {}
    if not reference.get("requirements") and not reference.get("prepare"):
        return str(environment["serve_python"])
    command = _reference_env_command(environment, model, check_only=False)
    completed = subprocess.run(command, capture_output=True, text=True, env=build_env(environment),
                               cwd=environment.path("repo"), timeout=10800)
    if completed.returncode != 0:
        raise ServiceError(f"reference environment for {model['catalog_profile']} failed: {completed.stderr[-800:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])["python"]


def platform_fingerprint(environment: Environment, python: str | None = None) -> dict[str, Any]:
    """Fingerprint of a serving environment (GPU architecture, framework and CUDA versions)."""
    completed = subprocess.run([python or str(environment["serve_python"]), "-m", "trtmc_perf_serving", "platform"],
                               capture_output=True, text=True, env=_serve_env(environment),
                               cwd=environment.path("repo"), check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def platform_id(fingerprint: Mapping[str, Any]) -> str:
    """Readable, stable platform name: GPU architecture plus a hash of the whole fingerprint."""
    from .suites import canonical, sha256_text

    return f"{fingerprint.get('gpu_arch', 'unknown')}-{sha256_text(canonical(dict(fingerprint)))[:10]}"


@contextmanager
def serving(environment: Environment, model: dict[str, Any], backend: str, out: Path, *,
            mode: str = "eager", precision: str | None = None, deterministic: bool = False,
            isolate_requests: bool = False, python: str | None = None, keep_artifacts: bool = False, memory_probe: bool = False,
            port: int | None = None, extra_env: Mapping[str, str] | None = None,
            service: str = "perf-serving", model_name: str = "trtmc",
            compile_fallback: str | None = None) -> Iterator[dict[str, Any]]:
    """Run one server for the model; yields its URL and /v1/serving/info.

    backend: ``trtmc`` (candidate) or ``reference`` (generic HF adapters, run in ``python``: the model's
    reference environment). A ``compile`` mode reference that stopped serving (torch.compile failed on some
    request) fails the work it served when that work ends. ``compile_fallback``: why this eager server replaces a
    compile one (recorded with its evidence).
    """
    if service == "trtmc-server":
        if backend != "trtmc" or isolate_requests or memory_probe or keep_artifacts:
            raise ServiceError("trtmc-server supports persistent text candidate profiling only")
        settings = {"bundle": str(environment.path("bundle_root") / model["candidate"]["bundle"]),
                    "model_name": model_name, "binary": str(environment["server_binary"]),
                    "runtime_root": str(environment["runtime_root"]),
                    "port": port or int(environment["ports"]["candidate"])}
        with text_serving(environment, settings, out, extra_env=extra_env) as running:
            yield running
        return
    if service != "perf-serving":
        raise ServiceError(f"unknown serving service: {service}")
    repo = environment.path("repo")
    port = port or int(environment["ports"]["candidate" if backend == "trtmc" else "reference"])
    out.mkdir(parents=True, exist_ok=True)
    command = [python or str(environment["serve_python"]), "-m", "trtmc_perf_serving", "serve",
               "--manifest-root", str(repo / "families"), "--profile", model["catalog_profile"],
               "--backend", backend, "--port", str(port), "--full-observations",
               "--records", str(out / "records.jsonl"), "--scratch", str(out / "scratch")]
    if operation := model.get("operation"):
        command += ["--operation", operation]
    reference = model["reference"]
    if reference.get("latent_adapter"):
        command += ["--latent-replay-adapter", str(repo / reference["latent_adapter"])]
    if model["candidate"].get("revision"):  # the pinned checkpoint (tokenizer, latent replay, reference)
        command += ["--revision", str(model["candidate"]["revision"])]
    if backend == "trtmc":
        command += ["--bundle", str(environment.path("bundle_root") / model["candidate"]["bundle"]),
                    "--runtime-root", str(environment["runtime_root"]), "--worker", str(environment["worker"])]
        if isolate_requests:
            command.append("--isolate-requests")
    else:
        command += ["--mode", mode, "--precision", precision or reference.get("precision", "fp32")]
        if reference.get("trust_remote_code"):
            command.append("--trust-remote-code")
        if deterministic:
            command.append("--deterministic")
        if reference.get("model_directory"):  # written into the reference environment by reference.prepare
            if not python:
                raise ServiceError("a reference model_directory needs the model's reference environment")
            command += ["--reference-model", str((Path(python).parent.parent / reference["model_directory"]).resolve())]
        elif reference.get("model"):
            command += ["--reference-model", reference["model"]]
        if reference.get("revision") and not reference.get("model_directory"):  # a local directory has none
            command += ["--reference-revision", str(reference["revision"])]
        if reference.get("options"):
            command += ["--reference-options", json.dumps(reference["options"])]
        if reference.get("adapter"):  # the family's own native pipeline
            command += ["--reference-adapter", str(repo / reference["adapter"])]
    if environment.media_root() is not None:  # requests name their media by digest
        command += ["--media-root", str(environment.media_root())]
    if keep_artifacts:  # checks that read output artifacts (audio, images) after the run
        command.append("--keep-artifacts")
    if memory_probe:  # peak GPU memory per call; only meaningful while this server is alone on the GPU
        command.append("--memory-probe")
    env = _serve_env(environment)
    if backend != "trtmc" and not reference.get("offline"):
        # References may fetch what their checkpoint does not carry (pipeline parts, remote code); one whose
        # gated repository refuses even the checks for optional files declares ``reference.offline``.
        env.pop("HF_HUB_OFFLINE", None)
    env.update(extra_env or {})
    (out / "command.json").write_text(json.dumps(command))
    if not _port_free(port):  # another server there would answer for this one
        raise ServiceError(f"port {port} is in use")
    process = subprocess.Popen(command, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT,
                               env=env, cwd=repo, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    try:
        info = _wait_ready(process, url, out)
        if info.get("backend") != backend:
            raise ServiceError(f"port {port} answered as {info.get('backend')!r}, not this {backend} server")
        if backend == "trtmc":  # which TensorRT and CUDA libraries the loaded bundle actually runs on
            (out / LOADED_LIBRARIES).write_text(json.dumps(loaded_libraries(process.pid), indent=2) + "\n")
        from .execution import service as execution_service

        identity = {**info, "side": "candidate" if backend == "trtmc" else "reference", "mode": mode,
                    "precision": model["candidate"]["precision"] if backend == "trtmc" else
                    info.get("precision", precision or reference.get("precision", "fp32")),
                    **({"compile_fallback": compile_fallback} if compile_fallback else {})}
        with execution_service(identity):
            yield {"url": url, "info": info, "records": out / "records.jsonl"}
        if backend != "trtmc" and mode == "compile" and (reason := _stopped_serving(url)):
            raise ServiceError(f"the torch.compile reference stopped serving: {reason}")
    finally:
        try:  # the record never keeps a server from stopping
            (out / MEMORY_NODES).write_text(json.dumps(memory_nodes(process.pid), indent=2) + "\n")
        finally:
            _stop(process)


LOADED_LIBRARIES = "loaded-libraries.json"
MEMORY_NODES = "memory-nodes.json"


def memory_nodes(group: int) -> dict[str, dict[str, float]]:
    """Where a server's process group holds its memory, per NUMA node, and each node's free GiB, read before it
    stops: the resident GiB of its anonymous mappings (heap, stacks) and of its file mappings (a file mapping's
    copy-on-write pages count with it; numa_maps does not split a mapping's nodes by kind). Where GPU memory is a
    NUMA node of its own (GB300), CPU memory placed there is slower for the CPU: a diagnostic of timing
    differences between server instances."""
    held: dict[str, dict[str, float]] = {"anonymous_mappings_gib": {}, "file_mappings_gib": {}, "node_free_gib": {}}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat.read_text().rsplit(") ", 1)[1].split()[2]) != group:
                continue
            lines = (stat.parent / "numa_maps").read_text().splitlines()
        except (OSError, IndexError, ValueError):
            continue
        for line in lines:
            fields = line.split()
            page = next((int(field[18:]) * 1024 for field in fields if field.startswith("kernelpagesize_kB=")), 4096)
            kind = held["file_mappings_gib" if " file=" in line else "anonymous_mappings_gib"]
            for field in fields:
                node, _, pages = field.partition("=")
                if node[:1] == "N" and node[1:].isdigit() and pages.isdigit():
                    kind[node] = kind.get(node, 0.0) + int(pages) * page / 2**30
    for meminfo in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/meminfo")):
        try:
            free = next(line.split()[3] for line in meminfo.read_text().splitlines() if "MemFree:" in line)
            held["node_free_gib"][f"N{meminfo.parent.name[4:]}"] = int(free) / 2**20
        except (OSError, StopIteration, IndexError, ValueError):
            continue
    return {kind: {node: round(value, 3) for node, value in nodes.items()} for kind, nodes in held.items()}
LIBRARY_NAMES = ("libnvinfer", "libnvonnxparser", "libcudart", "libcublas", "libcudnn")


def server_processes(group: int) -> set[int]:
    """Include native workers that created their own process group."""
    entries = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(") ", 1)[1].split()
            entries[int(stat.parent.name)] = (int(fields[1]), int(fields[2]))
        except (OSError, IndexError, ValueError):
            continue
    found = {pid for pid, (_, pgrp) in entries.items() if pgrp == group} | {group}
    while True:
        children = {pid for pid, (parent, _) in entries.items() if parent in found}
        if children <= found:
            return found
        found.update(children)


def loaded_libraries(group: int, names: tuple[str, ...] = LIBRARY_NAMES) -> list[str]:
    """The TensorRT and CUDA shared libraries mapped by the processes of a server's process group (its worker
    loads TensorRT at run time, from wherever the library path resolves it)."""
    found: set[str] = set()
    processes = server_processes(group)
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat.parent.name) not in processes:
                continue
            maps = (stat.parent / "maps").read_text()
        except (OSError, IndexError, ValueError):
            continue
        found.update(line.split()[-1] for line in maps.splitlines()
                     if "/" in line and any(name in line.rsplit("/", 1)[-1] for name in names))
    return sorted(found)


GPU_FIELDS = ("uuid", "name", "driver_version", "clocks.max.sm", "clocks.max.mem", "power.limit", "persistence_mode",
              "compute_mode")


def gpu_identity(environment: Environment) -> dict[str, Any]:
    """Where a result was measured: the host and the GPU (UUID, driver, clocks, power limit, persistence and
    compute mode); fields that cannot be read are absent. The libraries TRTMC ran on are ``loaded_libraries``."""
    identity: dict[str, Any] = {"hostname": socket.gethostname()}
    selector = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    try:
        line = subprocess.run(["nvidia-smi", *(["-i", selector] if selector else []), f"--query-gpu={','.join(GPU_FIELDS)}",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60,
                              check=True).stdout.splitlines()[0]
        identity["gpu"] = dict(zip(GPU_FIELDS, (value.strip() for value in line.split(","))))
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return identity


def _port_free(port: int) -> bool:
    import socket as sockets

    with sockets.socket(sockets.AF_INET, sockets.SOCK_STREAM) as probe:
        probe.setsockopt(sockets.SOL_SOCKET, sockets.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def gpu_memory_mib() -> tuple[int, int] | None:
    """(used, total) MiB of the first visible GPU, or None without nvidia-smi."""
    try:
        line = cancel.output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             60).splitlines()[0]
        used, total = (int(value) for value in line.split(","))
        return used, total
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def replicas_that_fit(before: tuple[int, int] | None, after: tuple[int, int] | None, wanted: int,
                      reserve_mib: int = 0) -> int:
    """How many copies of a server fit: ``after`` (one copy loaded) - ``before`` is one copy's memory;
    each needs REPLICA_GROWTH times that at its peak, with REPLICA_HEADROOM_MIB and ``reserve_mib`` left free."""
    if wanted <= 1 or before is None or after is None:
        return 1
    one = max(after[0] - before[0], 1)
    room = after[1] - before[0] - REPLICA_HEADROOM_MIB - reserve_mib
    return max(1, min(wanted, int(room // (one * REPLICA_GROWTH))))


def copy_port(environment: Environment, backend: str, index: int) -> int:
    """Copy ``index`` of a backend's server: its configured port, then <port> + offset + index (disjoint)."""
    base = int(environment["ports"]["candidate" if backend == "trtmc" else "reference"])
    return base if index == 0 else base + REPLICA_PORT_OFFSETS[backend] + index


MPS_CONTROL = re.compile(r"Control (\d+)\] Starting control daemon")
MPS_SERVER = re.compile(r"Starting new server (\d+)")
MPS_START_S, MPS_QUIT_S, MPS_EXIT_S = 30, 120, 60  # the daemon's log line; its quit; its processes' exit


def _alive(pid: int) -> bool:
    """A process that still runs (a zombie has exited: only its parent has not collected it)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


MPS_PROGRAMS = ("nvidia-cuda-mps-control", "nvidia-cuda-mps-server")


def _ours(pid: int, pipe: str) -> bool:
    """A process of this run's daemon: an MPS program whose environment names this run's private pipe directory
    (a logged pid that the system reused, or a log naming another process, is never signalled)."""
    try:
        program = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode(errors="replace")
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False
    return os.path.basename(program) in MPS_PROGRAMS and f"CUDA_MPS_PIPE_DIRECTORY={pipe}".encode() in environ


def _mps_pids(directory: Path) -> list[int]:
    """The daemon's control and server processes, as its log names them ([] before it logged)."""
    try:
        text = (directory / "log" / "control.log").read_text(errors="replace")
    except OSError:
        return []
    return [int(pid) for pattern in (MPS_CONTROL, MPS_SERVER) for pid in pattern.findall(text)]


def _mps_devices(env: Mapping[str, str]) -> str | None:
    """CUDA_VISIBLE_DEVICES as GPU UUIDs (MPS renumbers its clients' devices), None when unset. Raises
    ServiceError for ordinals that do not name one GPU unambiguously (several GPUs not in PCI bus order)."""
    entries = [entry.strip() for entry in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if entry.strip()]
    if not entries or all(entry.startswith(("GPU-", "MIG-")) for entry in entries):
        return ",".join(entries) or None
    try:
        lines = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=60, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        raise ServiceError(f"GPU UUIDs unavailable: {error}") from error
    uuids = dict(tuple(part.strip() for part in line.split(",", 1)) for line in lines if "," in line)
    if len(uuids) > 1 and env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ServiceError("CUDA ordinals in CUDA_VISIBLE_DEVICES are ambiguous without CUDA_DEVICE_ORDER=PCI_BUS_ID")
    try:
        return ",".join(entry if entry.startswith(("GPU-", "MIG-")) else uuids[entry] for entry in entries)
    except KeyError as error:
        raise ServiceError(f"no GPU {error} for CUDA_VISIBLE_DEVICES") from error


def _mps_stop(env: Mapping[str, str], directory: Path) -> None:
    """Quit the daemon and make sure its processes exited (signalled if they outlive the quit; only processes that
    ``_ours`` confirms); raises GpuStateError when one still runs, so nothing follows on this GPU. Nothing to do
    when no daemon logged."""
    pids = _mps_pids(directory)
    if not pids:
        return
    pipe = str(env["CUDA_MPS_PIPE_DIRECTORY"])
    running = lambda candidates: [pid for pid in candidates if _alive(pid) and _ours(pid, pipe)]  # noqa: E731
    try:
        completed = subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=dict(env),
                                   capture_output=True, timeout=MPS_QUIT_S)
        note = f"quit exited {completed.returncode}"
    except (OSError, subprocess.SubprocessError) as error:
        note = f"quit failed: {type(error).__name__}"
    for sig, wait_s in ((None, MPS_EXIT_S), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        living = running(pids)
        for pid in living if sig else []:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + wait_s
        while living and time.time() < deadline:
            time.sleep(1)
            living = running(living)
        if not living:
            return
    raise GpuStateError(f"MPS processes {living} still run after the daemon's quit ({note})")


@contextmanager
def mps(environment: Environment, directory: Path) -> Iterator[dict[str, str]]:
    """With ``acc_mps`` (environment), a CUDA MPS daemon of its own (private pipe directory): the processes given
    the yielded variables share the GPU's SMs concurrently instead of time-slicing it; others are unaffected.
    The daemon and its clients name the GPU by UUID. Yields {} without it or when the daemon does not start (the
    copies then time-slice, still correct); a daemon that started is stopped and its exit verified either way."""
    if not environment.values.get("acc_mps"):
        yield {}
        return
    # A directory of this attempt's own (a retry gets the next one): its log names only this daemon's processes.
    directory = next(path for path in (directory, *(directory.with_name(f"{directory.name}-{n}") for n in range(2, 100)))
                     if not path.exists())
    variables = {"CUDA_MPS_PIPE_DIRECTORY": str(directory / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(directory / "log")}
    for path in variables.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    env = {**_serve_env(environment), **variables}
    try:
        devices = _mps_devices(env)
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = variables["CUDA_VISIBLE_DEVICES"] = devices
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True, capture_output=True, timeout=60)
        deadline = time.time() + MPS_START_S
        while not _mps_pids(directory) and time.time() < deadline:
            time.sleep(0.5)
        if not _mps_pids(directory):
            raise ServiceError("the MPS daemon did not log its start")
    except (OSError, subprocess.SubprocessError, ServiceError) as error:
        (directory / "mps-unavailable.txt").write_text(f"{type(error).__name__}: {error}\n")
        _mps_stop(env, directory)
        yield {}
        return
    try:
        yield variables
    finally:  # after the clients stopped (the caller's servers exit first)
        _mps_stop(env, directory)


@contextmanager
def serving_replicas(environment: Environment, model: dict[str, Any], backend: str, out: Path, *, count: int,
                     mps_env: Mapping[str, str] | None = None, reserve_mib: int = 0,
                     **options: Any) -> Iterator[dict[str, Any]]:
    """Up to ``count`` copies of one server on the GPU, as many as its free memory holds (the first copy
    measures what one needs; the others then start together); yields the first copy's service with ``urls`` of
    all and ``replicas``. Each copy still serves one request at a time; clients spread their requests over
    ``urls`` and ``footprint_mib`` (one copy's memory, when measured). ``mps_env``: an MPS daemon's variables the
    caller already runs (both sides' copies at once), instead of a daemon of their own; ``reserve_mib``: memory
    held back for the other side's growth while it runs."""
    count = min(count, MAX_COPIES)
    before = gpu_memory_mib()  # one copy's footprint, also when it is the only one (the other side reserves for it)
    with ExitStack() as stack:
        if mps_env is not None:
            shared = dict(mps_env)
        else:
            shared = stack.enter_context(mps(environment, out.parent / f"{out.name}-mps")) if count > 1 else {}
        first = stack.enter_context(serving(environment, model, backend, out, extra_env=shared, **options))
        urls = [first["url"]]
        # The other copies start together (sized above for their peak); each one that starts serves.
        after = gpu_memory_mib() if before else None
        copies = [serving(environment, model, backend, out.parent / f"{out.name}-replica{index}",
                          port=copy_port(environment, backend, index), extra_env=shared, **options)
                  for index in range(1, replicas_that_fit(before, after, count, reserve_mib))]
        if copies:
            failure: BaseException | None = None
            with ThreadPoolExecutor(max_workers=len(copies)) as pool:
                started = [pool.submit(copy.__enter__) for copy in copies]
                cancelled_here = False
                while True:  # every start finishes before any outcome is read; an interrupt is raised afterwards
                    try:
                        wait(started)
                        break
                    except BaseException as error:  # noqa: BLE001 - interrupted while waiting: wait on
                        failure = failure or error
                        if not cancel.EVENT.is_set():  # the starts still under way give up instead of finishing
                            cancel.EVENT.set()
                            cancelled_here = True
                if cancelled_here and isinstance(failure, Exception):  # an interrupt keeps it set: teardown is short
                    cancel.EVENT.clear()
                # All done; registered before the pool shuts down: every copy that started stops with the rest.
                for copy, future in zip(copies, started):
                    error = future.exception()
                    if error is None:
                        stack.push(copy)
                        urls.append(future.result()["url"])
                    elif not isinstance(error, ServiceError):  # a copy that did not start leaves the others serving
                        failure = failure or error
            if failure is not None:
                raise failure
        yield {**first, "urls": urls, "replicas": len(urls), "mps": bool(shared),
               "footprint_mib": max(after[0] - before[0], 0) if before and after else None}


def _stopped_serving(url: str) -> str | None:
    """Why a running server answers ``/health/ready`` unavailable (its backend stopped serving), or None."""
    try:
        urllib.request.urlopen(f"{url}/health/ready", timeout=30)
        return None
    except urllib.error.HTTPError as error:
        if error.code != 503:
            return None
        try:
            return str(json.loads(error.read() or b"{}").get("reason") or "unavailable")
        except ValueError:
            return "unavailable"
    except OSError as error:  # no longer answering at all
        return f"{type(error).__name__}: {error}"


def _wait_ready(process: subprocess.Popen, url: str, out: Path, timeout_s: float = 1800) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        cancel.check()
        if process.poll() is not None:
            raise ServiceError(f"server exited {process.returncode}: {(out / 'server.log').read_text()[-600:]}")
        try:
            urllib.request.urlopen(f"{url}/health/ready", timeout=2)
            return json.loads(urllib.request.urlopen(f"{url}/v1/serving/info", timeout=5).read())
        except OSError:
            time.sleep(2)
    raise ServiceError("server did not become ready")


STOP_S, CANCELLED_STOP_S = 120, 10  # a server's grace to stop; shorter once the run is cancelled


def _stop(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(CANCELLED_STOP_S if cancel.EVENT.is_set() else STOP_S)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def text_serving(environment: Environment, settings: Mapping[str, Any], out: Path, *,
                 extra_env: Mapping[str, str] | None = None) -> Iterator[dict[str, Any]]:
    """Launch Vivian's server and verify its health and registered API model."""
    repo = environment.path("repo")
    out.mkdir(parents=True, exist_ok=True)
    port = int(settings.get("port", 8000))
    if not _port_free(port):
        raise ServiceError(f"port {port} is in use")
    command = [str(environment["serve_python"]), "-m", "trtmc_server", str(settings["bundle"]),
               "--model-name", str(settings["model_name"]), "--worker-binary", str(settings["binary"]),
               "--port", str(port), "--replicas", str(settings.get("replicas", 1)),
               "--records", str(out / "records.jsonl"),
               "--startup-timeout", str(settings.get("startup_timeout", 120)),
               "--request-timeout", str(settings.get("request_timeout", 120))]
    if settings.get("runtime_root"):
        command += ["--runtime-root", str(settings["runtime_root"])]
    if settings.get("cuda_graphs"):
        command.append("--cuda-graphs")
    if settings.get("max_body_bytes") is not None:
        command += ["--max-body-bytes", str(settings["max_body_bytes"])]
    env = {**_serve_env(environment), **dict(extra_env or {})}
    env["PYTHONPATH"] = f"{repo}/apps/server/python:" + env["PYTHONPATH"]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    url = f"http://127.0.0.1:{port}"
    with (out / "server.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   cwd=repo, start_new_session=True)
        try:
            info = _wait_text_ready(process, url, str(settings["model_name"]),
                                    float(settings.get("startup_timeout", 120)))
            (out / "models.json").write_text(json.dumps(info, indent=2) + "\n")
            (out / LOADED_LIBRARIES).write_text(json.dumps(loaded_libraries(process.pid,
                (*LIBRARY_NAMES, "libtrtmc")), indent=2) + "\n")
            yield {"url": url, "info": info, "records": out / "records.jsonl"}
        finally:
            _stop(process)


def _wait_text_ready(process: subprocess.Popen, url: str, model_name: str,
                     timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cancel.check()
        if process.poll() is not None:
            raise ServiceError(f"text server exited {process.returncode} before readiness")
        try:
            with urllib.request.urlopen(f"{url}/health/ready", timeout=2) as response:
                health = json.load(response)
            if health.get("status") != "ready":
                raise ServiceError("text server returned an invalid readiness record")
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as response:
                models = json.load(response)
            match = [item for item in models.get("data", []) if item.get("id") == model_name]
            if len(match) != 1:
                raise ServiceError(f"text server did not register model {model_name!r}")
            return match[0]
        except OSError:
            time.sleep(0.2)
    raise ServiceError("text server did not become ready")
