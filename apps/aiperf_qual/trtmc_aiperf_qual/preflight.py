# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-flight checks of an environment file on its machine (``doctor --environment``)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping

from .config import Environment

# key -> kind: existing directory, executable file, or a directory created on first use.
PATHS = {"repo": "dir", "data_root": "dir", "runtime_root": "dir", "worker": "exe", "serve_python": "exe",
         "aiperf": "exe", "bundle_root": "created", "hf_datasets_cache": "created",
         "reference_env_root": "created"}
# The TRTMC runtime (torch, transformers) and apps/perf_serving/requirements.txt: timm and diffusers serve the generic
# timm/ classifier and image-generation references, which run without a family environment.
SERVE_PACKAGES = ("torch", "transformers", "accelerate", "fastapi", "uvicorn", "multipart", "soundfile", "PIL", "numpy",
                  "timm", "diffusers")
# Imports each package named on its command line (an installed package can still fail to import: a missing or
# mismatched dependency) and prints, as its last line, the JSON list of those that fail, each with its error.
IMPORT_PROBE = """\
import importlib, json, sys
failed = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as error:  # an ImportError, or the OSError of a missing shared library
        failed.append(f"{name} ({type(error).__name__}: {error})"[:300])
print(json.dumps(failed))
"""
# One cuDNN convolution: an interpreter that mixes cuDNN versions imports fine but fails here, as would every
# native reference with a convolution (vision, audio).
CONVOLUTION_PROBE = ("import torch; torch.nn.functional.conv2d(torch.ones(1, 3, 8, 8, device='cuda'), "
                     "torch.ones(4, 3, 3, 3, device='cuda')); print(torch.backends.cudnn.version())")


def _value(values: Mapping[str, Any], key: str) -> Any:
    for part in key.split("."):
        if not isinstance(values, Mapping) or part not in values:
            return None
        values = values[part]
    return values


def _writable_parent(path: Path) -> bool:
    parent = next((item for item in [path, *path.parents] if item.exists()), None)
    return parent is not None and os.access(parent, os.W_OK)


def check_paths(environment: Environment) -> dict[str, str]:
    checks = {}
    for key, kind in PATHS.items():
        value = _value(environment.values, key)
        if value is None:
            checks[key] = "missing key"
            continue
        path = Path(str(value))
        if kind == "exe":
            checks[key] = "ok" if path.is_file() and os.access(path, os.X_OK) else f"missing executable {path}"
        elif path.is_dir():
            checks[key] = "ok"
        elif kind == "created" and _writable_parent(path):
            checks[key] = "ok (created on first use)"
        else:
            checks[key] = f"missing directory {path}"
    return checks


def missing_serve_packages(environment: Environment) -> list[str] | str:
    """The serving packages serve_python cannot import, each with its error ([] when it imports them all), or why
    the probe itself failed (never empty, so a caller cannot read a failed probe as success)."""
    from .services import _serve_env

    completed = subprocess.run([str(environment["serve_python"]), "-c", IMPORT_PROBE, *SERVE_PACKAGES],
                               capture_output=True, text=True, env=_serve_env(environment), timeout=300)
    lines = completed.stdout.strip().splitlines()
    try:
        missing = json.loads(lines[-1]) if completed.returncode == 0 and lines else None
    except ValueError:
        missing = None
    if isinstance(missing, list):
        return missing
    return completed.stderr.strip()[-300:] or f"the import probe failed (exit status {completed.returncode})"


def check_serving(environment: Environment) -> dict[str, str]:
    """Import the serving packages in serve_python, read its GPU fingerprint, and run one cuDNN convolution."""
    from .services import _serve_env

    python = str(environment["serve_python"])
    missing = missing_serve_packages(environment)
    checks = {"serve_packages": "ok" if missing == [] else f"missing {missing}"}
    completed = subprocess.run([python, "-m", "trtmc_perf_serving", "platform"], capture_output=True, text=True,
                               env=_serve_env(environment), cwd=environment.path("repo"), timeout=300)
    if completed.returncode == 0:
        fingerprint = json.loads(completed.stdout.strip().splitlines()[-1])["fingerprint"]
        checks["gpu"] = f"ok ({fingerprint.get('gpu_arch')}, torch {fingerprint.get('packages', {}).get('torch')})"
    else:
        checks["gpu"] = f"unavailable: {completed.stderr.strip()[-300:]}"
        return checks
    completed = subprocess.run([python, "-c", CONVOLUTION_PROBE], capture_output=True, text=True,
                               env=_serve_env(environment), timeout=300)
    checks["cudnn"] = (f"ok (cuDNN {(completed.stdout.split() or ['?'])[-1]})" if completed.returncode == 0 else
                       "convolution failed (Jetson Thor: serve_env in config/environments/example.yaml): "
                       + completed.stderr.strip()[-300:])
    return checks


def problems(checks: Mapping[str, str]) -> list[str]:
    return [key for key, value in checks.items() if not value.startswith("ok")]


# Subprocess probe executed inside the model's ACTUAL reference environment (or serve_python when the model
# declares no family reference env). Never runs in the orchestrator interpreter, whose transformers version
# may diverge from the serving/reference interpreter.
MODEL_COMPAT_PROBE = """\
import importlib.util, json, os, sys
from pathlib import Path

payload = json.loads(sys.argv[1])
result = {"status": "pass", "checks": {}, "errors": []}

def _fail(name, error):
    msg = f"{type(error).__name__}: {error}"[:400]
    result["checks"][name] = f"fail: {msg}"
    result["errors"].append(f"{name}: {msg}")
    result["status"] = "fail"

def _load_file_module(label, file_path):
    p = Path(file_path)
    if not p.is_file():
        _fail(label, FileNotFoundError(f"missing {p}"))
        return
    try:
        mod_name = f"_trtmc_preflight_{label}"
        spec = importlib.util.spec_from_file_location(mod_name, p)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot build module spec for {p}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        result["checks"][label] = "ok"
    except Exception as error:
        _fail(label, error)

def _load_adapter_class(file_path):
    p = Path(file_path).resolve()
    if not p.is_file():
        _fail("reference_adapter", FileNotFoundError(f"missing {p}"))
        return
    try:
        from trtmc_perf_serving.backends.reference import _family_adapter
        adapter_cls = _family_adapter(str(p))
        if not callable(adapter_cls):
            raise TypeError(f"{p}: Adapter is not callable")
        result["checks"]["reference_adapter"] = f"ok ({getattr(adapter_cls, '__name__', type(adapter_cls).__name__)})"
    except Exception as error:
        _fail("reference_adapter", error)

adapter_path = payload.get("adapter")
if adapter_path:
    _load_adapter_class(adapter_path)

inputs_path = payload.get("inputs")
if inputs_path:
    _load_file_module("reference_inputs", inputs_path)

ref_model = payload.get("reference_model")
revision = payload.get("revision") or None
candidate_model = payload.get("candidate_model")
candidate_revision = payload.get("candidate_revision") or None
trust_remote_code = bool(payload.get("trust_remote_code"))
local_only = bool(payload.get("offline"))
operation = str(payload.get("operation") or "")
require_chat_template = bool(payload.get("require_chat_template"))
require_text_chat_template = bool(payload.get("require_text_chat_template", require_chat_template))
require_vision_chat_template = bool(payload.get("require_vision_chat_template", False))
processor_kwargs = dict(payload.get("processor_kwargs") or {})
is_diffusion = operation in ("generate_image", "generate_video", "edit_image")
has_custom_adapter = bool(adapter_path)
is_timm = bool(ref_model) and str(ref_model).startswith("timm/")
needs_generic_check = (
    bool(ref_model)
    and not is_timm
    and payload.get("backend") == "reference"
    and not has_custom_adapter
)

if is_timm and payload.get("backend") == "reference" and not has_custom_adapter:
    try:
        import timm
        import torch
        if not callable(getattr(timm, "create_model", None)):
            raise AttributeError("timm.create_model is not callable")
        result["checks"]["timm"] = f"ok ({getattr(timm, '__version__', 'installed')}, torch {getattr(torch, '__version__', '?')})"
    except Exception as error:
        _fail("timm", error)

if needs_generic_check:
    kwargs = {"trust_remote_code": trust_remote_code, "local_files_only": local_only}
    if revision:
        kwargs["revision"] = revision
    cfg = None
    if is_diffusion:
        try:
            from diffusers import DiffusionPipeline
            d_kwargs = {"local_files_only": local_only}
            if revision:
                d_kwargs["revision"] = revision
            cfg = DiffusionPipeline.load_config(ref_model, **d_kwargs)
            result["checks"]["diffusion_config"] = f"ok ({cfg.get('_class_name', 'pipeline')})"
        except Exception as error:
            _fail("diffusion_config", error)
    else:
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(ref_model, **kwargs)
            result["checks"]["auto_config"] = f"ok ({getattr(cfg, 'model_type', type(cfg).__name__)})"
        except Exception as error:
            _fail("auto_config", error)

    def _verify_chat_template(key, renderer, *, vision=False):
        tpl = getattr(renderer, "chat_template", None)
        if not tpl:
            _fail(key, ValueError("chat_template is not configured"))
            return
        if callable(getattr(renderer, "apply_chat_template", None)):
            sample = (
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe."}]}]
                if vision
                else [{"role": "user", "content": "Hello"}]
            )
            try:
                rendered = renderer.apply_chat_template(sample, tokenize=False, add_generation_prompt=True)
                if not isinstance(rendered, str) or not rendered.strip():
                    raise ValueError("apply_chat_template returned empty output")
                if vision:
                    # Serving invokes processor.apply_chat_template(..., tokenize=True, return_dict=True,
                    # return_tensors="pt") with a real PIL image; verify the tokenized image path as well.
                    dummy_image = None
                    try:
                        from PIL import Image
                        dummy_image = Image.new("RGB", (32, 32), color=(128, 128, 128))
                    except Exception:
                        dummy_image = None
                    tok_content = [
                        {"type": "image", **({"image": dummy_image} if dummy_image is not None else {})},
                        {"type": "text", "text": "Describe."},
                    ]
                    tok_kwargs = {"add_generation_prompt": True, "tokenize": True, "return_dict": True}
                    try:
                        import torch  # noqa: F401
                        tok_kwargs["return_tensors"] = "pt"
                    except Exception:
                        pass
                    tokenized = renderer.apply_chat_template([{"role": "user", "content": tok_content}], **tok_kwargs)
                    if not isinstance(tokenized, dict) and not hasattr(tokenized, "get"):
                        raise ValueError("apply_chat_template(tokenize=True) did not return a mapping")
                    if not callable(getattr(tokenized, "to", None)):
                        raise ValueError("apply_chat_template(tokenize=True) result has no .to() method required by serving")
                    input_ids = tokenized.get("input_ids") if hasattr(tokenized, "get") else None
                    if input_ids is None:
                        raise ValueError("apply_chat_template(tokenize=True) returned no input_ids")
                    ids_shape = getattr(input_ids, "shape", None)
                    if ids_shape is not None:
                        if len(ids_shape) == 0 or any(int(dim) <= 0 for dim in ids_shape):
                            raise ValueError(f"apply_chat_template(tokenize=True) returned empty input_ids shape {ids_shape}")
                    else:
                        if len(input_ids) == 0 or (isinstance(input_ids[0], (list, tuple)) and len(input_ids[0]) == 0):
                            raise ValueError("apply_chat_template(tokenize=True) returned empty input_ids")
            except Exception as error:
                _fail(key, error)
                return
        result["checks"][key] = "ok"

    if operation == "generate":
        if cfg is not None and hasattr(cfg, "vision_config"):
            try:
                from transformers import AutoProcessor
                proc = AutoProcessor.from_pretrained(ref_model, **kwargs, **processor_kwargs)
                tok = getattr(proc, "tokenizer", None)
                result["checks"]["processor"] = f"ok ({type(proc).__name__})"
                if tok is None:
                    _fail("tokenizer", AttributeError(f"{type(proc).__name__} has no tokenizer"))
                else:
                    result["checks"]["tokenizer"] = f"ok ({type(tok).__name__})"
                    if require_text_chat_template:
                        # Text-only chat on a VLM calls self.tokenizer.apply_chat_template directly;
                        # processor.chat_template alone does not satisfy tokenizer chat rendering.
                        _verify_chat_template("chat_template", tok, vision=False)
                    if require_vision_chat_template:
                        # Vision requests in serving call self.processor.apply_chat_template directly;
                        # never fall back to tokenizer.chat_template when the processor template is absent or broken.
                        vkey = "vision_chat_template" if require_text_chat_template else "chat_template"
                        _verify_chat_template(vkey, proc, vision=True)
            except Exception as error:
                _fail("processor", error)
        else:
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(ref_model, **kwargs)
                result["checks"]["tokenizer"] = f"ok ({type(tok).__name__})"
                if require_text_chat_template:
                    _verify_chat_template("chat_template", tok, vision=False)
                if require_vision_chat_template:
                    # Serving rejects image_path on models without vision_config/processor.
                    vkey = "vision_chat_template" if require_text_chat_template else "chat_template"
                    _fail(vkey, ValueError("vision request requires an image-text-to-text model with vision_config"))
            except Exception as error:
                _fail("tokenizer", error)
    elif operation == "rerank":
        try:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(ref_model, **kwargs, **processor_kwargs)
            result["checks"]["processor"] = f"ok ({type(proc).__name__})"
        except Exception as error:
            _fail("processor", error)
    elif operation in ("translate", "encode", "embed"):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ref_model, **kwargs)
            result["checks"]["tokenizer"] = f"ok ({type(tok).__name__})"
            if require_text_chat_template or require_vision_chat_template:
                _verify_chat_template("chat_template", tok, vision=False)
        except Exception as error:
            _fail("tokenizer", error)
    elif operation == "segment_prompted":
        try:
            from transformers import SamProcessor
            proc = SamProcessor.from_pretrained(ref_model, **kwargs, **processor_kwargs)
            result["checks"]["processor"] = f"ok ({type(proc).__name__})"
        except Exception as error:
            _fail("processor", error)
    elif operation in ("classify", "detect", "segment", "extract_features"):
        try:
            from transformers import AutoImageProcessor
            proc = AutoImageProcessor.from_pretrained(ref_model, **kwargs, **processor_kwargs)
            result["checks"]["processor"] = f"ok ({type(proc).__name__})"
        except Exception as error:
            _fail("processor", error)
    elif operation in ("transcribe", "generate_audio"):
        try:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(ref_model, **kwargs, **processor_kwargs)
            result["checks"]["processor"] = f"ok ({type(proc).__name__})"
        except Exception as error:
            _fail("processor", error)

if require_text_chat_template and candidate_model and (
    "chat_template" not in result["checks"]
    or candidate_model != ref_model
    or candidate_revision != revision
):
    cand_kwargs = {"trust_remote_code": trust_remote_code, "local_files_only": local_only}
    if candidate_revision:
        cand_kwargs["revision"] = candidate_revision
    cand_key = "candidate_chat_template" if "chat_template" in result["checks"] else "chat_template"
    try:
        from transformers import AutoTokenizer
        ctok = AutoTokenizer.from_pretrained(candidate_model, **cand_kwargs)
        if not getattr(ctok, "chat_template", None):
            _fail(cand_key, ValueError("candidate tokenizer has no chat_template configured"))
        elif callable(getattr(ctok, "apply_chat_template", None)):
            rendered = ctok.apply_chat_template(
                [{"role": "user", "content": "Hello"}], tokenize=False, add_generation_prompt=True
            )
            if not isinstance(rendered, str) or not rendered.strip():
                _fail(cand_key, ValueError("candidate apply_chat_template returned empty output"))
            else:
                result["checks"][cand_key] = "ok"
        else:
            result["checks"][cand_key] = "ok"
    except Exception as error:
        _fail(cand_key, error)

print(json.dumps(result))
"""


def check_family_dso(environment: Environment, model: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the family's compiled C++ runtime DSO(s) exist under ``runtime_root``."""
    from . import bundles

    repo_raw = environment.values.get("repo")
    runtime_raw = environment.values.get("runtime_root")
    family = str(model.get("family") or "")
    if not repo_raw or not family:
        return {"status": "not_applicable", "expected": [], "missing": []}
    expected = bundles.expected_family_dsos(Path(str(repo_raw)), family)
    if not expected:
        return {"status": "not_applicable", "expected": [], "missing": []}
    if not runtime_raw:
        return {"status": "fail", "phase": "family_dso_build", "expected": expected, "missing": expected,
                "reason": "runtime_root is not configured"}
    missing = bundles.missing_family_dsos(environment, model)
    if missing:
        return {
            "status": "fail",
            "phase": "family_dso_build",
            "expected": expected,
            "missing": missing,
            "reason": f"missing family runtime DSO(s) in {runtime_raw}: {', '.join(missing)}",
        }
    return {"status": "pass", "expected": expected, "missing": []}


def _catalog_manifest_testcase(model: Mapping[str, Any]) -> dict[str, Any]:
    """Read the first testcase from ``candidate.manifest`` when available so catalog-inherited request flags
    (such as ``use_chat_template: true`` on ``gemma-3-1b.json``) are visible to preflight."""
    manifest_raw = (model.get("candidate") or {}).get("manifest")
    if not isinstance(manifest_raw, (str, Path)) or not str(manifest_raw):
        return {}
    manifest_path = Path(str(manifest_raw))
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    testcases = data.get("testcases") if isinstance(data, Mapping) else None
    if isinstance(testcases, list) and testcases and isinstance(testcases[0], Mapping):
        return dict(testcases[0])
    return {}


def _uses_catalog_request(suite_def: Mapping[str, Any]) -> bool:
    source = suite_def.get("source")
    return bool(
        suite_def.get("base_profile")
        or (isinstance(source, Mapping) and source.get("kind") == "catalog_testcase")
    )


def _chat_template_requirements(model: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(require_text_chat_template, require_vision_chat_template)`` from all resolved requests."""
    text = False
    vision = False
    operation = str(model.get("operation") or "")
    manifest_tc = _catalog_manifest_testcase(model)
    catalog_override = model.get("catalog_request")
    effective_catalog = {
        **manifest_tc,
        **(dict(catalog_override) if isinstance(catalog_override, Mapping) else {}),
    }
    if isinstance(catalog_override, Mapping):
        if effective_catalog.get("image_path"):
            if operation == "generate" or effective_catalog.get("use_chat_template"):
                vision = True
        elif "messages" in effective_catalog or effective_catalog.get("use_chat_template"):
            text = True
    for item in model.get("absolute") or ():
        if not isinstance(item, Mapping):
            continue
        suite_def = item.get("suite_definition") if isinstance(item.get("suite_definition"), Mapping) else {}
        suite_req = dict(suite_def.get("request") or {}) if isinstance(suite_def.get("request"), Mapping) else {}
        if _uses_catalog_request(suite_def):
            suite_req = {**effective_catalog, **suite_req}
        fields = suite_def.get("fields") if isinstance(suite_def.get("fields"), Mapping) else {}
        has_image = bool(suite_req.get("image_path") or "image" in fields or "images" in fields)
        effective_chat = item.get("use_chat_template") if "use_chat_template" in item else suite_req.get("use_chat_template")
        if item.get("endpoint") == "chat" or effective_chat:
            if has_image:
                vision = True
            else:
                text = True
        elif has_image and operation == "generate":
            vision = True
    perf = model.get("performance")
    perf_suite = perf.get("suite") if isinstance(perf, Mapping) else None
    if isinstance(perf_suite, Mapping):
        perf_req = dict(perf_suite.get("request") or {}) if isinstance(perf_suite.get("request"), Mapping) else {}
        if _uses_catalog_request(perf_suite):
            perf_req = {**effective_catalog, **perf_req}
        perf_fields = perf_suite.get("fields") if isinstance(perf_suite.get("fields"), Mapping) else {}
        has_image = bool(perf_req.get("image_path") or "image" in perf_fields or "images" in perf_fields)
        if perf_req.get("use_chat_template") or "messages" in perf_req:
            if has_image:
                vision = True
            else:
                text = True
        elif has_image and operation == "generate":
            vision = True
    elif manifest_tc and not (model.get("absolute") or model.get("supplementary")):
        if effective_catalog.get("image_path"):
            if operation == "generate" or effective_catalog.get("use_chat_template"):
                vision = True
        elif "messages" in effective_catalog or effective_catalog.get("use_chat_template"):
            text = True
    for item in model.get("supplementary") or ():
        if not isinstance(item, Mapping):
            continue
        req = dict(item.get("request") or {}) if isinstance(item.get("request"), Mapping) else {}
        if item.get("suite_definition") and isinstance(item.get("suite_definition"), Mapping):
            if _uses_catalog_request(item["suite_definition"]):
                req = {**effective_catalog, **req}
        has_image = bool(req.get("image_path"))
        if req.get("use_chat_template") or "messages" in req:
            if has_image:
                vision = True
            else:
                text = True
        elif has_image and operation == "generate":
            vision = True
    return text, vision


def _uses_chat_template(model: Mapping[str, Any]) -> bool:
    text, vision = _chat_template_requirements(model)
    return text or vision


def _check_prepared_paths(env_root: Path, model: Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Validate both candidate and reference prepared model directories and declared required assets."""
    from .services import _required_prepared_paths

    checks: dict[str, str] = {}
    errors: list[str] = []
    candidate = model.get("candidate") or {}
    reference = model.get("reference") or {}

    def _has_broken_symlinks(root: Path) -> list[Path]:
        broken: list[Path] = []
        visited: set[tuple[int, int]] = set()
        stack: list[Path] = [root]
        while stack:
            current = stack.pop()
            try:
                st = current.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in visited:
                continue
            visited.add(key)
            try:
                with os.scandir(current) as it:
                    entries = list(it)
            except OSError:
                continue
            for entry in entries:
                p = Path(entry.path)
                if entry.is_symlink():
                    try:
                        p.resolve(strict=True)
                        is_dir = p.is_dir()
                    except (OSError, RuntimeError):
                        broken.append(p)
                        continue
                    if is_dir:
                        stack.append(p)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(p)
        return broken

    for label, section in (("candidate_model_directory", candidate), ("model_directory", reference)):
        rel = section.get("model_directory")
        if not rel:
            continue
        try:
            prepared_dir = (env_root / str(rel)).resolve()
        except (OSError, RuntimeError) as error:
            msg = f"prepared {label} cannot be resolved ({rel}): {error}"
            checks[label] = f"fail: {msg}"
            errors.append(msg)
            continue
        if not prepared_dir.is_dir():
            msg = f"prepared {label} is missing: {prepared_dir}"
            checks[label] = f"fail: {msg}"
            errors.append(msg)
            continue
        try:
            entries = list(prepared_dir.iterdir())
        except OSError as error:
            msg = f"prepared {label} is unreadable ({prepared_dir}): {error}"
            checks[label] = f"fail: {msg}"
            errors.append(msg)
            continue
        if not entries:
            msg = f"prepared {label} is empty: {prepared_dir}"
            checks[label] = f"fail: {msg}"
            errors.append(msg)
            continue
        broken = _has_broken_symlinks(prepared_dir)
        if broken:
            msg = f"prepared {label} has dangling symlink(s): {', '.join(str(p) for p in broken[:3])}"
            checks[label] = f"fail: {msg}"
            errors.append(msg)
            continue
        checks[label] = f"ok ({prepared_dir})"

    missing_assets: list[str] = []
    for rel in _required_prepared_paths(model):
        expect_dir = rel.endswith("/")
        clean_rel = rel.rstrip("/") if expect_dir else rel
        target = env_root / clean_rel
        try:
            if expect_dir:
                ok = target.is_dir() and any(target.iterdir())
            else:
                ok = target.is_file()
        except (OSError, RuntimeError):
            ok = False
        if not ok:
            missing_assets.append(rel)
    if missing_assets:
        msg = f"missing required prepared asset(s) in {env_root}: {', '.join(missing_assets)}"
        checks["prepared_assets"] = f"fail: {msg}"
        errors.append(msg)
    return checks, errors


def check_reference_env_compat(
    environment: Environment,
    model: Mapping[str, Any],
    *,
    python: str | None = None,
    prepare_env: bool = False,
    offline: bool = True,
) -> dict[str, Any]:
    """Probe AutoConfig/tokenizer/processor/chat_template and family reference adapter/inputs imports
    inside the model's actual reference Python interpreter."""
    from . import bundles
    from .services import _serve_env, cached_reference_python, reference_python

    reference = model.get("reference") or {}
    needs_ref_env = bool(reference.get("requirements") or reference.get("prepare"))
    interpreter = python
    interpreter_kind = "explicit" if python else "serve_python"
    if interpreter is None:
        if needs_ref_env:
            if not prepare_env:
                cached = cached_reference_python(environment, model)
                if cached:
                    interpreter = cached
                    interpreter_kind = "cached_ref_env"
                else:
                    return {
                        "status": "blocked",
                        "phase": "ref_env_install",
                        "interpreter": None,
                        "interpreter_kind": "unprepared_ref_env",
                        "checks": {},
                        "errors": [
                            "model declares reference requirements/prepare and no valid cached ref-env exists "
                            "(pass prepare_env=True / --prepare-env to create and validate the ref-env)"
                        ],
                    }
            else:
                try:
                    interpreter = reference_python(environment, model)
                    interpreter_kind = "ref_env"
                except Exception as error:  # noqa: BLE001
                    msg = f"{type(error).__name__}: {error}"[:400]
                    return {
                        "status": "fail",
                        "phase": bundles.classify_build_phase(msg, default="ref_env_install"),
                        "interpreter": None,
                        "interpreter_kind": "ref_env",
                        "checks": {},
                        "errors": [msg],
                    }
        else:
            interpreter = str(environment.values.get("serve_python") or "")
            if not interpreter or not Path(interpreter).is_file():
                return {
                    "status": "blocked",
                    "phase": "ref_env_install",
                    "interpreter": interpreter or None,
                    "interpreter_kind": "serve_python",
                    "checks": {},
                    "errors": [f"serve_python is missing or not executable: {interpreter!r}"],
                }

    repo = Path(str(environment.values["repo"])) if environment.values.get("repo") else None
    adapter = reference.get("adapter")
    if adapter and repo and not Path(str(adapter)).is_absolute():
        adapter = str((repo / str(adapter)).resolve())
    family = str(model.get("family") or "")
    inputs_candidate = (repo / "families" / family / "reference" / "inputs.py") if (repo and family) else None
    inputs_path = str(inputs_candidate) if (inputs_candidate and inputs_candidate.is_file()) else None

    env_root = Path(str(interpreter)).parent.parent
    prepared_checks, prepared_errors = _check_prepared_paths(env_root, model)
    if prepared_errors:
        return {
            "status": "fail",
            "phase": "reference_prepare",
            "interpreter": str(interpreter),
            "interpreter_kind": interpreter_kind,
            "checks": prepared_checks,
            "errors": prepared_errors,
        }

    candidate = model.get("candidate") or {}
    candidate_checkpoint = candidate.get("checkpoint")
    candidate_revision = candidate.get("revision")
    ref_model_dir = reference.get("model_directory")
    if ref_model_dir:
        prepared_dir = (env_root / str(ref_model_dir)).resolve()
        ref_model: str | None = str(prepared_dir)
        ref_revision: str | None = None
    elif reference.get("model"):
        ref_model = str(reference["model"])
        ref_revision = (
            reference.get("revision")
            if ref_model != candidate_checkpoint
            else (reference.get("revision") or candidate_revision)
        )
    else:
        ref_model = candidate_checkpoint
        ref_revision = reference.get("revision") or candidate_revision

    require_text_chat, require_vision_chat = _chat_template_requirements(model)
    probe_payload = {
        "backend": reference.get("backend") or "reference",
        "operation": model.get("operation") or "",
        "reference_model": ref_model,
        "revision": ref_revision,
        "candidate_model": candidate_checkpoint,
        "candidate_revision": candidate_revision,
        "trust_remote_code": bool(reference.get("trust_remote_code")),
        "require_chat_template": require_text_chat or require_vision_chat,
        "require_text_chat_template": require_text_chat,
        "require_vision_chat_template": require_vision_chat,
        "processor_kwargs": dict((reference.get("options") or {}).get("processor_kwargs") or {}),
        "adapter": adapter,
        "inputs": inputs_path,
        "offline": offline,
    }
    env = _serve_env(environment)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
    try:
        completed = subprocess.run(
            [str(interpreter), "-c", MODEL_COMPAT_PROBE, json.dumps(probe_payload)],
            capture_output=True,
            text=True,
            env=env,
            cwd=repo if (repo and repo.is_dir()) else None,
            timeout=300,
        )
    except (subprocess.TimeoutExpired, OSError) as error:
        msg = f"{type(error).__name__}: {error}"[:400]
        return {
            "status": "fail",
            "phase": "ref_env_install",
            "interpreter": str(interpreter),
            "interpreter_kind": interpreter_kind,
            "checks": {},
            "errors": [f"compatibility probe failed to execute: {msg}"],
        }
    lines = completed.stdout.strip().splitlines()
    try:
        parsed = json.loads(lines[-1]) if completed.returncode == 0 and lines else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and parsed.get("status") in ("pass", "fail"):
        return {
            **parsed,
            "checks": {**prepared_checks, **dict(parsed.get("checks") or {})},
            "interpreter": str(interpreter),
            "interpreter_kind": interpreter_kind,
        }
    detail = (completed.stderr.strip() or completed.stdout.strip() or f"exit {completed.returncode}")[-400:]
    return {
        "status": "fail",
        "phase": bundles.classify_build_phase(detail, default="ref_env_install"),
        "interpreter": str(interpreter),
        "interpreter_kind": interpreter_kind,
        "checks": {},
        "errors": [f"compatibility probe crashed: {detail}"],
    }


def check_dataset_plan(
    environment: Environment,
    model: Mapping[str, Any],
    *,
    min_samples: int = 1,
    ref_python: str | None = None,
    ref_env_blocked: bool = False,
    ref_env_failed: bool = False,
) -> dict[str, Any]:
    """Validate that every configured ``absolute`` benchmark produces at least ``min_samples`` valid
    filtered requests (catching 32/72-token bundle truncation and dataset schema/KeyError defects)."""
    from . import absolute

    entries = list(model.get("absolute") or ())
    if not entries:
        return {"status": "not_applicable", "suites": [], "errors": []}
    max_seq = (model.get("candidate") or {}).get("max_sequence_length")
    suites_report: list[dict[str, Any]] = []
    errors: list[str] = []
    blocked = False
    for item in entries:
        suite_name = str(item.get("suite") or item.get("name") or "<unnamed>")
        source_kind = ((item.get("suite_definition") or {}).get("source") or {}).get("kind") if item.get("metric") else None
        if source_kind == "family_inputs" and ref_env_blocked:
            msg = f"{suite_name}: requires prepared reference environment (--prepare-env) for family_inputs"
            suites_report.append({
                "suite": suite_name,
                "status": "blocked",
                "effective_samples": 0,
                "min_required_samples": min_samples,
                "max_sequence_length": max_seq,
                "error": msg,
            })
            errors.append(msg)
            blocked = True
            continue
        if source_kind == "family_inputs" and ref_env_failed:
            msg = f"{suite_name}: reference environment preparation failed; skipping family_inputs dataset plan"
            suites_report.append({
                "suite": suite_name,
                "status": "fail",
                "effective_samples": 0,
                "min_required_samples": min_samples,
                "max_sequence_length": max_seq,
                "error": msg,
            })
            errors.append(msg)
            continue
        try:
            planned = (
                absolute.plan(environment, model, item, python=ref_python)
                if source_kind == "family_inputs" and ref_python
                else absolute.plan(environment, model, item)
            )
            count = len(planned)
        except Exception as error:  # noqa: BLE001
            msg = f"{suite_name}: {type(error).__name__}: {error}"[:400]
            suites_report.append({
                "suite": suite_name,
                "status": "fail",
                "effective_samples": 0,
                "min_required_samples": min_samples,
                "max_sequence_length": max_seq,
                "error": msg,
            })
            errors.append(msg)
            continue
        if count < min_samples:
            msg = (
                f"{suite_name}: filtered dataset plan has {count} sample(s) "
                f"(minimum required: {min_samples}, max_sequence_length={max_seq})"
            )
            suites_report.append({
                "suite": suite_name,
                "status": "fail",
                "effective_samples": count,
                "min_required_samples": min_samples,
                "max_sequence_length": max_seq,
                "error": msg,
            })
            errors.append(msg)
        else:
            suites_report.append({
                "suite": suite_name,
                "status": "pass",
                "effective_samples": count,
                "min_required_samples": min_samples,
                "max_sequence_length": max_seq,
            })
    failed = any(s["status"] == "fail" for s in suites_report)
    return {
        "status": "fail" if failed else ("blocked" if blocked else "pass"),
        "suites": suites_report,
        "errors": errors,
    }


def preflight_model(
    environment: Environment,
    model: Mapping[str, Any],
    *,
    python: str | None = None,
    prepare_env: bool = False,
    check_datasets: bool = True,
    offline: bool = True,
    min_samples: int = 1,
) -> dict[str, Any]:
    """Run full pre-qualification checks for one model: family DSO, real ref-env compatibility, and dataset plan."""
    dso = check_family_dso(environment, model)
    ref_compat = check_reference_env_compat(
        environment, model, python=python, prepare_env=prepare_env, offline=offline
    )
    ref_python = ref_compat.get("interpreter") if ref_compat.get("status") != "blocked" else None
    ref_env_blocked = ref_compat.get("status") == "blocked"
    ref_env_failed = ref_compat.get("status") == "fail" and ref_python is None
    dataset = (
        check_dataset_plan(
            environment, model, min_samples=min_samples,
            ref_python=ref_python, ref_env_blocked=ref_env_blocked, ref_env_failed=ref_env_failed,
        )
        if check_datasets
        else (
            {"status": "skipped", "suites": [], "errors": []}
            if model.get("absolute")
            else {"status": "not_applicable", "suites": [], "errors": []}
        )
    )
    checks = {"family_dso": dso, "ref_env_compat": ref_compat, "dataset_plan": dataset}
    skipped_checks = [name for name, entry in checks.items() if entry["status"] == "skipped"]
    statuses = [entry["status"] for entry in checks.values()]
    if "fail" in statuses:
        overall = "fail"
    elif "blocked" in statuses:
        overall = "blocked"
    elif skipped_checks:
        overall = "partial"
    else:
        overall = "pass"
    issue_list: list[str] = []
    if dso["status"] == "fail":
        issue_list.append(str(dso.get("reason") or "missing family DSO"))
    issue_list.extend(ref_compat.get("errors") or ())
    issue_list.extend(dataset.get("errors") or ())
    return {
        "profile": model.get("model") or model.get("catalog_profile"),
        "family": model.get("family"),
        "task": model.get("task"),
        "status": overall,
        "skipped_checks": skipped_checks,
        "checks": checks,
        "problems": issue_list,
    }
