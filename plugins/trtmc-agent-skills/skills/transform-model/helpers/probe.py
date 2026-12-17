# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate an offline model and report its declared family without loading weights."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[5]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT / "core/builder"), str(ROOT)]

from tensorrt_model_connect import model_support as support  # noqa: E402
from tensorrt_model_connect.provenance import checkpoint_identity  # noqa: E402


def _locate(model: str, revision: str | None) -> Path:
    """Prefer a supplied path. A Hub ID must resolve through an exact cached SHA."""
    path = Path(model).expanduser()
    if not model.strip() or (revision is not None and not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError
    if path.exists() or path.is_symlink():
        path = path.resolve(strict=True)
        if revision and (checkpoint_identity(path) or {}).get("revision") != revision:
            raise ValueError
        return path
    if not re.fullmatch(r"\w[\w.-]*(/\w[\w.-]*)?", model) or "--" in model:
        raise FileNotFoundError

    home = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    default = Path(os.getenv("HF_HOME", home)) / "hub"
    cache = os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or default
    repo = Path(cache).expanduser() / ("models--" + model.replace("/", "--"))
    if revision is None:
        try:
            revision = (repo / "refs/main").read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            # Caching a pinned commit does not create a main ref. A unique
            # snapshot can be identified exactly without guessing a branch.
            snapshots = [
                p.name
                for p in (repo / "snapshots").iterdir()
                if re.fullmatch("[0-9a-f]{40}", p.name) and p.is_dir()
            ]
            if len(snapshots) != 1:
                raise
            revision = snapshots[0]
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError
    path = (repo / "snapshots" / revision).resolve(strict=True)
    if checkpoint_identity(path) != {"hf_id": model, "revision": revision}:
        raise ValueError
    return path


def _manifests(family: str, tasks: tuple[str, ...], identity: dict) -> list[dict]:
    """Only claim a profile match when both repository ID and commit are known."""
    if not identity:
        return []
    matches = []
    for path in sorted((ROOT / "families" / family / "tests/manifests").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("family") != family
            or data.get("task") not in tasks
            or data.get("hf_id") != identity["hf_id"]
            or data.get("hf_revision") != identity["revision"]
        ):
            continue
        keys = (
            "name",
            "task",
            "precision",
            "quantization",
            "tensor_parallel_size",
            "context_parallel_size",
            "max_sequence_length",
            "max_batch_size",
            "fp32_layers",
            "image_height",
            "image_width",
            "video_num_frames",
        )
        cases = [case["name"] for case in data.get("testcases", []) if case.get("name")]
        matches.append(
            {
                **identity,
                "manifest": path.relative_to(ROOT).as_posix(),
                **{k: data[k] for k in keys if k in data},
                "testcases": cases[:8],
            }
        )
    matches.sort(key=lambda m: (m.get("tensor_parallel_size", 1), bool(m.get("quantization"))))
    return matches[:8]


def probe(model: str, revision: str | None = None) -> dict:
    info: dict = {"path": None}

    def result(status: str, diagnostic: str, **fields) -> dict:
        return {
            **info,
            "status": status,
            "diagnostic": diagnostic,
            "task_guide": "website/docs/api/task-interfaces.md",
            **fields,
        }

    try:
        path = _locate(model, revision)
    except FileNotFoundError:
        return result("missing", "Supply a local path or cached Hub ID and revision.")
    except (OSError, ValueError, RuntimeError):
        return result("invalid", "Check the model path and 40-character revision.")

    try:
        info["path"] = str(path)
        identity = checkpoint_identity(path) or {}
        info.update(identity)
        if path.is_dir():
            metadata = support.load_model_metadata(path)
            extensions = {Path(name).suffix for name in metadata.files}
            if ".py" in extensions and extensions <= {".py", ".md", ".txt"}:
                return result("source_only", "Inspect the approved source without executing it.")
        elif path.is_file() and path.suffix == ".py":
            return result("source_only", "Inspect the approved source without executing it.")
        else:
            raise ValueError
        family, capabilities = support.resolve_family(metadata)
        # Some comparisons depend on an independently pinned dataset or
        # reference implementation. Flag this before the agent starts a build.
        source = ROOT / "families" / family / "tests/reference-source.json"
        if source.is_file():
            pin = json.loads(source.read_text(encoding="utf-8"))
            directory = os.getenv("TRTMC_REFERENCE_SOURCE_DIR")
            info["reference_source"] = {
                "repository": pin["repository"],
                "revision": pin["revision"],
                "directory_present": bool(directory and Path(directory).is_dir()),
            }
        return result(
            "matched",
            "Metadata match only. Verify the Task, inputs and outputs before building.",
            family=family,
            tasks=list(capabilities.tasks),
            default_task=capabilities.default_task,
            default_precision=capabilities.default_precision,
            manifests=_manifests(family, capabilities.tasks, identity),
        )
    except support.AmbiguousFamilyError as exc:
        return result(
            "ambiguous",
            "Multiple families match. Resolve ownership before building.",
            families=[name for name, _ in exc.matches],
        )
    except support.FamilyResolutionError:
        return result(
            "unsupported",
            "No installed family matches. Check the approved source and local examples before adding one.",
        )
    except (OSError, ValueError, ImportError, TypeError, RuntimeError, LookupError, AttributeError):
        return result("invalid", "Check the model metadata and family declarations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local directory, Python file or cached Hugging Face ID")
    parser.add_argument("--revision", help="Full 40-character commit of the cached checkpoint")
    args = parser.parse_args()
    result = probe(args.model, args.revision)
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result["status"] == "matched" else 2)
