# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Absolute accuracy: both sides scored against gold answers, then compared.

TRTMC and the native model (the generic adapter, eager, at the candidate precision) answer the same
problems, and each side is scored against the gold answers:

- ``plugin`` entries run an AIPerf accuracy benchmark (trtmc_aiperf_plugins.benchmarks: MMLU, GSM8K,
  MATH-500, LAMBADA at pinned revisions, greedy decoding) graded by AIPerf;
- ``metric`` entries send a suite with gold labels (images, audio, sentence pairs) through AIPerf's
  trtmc_task endpoint and score the outputs here (gold_metrics).

Each entry is a paired non-inferiority decision (``noninferiority``): fail when TRTMC's measured
regression against the native model exceeds the benchmark's margin, pass otherwise. Native absolute
capability does not veto the comparison.
A sampled model answers once per seed on each side and
is judged on the per-problem seed means.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import hashlib
import json
import math
import re
import shutil
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Sequence

from . import cancel, diagnostics, execution, gold_metrics, noninferiority, services
from .aiperf_runner import RAW_EXPORT, READY_MARKER, FailFastError, run_aiperf
from .config import ConfigError, Environment
from .judge import CPU_REFERENCE_TIMING, light
from .services import _alive, serving_replicas
from .suites import SELECTION_SEED, build_suite, request_sha

WORKLOAD_MARGIN_PERCENT = 5.0
# A request answers within seconds; whole-benchmark runs of large native models take hours.
RUN_TIMEOUT_S = 12 * 3600
# Hard budgets for torch.compile references: bounded 2-sample probe, shorter per-request timeout,
# and bounded settle() calls so dynamic-shape recompiles fall back to eager instead of stalling hours.
COMPILE_PROBE_BUDGET_S = 600.0
COMPILE_REQUEST_TIMEOUT_S = 300.0
SETTLE_REQUEST_TIMEOUT_S = 1800.0
COMPILE_HIGH_GRAPH_BREAKS = 10
COMPILE_PROBE_MAX_TOKENS = 16
COMPILE_POLL_INTERVAL_S = 5.0


class CompileBudgetError(RuntimeError):
    """A torch.compile reference exceeded its compile budget or failed fast."""


def run_timeout(environment: Environment, model: Mapping[str, Any]) -> float:
    """An explicit per-profile deadline, else the whole-benchmark default.

    Scheduling ledgers may come from rescoring recorded outputs and omit inference time. They cannot
    safely bound a fresh Native run, so they affect assignment only.
    """
    profile = model.get("catalog_profile")
    deadline = (environment.values.get("deadlines") or {}).get(profile)
    if deadline:
        return float(deadline)
    return RUN_TIMEOUT_S


def _validate_positive_seconds(raw: Any, key: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) <= 0:
        raise ConfigError(f"{key} must be positive seconds, got {raw!r}")
    return float(raw)


def _positive_budget_seconds(environment: Environment | None, model: Mapping[str, Any] | None,
                             key: str, default: float) -> float:
    """Resolve a compile budget with explicit precedence: model ``reference.<key>`` overrides
    environment ``<key>``, which overrides ``default``. Both sources are validated strictly."""
    ref = (model or {}).get("reference")
    model_raw = ref.get(key) if isinstance(ref, Mapping) else None
    env_raw = environment.values.get(key) if environment is not None else None
    if model_raw is not None:
        return _validate_positive_seconds(model_raw, f"reference.{key}")
    if env_raw is not None:
        return _validate_positive_seconds(env_raw, key)
    return default


def compile_probe_budget(environment: Environment | None, model: Mapping[str, Any]) -> float:
    """Total wall-clock budget for the torch.compile probe before forcing fallback to eager."""
    budget = _positive_budget_seconds(environment, model, "compile_probe_timeout_s", COMPILE_PROBE_BUDGET_S)
    return min(budget, run_timeout(environment, model)) if environment is not None else budget


def compile_request_timeout(environment: Environment | None, model: Mapping[str, Any]) -> float:
    """Per-request timeout for AIPerf runs against a torch.compile reference."""
    timeout = _positive_budget_seconds(environment, model, "compile_request_timeout_s", COMPILE_REQUEST_TIMEOUT_S)
    return min(timeout, run_timeout(environment, model)) if environment is not None else timeout


def settle_timeout(environment: Environment | None, model: Mapping[str, Any], *, mode: str = "eager") -> float:
    """Per-request timeout for settle() calls.

    For torch.compile references, cap at ``compile_request_timeout`` (bounded by ``run_timeout``).
    For candidate and eager references, preserve ``run_timeout`` (identical to main).
    """
    total = run_timeout(environment, model)
    if mode == "compile":
        return min(total, compile_request_timeout(environment, model))
    return total


@functools.lru_cache(maxsize=None)
def _has_tokenizer(name: str, revision: str | None, trust_remote_code: bool) -> bool:
    from transformers import AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=trust_remote_code)
    except Exception:  # noqa: BLE001 - for example an adapter-only checkpoint (LoRA) without tokenizer files
        return False
    return True


@functools.lru_cache(maxsize=None)
def _tokenizer_json_directory(checkpoint: str, revision: str | None, repo: str, json_revision: str) -> str:
    """A local tokenizer directory: ``repo``'s tokenizer.json as a plain fast tokenizer, with the checkpoint's
    tokenizer settings (special tokens, chat template) but not its remote-code tokenizer class.

    The directory lives in the user's Hugging Face home, not a shared temporary directory, because it is loaded
    with the profile's trust_remote_code: it is written once into a private (0700) staging directory and renamed
    into place, so every process of the run (the plan, both sides' AIPerf) reads the same complete files."""
    from huggingface_hub import constants, hf_hub_download

    key = hashlib.sha256(f"{checkpoint}@{revision}|{repo}@{json_revision}".encode()).hexdigest()[:16]
    root = Path(constants.HF_HOME) / "trtmc-aiperf-tokenizers"
    directory = root / key
    if directory.is_dir():
        return str(directory)
    tokenizer_file = Path(hf_hub_download(repo, "tokenizer.json", revision=json_revision))
    settings = json.loads(Path(hf_hub_download(checkpoint, "tokenizer_config.json", revision=revision)).read_text())
    settings.pop("auto_map", None)
    settings["tokenizer_class"] = "PreTrainedTokenizerFast"
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=root, prefix=f".{key}-"))
    shutil.copyfile(tokenizer_file, staging / "tokenizer.json")
    (staging / "tokenizer_config.json").write_text(json.dumps(settings, indent=1, sort_keys=True))
    try:
        staging.rename(directory)
    except OSError:
        shutil.rmtree(staging)
        if not directory.is_dir():  # not a copy another process of the run renamed first: a real failure
            raise
    return str(directory)


def tokenizer_source(model: Mapping[str, Any]) -> tuple[str, str | None]:
    """The checkpoint whose tokenizer counts and formats the prompts: the candidate's, unless it carries
    none (an adapter on a base model), then the native reference model's (that base model).

    A profile's ``candidate.tokenizer_json`` (``{repo, revision}``) names the tokenizer.json the bundle
    carries instead, for a checkpoint whose remote-code tokenizer counts differently (InternLM2 on
    transformers 5.x splits text into characters): the source is then a local directory that loads it."""
    candidate = (str(model["candidate"]["checkpoint"]), model["candidate"].get("revision") or None)
    json_source = model["candidate"].get("tokenizer_json")
    if json_source:
        return _tokenizer_json_directory(*candidate, str(json_source["repo"]), str(json_source["revision"])), None
    reference = model["reference"]
    if reference.get("model") and not _has_tokenizer(*candidate, bool(reference.get("trust_remote_code"))):
        return str(reference["model"]), reference.get("revision") or None
    return candidate


COMMIT = re.compile(r"[0-9a-f]{40}")


@functools.lru_cache(maxsize=None)
def pinned_revision(name: str, revision: str | None) -> str | None:
    """The commit a tokenizer revision resolves to now, so every selection (the plan and both sides' AIPerf runs)
    loads exactly it: the hub's answer, else (offline, gated) the commit of the cached snapshot the revision
    resolves to; a commit or a local directory as given; the revision as given when neither resolves it (the
    plugin then does not cache that selection)."""
    if Path(name).is_dir() or (revision and COMMIT.fullmatch(revision)):
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(name, revision=revision or None).sha or revision
    except Exception:  # noqa: BLE001 - offline, gated, or unknown: the cached snapshot's commit, else as given
        pass
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(name, "tokenizer_config.json", revision=revision or None)
    except Exception:  # noqa: BLE001
        return revision
    cached = Path(found).parent.name if isinstance(found, str) and Path(found).parent.parent.name == "snapshots" else ""
    return cached if COMMIT.fullmatch(cached) else revision


def selection_environment(environment: Environment, model: Mapping[str, Any], item: Mapping[str, Any]) -> dict[str, str]:
    """TRTMC_ACCURACY_* settings of the plugin's problem selection (identical for both sides)."""
    tokenizer, revision = tokenizer_source(model)
    environ = {"HF_DATASETS_CACHE": str(environment["hf_datasets_cache"]),
               # One selection per settings: the plan's, read back by both sides' AIPerf runs.
               "TRTMC_ACCURACY_CACHE": str(Path(environment["hf_datasets_cache"]) / "trtmc-accuracy-selections"),
               "TRTMC_ACCURACY_TOKEN_LIMIT": str(model["candidate"]["max_sequence_length"]),
               # The chat route counts the prompt as rendered (else a 128-token allowance when the tokenizer has
               # no template); plain completions add at most a BOS token.
               "TRTMC_ACCURACY_TEMPLATE_MARGIN": "128" if item.get("endpoint") == "chat" else "8",
               "TRTMC_ACCURACY_SEED": str(SELECTION_SEED),
               "TRTMC_ACCURACY_TOKENIZER": tokenizer}
    revision = pinned_revision(tokenizer, revision)
    if revision:
        environ["TRTMC_ACCURACY_TOKENIZER_REVISION"] = str(revision)
    if model["reference"].get("trust_remote_code"):
        environ["TRTMC_ACCURACY_TRUST_REMOTE_CODE"] = "1"
    if item.get("endpoint") == "chat":
        environ["TRTMC_ACCURACY_CHAT"] = "1"
    for key, name in (("per_task", "TRTMC_ACCURACY_PER_TASK"), ("limit", "TRTMC_ACCURACY_LIMIT"),
                      ("max_new_tokens", "TRTMC_ACCURACY_MAX_NEW_TOKENS"),
                      ("answer_tokens", "TRTMC_ACCURACY_ANSWER_TOKENS"), ("prompt_frame", "TRTMC_ACCURACY_PROMPT_FRAME")):
        if item.get(key):
            environ[name] = str(item[key])
    if environment.values.get("smoke"):  # one problem
        environ.pop("TRTMC_ACCURACY_PER_TASK", None)
        environ["TRTMC_ACCURACY_LIMIT"] = "1"
    return environ


def plan(environment: Environment, model: Mapping[str, Any], item: Mapping[str, Any], *,
         python: str | None = None) -> list[dict[str, Any]]:
    """The problems a run sends, in request order: their task and gold answer (and the request)."""
    if item.get("metric"):
        definition = item["suite_definition"]
        if definition["source"].get("kind") == "family_inputs":  # the family's script, in its environment
            if python is None:
                from .services import reference_python

                python = reference_python(environment, dict(model))
            definition = {**definition, "source": {**definition["source"], "python": python}}
        suite = build_suite(definition, environment)
        samples = suite.samples
        if item.get("pretokenize"):  # pretokenized-only runtimes: identical token_ids on both sides
            limit = int(item["truncate_tokens"]) if item.get("truncate_tokens") else None
            samples = _pretokenized(
                model,
                samples,
                limit,
                environment=environment,
                tokenizer_class=item.get("tokenizer_class"),
            )
        elif item.get("truncate_tokens"):  # the same text on both sides, whatever each side's own cut
            samples = _head_truncated(model, samples, int(item["truncate_tokens"]))
        if item.get("fit_prompt"):  # text prompts on a generation bundle: the shipped length decides
            samples = _fitted(model, samples, int(item.get("min_new_tokens", 16)))
        if item.get("pair_format"):  # reranking pairs on an encoder bundle: the shipped length decides
            samples = _pairs_fitted(model, samples, str(item["pair_format"]))
        if item.get("max_audio_seconds"):  # clips longer than the bundle accepts: dropped for both sides
            samples = _audio_fitted(environment, samples, float(item["max_audio_seconds"]))
        return [{"task": sample.get("task", suite.name), "gold": sample.get("label"), "sample_id": sample["sample_id"],
                 "request": sample["request"], "request_sha": sample["request_sha"],
                 **{key: sample[key] for key in ("cluster", "series") if key in sample}} for sample in samples]
    from trtmc_aiperf_plugins.benchmarks import problems
    from . import retention

    selection = selection_environment(environment, model, item)
    retention.note_checkpoint_repo_touched(
        selection.get("TRTMC_ACCURACY_TOKENIZER"), revision=selection.get("TRTMC_ACCURACY_TOKENIZER_REVISION")
    )
    chosen = problems(item["plugin"], item.get("tasks"), int(item.get("n_shots", 0)), selection)

    def _problem_generation_size(problem: Any) -> int | None:
        raw = getattr(problem, "generation_size", None)
        if raw is None:
            meta = getattr(problem, "metadata", None)
            if isinstance(meta, Mapping):
                raw = meta.get("generation_size")
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    return [{
        "task": problem.task,
        "gold": problem.ground_truth,
        **({"probe_prompt": problem.prompt} if isinstance(getattr(problem, "prompt", None), str) else {}),
        **({"probe_messages": problem.raw_messages} if getattr(problem, "raw_messages", None) else {}),
        **({"generation_size": size} if (size := _problem_generation_size(problem)) is not None else {}),
    } for problem in chosen]


def _audio_fitted(environment: Environment, samples: Sequence[Mapping[str, Any]],
                  seconds: float) -> list[dict[str, Any]]:
    """Samples whose ``audio_path`` clip lasts at most ``seconds`` (the bundle's stated limit); the others are
    dropped for both sides, as ``fit_prompt`` drops prompts the bundle cannot hold."""
    import base64
    import io

    import soundfile

    root = environment.media_root()
    kept = []
    for sample in samples:
        media = (sample["request"].get("audio_path") or {}).get("$file") if isinstance(
            sample["request"].get("audio_path"), Mapping) else None
        if media is None:
            source: Any = str(sample["request"].get("audio_path"))
        elif "b64" in media:
            source = io.BytesIO(base64.b64decode(media["b64"]))
        else:
            if root is None:
                raise ConfigError("max_audio_seconds needs the media store (media_root or hf_datasets_cache)")
            source = str(root / media["sha256"][:2] / f"{media['sha256']}{media['suffix']}")
        if soundfile.info(source).duration <= seconds:
            kept.append(dict(sample))
    return kept


def _fitted(model: Mapping[str, Any], samples: Sequence[Mapping[str, Any]], min_new: int) -> list[dict[str, Any]]:
    """Samples whose prompt leaves at least ``min_new`` tokens to generate on the bundle, each generating at
    most what is left (the same requests on both sides); the others are dropped (the shipped length decides)."""
    from transformers import AutoTokenizer
    from . import retention

    length = int(model["candidate"].get("max_sequence_length") or 0)
    if not length:
        return list(samples)
    name, revision = tokenizer_source(model)
    retention.note_checkpoint_repo_touched(name, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision,
                                              trust_remote_code=bool(model["reference"].get("trust_remote_code")))
    kept = []
    for sample in samples:
        request = dict(sample["request"])
        budget = length - len(tokenizer(
            str(request.get("prompt") or request.get("source_text") or ""),
            add_special_tokens=True)["input_ids"]) - 8
        if budget < min_new:
            continue
        request["max_new_tokens"] = min(int(request.get("max_new_tokens", budget)), budget)
        kept.append({**sample, "request": request, "request_sha": request_sha(request)})
    return kept


# The bundle's own tokenizer may count a pair or a cut document a few tokens apart from Transformers'.
PAIR_MARGIN_TOKENS = 4


def _candidate_tokenizer(model: Mapping[str, Any]) -> Any:
    from transformers import AutoTokenizer
    from . import retention

    name, revision = tokenizer_source(model)
    retention.note_checkpoint_repo_touched(name, revision=revision)
    options = ({"subfolder": model["candidate"]["tokenizer_subfolder"]}
               if model["candidate"].get("tokenizer_subfolder") else {})
    return AutoTokenizer.from_pretrained(name, revision=revision, **options,
                                         trust_remote_code=bool(model["reference"].get("trust_remote_code")))


def _pairs_fitted(model: Mapping[str, Any], samples: Sequence[Mapping[str, Any]],
                  pair_format: str) -> list[dict[str, Any]]:
    """Reranking samples whose documents keep their head, so that each query-document pair, as the bundle's
    reranker forms it (``pair_format`` with ``{query}`` and ``{document}``), fits the bundle's
    max_sequence_length (a margin of PAIR_MARGIN_TOKENS); the same documents go to both sides."""
    length = int(model["candidate"].get("max_sequence_length") or 0)
    if not length:
        return list(samples)
    tokenizer = _candidate_tokenizer(model)
    limit = length - PAIR_MARGIN_TOKENS
    if limit <= 0:
        raise ValueError(f"no room for a query-document pair: max_sequence_length {length} with "
                         f"{PAIR_MARGIN_TOKENS} tokens of margin")

    def excess(query: str, document: str) -> int:
        text = pair_format.format(query=query, document=document)
        return len(tokenizer(text, add_special_tokens=True)["input_ids"]) - limit

    result = []
    for sample in samples:
        request = dict(sample["request"])
        query, documents = str(request["query"]), []
        for document in request["documents"]:
            ids = tokenizer(str(document), add_special_tokens=False)["input_ids"]
            keep, text = len(ids), str(document)
            while keep > 0 and (over := excess(query, text)) > 0:  # decoding can merge tokens: check again
                keep = max(0, keep - over)
                text = tokenizer.decode(ids[:keep], skip_special_tokens=True)
            if excess(query, text) > 0:  # the query and the format alone exceed the bundle
                raise ValueError(f"no room for a query-document pair: sample {sample.get('sample_id')} needs "
                                 f"{excess(query, text)} tokens more than max_sequence_length {length} allows "
                                 f"with {PAIR_MARGIN_TOKENS} tokens of margin")
            documents.append(text)
        request["documents"] = documents
        result.append({**sample, "request": request, "request_sha": request_sha(request)})
    return result


def _head_truncated(model: Mapping[str, Any], samples: Sequence[Mapping[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Samples whose ``prompt`` keeps only its first ``limit`` tokens (the model's tokenizer), fewer when the
    bundle's max_sequence_length cannot hold that many with the tokenizer's special tokens (less the margin)."""
    tokenizer = _candidate_tokenizer(model)
    length = int(model["candidate"].get("max_sequence_length") or 0)
    if length:
        specials = len(tokenizer("", add_special_tokens=True)["input_ids"])
        limit = min(limit, length - specials - PAIR_MARGIN_TOKENS)
    if limit <= 0:  # a negative slice would keep most of the text, an empty one all of it away
        raise ValueError(f"no room for document tokens: limit {limit} (max_sequence_length {length or 'unset'}, "
                         f"{PAIR_MARGIN_TOKENS} tokens of margin)")

    def _fit_decoded(original: str, token_ids: list[int], count: int) -> str:
        decoded = tokenizer.decode(token_ids[:count], skip_special_tokens=True)
        if not length:
            return decoded
        if len(tokenizer(decoded, add_special_tokens=True)["input_ids"]) <= length:
            return decoded
        # Character/protein tokenizers (e.g. ESMC) insert inter-token spaces on decode(), doubling token count.
        if " " not in original:
            compact = "".join(decoded.split())
            if compact and len(tokenizer(compact, add_special_tokens=True)["input_ids"]) <= length:
                return compact
        lo, hi, best = 1, count, ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = tokenizer.decode(token_ids[:mid], skip_special_tokens=True)
            if " " not in original:
                candidate = "".join(candidate.split())
            if candidate and len(tokenizer(candidate, add_special_tokens=True)["input_ids"]) <= length:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        if not best:
            raise ValueError(f"truncated prompt cannot fit max_sequence_length={length}")
        return best

    result = []
    for sample in samples:
        request = dict(sample["request"])
        if isinstance(request.get("prompt"), str):
            original = request["prompt"]
            ids = tokenizer(original, add_special_tokens=False)["input_ids"]
            if len(ids) > limit:
                request["prompt"] = _fit_decoded(original, list(ids), limit)
        result.append({**sample, "request": request, "request_sha": request_sha(request)})
    return result


def _pretokenize_via_reference_python(
    model: Mapping[str, Any],
    prompts: Sequence[str],
    effective: int | None,
    environment: Environment,
    tokenizer_class: str | None = None,
) -> list[list[int]]:
    """Tokenize prompts inside the model's reference Python venv when its tokenizer needs family packages
    (such as rjieba or sacremoses) absent from the orchestrator environment."""
    from .services import _serve_env, reference_python

    python = reference_python(environment, dict(model))
    if not python:
        raise RuntimeError("reference Python environment unavailable for pretokenization")
    source, revision = tokenizer_source(model)
    trust = bool(model.get("reference", {}).get("trust_remote_code"))
    payload = json.dumps(
        {
            "source": source,
            "revision": revision,
            "trust_remote_code": trust,
            "max_length": effective,
            "prompts": list(prompts),
            "tokenizer_class": tokenizer_class,
        }
    )
    script = (
        "import json, sys\n"
        "import transformers\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "src, rev, trust = cfg['source'], cfg['revision'], cfg['trust_remote_code']\n"
        "cls_name = cfg.get('tokenizer_class')\n"
        "if cls_name:\n"
        "    cls = getattr(transformers, cls_name)\n"
        "    tok = cls.from_pretrained(src, revision=rev, trust_remote_code=trust)\n"
        "else:\n"
        "    tok = transformers.AutoTokenizer.from_pretrained(src, revision=rev, trust_remote_code=trust)\n"
        "kw = {'add_special_tokens': True}\n"
        "if cfg['max_length'] is not None:\n"
        "    kw.update(truncation=True, max_length=int(cfg['max_length']))\n"
        "out = [[int(t) for t in tok(p, **kw)['input_ids']] for p in cfg['prompts']]\n"
        "print(json.dumps(out))\n"
    )
    env = _serve_env(environment)
    if not model.get("reference", {}).get("offline"):
        env.pop("HF_HUB_OFFLINE", None)
    completed = subprocess.run(
        [python, "-c", script],
        input=payload,
        capture_output=True,
        text=True,
        cwd=environment.path("repo"),
        env=env,
        timeout=300,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"reference pretokenization failed ({completed.returncode}): {completed.stderr[-500:]}"
        )
    return json.loads(completed.stdout)


def _pretokenized(model: Mapping[str, Any], samples: Sequence[Mapping[str, Any]],
                  limit: int | None = None, *,
                  environment: Environment | None = None,
                  tokenizer_class: str | None = None) -> list[dict[str, Any]]:
    """Replace ``prompt`` with ``token_ids`` from the checkpoint tokenizer, capped to the bundle's
    ``max_sequence_length`` (and ``limit`` when set), so pretokenized-only runtimes and native references
    run on identical token IDs."""
    length = int(model["candidate"].get("max_sequence_length") or 0)
    effective = min(limit, length) if (limit and length) else (limit or length or None)
    if effective is not None and effective <= 0:
        raise ValueError(f"pretokenize requires a positive sequence limit (got {effective})")
    prompts = [
        sample["request"]["prompt"]
        for sample in samples
        if isinstance(sample["request"].get("prompt"), str) and "token_ids" not in sample["request"]
    ]
    encoded_list: list[list[int]] | None = None
    tokenizer: Any = None
    if tokenizer_class and environment is not None:
        encoded_list = _pretokenize_via_reference_python(
            model, prompts, effective, environment, tokenizer_class=tokenizer_class
        )
    else:
        try:
            tokenizer = _candidate_tokenizer(model)
        except Exception:
            if environment is None or not model.get("reference", {}).get("requirements"):
                raise
            encoded_list = _pretokenize_via_reference_python(model, prompts, effective, environment)
    result = []
    encoded_idx = 0
    for sample in samples:
        request = dict(sample["request"])
        if isinstance(request.get("prompt"), str) and "token_ids" not in request:
            prompt = request.pop("prompt")
            if encoded_list is not None:
                ids = [int(token) for token in encoded_list[encoded_idx]]
                encoded_idx += 1
            else:
                kwargs: dict[str, Any] = {"add_special_tokens": True}
                if effective is not None:
                    kwargs.update(truncation=True, max_length=effective)
                ids = [int(token) for token in tokenizer(prompt, **kwargs)["input_ids"]]
            if not ids:
                raise ValueError(f"tokenizer produced empty token_ids for sample {sample.get('sample_id')!r}")
            request["token_ids"] = ids
        result.append({**sample, "request": request, "request_sha": request_sha(request)})
    return result


def _targets(service: Mapping[str, Any], path: str = "") -> list[str]:
    """AIPerf's --url of every copy of the server, one request in flight per copy (round robin)."""
    urls = list(service.get("urls") or [service["url"]])
    return [flag for url in urls for flag in ("--url", f"{url}{path}")] + ["--concurrency", str(len(urls))]


def _arguments(model: Mapping[str, Any], item: Mapping[str, Any], service: Mapping[str, Any], count: int,
               seed: int | None) -> list[str]:
    arguments = ["--endpoint-type", item["endpoint"], *_targets(service),
                 "--tokenizer", tokenizer_source(model)[0],
                 "--accuracy-benchmark", item["plugin"], "--accuracy-n-shots", str(int(item.get("n_shots", 0))),
                 "--request-count", str(count)]
    if tokenizer_source(model)[1]:
        arguments += ["--tokenizer-revision", str(tokenizer_source(model)[1])]
    if model["reference"].get("trust_remote_code"):
        arguments.append("--tokenizer-trust-remote-code")
    if item.get("tasks"):
        arguments += ["--accuracy-tasks", *item["tasks"]]
    if item.get("grader"):
        arguments += ["--accuracy-grader", item["grader"]]
    # The serving base request is the catalog request: greedy as it is unless it samples (top_k 1 or temperature 0;
    # a family may pin its greedy contract, Qwen3-Omni: temperature 1 with top_k 1); a sampling model's runs are
    # repeated with distinct seeds.
    if seed is not None:
        arguments += ["--extra-inputs", f"seed:{seed}"]
    return arguments


def _suite_side(environment: Environment, service: Mapping[str, Any], model: Mapping[str, Any],
                item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], out: Path, *,
                capacity: bool = False) -> dict[str, Any]:
    """A gold suite through AIPerf's trtmc_task endpoint: the observation and timing of every problem."""
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = out.parent / f"{out.name}.inputs.jsonl"
    with open(inputs, "w") as handle:
        for problem in problems:
            handle.write(json.dumps({"text": json.dumps({"request": problem["request"]})}) + "\n")
    compile_kwargs = compile_aiperf_kwargs(environment, service, model, out)
    try:
        run = run_aiperf(environment, out, ["--endpoint-type", "trtmc_task",
                                            *_targets(service, f"/v1/tasks/{model['operation']}"), "--input-file", str(inputs), "--custom-dataset-type", "single_turn",
                                            "--dataset-sampling-strategy", "sequential",
                                            "--request-count", str(len(problems))], timeout_s=run_timeout(environment, model),
                         **compile_kwargs)
    except (FailFastError, subprocess.TimeoutExpired) as error:
        if service.get("mode") == "compile":
            _force_stop_service(service)
            raise CompileBudgetError(f"torch.compile aborted during {item['suite']}: {error}") from error
        raise
    by_request, timing_by_request, rejected, failing = {}, {}, {}, []
    for record in run.raw_records():
        if record.get("status") != 200 or not record.get("responses"):
            reason = capacity_rejection(record) if capacity else None
            if reason and "request" in (record.get("payload") or {}):
                rejected[request_sha(record["payload"]["request"])] = reason
            else:
                failing.append(record)
            continue
        body = json.loads(record["responses"][-1]["text"])
        key = request_sha(record["payload"]["request"])
        by_request[key] = body.get("trtmc_observation") or {}
        if item.get("postprocess") or bool((item.get("gate") or {}).get("keep_artifacts")):
            by_request[key]["artifact_directory"] = str(Path(service["records"]).parent / "scratch" / body["id"])
        timing = body.get("trtmc_timing") or {}
        timing_by_request[key] = {"model_call_ms": float(timing.get("model_call_ms", 0)),
                                  "completion_tokens": by_request[key].get("output_tokens"),
                                  **({"reference_device": timing["reference_device"]} if timing.get("reference_device") else {})}
    observations = {index: by_request[problem["request_sha"]] for index, problem in enumerate(problems)
                    if problem["request_sha"] in by_request}
    found = {index: timing_by_request[problem["request_sha"]] for index, problem in enumerate(problems)
             if problem["request_sha"] in timing_by_request}
    side = {"observations": {"greedy": observations}, "exit": {"greedy": run.exit_code}, "timings": {"greedy": found}}
    out_of_capacity = {index: rejected[problem["request_sha"]] for index, problem in enumerate(problems)
                       if problem["request_sha"] in rejected and problem["request_sha"] not in by_request}
    if out_of_capacity:
        side["rejected"] = {"greedy": out_of_capacity}
    if failing:
        side["failed"] = {"greedy": failed_reason(failing, len(failing))}
    if item.get("postprocess"):
        from .services import reference_python

        postprocess(environment, item, observations, out, python=reference_python(environment, model))
    return side


def postprocess(environment: Environment, item: Mapping[str, Any], observations: dict[int, Any], out: Path, *,
                python: str | None = None) -> None:
    """Augment saved outputs after profiling; a separate process releases its model on exit."""
    import subprocess

    config = item["postprocess"]
    source, target = out.parent / f"{out.name}.postprocess-input.json", out.parent / f"{out.name}.postprocess-output.json"
    source.write_text(json.dumps(observations))
    command = [str(environment.values.get("scoring_python") or python or environment["serve_python"]),
               str(environment.path("repo") / config["script"]), "--input", str(source), "--output", str(target),
               *config.get("arguments", [])]
    with (out.parent / f"{out.name}.postprocess.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       timeout=float(config.get("timeout_s", 14400)))
    updated = {int(index): value for index, value in json.loads(target.read_text()).items()}
    if set(updated) != set(observations):
        raise ValueError("output postprocessing changed the sample identities")
    for index, original in observations.items():
        if any(updated[index].get(key) != value for key, value in original.items()):
            raise ValueError("output postprocessing changed original evidence")
    observations.update(updated)


def run_side(environment: Environment, service: Mapping[str, Any], model: Mapping[str, Any],
             item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], out: Path, *,
             capacity: bool = False) -> dict[str, Any]:
    units = [problem.get("cluster", problem.get("series", index)) for index, problem in enumerate(problems)]
    with execution.workload(item["suite"], "both", units=units):
        return _run_side(environment, service, model, item, problems, out, capacity=capacity)


def _run_side(environment: Environment, service: Mapping[str, Any], model: Mapping[str, Any],
             item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], out: Path, *,
             capacity: bool = False) -> dict[str, Any]:
    """Graded records per repetition ({seed or "greedy": {problem index: record}}) and the AIPerf exits. With
    ``capacity`` (TRTMC's side), problems the bundle rejects as beyond its capacity are recorded apart."""
    if item.get("metric"):
        return _suite_side(environment, service, model, item, problems, out / item["suite"], capacity=capacity)
    count = len(problems)
    runs: dict[str, Any] = {"records": {}, "exit": {}, "timings": {}}
    for seed in item.get("seeds") or [None]:  # smoke too: the seed-mean scorer of a sampled model runs
        name = "greedy" if seed is None else f"seed{seed}"
        run_out = out / f"{item['suite']}-{name}"
        compile_kwargs = compile_aiperf_kwargs(environment, service, model, run_out)
        try:
            run = run_aiperf(environment, run_out, _arguments(model, item, service, count, seed),
                             env=selection_environment(environment, model, item), timeout_s=run_timeout(environment, model),
                             **compile_kwargs)
        except (FailFastError, subprocess.TimeoutExpired) as error:
            if service.get("mode") == "compile":
                _force_stop_service(service)
                raise CompileBudgetError(f"torch.compile aborted during {item['suite']}: {error}") from error
            raise
        side = plugin_side(run, problems, capacity=capacity)
        for key in ("records", "exit", "timings", "token_ids", "rejected", "failed"):
            if key in side:
                runs.setdefault(key, {})[name] = side[key]
    return runs


def plugin_side(run, problems: Sequence[Mapping[str, Any]], *, capacity: bool = False,
                grades: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Read one recorded benchmark pass, keyed by the actual dataset question."""
    indices = run.conversation_indices()
    if len(indices) != len(problems):
        raise ValueError(f"accuracy inputs contain {len(indices)} questions, expected {len(problems)}")

    def index(metadata):
        identity = execution.normalize_sample_id(metadata.get("conversation_id"))
        if identity not in indices:
            raise ValueError(f"accuracy conversation {identity!r} is absent from saved inputs")
        return indices[identity]

    raw = run.raw_records()
    # Rejected capacity stays outside the comparison; other failed requests remain missing answers.
    rejected = {index(record["metadata"]): reason for record in raw
                if capacity and (reason := capacity_rejection(record))}
    failing = [record for record in raw if unanswered(record) and index(record["metadata"]) not in rejected]
    failed = {index(record["metadata"]) for record in failing}
    records = {}
    for record in run.accuracy_records() if grades is None else grades:
        position = index(record)
        if position in failed | set(rejected):
            continue
        if position in records:
            raise ValueError(f"duplicate accuracy conversation {record['conversation_id']!r}")
        expected = str(record.get("expected", "")).strip()
        gold = str(problems[position]["gold"]).strip()
        if expected != gold and record.get("grader_name"):
            # Some graders export a canonical gold (for example normalized
            # sentence punctuation). Validate with that same grader, not a new rule.
            import asyncio

            from aiperf.plugin import plugins
            from aiperf.plugin.enums import PluginType

            grader = plugins.get_class(PluginType.ACCURACY_GRADER, record["grader_name"])(run=None)
            try:
                gold = asyncio.run(grader.grade("", problems[position]["gold"])).ground_truth.strip()
            finally:
                asyncio.run(grader.aclose())
        if expected != gold:
            raise ValueError(f"accuracy conversation {record['conversation_id']!r} has a mismatched gold answer")
        records[position] = record
    side = {"records": records, "exit": run.exit_code, "timings": timings(raw, indices)}
    if diagnostics.current() is not None and _raw_has_token_ids(raw):
        side["token_ids"] = _LazyTokenLookup(run, indices)
    if rejected:
        side["rejected"] = rejected
    if failed:
        side["failed"] = failed_reason(failing, len(failed))
    return side


def unanswered(record: Mapping[str, Any]) -> bool:
    """A request without an answer (an HTTP or transport failure). An HTTP 200 with empty content (AIPerf's
    InvalidInferenceResultError) is an answer: AIPerf grades it, as a wrong one."""
    overflowed = record.get("_overflow_fields") or ()
    if "status" in overflowed or "error" in overflowed:
        return True
    if record.get("status") != 200:
        return True
    error = record.get("error")
    return bool(error) and not (isinstance(error, Mapping) and error.get("type") == "InvalidInferenceResultError")


# Words of TRTMC's prompt-length rejections (the near-capacity request's search).
CAPACITY_WORDS = ("exceed", "capacity", "exhaust")
# TRTMC's rejection of an input beyond the bundle's shipped capacity: exceeding its prompt or cache length or an
# input limit ("prompt exceeds the prefill profile", "exceeds the model's fixed KV cache capacity", "exceeded its
# fixed cache length", "exceeds the bundle's single-segment limit"), not any other rejected request.
CAPACITY_VERB_RE = re.compile(r"\b(?:exceed|exhaust)\w*\b", re.IGNORECASE)
CAPACITY_NOUN_RE = re.compile(
    r"\b(?:prefill profile|kv ?cache|cache length|max_length|max_seq_len"
    r"|max_input_duration|segment limit|engine capacity)",
    re.IGNORECASE,
)


class _CapacityLimitMatcher:
    """Linear-time two-phase matcher equivalent to ``\\b(exceed|exhaust)\\w*\\b.*\\b(<limit>)``
    (matching within a single line without DOTALL and without trailing word boundary on ``<limit>``)
    without quadratic regex backtracking on repeated ``exceed`` tokens."""

    def search(self, text: str) -> re.Match[str] | None:
        pos = 0
        n = len(text)
        while pos < n:
            nl = text.find("\n", pos)
            line_end = n if nl < 0 else nl
            verb = CAPACITY_VERB_RE.search(text, pos, line_end)
            if verb is not None:
                noun = CAPACITY_NOUN_RE.search(text, verb.end(), line_end)
                if noun is not None:
                    return noun
            if nl < 0:
                break
            pos = nl + 1
        return None


CAPACITY_LIMIT = _CapacityLimitMatcher()


def capacity_rejection(record: Mapping[str, Any]) -> str | None:
    """TRTMC's message when it rejected the request (HTTP 422, ``backend_rejected_request``) because the input
    exceeds the bundle's capacity, else None (such a problem is out of scope)."""
    error = record.get("error")
    if record.get("status") != 422 or not isinstance(error, Mapping):
        return None
    try:  # the server's JSON error body inside AIPerf's error
        body = json.loads(error.get("message") or "")["error"]
    except (TypeError, ValueError, KeyError):
        return None
    if not isinstance(body, Mapping):
        return None
    message = str(body.get("message") or "")
    if body.get("code") != "backend_rejected_request" or not CAPACITY_LIMIT.search(message):
        return None
    return message[:300]


def failed_reason(raw_records: Sequence[Mapping[str, Any]], count: int) -> str:
    """How many requests failed, and the first error (e.g. the backend rejecting every request)."""
    first = next((record.get("error") for record in raw_records if unanswered(record)), None)
    message = (first or {}).get("message") if isinstance(first, Mapping) else first
    return f"{count} requests failed: {str(message)[:300]}"


def timings(raw_records: Sequence[Mapping[str, Any]], indices: Mapping[str, int] | None = None) -> dict[int, dict[str, Any]]:
    """Read each problem's model-call time, token counts, and optional reference device."""
    found = {}
    for record in raw_records:
        for response in record.get("responses") or []:
            try:
                body = json.loads(response.get("text") or "")
            except (TypeError, ValueError):
                continue
            timing, usage = body.get("trtmc_timing") or {}, body.get("usage") or {}
            if timing.get("model_call_ms") is not None:
                metadata = record["metadata"]
                position = (indices[execution.normalize_sample_id(metadata["conversation_id"])]
                            if indices is not None else int(metadata["session_num"]))
                found[position] = {"model_call_ms": float(timing["model_call_ms"]),
                                   "prompt_tokens": usage.get("prompt_tokens"),
                                   "completion_tokens": usage.get("completion_tokens"),
                                   **({"reference_device": timing["reference_device"]} if timing.get("reference_device") else {})}
    return found


def _raw_has_token_ids(raw_records: Sequence[Mapping[str, Any]]) -> bool:
    """Fast check for whether any raw response payload carries ``trtmc_observation.token_ids``."""
    for record in raw_records:
        for response in record.get("responses") or []:
            text = response.get("text")
            if isinstance(text, str) and "token_ids" in text:
                return True
    return False


def _extract_record_token_ids(
    record: Mapping[str, Any],
    indices: Mapping[str, int] | None,
    allowed_positions: Collection[int] | None = None,
) -> tuple[int, list[int]] | None:
    metadata = record.get("metadata") or {}
    try:
        position = (
            indices[execution.normalize_sample_id(metadata["conversation_id"])]
            if indices is not None
            else int(metadata["session_num"])
        )
    except (KeyError, TypeError, ValueError):
        return None
    if allowed_positions is not None and position not in allowed_positions:
        return None
    for response in record.get("responses") or []:
        text = response.get("text")
        if not isinstance(text, str) or "token_ids" not in text:
            continue
        try:
            body = json.loads(text)
        except (TypeError, ValueError):
            continue
        obs = body.get("trtmc_observation")
        tids = obs.get("token_ids") if isinstance(obs, Mapping) else None
        if not isinstance(tids, list):
            continue
        try:
            return position, [int(t) for t in tids]
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def _response_token_ids(
    raw_records: Sequence[Mapping[str, Any]],
    indices: Mapping[str, int] | None = None,
    *,
    positions: Collection[int] | None = None,
) -> dict[int, list[int]]:
    """Extract generated token_ids when response bodies include ``trtmc_observation.token_ids``.

    When ``positions`` is given, only those problem indices are parsed and retained so corpus-sized
    token arrays are never copied into memory for unselected samples.
    """
    allowed = set(positions) if positions is not None else None
    found: dict[int, list[int]] = {}
    for record in raw_records:
        extracted = _extract_record_token_ids(record, indices, allowed)
        if extracted is not None:
            pos, tids = extracted
            found[pos] = tids
    return found


class _LazyTokenLookup(Mapping[int, list[int]]):
    """On-demand token_ids accessor that extracts full sequences only for selected diagnostic rows.

    Retains only the run handle and index mapping (~O(1) memory relative to token counts) instead of
    copying every sample's token array across the entire corpus.
    """

    def __init__(
        self,
        run: Any,
        indices: Mapping[str, int] | None,
        *,
        keep: Sequence[int] | None = None,
    ) -> None:
        self._run = run
        self._indices = indices
        self._keep: tuple[int, ...] | None = tuple(keep) if keep is not None else None
        self._cache: dict[int, list[int] | None] = {}

    def remap(self, keep: Sequence[int]) -> "_LazyTokenLookup":
        if self._keep is None:
            mapped_keep = [int(old) for old in keep]
        else:
            mapped_keep = [self._keep[int(old)] for old in keep if 0 <= int(old) < len(self._keep)]
        return _LazyTokenLookup(self._run, self._indices, keep=mapped_keep)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _to_orig(self, pos: int) -> int | None:
        if self._keep is None:
            return pos
        if 0 <= pos < len(self._keep):
            return self._keep[pos]
        return None

    def prefetch(self, positions: Collection[int]) -> None:
        orig_to_local: dict[int, int] = {}
        for pos in positions:
            if pos in self._cache:
                continue
            orig = self._to_orig(pos)
            if orig is not None:
                orig_to_local[orig] = pos
        if not orig_to_local:
            return
        needed_orig = set(orig_to_local)
        extracted: dict[int, list[int]] = {}
        run_dir = getattr(self._run, "directory", None)
        if isinstance(run_dir, (str, Path)) and Path(run_dir).is_dir():
            from .aiperf_runner import _walk_matching

            exit_code = int(getattr(self._run, "exit_code", 0) or 0)
            try:
                walked = _walk_matching(Path(run_dir))
                merged, shards = walked["merged"], walked["shards"]
                if exit_code != 0:
                    paths = [*merged, *shards]
                else:
                    non_empty_merged = [p for p in merged if p.is_file() and p.stat().st_size > 0]
                    paths = non_empty_merged or shards or merged
                errors_mode = "replace" if exit_code != 0 else "strict"
                for path in paths:
                    try:
                        with open(path, "rb") as handle:
                            for raw_line in handle:
                                # Match both raw "token_ids" and JSON-escaped \"token_ids\" inside responses[].text.
                                if b"token_ids" not in raw_line:
                                    continue
                                stripped = raw_line.strip()
                                if not stripped:
                                    continue
                                try:
                                    item = json.loads(stripped.decode("utf-8", errors=errors_mode))
                                except ValueError:
                                    continue
                                if not isinstance(item, dict):
                                    continue
                                if (item.get("metadata") or {}).get("benchmark_phase") != "profiling":
                                    continue
                                got = _extract_record_token_ids(item, self._indices, needed_orig)
                                if got is not None:
                                    extracted[got[0]] = got[1]
                    except OSError as exc:
                        diagnostics.record_error("lazy_token_lookup_read", exc)
                        continue
            except OSError as exc:
                diagnostics.record_error("lazy_token_lookup_scan", exc)
                extracted = {}
        else:
            try:
                raw = self._run.raw_records()
            except Exception as exc:  # noqa: BLE001 - diagnostic token lookup must never break judging
                diagnostics.record_error("lazy_token_lookup_raw_records", exc)
                raw = []
            extracted = _response_token_ids(raw, self._indices, positions=needed_orig)
        for orig, local in orig_to_local.items():
            self._cache[local] = extracted.get(orig)

    def get(self, key: int, default: Any = None) -> Any:
        if not isinstance(key, int):
            return default
        if key not in self._cache:
            self.prefetch((key,))
        val = self._cache.get(key)
        return default if val is None else val

    def __getitem__(self, key: int) -> list[int]:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __iter__(self) -> Iterator[int]:
        return iter(k for k, v in self._cache.items() if v is not None)

    def __len__(self) -> int:
        return sum(1 for v in self._cache.values() if v is not None)


def workload_perf(candidate: Mapping[int, Mapping[str, Any]], native: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Model-call time on the benchmark's own requests, over the problems both sides answered with the
    same number of tokens (informational: the Perf performance gate times the catalog request)."""
    pairs = [(candidate[index], native[index]) for index in sorted(set(candidate) & set(native))
             if candidate[index].get("completion_tokens") == native[index].get("completion_tokens")]
    if not pairs:
        return {"pairs": 0}
    mine = statistics.median(item["model_call_ms"] for item, _ in pairs)
    theirs = statistics.median(item["model_call_ms"] for _, item in pairs)
    # The TRTMC backend does not count prompt tokens (0): the native side's count.
    prompts = [theirs_item.get("prompt_tokens") or item.get("prompt_tokens") for item, theirs_item in pairs]
    prompts = [value for value in prompts if value]
    result = {"pairs": len(pairs), "trtmc_p50_ms": round(mine, 2), "native_p50_ms": round(theirs, 2),
              "prompt_tokens_p50": statistics.median(prompts) if prompts else None}
    if any(item.get("reference_device") == "cpu" for item in native.values()):
        return {**result, "light": "white", "note": CPU_REFERENCE_TIMING}
    return {**result, "speedup": round(theirs / mine, 3) if mine else None,
            "light": light(mine, theirs, WORKLOAD_MARGIN_PERCENT) if mine and theirs else "white"}


NO_ANSWER = "(no TRTMC answer)"
# Corpus metrics where a missing TRTMC output scores as an empty one (an empty transcript or translation).
EMPTY_ANSWERS = {"wer": {"text": ""}, "cer": {"text": ""}, "chrf": {"text": ""}}


def _unanswered_note(count: int, candidate: Mapping[str, Any]) -> str:
    reason = next(iter((candidate.get("failed") or {}).values()), "")
    return f"{count} problems without a TRTMC answer are counted as wrong" + (f" ({reason})" if reason else "")


def _missing_as_wrong(candidate: Mapping[str, Any], native: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """``candidate`` with a wrong answer for every problem the native side answered and TRTMC did not: a
    request TRTMC failed or rejected is TRTMC's miss, not missing evidence (a native miss stays one)."""
    records, missed = {}, set()
    for name, theirs in (native.get("records") or {}).items():
        mine = dict((candidate.get("records") or {}).get(name) or {})
        for index in theirs:
            if index not in mine:
                mine[index] = {
                    "passed": False,
                    "unparsed": False,
                    "missing": True,
                    "failure_kind": "missing_output",
                    "actual": NO_ANSWER,
                }
                missed.add(index)
        records[name] = mine
    if not missed:
        return dict(candidate), None
    filled = {**candidate, "records": {**(candidate.get("records") or {}), **records}}
    return filled, _unanswered_note(len(missed), candidate)


def _correct(record: Mapping[str, Any] | None) -> bool | None:
    return None if record is None else bool(record.get("passed"))


def _record_failure_kind(record: Mapping[str, Any]) -> str:
    explicit = record.get("failure_kind")
    if isinstance(explicit, str) and explicit in diagnostics.FAILURE_KINDS:
        return explicit
    if record.get("missing") or record.get("actual") == NO_ANSWER:
        return "missing_output"
    if record.get("unparsed"):
        return "parse_error"
    return "tolerance_exceeded"


def _paired(problems: Sequence[Mapping[str, Any]], candidate: Mapping[int, Any],
            native: Mapping[int, Any], *,
            candidate_observations: Mapping[int, Any] | None = None,
            native_observations: Mapping[int, Any] | None = None,
            candidate_tokens: Mapping[int, Any] | None = None,
            native_tokens: Mapping[int, Any] | None = None,
            candidate_timings: Mapping[int, Any] | None = None,
            native_timings: Mapping[int, Any] | None = None,
            rejected_indices: Mapping[int, str] | None = None,
            collect_diagnostics: bool = False) -> dict[str, Any]:
    counts = Counter()
    per_task: dict[str, Counter] = defaultdict(Counter)
    examples = []
    failure_acc = diagnostics.FailureAccumulator()
    passing_controls = []
    pending_failures: list[
        tuple[str, int, str, Mapping[str, Any], str, Mapping[str, Any] | None, Mapping[str, Any] | None]
    ] = []
    pending_controls: list[tuple[int, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
    rejected_map = rejected_indices or {}
    for index, problem in enumerate(problems):
        cand_raw, nat_raw = candidate.get(index), native.get(index)
        mine, theirs = _correct(cand_raw), _correct(nat_raw)
        if mine is None or theirs is None:
            counts["missing_trtmc" if mine is None else "missing_native"] += 1
            if collect_diagnostics:
                sample_id = f"{problem['task']}/{index}"
                if mine is None and index in rejected_map:
                    diag_kind = "capacity_rejected"
                    diag_explanation = (
                        f"capacity rejected: {rejected_map[index]}"
                        + (" (native also missing)" if theirs is None else "")
                    )
                elif mine is None and theirs is None:
                    diag_kind = "missing_output"
                    diag_explanation = "missing TRTMC and native answers"
                elif mine is None:
                    diag_kind = "missing_output"
                    diag_explanation = "missing TRTMC answer (no paired grade record)"
                else:
                    diag_kind = "missing_output"
                    diag_explanation = "missing native answer (no paired grade record)"
                if len(pending_failures) < failure_acc.cap:
                    pending_failures.append((
                        diag_kind,
                        index,
                        sample_id,
                        problem,
                        diag_explanation,
                        cand_raw if isinstance(cand_raw, Mapping) else None,
                        nat_raw if isinstance(nat_raw, Mapping) else None,
                    ))
                else:
                    failure_acc.total += 1
                    failure_acc.kind_counts[diag_kind] += 1
            continue
        key = {(True, True): "both_correct", (True, False): "trtmc_only", (False, True): "native_only",
               (False, False): "both_wrong"}[(mine, theirs)]
        counts[key] += 1
        per_task[problem["task"]][key] += 1
        is_missing = bool(candidate[index].get("missing")) or candidate[index].get("actual") == NO_ANSWER
        counts["trtmc_missing"] += is_missing
        counts["trtmc_unparsed"] += bool(candidate[index].get("unparsed")) and not is_missing
        counts["native_unparsed"] += bool(native[index].get("unparsed"))
        if key == "native_only":
            fkind = _record_failure_kind(candidate[index])
            sample_id = f"{problem['task']}/{index}"
            if fkind == "missing_output" and index in rejected_map:
                diag_kind = "capacity_rejected"
                diag_explanation = f"capacity rejected: {rejected_map[index]}"
            else:
                diag_kind = fkind
                diag_explanation = (
                    f"native correct, TRTMC missing answer (gold {str(problem['gold'])[:80]!r})"
                    if fkind == "missing_output"
                    else f"native correct, TRTMC unparsed (gold {str(problem['gold'])[:80]!r})"
                    if fkind == "parse_error"
                    else f"native correct, TRTMC wrong (gold {str(problem['gold'])[:80]!r})"
                )
            explanation = (
                f"native correct, TRTMC missing answer (gold {str(problem['gold'])[:80]!r})"
                if fkind == "missing_output"
                else f"native correct, TRTMC unparsed (gold {str(problem['gold'])[:80]!r})"
                if fkind == "parse_error"
                else f"native correct, TRTMC wrong (gold {str(problem['gold'])[:80]!r})"
            )
            if len(examples) < 5:
                examples.append({
                    "sample_id": sample_id,
                    "failure_kind": fkind,
                    "explanation": explanation,
                    "actual": str(candidate[index].get("actual"))[:200],
                    "expected": str(native[index].get("actual"))[:200],
                })
            if collect_diagnostics:
                if len(pending_failures) < failure_acc.cap:
                    pending_failures.append((
                        diag_kind, index, sample_id, problem, diag_explanation, candidate[index], native[index]
                    ))
                else:
                    failure_acc.total += 1
                    failure_acc.kind_counts[diag_kind] += 1
        elif collect_diagnostics and key == "both_correct" and len(pending_controls) < diagnostics.MAX_PASSING_CONTROLS:
            pending_controls.append((index, problem, candidate[index], native[index]))
    if collect_diagnostics and (pending_failures or pending_controls):
        selected_indices = {item[1] for item in pending_failures} | {item[0] for item in pending_controls}

        def _collect_paired_diagnostics() -> None:
            cand_tok = candidate_tokens
            nat_tok = native_tokens
            try:
                if isinstance(cand_tok, _LazyTokenLookup):
                    try:
                        cand_tok.prefetch(selected_indices)
                    except Exception as exc:  # noqa: BLE001 - optional token enrichment must not drop failure rows
                        diagnostics.record_error("paired_candidate_token_prefetch", exc)
                        cand_tok = None
                if isinstance(nat_tok, _LazyTokenLookup):
                    try:
                        nat_tok.prefetch(selected_indices)
                    except Exception as exc:  # noqa: BLE001 - optional token enrichment must not drop failure rows
                        diagnostics.record_error("paired_native_token_prefetch", exc)
                        nat_tok = None
                for diag_kind, idx, sid, prob, exp, cand_rec, nat_rec in pending_failures:
                    def _make_row(
                        idx: int = idx,
                        sid: str = sid,
                        prob: Mapping[str, Any] = prob,
                        exp: str = exp,
                        cand_rec: Mapping[str, Any] | None = cand_rec,
                        nat_rec: Mapping[str, Any] | None = nat_rec,
                        cand_tok: Any = cand_tok,
                        nat_tok: Any = nat_tok,
                    ) -> dict[str, Any]:
                        cand_obs = _diagnostic_record_obs(
                            cand_rec, (candidate_observations or {}).get(idx), (cand_tok or {}).get(idx)
                        )
                        nat_obs = _diagnostic_record_obs(
                            nat_rec, (native_observations or {}).get(idx), (nat_tok or {}).get(idx)
                        )
                        row: dict[str, Any] = {
                            "index": idx,
                            "sample_id": sid,
                            "task": prob["task"],
                            "explanation": exp,
                            "actual": str(cand_rec.get("actual"))[:240] if isinstance(cand_rec, Mapping) else None,
                            "expected": str(nat_rec.get("actual"))[:240] if isinstance(nat_rec, Mapping) else None,
                            "input_boundary": diagnostics.summarize_input(prob, idx),
                            "candidate_boundary": diagnostics.summarize_observation(
                                cand_obs, timing=(candidate_timings or {}).get(idx)
                            ),
                            "native_boundary": diagnostics.summarize_observation(
                                nat_obs, timing=(native_timings or {}).get(idx)
                            ),
                        }
                        diff = diagnostics.summarize_pair_diff(cand_obs, nat_obs)
                        if diff:
                            row["diff"] = diff
                        return row

                    failure_acc.add(diag_kind, _make_row, fallback={"index": idx, "sample_id": sid, "explanation": exp})
                for idx, prob, cand_rec, nat_rec in pending_controls:
                    def _add_ctrl(
                        idx: int = idx,
                        prob: Mapping[str, Any] = prob,
                        cand_rec: Mapping[str, Any] = cand_rec,
                        nat_rec: Mapping[str, Any] = nat_rec,
                        cand_tok: Any = cand_tok,
                        nat_tok: Any = nat_tok,
                    ) -> None:
                        cand_obs = _diagnostic_record_obs(
                            cand_rec, (candidate_observations or {}).get(idx), (cand_tok or {}).get(idx)
                        )
                        nat_obs = _diagnostic_record_obs(
                            nat_rec, (native_observations or {}).get(idx), (nat_tok or {}).get(idx)
                        )
                        passing_controls.append({
                            "index": idx,
                            "sample_id": f"{prob['task']}/{idx}",
                            "input_boundary": diagnostics.summarize_input(prob, idx),
                            "candidate_boundary": diagnostics.summarize_observation(
                                cand_obs, timing=(candidate_timings or {}).get(idx)
                            ),
                            "native_boundary": diagnostics.summarize_observation(
                                nat_obs, timing=(native_timings or {}).get(idx)
                            ),
                        })

                    diagnostics.safe_record("paired_control", _add_ctrl)
            finally:
                if isinstance(candidate_tokens, _LazyTokenLookup):
                    candidate_tokens.clear_cache()
                if isinstance(native_tokens, _LazyTokenLookup):
                    native_tokens.clear_cache()

        diagnostics.safe_record("paired_diagnostics", _collect_paired_diagnostics)
    return {
        "counts": dict(counts),
        "per_task": per_task,
        "examples": examples,
        "failure_acc": failure_acc,
        "passing_controls": passing_controls,
    }


def _diagnostic_record_obs(
    record: Mapping[str, Any] | None, observation: Any, token_ids: Any
) -> dict[str, Any] | None:
    if record is None and observation is None and token_ids is None:
        return None
    merged: dict[str, Any] = {}
    if isinstance(observation, Mapping):
        merged.update(observation)
    if isinstance(record, Mapping):
        for key in ("actual", "passed", "unparsed", "missing", "model_output"):
            if key in record and key not in merged:
                merged[key] = record[key]
    if isinstance(token_ids, list) and "token_ids" not in merged:
        merged["token_ids"] = token_ids
    return merged


def status(entry: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Compare the conversion's scored difference, regardless of native absolute capability.

    Old reports may carry ``min_native``; it no longer overrides the difference
    test. Missing answers retain their own outcome. An ``inconclusive`` test of a report written before
    pass/fail-only judging is decided on its measured regression.
    """
    metrics, gate = entry.get("metrics") or {}, entry.get("gate") or {}
    expected, paired = int(entry.get("expected_samples") or 0), int(entry.get("samples") or 0)
    if paired < expected:
        return "error", [f"{expected - paired} of {expected} problems lack a graded answer on one side"
                         + (f" ({metrics['failed']})" if metrics.get("failed") else "")]
    native = metrics.get("native_score")
    test = metrics.get("test") or {}
    if test.get("outcome") is None:
        return "error", ["no non-inferiority outcome"]
    result = test["outcome"]
    if result == "inconclusive":
        result = noninferiority.outcome(float(test.get("regression_points", 0.0)), noninferiority.margin(gate, native))
    reasons = [] if result == "pass" else [
        f"regression {test.get('regression_points', 0.0):+.3f} points against margin "
        f"{noninferiority.margin(gate, native):g}: {result}"]
    guard_reasons = [str(reason) for reason in metrics.get("guard_reasons") or ()]
    if guard_reasons:
        return "fail", [*reasons, *guard_reasons] if result != "pass" else guard_reasons
    return result, reasons


def binary_test(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The non-inferiority outcome of a right/wrong entry from its recorded counts or per-problem
    regressions (so a re-judge under a new gate needs no rerun)."""
    gate, metrics = entry.get("gate") or {}, entry.get("metrics") or {}
    delta = noninferiority.margin(gate, metrics.get("native_score"))
    if metrics.get("per_problem_regression") is not None:
        return noninferiority.paired_means(metrics["per_problem_regression"], delta)
    counts = entry.get("counts") or {}
    return noninferiority.binary(counts.get("native_only", 0), counts.get("trtmc_only", 0), int(entry.get("samples") or 0),
                                 delta)


def _graded(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], side: Mapping[str, Any]) -> dict[str, Any]:
    """A gold suite's observations graded right/wrong by a binary metric, as AIPerf records look."""
    grade = gold_metrics.BINARY[item["metric"]]
    records = {}
    for name, observations in side["observations"].items():
        records[name] = {}
        for index, observation in observations.items():
            correct, answer = grade(problems[index]["gold"], observation, problems[index].get("task"))
            records[name][index] = {"passed": correct, "unparsed": not answer, "actual": answer}
    return {**side, "records": records}


def _pair_diff_differs(pair_diff: Mapping[str, Any] | None) -> bool:
    if not isinstance(pair_diff, Mapping):
        return False
    for dv in pair_diff.values():
        if isinstance(dv, Mapping):
            if (
                dv.get("identical") is False
                or dv.get("non_finite")
                or dv.get("diff_overflow")
                or dv.get("length_mismatch")
            ):
                return True
            if isinstance(dv.get("max_abs_diff"), (int, float)) and dv["max_abs_diff"] > 1e-9:
                return True
            if isinstance(dv.get("delta"), (int, float)) and abs(dv["delta"]) > 1e-9:
                return True
    return False


def _complete_comparable_corpus_indices(
    metric: str,
    problems: Sequence[Mapping[str, Any]],
    comparable_set: set[int],
) -> tuple[list[int], int]:
    """Return ``(complete_indices, min_units_for_grouped_stat)`` preserving structural grouping for
    multi-sample metrics (e.g. ``sts_spearman`` sentence pairs, ``retrieval_ndcg`` query/doc blocks)."""
    if metric == "sts_spearman":
        complete: list[int] = []
        for idx in range(0, len(problems) - 1, 2):
            if idx in comparable_set and (idx + 1) in comparable_set:
                complete.extend((idx, idx + 1))
        return complete, 3
    if metric == "retrieval_ndcg":
        complete = []
        idx = 0
        while idx < len(problems):
            if problems[idx].get("task") != "query":
                idx += 1
                continue
            end = idx + 1
            while end < len(problems) and problems[end].get("task") == "document":
                end += 1
            if end > idx + 1 and all(k in comparable_set for k in range(idx, end)):
                complete.extend(range(idx, end))
            idx = end
        return complete, 1
    if metric == "retrieval_ndcg10":
        documents = [idx for idx, problem in enumerate(problems) if problem.get("task") == "document"]
        queries = [idx for idx, problem in enumerate(problems) if problem.get("task") == "query" and idx in comparable_set]
        if documents and queries and all(idx in comparable_set for idx in documents):
            keep = set(documents) | set(queries)
            return [idx for idx in range(len(problems)) if idx in keep], 1
        return [], 1
    return sorted(comparable_set), 1


def judge_corpus(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any],
                 native: Mapping[str, Any]) -> dict[str, Any]:
    """The entry of a corpus metric (WER, chrF, Spearman, mAP): both sides' statistic and the bootstrap
    outcome."""
    expected = len(problems)
    raw_mine = candidate["observations"]["greedy"]
    raw_theirs = native["observations"]["greedy"]
    answered_mine = gold_metrics.answered(item["metric"], problems, raw_mine)
    theirs = gold_metrics.answered(item["metric"], problems, raw_theirs)
    missed = sorted(set(theirs) - set(answered_mine)) if item["metric"] in EMPTY_ANSWERS else []
    missed_set = set(missed)
    mine = {**answered_mine, **{index: dict(EMPTY_ANSWERS[item["metric"]]) for index in missed}}
    paired = len(set(mine) & set(theirs))
    entry: dict[str, Any] = {"suite": item["suite"], "source": "absolute", "benchmark": item["metric"],
                             "endpoint": "trtmc_task", "expected_samples": expected, "samples": paired, "passed": None,
                             "gate": dict(item["gate"]),
                             "aiperf_exit": {"trtmc": candidate["exit"], "native": native["exit"]}}
    beyond_map = rejected(candidate)
    if paired < expected:
        entry["status"], entry["reasons"] = "error", [f"{expected - paired} of {expected} problems lack a usable output "
                                                      "on one side"]
        def _record_corpus_error() -> None:
            utterance_ledger = None
            err_controls: list[dict[str, Any]] = []
            cand_malformed_set = {idx for idx in range(expected) if idx in raw_mine and idx not in answered_mine}
            nat_malformed_set = {idx for idx in range(expected) if idx in raw_theirs and idx not in theirs}
            cand_missing_set = {idx for idx in range(expected) if idx not in answered_mine}
            extra_error_diag: dict[str, Any] = {}
            if item["metric"] in ("wer", "cer"):
                utterance_ledger, err_acc, err_controls = diagnostics.build_utterance_ledger_with_failures(
                    problems,
                    raw_mine,
                    raw_theirs,
                    metric=item["metric"],
                    missed_indices=cand_missing_set,
                    malformed_indices=cand_malformed_set,
                    native_malformed_indices=nat_malformed_set,
                    rejected_indices=beyond_map,
                    candidate_timings=(candidate.get("timings") or {}).get("greedy"),
                    native_timings=(native.get("timings") or {}).get("greedy"),
                    missing_explanation="missing TRTMC usable output",
                    include_boundary_summaries=True,
                )
            else:
                err_acc = diagnostics.FailureAccumulator()
                comparable_indices: list[int] = []
                for idx in range(expected):
                    cand_ok = idx in answered_mine
                    nat_ok = idx in theirs
                    if cand_ok and nat_ok:
                        comparable_indices.append(idx)
                        continue
                    cand_plain_missing = False
                    if not cand_ok:
                        if idx in cand_malformed_set:
                            fkind, explanation = "parse_error", "malformed TRTMC output (failed metric answer schema)"
                        elif idx in beyond_map:
                            fkind, explanation = "capacity_rejected", f"capacity rejected: {beyond_map[idx]}"
                        else:
                            cand_plain_missing = True
                            fkind = "missing_output"
                            explanation = (
                                "missing TRTMC usable output (native also missing)"
                                if (not nat_ok and idx not in nat_malformed_set)
                                else "missing TRTMC usable output"
                            )
                        err_acc.add(
                            fkind,
                            lambda i=idx, exp=explanation: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id") or i),
                                "explanation": exp,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(raw_theirs.get(i)),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": explanation},
                        )
                    if not nat_ok and (idx in nat_malformed_set or not cand_plain_missing):
                        if idx in nat_malformed_set:
                            nfkind, nexp = "parse_error", "malformed native output (failed metric answer schema)"
                        else:
                            nfkind, nexp = "missing_output", "missing native usable output"
                        err_acc.add(
                            nfkind,
                            lambda i=idx, exp=nexp: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id") or i),
                                "explanation": exp,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(raw_theirs.get(i)),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": nexp},
                        )
                if comparable_indices:
                    comparable_set = set(comparable_indices)
                    complete_indices, min_grouped_units = _complete_comparable_corpus_indices(
                        item["metric"], problems, comparable_set
                    )
                    complete_pos = {idx: pos for pos, idx in enumerate(complete_indices)}
                    units_of, statistic, higher = gold_metrics.CORPUS[item["metric"]]
                    mine_units: Sequence[Any] | None = None
                    theirs_units: Sequence[Any] | None = None
                    if complete_indices:
                        sub_problems = [problems[i] for i in complete_indices]
                        sub_mine = {pos: answered_mine[i] for pos, i in enumerate(complete_indices)}
                        sub_theirs = {pos: theirs[i] for pos, i in enumerate(complete_indices)}
                        try:
                            if item["metric"] in gold_metrics.PARAMETRIC:
                                mine_units = units_of(sub_problems, sub_mine, item.get("metric_params") or {})
                                theirs_units = units_of(sub_problems, sub_theirs, item.get("metric_params") or {})
                            else:
                                mine_units = units_of(sub_problems, sub_mine)
                                theirs_units = units_of(sub_problems, sub_theirs)
                        except Exception:  # noqa: BLE001 - diagnostic scoring must never break corpus error path
                            mine_units = None
                            theirs_units = None
                    aligned_units = (
                        mine_units is not None
                        and theirs_units is not None
                        and len(mine_units) == len(complete_indices)
                        and len(theirs_units) == len(complete_indices)
                        and item["metric"] not in STRUCTURED_METRICS
                    )
                    grouped_cand_score: float | None = None
                    grouped_nat_score: float | None = None
                    grouped_reg: float | None = None
                    if (
                        mine_units is not None
                        and theirs_units is not None
                        and len(mine_units) >= min_grouped_units
                        and len(theirs_units) >= min_grouped_units
                    ):
                        try:
                            gcs = diagnostics._safe_float(statistic(mine_units))
                            gns = diagnostics._safe_float(statistic(theirs_units))
                            if gcs is not None and gns is not None and math.isfinite(gcs) and math.isfinite(gns):
                                grouped_cand_score, grouped_nat_score = gcs, gns
                                gdiff = (gns - gcs) if higher else (gcs - gns)
                                if math.isfinite(gdiff):
                                    grouped_reg = gdiff
                                    extra_error_diag["comparable_subset_metrics"] = {
                                        "complete_samples": len(complete_indices),
                                        "complete_units": len(mine_units),
                                        "candidate_score": gcs,
                                        "native_score": gns,
                                        "regression": gdiff,
                                    }
                        except Exception:  # noqa: BLE001 - best-effort grouped comparison
                            pass
                    for idx in comparable_indices:
                        pos = complete_pos.get(idx)
                        cand_score: float | None = None
                        nat_score: float | None = None
                        reg: float | None = None
                        if aligned_units and pos is not None:
                            try:
                                cs = diagnostics._safe_float(statistic([mine_units[pos]]))  # type: ignore[index]
                                ns = diagnostics._safe_float(statistic([theirs_units[pos]]))  # type: ignore[index]
                                if cs is not None and ns is not None and math.isfinite(cs) and math.isfinite(ns):
                                    cand_score, nat_score = cs, ns
                                    diff_score = (ns - cs) if higher else (cs - ns)
                                    if math.isfinite(diff_score):
                                        reg = diff_score
                            except Exception:  # noqa: BLE001 - multi-sample-only stats (e.g. spearman)
                                pass
                        if reg is not None and reg > 1e-12:
                            exp = (
                                f"{item['metric']} regression: candidate {cand_score:.6g} vs "
                                f"native {nat_score:.6g} (delta {reg:.6g})"
                            )
                            err_acc.add(
                                "tolerance_exceeded",
                                lambda i=idx, e=exp, cs_v=cand_score, ns_v=nat_score, rg=reg: {
                                    "index": i,
                                    "sample_id": str(problems[i].get("sample_id") or i),
                                    "explanation": e,
                                    "candidate_score": cs_v,
                                    "native_score": ns_v,
                                    "regression": rg,
                                    "input_boundary": diagnostics.summarize_input(problems[i], i),
                                    "candidate_boundary": diagnostics.summarize_observation(
                                        raw_mine.get(i), timing=(candidate.get("timings") or {}).get("greedy", {}).get(i)
                                    ),
                                    "native_boundary": diagnostics.summarize_observation(
                                        raw_theirs.get(i), timing=(native.get("timings") or {}).get("greedy", {}).get(i)
                                    ),
                                    **({"diff": d} if (d := diagnostics.summarize_pair_diff(raw_mine.get(i), raw_theirs.get(i))) else {}),
                                },
                                fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": exp},
                            )
                        elif reg is not None:
                            if len(err_controls) < diagnostics.MAX_PASSING_CONTROLS:
                                err_controls.append({
                                    "index": idx,
                                    "sample_id": str(problems[idx].get("sample_id") or idx),
                                    "candidate_score": cand_score,
                                    "native_score": nat_score,
                                    "input_boundary": diagnostics.summarize_input(problems[idx], idx),
                                    "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(idx)),
                                    "native_boundary": diagnostics.summarize_observation(raw_theirs.get(idx)),
                                })
                        elif pos is not None and grouped_reg is not None:
                            pair_diff = diagnostics.summarize_pair_diff(raw_mine.get(idx), raw_theirs.get(idx))
                            differs = _pair_diff_differs(pair_diff)
                            if grouped_reg > 1e-12 and differs:
                                exp = (
                                    f"{item['metric']} grouped regression on comparable subset "
                                    f"(candidate {grouped_cand_score:.6g} vs native {grouped_nat_score:.6g}, "
                                    f"delta {grouped_reg:.6g}); sample output differs"
                                )
                                err_acc.add(
                                    "tolerance_exceeded",
                                    lambda i=idx, e=exp, pd=pair_diff, gcs_v=grouped_cand_score, gns_v=grouped_nat_score, grg=grouped_reg: {
                                        "index": i,
                                        "sample_id": str(problems[i].get("sample_id") or i),
                                        "explanation": e,
                                        "grouped_candidate_score": gcs_v,
                                        "grouped_native_score": gns_v,
                                        "grouped_regression": grg,
                                        "input_boundary": diagnostics.summarize_input(problems[i], i),
                                        "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(i)),
                                        "native_boundary": diagnostics.summarize_observation(raw_theirs.get(i)),
                                        **({"diff": pd} if pd else {}),
                                    },
                                    fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": exp},
                                )
                            elif grouped_reg <= 1e-12 and not differs and len(err_controls) < diagnostics.MAX_PASSING_CONTROLS:
                                err_controls.append({
                                    "index": idx,
                                    "sample_id": str(problems[idx].get("sample_id") or idx),
                                    "grouped_candidate_score": grouped_cand_score,
                                    "grouped_native_score": grouped_nat_score,
                                    "input_boundary": diagnostics.summarize_input(problems[idx], idx),
                                    "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(idx)),
                                    "native_boundary": diagnostics.summarize_observation(raw_theirs.get(idx)),
                                    **({"diff": pair_diff} if pair_diff else {}),
                                })
            diagnostics.record_suite(diagnostics.build_suite_record(
                suite=item["suite"],
                source="absolute",
                benchmark=item["metric"],
                metric=item["metric"],
                status="error",
                expected_samples=expected,
                samples=paired,
                failures=err_acc.rows,
                total_failures=err_acc.total,
                failure_kind_counts=err_acc.kind_counts,
                passing_controls=err_controls,
                utterance_ledger=utterance_ledger,
                extra=extra_error_diag or None,
            ))

        diagnostics.safe_record("corpus_error", _record_corpus_error)
        return entry
    comparison = gold_metrics.compare_corpus(item["metric"], problems, mine, theirs, item["gate"], item.get("metric_params"))
    test = {key: comparison[key] for key in ("outcome", "regression_points", "margin_points", "excess_interval90",
                                             "clusters", "resamples", "block", "reason") if key in comparison}
    entry["metrics"] = {"trtmc_score": comparison["trtmc"], "native_score": comparison["native"],
                        "higher_is_better": comparison["higher_is_better"], "units": comparison["units"], "test": test}
    entry["workload_perf"] = workload_perf(candidate["timings"]["greedy"], native["timings"]["greedy"])
    entry["status"], entry["reasons"] = status(entry)
    if missed:
        entry["notes"] = [_unanswered_note(len(missed), candidate)]

    def _record_corpus_diag() -> None:
        utterance_ledger = None
        passing_controls: list[dict[str, Any]] = []
        malformed_set = {idx for idx in missed_set if idx in raw_mine}
        if item["metric"] in ("wer", "cer"):
            utterance_ledger, corpus_acc, passing_controls = diagnostics.build_utterance_ledger_with_failures(
                problems,
                raw_mine,
                raw_theirs,
                metric=item["metric"],
                missed_indices=missed_set,
                malformed_indices=malformed_set,
                rejected_indices=beyond_map,
                candidate_timings=(candidate.get("timings") or {}).get("greedy"),
                native_timings=(native.get("timings") or {}).get("greedy"),
                missing_explanation=NO_ANSWER,
                include_boundary_summaries=True,
            )
        else:
            corpus_acc = diagnostics.FailureAccumulator()
            for idx in missed:
                if idx in malformed_set:
                    fkind = "parse_error"
                    explanation = "malformed candidate output (failed metric answer schema)"
                elif idx in beyond_map:
                    fkind = "capacity_rejected"
                    explanation = f"capacity rejected: {beyond_map[idx]}"
                else:
                    fkind = "missing_output"
                    explanation = NO_ANSWER
                corpus_acc.add(
                    fkind,
                    lambda i=idx, exp=explanation: {
                        "index": i,
                        "sample_id": str(problems[i].get("sample_id") or i),
                        "explanation": exp,
                        "input_boundary": diagnostics.summarize_input(problems[i], i),
                        "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(i)),
                        "native_boundary": diagnostics.summarize_observation(raw_theirs.get(i)),
                    },
                    fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": explanation},
                )
            units_of, statistic, higher = gold_metrics.CORPUS[item["metric"]]
            mine_units: Sequence[Any] | None = None
            theirs_units: Sequence[Any] | None = None
            try:
                if item["metric"] in gold_metrics.PARAMETRIC:
                    mine_units = units_of(problems, mine, item.get("metric_params") or {})
                    theirs_units = units_of(problems, theirs, item.get("metric_params") or {})
                else:
                    mine_units = units_of(problems, mine)
                    theirs_units = units_of(problems, theirs)
            except Exception:  # noqa: BLE001 - diagnostic scoring must never break corpus judging
                mine_units = None
                theirs_units = None
            per_sample_units_aligned = (
                mine_units is not None
                and theirs_units is not None
                and len(mine_units) == expected
                and len(theirs_units) == expected
            )
            for idx in range(expected):
                if idx in missed_set:
                    continue
                cand_score: float | None = None
                nat_score: float | None = None
                reg: float | None = None
                if per_sample_units_aligned:
                    try:
                        cs = diagnostics._safe_float(statistic([mine_units[idx]]))  # type: ignore[index]
                        ns = diagnostics._safe_float(statistic([theirs_units[idx]]))  # type: ignore[index]
                        if cs is not None and ns is not None and math.isfinite(cs) and math.isfinite(ns):
                            cand_score, nat_score = cs, ns
                            diff_score = (ns - cs) if higher else (cs - ns)
                            if math.isfinite(diff_score):
                                reg = diff_score
                    except Exception:  # noqa: BLE001 - multi-sample-only stats (e.g. spearman)
                        pass
                if reg is not None and reg > 1e-12:
                    exp_text = (
                        f"{item['metric']} regression: candidate {cand_score:.6g} vs native {nat_score:.6g} "
                        f"(regression {reg:+.6g})"
                    )
                    corpus_acc.add(
                        "tolerance_exceeded",
                        lambda i=idx, exp=exp_text, cs=cand_score, ns=nat_score, rg=reg: {
                            "index": i,
                            "sample_id": str(problems[i].get("sample_id") or i),
                            "explanation": exp,
                            "candidate_score": cs,
                            "native_score": ns,
                            "regression": rg,
                            "input_boundary": diagnostics.summarize_input(problems[i], i),
                            "candidate_boundary": diagnostics.summarize_observation(
                                raw_mine.get(i), timing=((candidate.get("timings") or {}).get("greedy") or {}).get(i)
                            ),
                            "native_boundary": diagnostics.summarize_observation(
                                raw_theirs.get(i), timing=((native.get("timings") or {}).get("greedy") or {}).get(i)
                            ),
                            **({"diff": d} if (d := diagnostics.summarize_pair_diff(raw_mine.get(i), raw_theirs.get(i))) else {}),
                        },
                        fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": exp_text},
                    )
                elif reg is not None:
                    if len(passing_controls) < diagnostics.MAX_PASSING_CONTROLS:
                        passing_controls.append({
                            "index": idx,
                            "sample_id": str(problems[idx].get("sample_id") or idx),
                            "candidate_score": cand_score,
                            "native_score": nat_score,
                            "input_boundary": diagnostics.summarize_input(problems[idx], idx),
                            "candidate_boundary": diagnostics.summarize_observation(
                                raw_mine.get(idx), timing=((candidate.get("timings") or {}).get("greedy") or {}).get(idx)
                            ),
                            "native_boundary": diagnostics.summarize_observation(
                                raw_theirs.get(idx), timing=((native.get("timings") or {}).get("greedy") or {}).get(idx)
                            ),
                            **({"diff": d} if (d := diagnostics.summarize_pair_diff(raw_mine.get(idx), raw_theirs.get(idx))) else {}),
                        })
                else:
                    # Multi-sample-only statistic (e.g. spearman): classify differing samples on failed suites as
                    # regression contributors instead of falsely labeling them passing controls.
                    pair_diff = diagnostics.summarize_pair_diff(raw_mine.get(idx), raw_theirs.get(idx))
                    differs = _pair_diff_differs(pair_diff)
                    if entry["status"] == "fail" and differs:
                        exp_text = f"{item['metric']} output differs from native on failed corpus suite"
                        corpus_acc.add(
                            "tolerance_exceeded",
                            lambda i=idx, exp=exp_text, pd=pair_diff: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id") or i),
                                "explanation": exp,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(raw_theirs.get(i)),
                                **({"diff": pd} if pd else {}),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id") or idx), "explanation": exp_text},
                        )
                    elif (entry["status"] != "fail" or not differs) and len(passing_controls) < diagnostics.MAX_PASSING_CONTROLS:
                        passing_controls.append({
                            "index": idx,
                            "sample_id": str(problems[idx].get("sample_id") or idx),
                            "input_boundary": diagnostics.summarize_input(problems[idx], idx),
                            "candidate_boundary": diagnostics.summarize_observation(raw_mine.get(idx)),
                            "native_boundary": diagnostics.summarize_observation(raw_theirs.get(idx)),
                            **({"diff": pair_diff} if pair_diff else {}),
                        })
        diagnostics.record_suite(diagnostics.build_suite_record(
            suite=item["suite"],
            source="absolute",
            benchmark=item["metric"],
            metric=item["metric"],
            status=entry["status"],
            expected_samples=expected,
            samples=paired,
            failures=corpus_acc.rows,
            total_failures=corpus_acc.total,
            failure_kind_counts=corpus_acc.kind_counts,
            passing_controls=passing_controls,
            utterance_ledger=utterance_ledger,
        ))

    diagnostics.safe_record("corpus_suite", _record_corpus_diag)
    return entry


def judge_parity(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any],
                 native: Mapping[str, Any]) -> dict[str, Any]:
    """A conversion-parity entry: every problem's TRTMC output within the gate's tolerance of the native
    output (no gold answer; a deterministic per-sample check, so no statistical test)."""
    compare = gold_metrics.PARITY[item["metric"]]
    mine, theirs = candidate["observations"]["greedy"], native["observations"]["greedy"]
    expected = len(problems)

    def usable(observation: Any) -> bool:  # a valid output agrees with itself (unreadable or not finite: it does not)
        try:
            return isinstance(observation, Mapping) and compare(observation, observation, item["gate"])[0] is True
        except Exception:  # noqa: BLE001 - malformed values
            return False

    native_usable = [index for index in range(expected) if usable(theirs.get(index))]
    missing_indices = [index for index in native_usable if index not in mine]
    unusable_indices = [index for index in native_usable if index in mine and not usable(mine.get(index))]
    paired = [index for index in native_usable if index in mine and usable(mine.get(index))]
    entry: dict[str, Any] = {"suite": item["suite"], "source": "absolute", "benchmark": item["metric"],
                             "endpoint": "trtmc_task", "expected_samples": expected, "samples": len(native_usable),
                             "gate": dict(item["gate"]), "aiperf_exit": {"trtmc": candidate["exit"], "native": native["exit"]}}
    if len(native_usable) < expected:
        err_entry = {**entry, "passed": None, "status": "error",
                     "reasons": [f"{expected - len(native_usable)} of {expected} problems lack a usable native output"]}

        def _record_native_unusable_parity() -> None:
            err_acc = diagnostics.FailureAccumulator()
            native_usable_set = set(native_usable)
            beyond_map = rejected(candidate)
            missing_set_err = set(missing_indices)
            paired_set_err = set(paired)
            for idx in range(expected):
                if idx not in native_usable_set:
                    if idx not in theirs:
                        nfkind, nrsn = "missing_output", "native output missing"
                    else:
                        nfkind, raw_rsn = diagnostics.classify_parity_self_check(
                            theirs.get(idx), compare, item["gate"]
                        )
                        nrsn = f"native: {raw_rsn}"
                    err_acc.add(
                        nfkind,
                        lambda i=idx, r=nrsn: {
                            "index": i,
                            "sample_id": str(problems[i].get("sample_id", i)),
                            "explanation": r,
                            "input_boundary": diagnostics.summarize_input(problems[i], i),
                            "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                            "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                        },
                        fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": nrsn},
                    )
                    if idx in mine and not usable(mine.get(idx)):
                        cfkind, raw_crsn = diagnostics.classify_parity_self_check(
                            mine.get(idx), compare, item["gate"]
                        )
                        crsn = f"candidate: {raw_crsn}"
                        err_acc.add(
                            cfkind,
                            lambda i=idx, r=crsn: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id", i)),
                                "explanation": r,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": crsn},
                        )
                    elif idx not in mine and idx in beyond_map:
                        crsn = f"capacity rejected: {beyond_map[idx]}"
                        err_acc.add(
                            "capacity_rejected",
                            lambda i=idx, r=crsn: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id", i)),
                                "explanation": r,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": crsn},
                        )
                elif idx in missing_set_err:
                    if idx in beyond_map:
                        mfkind, mrsn = "capacity_rejected", f"capacity rejected: {beyond_map[idx]}"
                    else:
                        mfkind, mrsn = "missing_output", NO_ANSWER
                    err_acc.add(
                        mfkind,
                        lambda i=idx, r=mrsn: {
                            "index": i,
                            "sample_id": str(problems[i].get("sample_id", i)),
                            "explanation": r,
                            "input_boundary": diagnostics.summarize_input(problems[i], i),
                            "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                            "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                        },
                        fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": mrsn},
                    )
                elif idx in paired_set_err:
                    ok_p, rsn_p = compare(mine[idx], theirs[idx], item["gate"])
                    if ok_p is not True:
                        pfkind = "tolerance_exceeded" if ok_p is False else "parse_error"
                        err_acc.add(
                            pfkind,
                            lambda i=idx, r=rsn_p: {
                                "index": i,
                                "sample_id": str(problems[i].get("sample_id", i)),
                                "explanation": r,
                                "input_boundary": diagnostics.summarize_input(problems[i], i),
                                "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                                "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                            },
                            fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": rsn_p},
                        )
                else:
                    cfkind, crsn = diagnostics.classify_parity_self_check(mine.get(idx), compare, item["gate"])
                    err_acc.add(
                        cfkind,
                        lambda i=idx, r=crsn: {
                            "index": i,
                            "sample_id": str(problems[i].get("sample_id", i)),
                            "explanation": r,
                            "input_boundary": diagnostics.summarize_input(problems[i], i),
                            "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                            "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                        },
                        fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": crsn},
                    )
            diagnostics.record_suite(diagnostics.build_suite_record(
                suite=item["suite"],
                source="absolute",
                benchmark=item["metric"],
                metric=item["metric"],
                status="error",
                expected_samples=expected,
                samples=len(native_usable),
                failures=err_acc.rows,
                total_failures=err_acc.total,
                failure_kind_counts=err_acc.kind_counts,
            ))

        diagnostics.safe_record("parity_native_unusable", _record_native_unusable_parity)
        return err_entry
    results: list[tuple[int, bool | None, str, str]] = []
    for index in paired:
        ok, reason = compare(mine[index], theirs[index], item["gate"])
        fkind = "tolerance_exceeded" if ok is False else ("parse_error" if ok is None else "pass")
        results.append((index, ok, reason, fkind))
    missing_set = set(missing_indices)
    for index in sorted(missing_indices + unusable_indices):
        if index in missing_set:
            results.append((index, False, NO_ANSWER, "missing_output"))
        else:
            fkind, reason = diagnostics.classify_parity_self_check(mine.get(index), compare, item["gate"])
            results.append((index, False, reason, fkind))
    unreadable = [(index, reason) for index, ok, reason, _ in results if ok is None]
    if unreadable:  # an output missing or unreadable is missing evidence, never a failure
        err_entry = {**entry, "passed": None, "status": "error",
                     "reasons": [f"{len(unreadable)} of {expected} outputs lack readable evidence ({unreadable[0][1][:200]})"]}
        def _record_unreadable() -> None:
            beyond_map = rejected(candidate)
            unreadable_acc = diagnostics.FailureAccumulator()
            for idx, ok_r, rsn, fk in sorted(results, key=lambda row: row[0]):
                if ok_r is True:
                    continue
                if ok_r is False and idx in missing_set and idx in beyond_map:
                    ufk, ursn = "capacity_rejected", f"capacity rejected: {beyond_map[idx]}"
                else:
                    ufk, ursn = (fk if ok_r is False else "parse_error"), rsn
                unreadable_acc.add(
                    ufk,
                    lambda i=idx, r=ursn: {
                        "index": i,
                        "sample_id": str(problems[i].get("sample_id", i)),
                        "explanation": r,
                        "input_boundary": diagnostics.summarize_input(problems[i], i),
                        "candidate_boundary": diagnostics.summarize_observation(mine.get(i)),
                        "native_boundary": diagnostics.summarize_observation(theirs.get(i)),
                    },
                    fallback={"index": idx, "sample_id": str(problems[idx].get("sample_id", idx)), "explanation": ursn},
                )
            diagnostics.record_suite(diagnostics.build_suite_record(
                suite=item["suite"],
                source="absolute",
                benchmark=item["metric"],
                metric=item["metric"],
                status="error",
                expected_samples=expected,
                samples=len(native_usable),
                failures=unreadable_acc.rows,
                total_failures=unreadable_acc.total,
                failure_kind_counts=unreadable_acc.kind_counts,
            ))

        diagnostics.safe_record("parity_unreadable", _record_unreadable)
        return err_entry
    failures = [
        {"sample_id": problems[index].get("sample_id", str(index)), "failure_kind": fkind, "explanation": reason}
        for index, ok, reason, fkind in results
        if not ok
    ]
    allowed = _tolerated_outliers(item["gate"], compare, mine, theirs, results, expected) if failures else None
    if allowed is not None:  # single-sample outliers of one precision, each within the relaxed outlier gate
        entry.update(passed=expected - len(failures), required_passes=expected - allowed, failures=[],
                     outliers=failures[:10], status="pass", reasons=[],
                     notes=[f"{len(failures)} of {expected} outputs outside the tolerance but within the outlier gate "
                            f"(at most {allowed} allowed)"])
    else:
        entry.update(passed=expected - len(failures), required_passes=expected, failures=failures[:5],
                     status="pass" if not failures else "fail",
                     reasons=[f"{len(failures)} of {expected} outputs outside the tolerance"] if failures else [])

    def _record_parity_diag() -> None:
        beyond_map = rejected(candidate)
        cand_timings = (candidate.get("timings") or {}).get("greedy") or {}
        nat_timings = (native.get("timings") or {}).get("greedy") or {}
        diag_acc = diagnostics.FailureAccumulator()
        passing_controls: list[dict[str, Any]] = []
        for index, ok, reason, fkind in results:
            sample_id = str(problems[index].get("sample_id", index))
            if not ok:
                diag_kind = "capacity_rejected" if (index in missing_set and index in beyond_map) else fkind
                diag_reason = f"capacity rejected: {beyond_map[index]}" if diag_kind == "capacity_rejected" else reason
                def _make_parity_row(i: int = index, sid: str = sample_id, rsn: str = diag_reason) -> dict[str, Any]:
                    row: dict[str, Any] = {
                        "index": i,
                        "sample_id": sid,
                        "explanation": rsn,
                        "input_boundary": diagnostics.summarize_input(problems[i], i),
                        "candidate_boundary": diagnostics.summarize_observation(
                            mine.get(i), timing=cand_timings.get(i)
                        ),
                        "native_boundary": diagnostics.summarize_observation(
                            theirs.get(i), timing=nat_timings.get(i)
                        ),
                    }
                    diff = diagnostics.summarize_pair_diff(mine.get(i), theirs.get(i))
                    if diff:
                        row["diff"] = diff
                    return row

                diag_acc.add(diag_kind, _make_parity_row, fallback={"index": index, "sample_id": sample_id, "explanation": diag_reason})
            elif len(passing_controls) < diagnostics.MAX_PASSING_CONTROLS:
                ctrl: dict[str, Any] = {
                    "index": index,
                    "sample_id": sample_id,
                    "explanation": reason,
                    "input_boundary": diagnostics.summarize_input(problems[index], index),
                    "candidate_boundary": diagnostics.summarize_observation(
                        mine.get(index), timing=cand_timings.get(index)
                    ),
                    "native_boundary": diagnostics.summarize_observation(
                        theirs.get(index), timing=nat_timings.get(index)
                    ),
                }
                diff = diagnostics.summarize_pair_diff(mine.get(index), theirs.get(index))
                if diff:
                    ctrl["diff"] = diff
                passing_controls.append(ctrl)
        diagnostics.record_suite(diagnostics.build_suite_record(
            suite=item["suite"],
            source="absolute",
            benchmark=item["metric"],
            metric=item["metric"],
            status=entry["status"],
            expected_samples=expected,
            samples=len(native_usable),
            failures=diag_acc.rows if allowed is None else [],
            total_failures=diag_acc.total if allowed is None else 0,
            failure_kind_counts=diag_acc.kind_counts if allowed is None else {},
            passing_controls=passing_controls,
            extra={"tolerated_outliers": diag_acc.rows} if allowed is not None else None,
        ))

    diagnostics.safe_record("parity_suite", _record_parity_diag)
    return entry


def _tolerated_outliers(gate: Mapping[str, Any], compare: Callable, mine: Mapping[int, Any], theirs: Mapping[int, Any],
                        results: Sequence[tuple[int, bool | None, str, str]], expected: int) -> int | None:
    """How many outliers the gate's ``outliers`` policy (``max_fraction`` of the problems, each within
    ``outliers.gate`` merged over the gate) allows, when every output outside the tolerance is such an
    outlier; None otherwise. A missing, unparseable, or non-finite answer is never an outlier, and a
    systematic error fails as before."""
    policy = gate.get("outliers")
    if not policy:
        return None
    failed = [(index, reason, fkind) for index, ok, reason, fkind in results if not ok]
    allowed = int(float(policy["max_fraction"]) * expected)
    if len(failed) > allowed:
        return None
    relaxed = {**{key: value for key, value in gate.items() if key != "outliers"}, **dict(policy.get("gate") or {})}
    if any(
        fkind != "tolerance_exceeded"
        or reason == NO_ANSWER
        or index not in mine
        or compare(mine[index], theirs[index], relaxed)[0] is not True
        for index, reason, fkind in failed
    ):
        return None
    return allowed


def _as_observations(side: Mapping[str, Any]) -> dict[str, Any]:
    """An AIPerf benchmark side (graded records) as text observations: each answer's normalized sentence."""
    from trtmc_aiperf_plugins.benchmarks import _sentence

    records = side["records"].get("greedy", {})
    return {**side, "observations": {"greedy": {index: {"text": _sentence(record.get("model_output") or "")}
                                                for index, record in records.items()}}}


def judge(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any],
          native: Mapping[str, Any]) -> dict[str, Any]:
    """The entry of one benchmark from both sides' graded records."""
    if item.get("corpus_metric"):  # an AIPerf benchmark scored as a corpus (BART: chrF++ of its sentences)
        from trtmc_aiperf_plugins.benchmarks import _sentence

        corpus = {**item, "metric": item["corpus_metric"]}
        golds = [{**problem, "gold": _sentence(str(problem["gold"]))} for problem in problems]
        entry = judge_corpus(corpus, golds, _as_observations(candidate), _as_observations(native))
        return {**entry, "benchmark": f"{item.get('plugin')} ({item['corpus_metric']})", "endpoint": item.get("endpoint")}
    if item.get("metric") in gold_metrics.PARITY:
        return judge_parity(item, problems, candidate, native)
    if item.get("metric") in gold_metrics.CORPUS:
        return judge_corpus(item, problems, candidate, native)
    if item.get("metric"):
        candidate, native = _graded(item, problems, candidate), _graded(item, problems, native)
    candidate, unanswered_note = _missing_as_wrong(candidate, native)
    expected = len(problems)
    entry: dict[str, Any] = {"suite": item["suite"], "source": "absolute",
                             "benchmark": item.get("plugin") or item["metric"],
                             "endpoint": item.get("endpoint", "trtmc_task"), "expected_samples": expected, "passed": None,
                             "gate": dict(item["gate"]), "aiperf_exit": {"trtmc": candidate["exit"], "native": native["exit"]}}
    repetitions = list(candidate["records"])
    collect_diag = diagnostics.current() is not None
    beyond_map = rejected(candidate)
    paired = [
        _paired(
            problems,
            candidate["records"][name],
            native["records"].get(name, {}),
            candidate_observations=(candidate.get("observations") or {}).get(name),
            native_observations=(native.get("observations") or {}).get(name),
            candidate_tokens=(candidate.get("token_ids") or {}).get(name),
            native_tokens=(native.get("token_ids") or {}).get(name),
            candidate_timings=(candidate.get("timings") or {}).get(name),
            native_timings=(native.get("timings") or {}).get(name),
            rejected_indices=beyond_map,
            collect_diagnostics=collect_diag,
        )
        for name in repetitions
    ]
    answered = [index for index in range(expected)
                if all(index in candidate["records"][name] and index in native["records"].get(name, {})
                       for name in repetitions)]
    scored = len(answered)
    mine = sum(_correct(candidate["records"][name][index]) for name in repetitions for index in answered)
    theirs = sum(_correct(native["records"][name][index]) for name in repetitions for index in answered)
    total = scored * len(repetitions)
    metrics: dict[str, Any] = {"trtmc_score": 100.0 * mine / total if total else 0.0,
                               "native_score": 100.0 * theirs / total if total else 0.0}
    metrics["regression_points"] = metrics["native_score"] - metrics["trtmc_score"]
    if len(repetitions) == 1:
        counts = paired[0]["counts"]
        metrics["answer_agreement"] = (counts.get("both_correct", 0) + counts.get("both_wrong", 0)) / scored if scored else None
        entry["counts"] = counts
        tasks = paired[0]["per_task"]
        deltas = {task: (c["trtmc_only"] - c["native_only"]) / max(1, sum(c.values())) for task, c in tasks.items()}
        entry["per_task_delta_points"] = {task: round(100 * deltas[task], 1)
                                          for task in sorted(deltas, key=lambda t: abs(deltas[t]), reverse=True)[:5]
                                          if deltas[task]}
        entry["failures"] = paired[0]["examples"]
    else:  # seeds stay inside their problem: one regression per problem, averaged over the seeds
        metrics["per_problem_regression"] = [
            100.0 * sum(_correct(native["records"][name][index]) - _correct(candidate["records"][name][index])
                        for name in repetitions) / len(repetitions) for index in answered]
    entry["samples"] = scored
    failures = [*(candidate.get("failed") or {}).values(), *(native.get("failed") or {}).values()]
    if failures:
        metrics["failed"] = "; ".join(failures)[:600]
    entry["metrics"] = metrics
    metrics["test"] = binary_test(entry)
    first = repetitions[0]
    entry["workload_perf"] = workload_perf(candidate.get("timings", {}).get(first, {}),
                                           native.get("timings", {}).get(first, {}))
    entry["status"], entry["reasons"] = status(entry)
    if unanswered_note:
        entry["notes"] = [*entry.get("notes", []), unanswered_note]
    def _record_binary_diag() -> None:
        if len(repetitions) == 1:
            merged_acc = paired[0]["failure_acc"]
            diag_controls = paired[0]["passing_controls"]
        else:
            merged_acc = diagnostics.FailureAccumulator()
            for rep_name, p in zip(repetitions, paired):
                merged_acc.merge_from(p["failure_acc"], extra_fields={"repetition": rep_name})
            diag_controls = [
                ctrl
                for ctrl in (paired[0]["passing_controls"] if paired else [])
                if all(
                    _correct(candidate["records"][rep].get(ctrl["index"])) is True
                    and _correct(native["records"].get(rep, {}).get(ctrl["index"])) is True
                    for rep in repetitions
                )
            ]
        diagnostics.record_suite(diagnostics.build_suite_record(
            suite=item["suite"],
            source="absolute",
            benchmark=item.get("plugin") or item["metric"],
            metric=item.get("metric") or item.get("plugin"),
            status=entry["status"],
            expected_samples=expected,
            samples=scored,
            failures=merged_acc.rows,
            total_failures=merged_acc.total,
            failure_kind_counts=merged_acc.kind_counts,
            passing_controls=diag_controls,
            extra={"repetitions": repetitions, "endpoint": entry["endpoint"]},
        ))

    diagnostics.safe_record("binary_suite", _record_binary_diag)
    return entry


def rejected(side: Mapping[str, Any]) -> dict[int, str]:
    """The problems a side's backend rejected as beyond the bundle's capacity, in any repetition."""
    return {index: reason for found in (side.get("rejected") or {}).values() for index, reason in found.items()}


def _kept(side: Mapping[str, Any], keep: Sequence[int]) -> dict[str, Any]:
    """``side`` with only the problems ``keep`` (old indices), renumbered in that order."""
    new = {old: index for index, old in enumerate(keep)}
    renumbered: dict[str, Any] = {}
    for key in ("records", "observations", "timings", "token_ids"):
        if key not in side:
            continue
        remapped: dict[str, Any] = {}
        for name, found in (side.get(key) or {}).items():
            if isinstance(found, _LazyTokenLookup):
                remapped[name] = found.remap(keep)
            else:
                remapped[name] = {new[old]: value for old, value in found.items() if old in new}
        renumbered[key] = remapped
    return {**side, **renumbered, "rejected": {}}


# Corpus metrics whose rows refer to each other (sentence pairs, a query and its documents): a row cannot leave alone.
STRUCTURED_METRICS = {"sts_spearman", "retrieval_ndcg", "retrieval_ndcg10"}
# Fixed-input custom family parity suites where every required sample must run (capacity rejections fail, never omit).
STRICT_PARITY_METRICS = {"family_parity"}


def _attach_capacity_diagnostics(
    suite_name: str,
    beyond: Mapping[int, str],
    *,
    keep: Sequence[int] | None = None,
    problems: Sequence[Mapping[str, Any]] | None = None,
    is_binary: bool = False,
    remap_sample_id: Callable[[str], str] | None = None,
) -> None:
    def _remap_row(row: Mapping[str, Any]) -> dict[str, Any]:
        item = dict(row)
        kept_idx = item.get("index")
        orig_idx: int | None = None
        if keep is not None and isinstance(kept_idx, int) and 0 <= kept_idx < len(keep):
            orig_idx = keep[kept_idx]
            item["index"] = orig_idx
            orig_prob = problems[orig_idx] if (problems is not None and 0 <= orig_idx < len(problems)) else None
            explicit_sid = orig_prob.get("sample_id") if isinstance(orig_prob, Mapping) else None
            if isinstance(item.get("input_boundary"), Mapping):
                ib = dict(item["input_boundary"])
                ib["index"] = orig_idx
                # Use authoritative provenance from the original problem instead of string-shape heuristics.
                if orig_prob is not None:
                    if explicit_sid:
                        ib["sample_id"] = diagnostics._preview_text(explicit_sid, 200)
                    elif orig_prob.get("task"):
                        ib["sample_id"] = diagnostics._preview_text(f"{orig_prob['task']}/{orig_idx}", 200)
                    else:
                        ib["sample_id"] = str(orig_idx)
                item["input_boundary"] = ib
            if orig_prob is not None:
                if is_binary and orig_prob.get("task"):
                    item["sample_id"] = f"{orig_prob['task']}/{orig_idx}"
                elif explicit_sid:
                    item["sample_id"] = diagnostics._preview_text(explicit_sid, 200)
                else:
                    item["sample_id"] = str(orig_idx)
                return item
        if remap_sample_id is not None and isinstance(item.get("sample_id"), str):
            item["sample_id"] = remap_sample_id(item["sample_id"])
        return item

    def _apply() -> None:
        session = diagnostics.current()
        if session is None or suite_name not in session.suites:
            return
        rec = dict(session.suites[suite_name])
        kind_counts: Counter[str] = Counter(
            {str(k): int(v) for k, v in (rec.get("failure_kind_counts") or {}).items() if int(v) > 0}
        )
        updated_failures: list[dict[str, Any]] = [_remap_row(failure) for failure in (rec.get("failures") or ())]
        rejected_detail = [
            {"index": int(idx), "failure_kind": "capacity_rejected", "reason": str(reason)[:300]}
            for idx, reason in sorted(beyond.items())[: diagnostics.MAX_LEDGER_FAILURES]
        ]
        if keep is not None:
            kind_counts["capacity_rejected"] += len(beyond)
            new_total = max(int(rec.get("total_failures") or 0) + len(beyond), sum(kind_counts.values()))
            rec["total_failures"] = new_total
            rec["passing_controls"] = [_remap_row(ctrl) for ctrl in (rec.get("passing_controls") or ())]
            if isinstance(rec.get("utterance_ledger"), Mapping):
                ul = dict(rec["utterance_ledger"])
                for ukey in ("utterances", "top_regressing_utterances"):
                    if isinstance(ul.get(ukey), list):
                        ul[ukey] = [_remap_row(u) for u in ul[ukey] if isinstance(u, Mapping)]
                rec["utterance_ledger"] = ul
            if isinstance(rec.get("tolerated_outliers"), list):
                rec["tolerated_outliers"] = [_remap_row(o) for o in rec["tolerated_outliers"] if isinstance(o, Mapping)]
        else:
            # Strict/structured suites already classify capacity-rejected indices before truncation in judge/judge_corpus/judge_parity.
            # Never overwrite unrelated native-failure rows on the same index; only add shortfall if any rejected index was uncounted.
            already = kind_counts.get("capacity_rejected", 0)
            if already < len(beyond):
                shortfall = len(beyond) - already
                kind_counts["capacity_rejected"] += shortfall
                new_total = max(int(rec.get("total_failures") or 0) + shortfall, sum(kind_counts.values()))
                rec["total_failures"] = new_total
        rec["failures"] = updated_failures
        rec["failure_kind_counts"] = {k: v for k, v in sorted(kind_counts.items()) if v > 0}
        rec["capacity_rejections_detail"] = rejected_detail
        rec["truncated_failures"] = max(
            0,
            int(rec.get("total_failures") or 0)
            - diagnostics._retained_failure_event_count(updated_failures, rejected_detail),
        )
        session.record_suite(rec)

    diagnostics.safe_record("attach_capacity_diagnostics", _apply)


def judge_in_capacity(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any],
                      native: Mapping[str, Any]) -> dict[str, Any]:
    """``judge`` over the problems within the bundle's capacity: one TRTMC rejected as exceeding it (prompt or
    cache length, an input limit) leaves the comparison on both sides, and the entry reports how many did
    (like an unfitted prompt). In a corpus whose rows refer to each other, or in a fixed-input family parity
    check, a capacity rejection stays a missing answer."""
    beyond = rejected(candidate)
    if not beyond:
        return judge(item, problems, candidate, native)
    note = (f"{len(beyond)} of {len(problems)} problems exceed the TRTMC bundle's capacity"
            f" ({next(iter(beyond.values()))})")
    if item.get("metric") in STRUCTURED_METRICS:
        entry = judge(item, problems, candidate, native)
        _attach_capacity_diagnostics(item["suite"], beyond)
        return {**entry, "out_of_capacity": len(beyond), "notes": [*entry.get("notes", []), note]}
    if item.get("metric") in STRICT_PARITY_METRICS:
        entry = judge(item, problems, candidate, native)
        _attach_capacity_diagnostics(item["suite"], beyond)
        # Do not set out_of_capacity here: timing coverage must not treat rejected parity samples as excluded.
        return {**entry, "capacity_rejections": len(beyond), "notes": [*entry.get("notes", []), note]}
    keep = [index for index in range(len(problems)) if index not in beyond]
    note += " and are left out on both sides"
    if not keep:
        entry = {**error_entry(item, len(problems), f"every problem exceeds the bundle's capacity: {note}"),
                 "out_of_capacity": len(beyond)}
        if diagnostics.current() is not None:
            diagnostics.record_suite(diagnostics.build_suite_record(
                suite=item["suite"],
                source="absolute",
                benchmark=item.get("plugin") or item.get("metric"),
                metric=item.get("metric") or item.get("plugin"),
                status="error",
                expected_samples=len(problems),
                samples=0,
                failures=[],
                capacity_rejections=beyond,
            ))
        return entry
    entry = judge(item, [problems[index] for index in keep], _kept(candidate, keep), _kept(native, keep))

    def original(sample_id: str) -> str:  # a right/wrong entry's task/index: the request's own index
        task, _, index = str(sample_id).rpartition("/")
        if "counts" in entry and task and index.isdigit():
            pos = int(index)
            if 0 <= pos < len(keep):
                return f"{task}/{keep[pos]}"
        return sample_id

    _attach_capacity_diagnostics(
        item["suite"],
        beyond,
        keep=keep,
        problems=problems,
        is_binary="counts" in entry,
        remap_sample_id=original,
    )
    failures = [{**failure, "sample_id": original(failure.get("sample_id", ""))} for failure in entry.get("failures", [])]
    return {**entry, **({"failures": failures} if "failures" in entry else {}), "out_of_capacity": len(beyond),
            "notes": [*entry.get("notes", []), note]}


def error_entry(item: Mapping[str, Any], expected: int, error: str) -> dict[str, Any]:
    return {"suite": item["suite"], "source": "absolute", "benchmark": item.get("plugin") or item.get("metric"),
            "status": "error",
            "samples": 0, "expected_samples": expected, "passed": None, "gate": dict(item["gate"]),
            "error": error[:800]}


def _force_stop_service(service: Mapping[str, Any]) -> None:
    trigger = service.get("_force_stop")
    if callable(trigger):
        trigger()


_ACTIVE_PROBE = threading.local()
_HTTP_GUARD_LOCK = threading.Lock()
_HTTP_GUARD_INSTALLED = False
_INSTANCE_GUARDS: dict[str, dict[str, Any]] = {}


def _install_http_probe_guards() -> None:
    """Install idempotent connection-bound + thread-local deadline/cancellation guards on ``urllib``
    and ``http.client`` boundaries so every probe path (including cross-thread wrapped ``urlopen``
    implementations) aborts cleanly before connecting or writing any bytes after timeout or cancellation."""
    global _HTTP_GUARD_INSTALLED
    if _HTTP_GUARD_INSTALLED:
        return
    with _HTTP_GUARD_LOCK:
        if _HTTP_GUARD_INSTALLED:
            return
        import http.client
        import urllib.request

        orig_do_open = urllib.request.AbstractHTTPHandler.do_open
        orig_http_connect = http.client.HTTPConnection.connect
        orig_https_connect = http.client.HTTPSConnection.connect
        orig_putrequest = http.client.HTTPConnection.putrequest
        orig_putheader = http.client.HTTPConnection.putheader
        orig_endheaders = http.client.HTTPConnection.endheaders
        orig_send = http.client.HTTPConnection.send

        def _guard_check(guard: dict[str, Any]) -> float:
            with guard["gate"]:
                if guard["aborted"].is_set() or cancel.EVENT.is_set():
                    raise TimeoutError(f"probe timed out after {guard['timeout_s']:g}s")
                left = guard["deadline"] - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"probe timed out after {guard['timeout_s']:g}s")
                return left

        def _lookup_instance_guard(token: Any) -> dict[str, Any] | None:
            if not token:
                return None
            with _HTTP_GUARD_LOCK:
                return _INSTANCE_GUARDS.get(str(token))

        def _conn_guard(conn: Any) -> dict[str, Any] | None:
            guard = getattr(conn, "_trtmc_probe_guard", None)
            if guard is not None:
                return guard
            guard = getattr(_ACTIVE_PROBE, "state", None)
            if guard is not None:
                conn._trtmc_probe_guard = guard
            return guard

        def _guarded_do_open(self: Any, http_class: Any, req: Any, **http_conn_args: Any) -> Any:
            guard = getattr(req, "_trtmc_probe_guard", None) or getattr(_ACTIVE_PROBE, "state", None)
            if guard is None and hasattr(req, "get_header"):
                guard = _lookup_instance_guard(req.get_header("X-trtmc-server-instance"))
            if guard is None:
                return orig_do_open(self, http_class, req, **http_conn_args)
            _guard_check(guard)

            def _bound_http_class(*args: Any, **kwargs: Any) -> Any:
                _guard_check(guard)
                conn = http_class(*args, **kwargs)
                conn._trtmc_probe_guard = guard
                with guard["gate"]:
                    if conn not in guard["conns"]:
                        guard["conns"].append(conn)
                return conn

            return orig_do_open(self, _bound_http_class, req, **http_conn_args)

        def _guarded_connect(orig_fn: Any) -> Any:
            def _wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
                guard = _conn_guard(self)
                if guard is None:
                    return orig_fn(self, *args, **kwargs)
                left = _guard_check(guard)
                self.timeout = left
                with guard["gate"]:
                    if self not in guard["conns"]:
                        guard["conns"].append(self)
                orig_fn(self, *args, **kwargs)
                with guard["gate"]:
                    if self.sock is not None and self.sock not in guard["socks"]:
                        guard["socks"].append(self.sock)
                    if guard["aborted"].is_set() or cancel.EVENT.is_set() or time.monotonic() >= guard["deadline"]:
                        services._close_socket(self.sock)
                        self.sock = None
                        raise TimeoutError(f"probe timed out after {guard['timeout_s']:g}s")
                return None

            return _wrapper

        def _guarded_putrequest(self: Any, *args: Any, **kwargs: Any) -> Any:
            guard = _conn_guard(self)
            if guard is not None:
                _guard_check(guard)
            return orig_putrequest(self, *args, **kwargs)

        def _guarded_putheader(self: Any, header: Any, *values: Any) -> Any:
            guard = _conn_guard(self)
            if guard is None and isinstance(header, str) and header.lower() == "x-trtmc-server-instance" and values:
                guard = _lookup_instance_guard(values[0])
                if guard is not None:
                    self._trtmc_probe_guard = guard
                    with guard["gate"]:
                        if self not in guard["conns"]:
                            guard["conns"].append(self)
            if guard is not None:
                _guard_check(guard)
            return orig_putheader(self, header, *values)

        def _guarded_endheaders(self: Any, *args: Any, **kwargs: Any) -> Any:
            guard = _conn_guard(self)
            if guard is not None:
                _guard_check(guard)
            return orig_endheaders(self, *args, **kwargs)

        def _guarded_send(self: Any, data: Any) -> Any:
            guard = _conn_guard(self)
            if guard is None:
                return orig_send(self, data)
            left = _guard_check(guard)
            if self.sock is None:
                self.connect()
                left = _guard_check(guard)
            if self.sock is not None:
                self.sock.settimeout(left)
            return orig_send(self, data)

        urllib.request.AbstractHTTPHandler.do_open = _guarded_do_open  # type: ignore[method-assign]
        http.client.HTTPConnection.connect = _guarded_connect(orig_http_connect)  # type: ignore[method-assign]
        http.client.HTTPSConnection.connect = _guarded_connect(orig_https_connect)  # type: ignore[method-assign]
        http.client.HTTPConnection.putrequest = _guarded_putrequest  # type: ignore[method-assign]
        http.client.HTTPConnection.putheader = _guarded_putheader  # type: ignore[method-assign]
        http.client.HTTPConnection.endheaders = _guarded_endheaders  # type: ignore[method-assign]
        http.client.HTTPConnection.send = _guarded_send  # type: ignore[method-assign]
        _HTTP_GUARD_INSTALLED = True


def _is_small_json(value: Any, *, max_bytes: int = 65536, max_nodes: int = 256) -> bool:
    """Return True only when the entire JSON structure is traversed within ``max_nodes`` AND
    its estimated serialized size is within ``max_bytes``. Exhausting ``max_nodes`` returns False
    so callers take the deadline-checked chunked encoder."""
    rem = [max_nodes]
    total = [0]

    def _walk(obj: Any) -> bool:
        if rem[0] <= 0:
            return False
        rem[0] -= 1
        if isinstance(obj, (str, bytes, bytearray)):
            total[0] += len(obj) + 2
            return total[0] <= max_bytes
        if obj is None or isinstance(obj, (bool, int, float)):
            total[0] += 16
            return total[0] <= max_bytes
        if isinstance(obj, Mapping):
            total[0] += 2
            if total[0] > max_bytes:
                return False
            for k, v in obj.items():
                if not isinstance(k, str):
                    return False
                total[0] += len(k) + 4
                if total[0] > max_bytes or not _walk(v):
                    return False
            return True
        if isinstance(obj, Sequence):
            total[0] += 2
            if total[0] > max_bytes:
                return False
            for item in obj:
                if not _walk(item):
                    return False
            return True
        return False

    return _walk(value)


def _encode_json_bounded(value: Any, check_active: Callable[[], float]) -> bytes:
    """Serialize ``value`` to UTF-8 JSON bytes while checking ``check_active()`` every 64 KiB on
    large strings so multi-megabyte payloads never overrun short probe deadlines under the GIL."""
    check_active()
    if _is_small_json(value, max_bytes=65536, max_nodes=256):
        data = json.dumps(value).encode("utf-8")
        check_active()
        return data
    buf = bytearray()

    def _emit(obj: Any) -> None:
        if isinstance(obj, str):
            if len(obj) <= 65536:
                buf.extend(json.dumps(obj).encode("ascii"))
                return
            buf.append(34)
            for start in range(0, len(obj), 65536):
                check_active()
                buf.extend(json.dumps(obj[start:start + 65536])[1:-1].encode("ascii"))
            buf.append(34)
        elif isinstance(obj, Mapping):
            buf.append(123)
            first = True
            for k, v in obj.items():
                check_active()
                if not first:
                    buf.append(44)
                first = False
                _emit(k if isinstance(k, str) else str(k))
                buf.append(58)
                _emit(v)
            buf.append(125)
        elif isinstance(obj, (list, tuple)):
            buf.append(91)
            for idx, item in enumerate(obj):
                if idx:
                    buf.append(44)
                if (idx & 31) == 0:
                    check_active()
                _emit(item)
            buf.append(93)
        else:
            buf.extend(json.dumps(obj).encode("utf-8"))

    _emit(value)
    check_active()
    return bytes(buf)


def _probe_http(url: str, payload: Mapping[str, Any], timeout_s: float = 3600, *,
                headers: Mapping[str, str] | None = None) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    _install_http_probe_guards()
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    aborted = threading.Event()
    gate = threading.Lock()
    req_headers = {"Content-Type": "application/json", "Connection": "close", **(headers or {})}
    sock_holder: list[Any] = []
    conn_holder: list[Any] = []
    guard: dict[str, Any] = {
        "deadline": deadline,
        "aborted": aborted,
        "gate": gate,
        "socks": sock_holder,
        "conns": conn_holder,
        "timeout_s": timeout_s,
    }
    instance_token = req_headers.get("X-TRTMC-Server-Instance")
    if instance_token:
        with _HTTP_GUARD_LOCK:
            if len(_INSTANCE_GUARDS) >= 256:
                _INSTANCE_GUARDS.pop(next(iter(_INSTANCE_GUARDS)))
            _INSTANCE_GUARDS[str(instance_token)] = guard

    def _check_active() -> float:
        with gate:
            if aborted.is_set() or cancel.EVENT.is_set():
                raise TimeoutError(f"probe timed out after {timeout_s:g}s")
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"probe timed out after {timeout_s:g}s")
            return left

    def _send() -> dict[str, Any]:
        _ACTIVE_PROBE.state = guard
        try:
            data = _encode_json_bounded(payload, _check_active)
            left = _check_active()
            call = urllib.request.Request(url, data=data, headers=req_headers)
            call._trtmc_probe_guard = guard  # type: ignore[attr-defined]
            _check_active()
            try:
                response = urllib.request.urlopen(call, timeout=left)
                try:
                    resp_sock = services._response_socket(None, response)
                    if resp_sock is not None:
                        with gate:
                            if resp_sock not in sock_holder:
                                sock_holder.append(resp_sock)
                    import http.client

                    declared_len: int | None = None
                    resp_headers = getattr(response, "headers", None)
                    if resp_headers is not None and not resp_headers.get("Transfer-Encoding"):
                        cl_raw = resp_headers.get("Content-Length")
                        if cl_raw is not None:
                            try:
                                declared_len = int(str(cl_raw).strip())
                            except ValueError:
                                declared_len = None
                    total_read = 0

                    def _verify_complete_eof() -> None:
                        rem_len = getattr(response, "length", None)
                        if isinstance(rem_len, int) and rem_len > 0:
                            raise http.client.IncompleteRead(bytes(small_buf[:256]), rem_len)
                        if declared_len is not None and total_read < declared_len:
                            raise http.client.IncompleteRead(bytes(small_buf[:256]), declared_len - total_read)

                    small_buf = bytearray()
                    stream_first_chunk: bytes | None = None
                    while True:
                        left = _check_active()
                        active_sock = services._response_socket(None, response)
                        if active_sock is not None:
                            active_sock.settimeout(left)
                        chunk = response.read(65536)
                        if not chunk:
                            _verify_complete_eof()
                            break
                        total_read += len(chunk)
                        if len(small_buf) + len(chunk) <= 65536:
                            small_buf.extend(chunk)
                        else:
                            stream_first_chunk = chunk
                            break
                    if stream_first_chunk is not None:
                        from . import aiperf_runner

                        def _resp_chunks() -> Iterator[tuple[bytes | None, bool]]:
                            nonlocal total_read
                            if small_buf:
                                yield bytes(small_buf), False
                            yield stream_first_chunk, False
                            while True:
                                rem_s = _check_active()
                                s_now = services._response_socket(None, response)
                                if s_now is not None:
                                    s_now.settimeout(rem_s)
                                nxt = response.read(65536)
                                if not nxt:
                                    _verify_complete_eof()
                                    break
                                total_read += len(nxt)
                                yield nxt, False

                        extracted, _, timed_out = aiperf_runner._stream_extract_object_from_chunks(
                            _resp_chunks(),
                            frozenset({"trtmc_timing", "id", "request_id", "error"}),
                            deadline=deadline,
                        )
                        if timed_out:
                            raise TimeoutError(f"probe timed out after {timeout_s:g}s")
                        _check_active()
                        return extracted if isinstance(extracted, dict) else {}
                    raw = bytes(small_buf)
                finally:
                    close = getattr(response, "close", None)
                    if close is not None:
                        close()
            except urllib.error.HTTPError as error:
                err_buf = bytearray()
                try:
                    err_sock = services._response_socket(None, getattr(error, "fp", error))
                    if err_sock is not None:
                        with gate:
                            if err_sock not in sock_holder:
                                sock_holder.append(err_sock)
                    while len(err_buf) < 4096:
                        rem_err = deadline - time.monotonic()
                        if rem_err <= 0 or aborted.is_set():
                            break
                        if err_sock is not None:
                            err_sock.settimeout(rem_err)
                        try:
                            part = error.read(4096 - len(err_buf))
                        except TypeError:
                            part = error.read()
                        if not part:
                            break
                        err_buf.extend(part[:4096 - len(err_buf)])
                except Exception:  # noqa: BLE001 - keep HTTP status error even if body read aborts
                    pass
                finally:
                    close = getattr(error, "close", None)
                    if close is not None:
                        try:
                            close()
                        except OSError:
                            pass
                cancel.check()
                if aborted.is_set():
                    raise TimeoutError(f"probe timed out after {timeout_s:g}s") from error
                err_body = bytes(err_buf).decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"probe rejected: {err_body}") from error
            except urllib.error.URLError as error:
                if isinstance(error.reason, (TimeoutError, socket.timeout)):
                    raise TimeoutError(f"probe timed out after {timeout_s:g}s") from error
                raise
            except (TimeoutError, socket.timeout) as error:
                raise TimeoutError(f"probe timed out after {timeout_s:g}s") from error
        finally:
            _ACTIVE_PROBE.state = None
        if not raw:
            return {}
        _check_active()
        try:
            decoded = json.loads(raw.decode(errors="replace"))
            _check_active()
            return decoded if isinstance(decoded, dict) else {}
        except ValueError:
            return {}

    try:
        return cancel.wait_for(_send, timeout_s=max(0.0, deadline - time.monotonic()))
    finally:
        with gate:
            aborted.set()
            socks = list(sock_holder)
            conns = list(conn_holder)
        for sock in socks:
            services._close_socket(sock)
        for conn in conns:
            services._close_socket(getattr(conn, "sock", None))
            try:
                conn.close()
            except OSError:
                pass


def _probe(service: Mapping[str, Any], operation: str, request: Mapping[str, Any],
           timeout_s: float = 3600) -> dict[str, Any]:
    instance = service.get("instance")
    headers = {"X-TRTMC-Server-Instance": str(instance)} if instance else None
    return _probe_http(f"{service['url']}/v1/tasks/{operation}", {"request": request},
                       timeout_s=timeout_s, headers=headers)


def _approx_size(value: Any, *, budget: list[int] | None = None) -> int:
    """Fast recursive size estimator that avoids serializing multi-megabyte strings under the GIL."""
    rem = budget if budget is not None else [256]
    if rem[0] <= 0:
        return 0
    rem[0] -= 1
    if isinstance(value, (str, bytes, bytearray)):
        return len(value)
    if value is None or isinstance(value, (bool, int, float)):
        return 8
    if isinstance(value, Mapping):
        total = 0
        for k, v in value.items():
            total += (len(k) if isinstance(k, str) else 8) + _approx_size(v, budget=rem)
            if rem[0] <= 0:
                break
        return total
    if isinstance(value, Sequence):
        total = 0
        for item in value:
            total += _approx_size(item, budget=rem)
            if rem[0] <= 0:
                break
        return total
    return 16


def _request_size(request: Mapping[str, Any]) -> int:
    if isinstance(request.get("documents"), Sequence) and not isinstance(request.get("documents"), (str, bytes)):
        doc_len = sum(_approx_size(doc) for doc in request["documents"][:64])
        query_len = len(request["query"]) if isinstance(request.get("query"), str) else 0
        return query_len + doc_len
    for key in ("prompt", "source_text", "text", "query"):
        if isinstance(request.get(key), str):
            return len(request[key])
    return _approx_size(request)


def _copy_mapping_bounded(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a mapping while checking the active probe-selection deadline periodically."""
    out: dict[str, Any] = {}
    for idx, (key, value) in enumerate(mapping.items()):
        if (idx & 1023) == 0:
            _check_probe_select_deadline()
        out[key] = value
    return out


def _as_probe_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:
    _check_probe_select_deadline()
    return mapping if isinstance(mapping, dict) else _copy_mapping_bounded(mapping)


def _capped_probe_request(request: Mapping[str, Any]) -> dict[str, Any]:
    copied = _copy_mapping_bounded(request)
    raw = copied.get("max_new_tokens")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > COMPILE_PROBE_MAX_TOKENS:
        copied["max_new_tokens"] = COMPILE_PROBE_MAX_TOKENS
    return copied


def _is_server_path_value(key: str, value: Any) -> bool:
    if not (key.endswith("_path") or key.endswith("_paths")):
        return False
    if isinstance(value, str):
        return True
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(isinstance(item, str) for item in value)
    return False


def _safe_base_overrides(base: Mapping[str, Any]) -> dict[str, Any]:
    """Overrides safe to send to /v1/tasks/{op} when falling back to the server's own base_request:
    the server already merges config.base_request and rejects echoed server-local paths with HTTP 400."""
    overrides: dict[str, Any] = {}
    if isinstance(base.get("max_new_tokens"), int) and base["max_new_tokens"] > COMPILE_PROBE_MAX_TOKENS:
        overrides["max_new_tokens"] = COMPILE_PROBE_MAX_TOKENS
    return overrides


def _strip_server_paths(request: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, (key, value) in enumerate(request.items()):
        if (idx & 1023) == 0:
            _check_probe_select_deadline()
        if not _is_server_path_value(key, value):
            out[key] = value
    return out


_TEMPLATE_MARKERS = ("<|", "|>", "[INST]", "[/INST]", "<s>", "</s>", "###")
_TEMPLATE_MARKER_RE = re.compile("|".join(re.escape(marker) for marker in _TEMPLATE_MARKERS))
_PROBE_SELECT_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "trtmc_probe_select_deadline", default=None,
)


def _check_probe_select_deadline(deadline: float | None = None) -> None:
    eff = deadline if deadline is not None else _PROBE_SELECT_DEADLINE.get()
    if eff is not None and time.monotonic() >= eff:
        raise TimeoutError("compile probe selection exceeded budget")


def _has_template_marker_bounded(prompt: str, *, deadline: float | None = None) -> bool:
    if len(prompt) <= 65536:
        return _TEMPLATE_MARKER_RE.search(prompt) is not None
    step = 65536
    overlap = 16
    pos = 0
    total = len(prompt)
    while pos < total:
        _check_probe_select_deadline(deadline)
        if _TEMPLATE_MARKER_RE.search(prompt, pos, min(total, pos + step + overlap)) is not None:
            return True
        pos += step
    return False


def _distinct_text_variant(request: Mapping[str, Any], model: Mapping[str, Any], *,
                           base_override_only: bool = False,
                           deadline: float | None = None) -> dict[str, Any] | None:
    """Create a strictly shorter text variant for a second compile probe without exceeding token limits or
    corrupting prompt frames / chat templates. Returns None when no safe strictly shorter variant exists."""
    _check_probe_select_deadline(deadline)
    prompt = request.get("prompt")
    if not isinstance(prompt, str):
        return None
    if (model.get("prompt_frame") or (model.get("candidate") or {}).get("prompt_frame")
            or request.get("prompt_frame")
            or _has_template_marker_bounded(prompt, deadline=deadline)):
        return None
    if len(prompt) > 65536:
        # Avoid allocating multi-megabyte token lists or stripped copies on huge prompts.
        _check_probe_select_deadline(deadline)
        head_words = prompt[:8192].split()
        if len(head_words) < 4:
            count = 0
            prev_word = False
            for start in range(0, len(prompt), 65536):
                _check_probe_select_deadline(deadline)
                chunk = prompt[start:start + 65536]
                words = chunk.split(None, 4)
                if words:
                    if prev_word and not chunk[0].isspace():
                        count += max(0, len(words) - 1)
                    else:
                        count += len(words)
                    if count >= 4:
                        break
                prev_word = bool(chunk) and not chunk[-1].isspace()
            if count < 4:
                return None
        cut_pos = max(1, (len(prompt) * 3) // 4)
        # Snap backward to a whitespace boundary so we do not bisect a word.
        ws_pos = -1
        for back in range(cut_pos, max(0, cut_pos - 4096), -1):
            if prompt[back].isspace():
                ws_pos = back
                break
        if ws_pos <= 0:
            return None
        # Find trimmed slice bounds [lo, hi) in 64 KiB chunks so 96 MiB padding never overruns budget.
        lo = 0
        while lo < ws_pos:
            _check_probe_select_deadline(deadline)
            seg = prompt[lo:min(ws_pos, lo + 65536)]
            stripped = seg.lstrip()
            if stripped:
                lo += len(seg) - len(stripped)
                break
            lo += len(seg)
        else:
            return None
        hi = ws_pos
        while hi > lo:
            _check_probe_select_deadline(deadline)
            chunk_lo = max(lo, hi - 65536)
            seg = prompt[chunk_lo:hi]
            stripped = seg.rstrip()
            if stripped:
                hi = chunk_lo + len(stripped)
                break
            hi = chunk_lo
        if hi <= lo:
            return None
        _check_probe_select_deadline(deadline)
        alt = prompt[lo:hi]
    else:
        words = prompt.split()
        if len(words) < 4:
            return None
        cut = max(1, len(words) - max(1, len(words) // 4))
        alt = " ".join(words[:cut]).strip()
    if not alt or alt == prompt or len(alt) >= len(prompt):
        return None
    if base_override_only:
        return {**_safe_base_overrides(request), "prompt": alt}
    return {**_capped_probe_request(_strip_server_paths(request)), "prompt": alt}


def _pick_two_requests(requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not requests:
        return []
    _check_probe_select_deadline()
    first = requests[0]
    chosen: list[Mapping[str, Any]] = [first]
    if len(requests) >= 2:
        first_size = _request_size(first)
        first_payload = {"request": first}
        first_key = _probe_payload_key("/v1/tasks/probe", first_payload)
        best_second: Mapping[str, Any] | None = None
        best_delta = -1
        for req in requests[1:]:
            _check_probe_select_deadline()
            if _probes_distinct("/v1/tasks/probe", first_payload, first_key, "/v1/tasks/probe", {"request": req}):
                delta = abs(_request_size(req) - first_size)
                if best_second is None or delta > best_delta:
                    best_second = req
                    best_delta = delta
        if best_second is not None:
            chosen.append(best_second)
    return [_capped_probe_request(req) for req in chosen]


def _extract_message_text(content: Any, *, max_chars: int = 65536, deadline: float | None = None) -> str:
    """Extract only textual content from a chat message without stringifying multi-megabyte media payloads."""
    _check_probe_select_deadline(deadline)
    if isinstance(content, str):
        return content if len(content) <= max_chars else content[:max_chars]
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        total = 0
        for item in content:
            _check_probe_select_deadline(deadline)
            if isinstance(item, str):
                piece = item
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                piece = item["text"]
            else:
                continue
            if not piece:
                continue
            remaining = max_chars - total
            if remaining <= 0:
                break
            if len(piece) > remaining:
                parts.append(piece[:remaining])
                total += remaining
                break
            parts.append(piece)
            total += len(piece)
        return "\n".join(parts)
    if content is None or isinstance(content, (int, float, bool)):
        return "" if content is None else str(content)
    return ""


def _plugin_probe_payload(endpoint: Any, problem: Mapping[str, Any], *,
                          deadline: float | None = None) -> tuple[str, dict[str, Any]]:
    _check_probe_select_deadline(deadline)
    raw_gen = problem.get("generation_size")
    max_tokens = (max(1, min(int(raw_gen), COMPILE_PROBE_MAX_TOKENS))
                  if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) and raw_gen > 0
                  else COMPILE_PROBE_MAX_TOKENS)
    if endpoint == "chat":
        messages = problem.get("probe_messages") or [{"role": "user", "content": str(problem.get("probe_prompt") or "")}]
        return ("/v1/chat/completions", {"model": "trtmc", "messages": messages, "max_tokens": max_tokens})
    raw_prompt = problem.get("probe_prompt")
    if isinstance(raw_prompt, str) and raw_prompt:
        prompt = raw_prompt
    else:
        pieces: list[str] = []
        total = 0
        max_chars = 65536
        for m in (problem.get("probe_messages") or ()):
            _check_probe_select_deadline(deadline)
            if not isinstance(m, Mapping):
                continue
            piece = _extract_message_text(m.get("content"), max_chars=max(0, max_chars - total), deadline=deadline)
            if piece:
                pieces.append(piece)
                total += len(piece)
                if total >= max_chars:
                    break
        prompt = "\n".join(pieces)
    return ("/v1/completions", {"model": "trtmc", "prompt": prompt, "max_tokens": max_tokens})


def _hash_bounded_str(hasher: Any, text: str) -> None:
    hasher.update(f"s:{len(text)}:".encode())
    if len(text) <= 4096:
        hasher.update(text.encode("utf-8", errors="surrogatepass"))
    else:
        hasher.update(text[:2048].encode("utf-8", errors="surrogatepass"))
        mid = len(text) // 2
        hasher.update(text[mid - 512:mid + 512].encode("utf-8", errors="surrogatepass"))
        hasher.update(text[-2048:].encode("utf-8", errors="surrogatepass"))


def _hash_value(hasher: Any, value: Any, *, budget: list[int] | None = None) -> None:
    _check_probe_select_deadline()
    rem = budget if budget is not None else [256]
    if rem[0] <= 0:
        hasher.update(b"...")
        return
    rem[0] -= 1
    if isinstance(value, str):
        _hash_bounded_str(hasher, value)
    elif isinstance(value, (bytes, bytearray)):
        hasher.update(f"b:{len(value)}:".encode())
        hasher.update(bytes(value[:2048]))
        if len(value) > 4096:
            hasher.update(bytes(value[-2048:]))
    elif isinstance(value, Mapping):
        hasher.update(f"{{{len(value)}:".encode())
        # Keep hashing strictly key-insertion-order independent so semantically identical mappings
        # never produce different keys and bypass _exact_values_equal().
        if len(value) <= 4096:
            keys_sorted = sorted(
                value.keys(),
                key=lambda k: k if isinstance(k, str) else (
                    repr(int(k)) if isinstance(k, float) and math.isfinite(k) and k.is_integer() else str(k)
                ),
            )
            for key in keys_sorted[:64]:
                if rem[0] <= 0:
                    break
                _check_probe_select_deadline()
                _hash_bounded_str(hasher, key if isinstance(key, str) else str(key))
                hasher.update(b":")
                _hash_value(hasher, value[key], budget=rem)
                hasher.update(b",")
        hasher.update(b"}")
    elif isinstance(value, Sequence):
        hasher.update(f"[{len(value)}:".encode())
        for item in value[:64]:
            if rem[0] <= 0:
                break
            _hash_value(hasher, item, budget=rem)
            hasher.update(b",")
        if len(value) > 64 and rem[0] > 0:
            _hash_value(hasher, value[-1], budget=rem)
        hasher.update(b"]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        norm = f"n:{int(fval)}" if (math.isfinite(fval) and fval.is_integer()) else f"n:{fval!r}"
        hasher.update(norm.encode("utf-8"))
    else:
        hasher.update(repr(value)[:256].encode("utf-8", errors="surrogatepass"))


def _probe_target(route: str, payload: Mapping[str, Any]) -> Any:
    return payload["request"] if (route.startswith("/v1/tasks/") and isinstance(payload.get("request"), Mapping)) else payload


def _probe_payload_key(route: str, payload: Mapping[str, Any]) -> str:
    target = _probe_target(route, payload)
    hasher = hashlib.sha256()
    hasher.update(route.encode("utf-8"))
    hasher.update(b":")
    _hash_value(hasher, target)
    return f"{route}:{hasher.hexdigest()}"


def _exact_values_equal(a: Any, b: Any, *, deadline: float | None = None) -> bool:
    """Deadline-checked exact structural comparison used to resolve sampled-key collisions."""
    _check_probe_select_deadline(deadline)
    if a is b:
        return True
    if isinstance(a, str) and isinstance(b, str):
        if len(a) != len(b):
            return False
        step = 65536
        for start in range(0, len(a), step):
            _check_probe_select_deadline(deadline)
            if a[start:start + step] != b[start:start + step]:
                return False
        return True
    if isinstance(a, (bytes, bytearray)) and isinstance(b, (bytes, bytearray)):
        if len(a) != len(b):
            return False
        step = 65536
        for start in range(0, len(a), step):
            _check_probe_select_deadline(deadline)
            if a[start:start + step] != b[start:start + step]:
                return False
        return True
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return False
        for key, val in a.items():
            _check_probe_select_deadline(deadline)
            if key not in b or not _exact_values_equal(val, b[key], deadline=deadline):
                return False
        return True
    if (isinstance(a, Sequence) and not isinstance(a, (str, bytes, bytearray))
            and isinstance(b, Sequence) and not isinstance(b, (str, bytes, bytearray))):
        if len(a) != len(b):
            return False
        for left, right in zip(a, b):
            _check_probe_select_deadline(deadline)
            if not _exact_values_equal(left, right, deadline=deadline):
                return False
        return True
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return bool(a == b)


def _probes_distinct(route_a: str, payload_a: Mapping[str, Any], key_a: str,
                     route_b: str, payload_b: Mapping[str, Any]) -> bool:
    if route_a != route_b:
        return True
    if _probe_payload_key(route_b, payload_b) != key_a:
        return True
    return not _exact_values_equal(_probe_target(route_a, payload_a), _probe_target(route_b, payload_b))


def _probe_payload_size(route: str, payload: Mapping[str, Any]) -> int:
    if route.startswith("/v1/tasks/") and isinstance(payload.get("request"), Mapping):
        return _request_size(payload["request"])
    if route == "/v1/chat/completions" and isinstance(payload.get("messages"), Sequence):
        return sum(_approx_size(m.get("content", "")) for m in payload["messages"][:64] if isinstance(m, Mapping))
    if isinstance(payload.get("prompt"), str):
        return len(payload["prompt"])
    return _approx_size(payload)


def _pick_two_probes(candidates: Sequence[tuple[str, dict[str, Any]]], *,
                     prefer_shortest_first: bool = False) -> list[tuple[str, dict[str, Any]]]:
    if not candidates:
        return []
    if prefer_shortest_first:
        ordered = sorted(candidates, key=lambda pair: _probe_payload_size(pair[0], pair[1]))
        first = ordered[0]
        chosen = [first]
        if len(ordered) >= 2:
            first_size = _probe_payload_size(first[0], first[1])
            first_key = _probe_payload_key(first[0], first[1])
            distinct_key = [
                pair for pair in ordered[1:]
                if _probes_distinct(first[0], first[1], first_key, pair[0], pair[1])
            ]
            distinct_len = [pair for pair in distinct_key if _probe_payload_size(pair[0], pair[1]) != first_size]
            if distinct_len:
                pick = distinct_len[min(len(distinct_len) - 1, max(0, len(distinct_len) // 4))]
                chosen.append(pick)
            elif distinct_key:
                chosen.append(distinct_key[0])
        return chosen
    first = candidates[0]
    chosen = [first]
    if len(candidates) >= 2:
        first_size = _probe_payload_size(first[0], first[1])
        first_key = _probe_payload_key(first[0], first[1])
        distinct = [
            pair for pair in candidates[1:]
            if _probes_distinct(first[0], first[1], first_key, pair[0], pair[1])
        ]
        if distinct:
            second = max(distinct, key=lambda pair: abs(_probe_payload_size(pair[0], pair[1]) - first_size))
            chosen.append(second)
    return chosen


def _ensure_two_probes(probes: Sequence[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """Ensure every non-empty compile probe selection executes two probes (distinct inputs preferred;
    replaying the sole input when no safe distinct variant exists)."""
    items = list(probes)
    if len(items) == 1:
        route, payload = items[0]
        items.append((route, copy.deepcopy(payload)))
    return items[:2]


def select_compile_probes(model: Mapping[str, Any], plans: Mapping[str, Sequence[Mapping[str, Any]]],
                          service: Mapping[str, Any],
                          probe_request: Mapping[str, Any] | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Select up to 2 distinct-shape probe requests for torch.compile validation (triggering both initial
    static compilation and dynamic-shape recompilation), covering quality_only metric suites, plugin benchmarks,
    and fixed-request/catalog fallbacks."""
    if not service.get("url"):
        return []
    operation = model.get("operation")
    metric_requests: list[Mapping[str, Any]] = []
    plugin_entries: list[tuple[Any, Mapping[str, Any]]] = []
    for item in model.get("absolute", []):
        _check_probe_select_deadline()
        problems = plans.get(item["suite"]) or ()
        for problem in problems:
            _check_probe_select_deadline()
            if not isinstance(problem, Mapping):
                continue
            if isinstance(problem.get("request"), Mapping):
                metric_requests.append(problem["request"])
            elif isinstance(problem.get("probe_prompt"), str) or problem.get("probe_messages"):
                plugin_entries.append((item.get("endpoint"), problem))
    metric_candidates: list[tuple[str, dict[str, Any]]] = (
        [(f"/v1/tasks/{operation}", {"request": req}) for req in metric_requests]
        if metric_requests and operation else []
    )
    plugin_candidates = [_plugin_probe_payload(endpoint, problem) for endpoint, problem in plugin_entries]
    if metric_candidates:
        chosen = _pick_two_probes(metric_candidates)
        if len(chosen) < 2 and plugin_candidates:
            chosen_keys = {_probe_payload_key(r, p) for r, p in chosen}
            extras = [pair for pair in sorted(plugin_candidates, key=lambda pair: _probe_payload_size(pair[0], pair[1]))
                      if _probe_payload_key(pair[0], pair[1]) not in chosen_keys]
            if extras:
                chosen.append(extras[0])
        selected = [(route, {"request": _capped_probe_request(payload["request"])}
                     if route.startswith("/v1/tasks/") and isinstance(payload.get("request"), Mapping)
                     else payload)
                    for route, payload in chosen]
        if len(selected) == 1 and operation in ("generate", "translate") and selected[0][0].startswith("/v1/tasks/"):
            if variant := _distinct_text_variant(selected[0][1]["request"], model):
                selected.append((selected[0][0], {"request": variant}))
        return _ensure_two_probes(selected)
    if plugin_candidates:
        return _ensure_two_probes(_pick_two_probes(plugin_candidates, prefer_shortest_first=True))
    if operation and probe_request is not None:
        clean = _capped_probe_request(_strip_server_paths(probe_request))
        probes = [(f"/v1/tasks/{operation}", {"request": clean})]
        if operation in ("generate", "translate") and (second_req := _distinct_text_variant(probe_request, model)):
            probes.append((f"/v1/tasks/{operation}", {"request": second_req}))
        return _ensure_two_probes(probes)
    base = (service.get("info") or {}).get("base_request") or model.get("catalog_request") or {}
    if operation and isinstance(base, Mapping) and base:
        # Send empty/scalar overrides so the server merges its own base_request without rejecting local paths.
        probes = [(f"/v1/tasks/{operation}", {"request": _safe_base_overrides(base)})]
        if operation in ("generate", "translate") and (
            second_req := _distinct_text_variant(base, model, base_override_only=True)
        ):
            probes.append((f"/v1/tasks/{operation}", {"request": second_req}))
        return _ensure_two_probes(probes)
    return []


def select_suite_compile_probes(model: Mapping[str, Any], suite: Any,
                                service: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Select 2 probe requests from a single Suite (preferring distinct shapes, replaying when singleton)."""
    if not service.get("url") or not model.get("operation") or not getattr(suite, "samples", None):
        return []
    _check_probe_select_deadline()
    operation = str(model["operation"])
    requests: list[Mapping[str, Any]] = []
    for sample in suite.samples:
        _check_probe_select_deadline()
        if isinstance(sample, Mapping) and isinstance(sample.get("request"), Mapping):
            requests.append(sample["request"])
    if not requests:
        return []
    chosen = _pick_two_requests(requests)
    if len(chosen) == 1 and operation in ("generate", "translate"):
        if variant := _distinct_text_variant(chosen[0], model):
            chosen.append(variant)
    return _ensure_two_probes([(f"/v1/tasks/{operation}", {"request": req}) for req in chosen])


def select_perf_compile_probes(model: Mapping[str, Any], suites: Sequence[Any],
                               service: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Select 2 probe requests for fixed-request perf timing under torch.compile (preferring distinct shapes)."""
    if not service.get("url") or not suites or not model.get("operation"):
        return []
    _check_probe_select_deadline()
    operation = str(model["operation"])
    requests: list[Mapping[str, Any]] = []
    for suite in suites:
        for sample in (getattr(suite, "samples", None) or ()):
            _check_probe_select_deadline()
            if isinstance(sample, Mapping) and isinstance(sample.get("request"), Mapping):
                requests.append(sample["request"])
    if not requests:
        return []
    chosen = _pick_two_requests(requests)
    if len(chosen) == 1 and operation in ("generate", "translate"):
        if variant := _distinct_text_variant(chosen[0], model):
            chosen.append(variant)
    return _ensure_two_probes([(f"/v1/tasks/{operation}", {"request": req}) for req in chosen])


def _write_compile_probe_record(out: Path | None, record: Mapping[str, Any]) -> None:
    if out is None:
        return
    services._atomic_write_text(out / "compile-probe.json", json.dumps(record, indent=2, default=str) + "\n")


def run_compile_probe(environment: Environment | None, service: Mapping[str, Any], model: Mapping[str, Any],
                      probes: Sequence[tuple[str, dict[str, Any]]], *, out: Path | None = None,
                      task_probe: Callable[..., Any] | None = None,
                      started: float | None = None) -> dict[str, Any]:
    """Run the bounded 2-sample compile probe, writing compile-probe.json and forcing server teardown on
    timeout or compile failure so first_native() falls back to eager immediately."""
    budget_s = compile_probe_budget(environment, model)
    started = time.monotonic() if started is None else float(started)
    deadline = started + budget_s
    probes = _ensure_two_probes(probes)
    if not probes:
        elapsed = time.monotonic() - started
        reason = "compile probe selection produced no executable probe requests"
        _force_stop_service(service)
        _write_compile_probe_record(out, {
            "budget_s": budget_s, "samples_planned": 0, "samples_completed": 0, "samples": [],
            "status": "error", "elapsed_s": round(elapsed, 3), "reason": reason,
            "compiled_graphs": 0, "graph_breaks": 0,
        })
        raise CompileBudgetError(reason)
    operation = str(model.get("operation") or "")
    task_route = f"/v1/tasks/{operation}" if operation else None
    instance = service.get("instance")
    instance_headers = {"X-TRTMC-Server-Instance": str(instance)} if instance else None
    samples: list[dict[str, Any]] = []
    compiled_graphs = 0
    graph_breaks = 0
    summary: dict[str, Any] = {
        "budget_s": budget_s,
        "samples_planned": len(probes),
        "samples_completed": 0,
        "samples": samples,
        "status": "running",
    }

    def _fail_timeout(reason: str, cause: BaseException | None = None) -> None:
        elapsed = time.monotonic() - started
        summary.update(status="timeout", elapsed_s=round(elapsed, 3), reason=reason,
                       compiled_graphs=compiled_graphs, graph_breaks=graph_breaks)
        _force_stop_service(service)
        _write_compile_probe_record(out, summary)
        if cause is not None:
            raise CompileBudgetError(reason) from cause
        raise CompileBudgetError(reason)

    for index, (route, payload) in enumerate(probes, start=1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _fail_timeout(f"compile probe exceeded budget ({budget_s:g}s) before sample {index}/{len(probes)}")
        sample_start = time.monotonic()
        try:
            if route == task_route and isinstance(payload.get("request"), Mapping):
                caller = task_probe or _probe
                response = caller(service, operation, payload["request"], remaining)
            else:
                response = _probe_http(f"{service['url']}{route}", payload, timeout_s=remaining,
                                       headers=instance_headers)
        except TimeoutError as error:
            elapsed = time.monotonic() - started
            samples.append({"index": index, "route": route, "elapsed_s": round(time.monotonic() - sample_start, 3),
                            "status": "timeout", "error": str(error)[:300]})
            _fail_timeout(
                f"compile probe timed out after {elapsed:.1f}s (budget {budget_s:g}s) on sample {index}/{len(probes)}",
                cause=error,
            )
        except Exception as error:
            elapsed = time.monotonic() - started
            reason = f"{type(error).__name__}: {str(error)[:400]}"
            summary.update(status="error", elapsed_s=round(elapsed, 3), reason=reason,
                           compiled_graphs=compiled_graphs, graph_breaks=graph_breaks)
            samples.append({"index": index, "route": route, "elapsed_s": round(time.monotonic() - sample_start, 3),
                            "status": "error", "error": reason})
            _force_stop_service(service)
            _write_compile_probe_record(out, summary)
            raise
        now = time.monotonic()
        sample_elapsed = now - sample_start
        timing = (response or {}).get("trtmc_timing") if isinstance(response, Mapping) else {}
        timing = timing if isinstance(timing, Mapping) else {}
        if timing.get("compiled_graphs") is not None:
            compiled_graphs = int(timing["compiled_graphs"])
        if timing.get("graph_breaks") is not None:
            graph_breaks = int(timing["graph_breaks"])
        if now > deadline:
            elapsed = now - started
            samples.append({"index": index, "route": route, "elapsed_s": round(sample_elapsed, 3),
                            "status": "timeout", "error": f"exceeded budget {budget_s:g}s"})
            _fail_timeout(
                f"compile probe exceeded budget ({elapsed:.3f}s > {budget_s:g}s) after sample {index}/{len(probes)}"
            )
        samples.append({
            "index": index,
            "route": route,
            "elapsed_s": round(sample_elapsed, 3),
            "status": "ok",
            **({"model_call_ms": float(timing["model_call_ms"])} if timing.get("model_call_ms") is not None else {}),
            **({"compiled_graphs": int(timing["compiled_graphs"])} if timing.get("compiled_graphs") is not None else {}),
            **({"graph_breaks": int(timing["graph_breaks"])} if timing.get("graph_breaks") is not None else {}),
        })
        summary["samples_completed"] = index
    total_elapsed = time.monotonic() - started
    high_breaks = graph_breaks >= COMPILE_HIGH_GRAPH_BREAKS
    summary.update(
        status="ok",
        elapsed_s=round(total_elapsed, 3),
        compiled_graphs=compiled_graphs,
        graph_breaks=graph_breaks,
        high_graph_breaks=high_breaks,
        **({"warning": f"high torch.compile graph fragmentation ({graph_breaks} graph breaks across "
                       f"{compiled_graphs} compiled graphs)"} if high_breaks else {}),
    )
    _write_compile_probe_record(out, summary)
    return summary


def _prepare_and_run_compile_probe(environment: Environment | None, service: Mapping[str, Any],
                                   model: Mapping[str, Any],
                                   select_probes: Callable[[], list[tuple[str, dict[str, Any]]]], *,
                                   out: Path | None = None,
                                   task_probe: Callable[..., Any] | None = None) -> dict[str, Any] | None:
    """Bound both probe selection and execution under the single compile probe budget."""
    import inspect

    budget_s = compile_probe_budget(environment, model)
    started = time.monotonic()
    token = _PROBE_SELECT_DEADLINE.set(started + budget_s)
    ctx = contextvars.copy_context()
    try:
        probes = cancel.wait_for(lambda: ctx.run(select_probes), timeout_s=budget_s)
    except TimeoutError as error:
        elapsed = time.monotonic() - started
        reason = f"compile probe selection timed out after {elapsed:.1f}s (budget {budget_s:g}s)"
        _force_stop_service(service)
        _write_compile_probe_record(out, {
            "budget_s": budget_s, "samples_planned": 0, "samples_completed": 0, "samples": [],
            "status": "timeout", "elapsed_s": round(elapsed, 3), "reason": reason,
            "compiled_graphs": 0, "graph_breaks": 0,
        })
        raise CompileBudgetError(reason) from error
    finally:
        _PROBE_SELECT_DEADLINE.reset(token)
    probes = _ensure_two_probes(probes or ())
    if not probes:
        if not service.get("url"):
            return None
        elapsed = time.monotonic() - started
        reason = "compile probe selection produced no executable probe requests"
        _force_stop_service(service)
        _write_compile_probe_record(out, {
            "budget_s": budget_s, "samples_planned": 0, "samples_completed": 0, "samples": [],
            "status": "error", "elapsed_s": round(elapsed, 3), "reason": reason,
            "compiled_graphs": 0, "graph_breaks": 0,
        })
        raise CompileBudgetError(reason)
    params = inspect.signature(run_compile_probe).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    extra: dict[str, Any] = {}
    if task_probe is not None:
        extra["task_probe"] = task_probe
    if accepts_var_kw or "started" in params:
        extra["started"] = started
    return run_compile_probe(environment, service, model, probes, out=out, **extra)


_probe_health_ready = services._probe_health_ready


def _file_edge_digests(path: Path, offset: int) -> tuple[bytes, bytes]:
    """Digest the first 512 bytes and the 512 bytes ending at ``offset`` to cheaply detect prefix rewrites."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(512)
            tail = b""
            if offset > 0:
                tail_start = max(0, offset - 512)
                handle.seek(tail_start)
                tail = handle.read(offset - tail_start)
        return hashlib.sha256(head).digest(), hashlib.sha256(tail).digest()
    except OSError:
        return b"", b""


def _verify_file_prefix_digest(path: Path, offset: int, expected: bytes, *,
                               deadline: float | None = None) -> tuple[bool, bool, bool]:
    """Stream-verify ``sha256(file[0:offset]) == expected``. Returns ``(matches, timed_out, io_ok)``."""
    hasher = hashlib.sha256()
    rem = offset
    try:
        with open(path, "rb") as handle:
            while rem > 0:
                if deadline is not None and time.monotonic() >= deadline:
                    return False, True, True
                chunk = handle.read(min(262144, rem))
                if not chunk:
                    return False, False, True
                hasher.update(chunk)
                rem -= len(chunk)
    except OSError:
        return False, False, False
    return hasher.digest() == expected, False, True


def make_compile_fail_fast(service: Mapping[str, Any], out: Path, *,
                           request_timeout_s: float) -> Callable[..., str | None]:
    """Build a lightweight poll callback for AIPerf runs against a torch.compile reference.

    Triggers immediate abort on: (1) server process exit, (2) /health/ready returning 503
    (BackendUnavailable) or connection refused, (3) an unresponsive /health/ready (timeouts,
    resets, unexpected disconnects, or non-200) or an in-flight request exceeding
    request_timeout_s + grace, (4) any raw AIPerf record violating the unanswered contract
    (excluding valid HTTP 200 InvalidInferenceResultError wrong answers and capacity 422s)
    across all line sizes using streaming top-level field extraction with resumable intra-line
    progress and prefix verification, or (5) per-replica records.jsonl stalling after active
    traffic started (ignoring client dataset loading and post-READY_MARKER export finalization).

    Pass ``final=True, deadline=<monotonic>`` after CLI exit and export settlement to require
    reading every stable raw file to EOF (raising ``TimeoutError`` if scanning cannot finish)."""
    from .aiperf_runner import _iter_jsonl_summaries_resumable, _walk_matching

    urls = list(service.get("urls") or ([service["url"]] if service.get("url") else []))
    raw_records = service.get("records_paths")
    if raw_records:
        records_paths = [Path(p) for p in raw_records if p is not None]
    elif service.get("records") is not None:
        records_paths = [Path(service["records"])]
    else:
        records_paths = []
    pids = list(service.get("pids") or ([service["pid"]] if service.get("pid") is not None else []))

    def _file_size(path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    now0 = time.monotonic()
    state: dict[str, Any] = {
        "replicas": {path: {"last_bytes": _file_size(path), "last_advance": now0, "saw_progress": False, "advances": 0}
                     for path in records_paths},
        "first_traffic_at": None,
        "offsets": {},
        "cursors": {},
        "prefix_hash": {},
        "file_ident": {},  # path -> (st_dev, st_ino, st_size, st_mtime_ns, head_digest, tail_digest)
        "unresponsive_since": {},
        "saw_in_flight_metric": False,
    }
    steady_limit = request_timeout_s + min(30.0, request_timeout_s * 0.25)
    health_timeout = min(2.0, max(0.05, request_timeout_s / 2.0))
    want_fields = frozenset({"status", "error", "metadata"})

    def _record_error_reason(record: Mapping[str, Any]) -> str | None:
        if not unanswered(record):
            return None
        if capacity_rejection(record) is not None:
            return None
        status = record.get("status")
        error = record.get("error")
        if status == 503:
            return f"compile reference returned HTTP 503 ({str(error or '')[:200]})"
        return f"compile request failed fast (status={status}, error={str(error or '')[:200]})"

    def _scan_raw_errors(*, final: bool = False, deadline: float | None = None) -> str | None:
        if not out.is_dir():
            return None
        try:
            walked = _walk_matching(out)
        except OSError as err:
            if final:
                raise TimeoutError(f"final raw export error scan failed to enumerate {out}: {err}") from err
            return None
        paths = walked["shards"] + walked["merged"]
        if not paths:
            return None
        now = time.monotonic()
        if final:
            scan_deadline = deadline
            ordered_paths = paths
        else:
            cap = now + min(0.05, max(0.01, health_timeout))
            scan_deadline = min(deadline, cap) if deadline is not None else cap
            start_idx = int(state.get("shard_cursor", 0)) % len(paths)
            ordered_paths = paths[start_idx:] + paths[:start_idx]
            state["shard_cursor"] = (start_idx + 1) % len(paths)
        total_shards = len(ordered_paths)
        for shard_idx, path in enumerate(ordered_paths):
            now_iter = time.monotonic()
            if scan_deadline is not None and now_iter >= scan_deadline:
                if final:
                    raise TimeoutError("final raw export error scan timed out before reaching EOF")
                return None
            if final or scan_deadline is None:
                shard_deadline = scan_deadline
            else:
                remaining_shards = max(1, total_shards - shard_idx)
                remaining_budget = max(0.0, scan_deadline - now_iter)
                slice_s = max(0.005, remaining_budget / remaining_shards)
                shard_deadline = min(scan_deadline, now_iter + slice_s)
            try:
                st = path.stat()
            except OSError:
                if final:
                    raise TimeoutError(f"final raw export error scan could not stat {path.name}")
                continue
            prev = state["file_ident"].get(path)
            offset = state["offsets"].get(path, 0)
            cursor = state["cursors"].get(path)
            prefix_h = state["prefix_hash"].get(path)
            size = st.st_size
            reset = False
            head_digest: bytes | None = None
            tail_digest: bytes | None = None
            if prev is None:
                reset = True
            else:
                prev_dev, prev_ino, prev_size, prev_mtime, prev_head, prev_tail = prev
                if st.st_dev != prev_dev or st.st_ino != prev_ino or size < offset:
                    reset = True
                elif cursor is not None and size < cursor.file_pos:
                    reset = True
                elif offset > 0 or cursor is not None:
                    check_pos = cursor.file_pos if cursor is not None else offset
                    head_digest, tail_digest = _file_edge_digests(path, check_pos)
                    if head_digest != prev_head or (check_pos > 0 and tail_digest != prev_tail):
                        reset = True
                    elif final and cursor is not None:
                        # Authoritative final check: cover the entire scanned prefix through cursor.file_pos.
                        if cursor.prefix_hasher is not None:
                            matches, ver_to, io_ok = _verify_file_prefix_digest(
                                path, cursor.file_pos, cursor.prefix_hasher.digest(), deadline=scan_deadline,
                            )
                            if ver_to:
                                raise TimeoutError(f"final raw export prefix verification timed out on {path.name}")
                            if not io_ok:
                                raise TimeoutError(f"final raw export prefix verification failed to read {path.name}")
                            if not matches:
                                reset = True
                        else:
                            reset = True
                    elif final and offset > 0:
                        if prefix_h is not None:
                            matches, ver_to, io_ok = _verify_file_prefix_digest(
                                path, offset, prefix_h.digest(), deadline=scan_deadline,
                            )
                            if ver_to:
                                raise TimeoutError(f"final raw export prefix verification timed out on {path.name}")
                            if not io_ok:
                                raise TimeoutError(f"final raw export prefix verification failed to read {path.name}")
                            if not matches:
                                reset = True
                        else:
                            reset = True
                elif size == offset and cursor is None and st.st_mtime_ns != prev_mtime:
                    reset = True
            malformed_paths: set[Path] = state.setdefault("malformed", set())
            if reset:
                offset = 0
                cursor = None
                prefix_h = hashlib.sha256()
                state["offsets"][path] = 0
                state["cursors"].pop(path, None)
                state["prefix_hash"][path] = prefix_h
                malformed_paths.discard(path)
            elif prefix_h is None:
                prefix_h = hashlib.sha256()
                state["prefix_hash"][path] = prefix_h
            if size <= offset and cursor is None:
                if final and path in malformed_paths:
                    return f"compile raw export {path.name} contained unreadable or truncated JSONL record"
                continue
            bad_lines: list[int] = []
            entries, new_offset, reached_eof, ok, next_cursor, new_prefix_h = _iter_jsonl_summaries_resumable(
                path, start_offset=offset, want_fields=want_fields, deadline=shard_deadline,
                cursor=cursor, prefix_hasher=prefix_h, strict_malformed=final,
                malformed_out=bad_lines,
            )
            if bad_lines:
                malformed_paths.add(path)
            state["offsets"][path] = new_offset
            state["prefix_hash"][path] = new_prefix_h
            if next_cursor is not None:
                state["cursors"][path] = next_cursor
            else:
                state["cursors"].pop(path, None)
            next_check_pos = next_cursor.file_pos if next_cursor is not None else new_offset
            new_head, new_tail = _file_edge_digests(path, next_check_pos)
            state["file_ident"][path] = (st.st_dev, st.st_ino, size, st.st_mtime_ns, new_head, new_tail)
            for fields, _, _ in entries:
                if reason := _record_error_reason(fields):
                    return reason
            if not ok or (final and path in malformed_paths):
                if final:
                    return f"compile raw export {path.name} contained unreadable or truncated JSONL record"
                continue
            if not reached_eof:
                if final:
                    raise TimeoutError(f"final raw export error scan timed out before EOF on {path.name}")
                continue
        return None

    def check(*, final: bool = False, deadline: float | None = None) -> str | None:
        for pid in pids:
            if not _alive(int(pid)):
                return f"compile reference server process {pid} exited unexpectedly"
        now = time.monotonic()
        for url in urls:
            probe_timeout = health_timeout
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if final:
                        raise TimeoutError("final health verification timed out")
                    break
                probe_timeout = min(probe_timeout, rem)
            try:
                status, raw = _probe_health_ready(url, probe_timeout)
            except ConnectionRefusedError:
                return f"compile reference unreachable at {url}: connection refused"
            except Exception as error:  # noqa: BLE001 - TimeoutError, ConnectionResetError, RemoteDisconnected, OSError
                if isinstance(getattr(error, "reason", None), ConnectionRefusedError):
                    return f"compile reference unreachable at {url}: connection refused"
                since = state["unresponsive_since"].setdefault(url, now)
                elapsed = time.monotonic() - since
                if elapsed > steady_limit:
                    return (f"compile reference at {url} unresponsive for {elapsed:.1f}s "
                            f"(limit {steady_limit:.1f}s, {type(error).__name__})")
                continue
            if status == 503:
                state["unresponsive_since"].pop(url, None)
                try:
                    reason = str(json.loads(raw.decode("utf-8", errors="replace") or "{}").get("reason") or "unavailable")
                except ValueError:
                    reason = "unavailable"
                return f"compile reference stopped serving: {reason[:300]}"
            if status != 200:
                since = state["unresponsive_since"].setdefault(url, now)
                elapsed = time.monotonic() - since
                if elapsed > steady_limit:
                    return (f"compile reference at {url} returned HTTP {status} for {elapsed:.1f}s "
                            f"(limit {steady_limit:.1f}s)")
                continue
            try:
                health = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
            except ValueError:
                since = state["unresponsive_since"].setdefault(url, now)
                elapsed = time.monotonic() - since
                if elapsed > steady_limit:
                    return (f"compile reference at {url} returned malformed health JSON for {elapsed:.1f}s "
                            f"(limit {steady_limit:.1f}s)")
                continue
            state["unresponsive_since"].pop(url, None)
            if isinstance(health, Mapping) and "in_flight" in health:
                state["saw_in_flight_metric"] = True
                if int(health.get("in_flight") or 0) > 0:
                    oldest = max(0.0, float(health.get("oldest_in_flight_s") or 0.0))
                    if oldest > steady_limit:
                        return (f"compile request on {url} stalled in flight for {oldest:.1f}s "
                                f"(limit {steady_limit:.1f}s)")
        if raw_reason := _scan_raw_errors(final=final, deadline=deadline):
            return raw_reason
        # Only fall back to per-replica records.jsonl stall tracking for servers without /health/ready
        # in_flight telemetry, and only after traffic has reached the server (never during dataset loading
        # or post-profile export finalization).
        exporting = out.is_dir() and (
            any(out.glob(f"**/{READY_MARKER}"))
            or any(out.glob(f"**/{RAW_EXPORT}"))
            or any(out.glob("**/profile_export.jsonl"))
        )
        if not state["saw_in_flight_metric"] and state["replicas"] and not exporting:
            now = time.monotonic()
            for path, rstate in state["replicas"].items():
                current = _file_size(path)
                if current > rstate["last_bytes"]:
                    rstate["last_bytes"] = current
                    rstate["last_advance"] = now
                    rstate["saw_progress"] = True
                    rstate["advances"] += 1
                    if state["first_traffic_at"] is None:
                        state["first_traffic_at"] = now
            total_advances = sum(r["advances"] for r in state["replicas"].values())
            for path, rstate in state["replicas"].items():
                if rstate["saw_progress"]:
                    stalled = now - rstate["last_advance"]
                    if stalled > steady_limit:
                        return (f"compile reference ({path.name}) stalled without completing a request "
                                f"for {stalled:.1f}s (limit {steady_limit:.1f}s)")
                elif len(state["replicas"]) > 1 and total_advances >= 2 and state["first_traffic_at"] is not None:
                    stalled = now - state["first_traffic_at"]
                    if stalled > steady_limit:
                        return (f"compile reference ({path.name}) stalled on initial request while peers advanced "
                                f"({stalled:.1f}s > {steady_limit:.1f}s)")
        return None

    return check


def compile_aiperf_kwargs(environment: Environment | None, service: Mapping[str, Any],
                          model: Mapping[str, Any], out: Path) -> dict[str, Any]:
    """Extra run_aiperf kwargs for torch.compile references; empty for non-compile runs."""
    if service.get("mode") != "compile":
        return {}
    req_timeout = compile_request_timeout(environment, model)
    return {
        "request_timeout_s": req_timeout,
        "fail_fast": make_compile_fail_fast(service, out, request_timeout_s=req_timeout),
        "poll_interval_s": min(COMPILE_POLL_INTERVAL_S, max(0.05, req_timeout / 4.0)),
    }


def keeps_artifacts(model: Mapping[str, Any]) -> bool:
    """A benchmark reads the output files the servers write (their scratch is then kept)."""
    return any(
        item.get("postprocess")
        or item.get("metric") in gold_metrics.ARTIFACT_METRICS
        or bool((item.get("gate") or {}).get("keep_artifacts"))
        for item in model.get("absolute", [])
    )


def run_native(environment: Environment, model: Mapping[str, Any], python: str, plans: Mapping[str, Sequence],
               out: Path, probe_request: Mapping[str, Any] | None = None, *, mps_env: Mapping[str, str] | None = None,
               precisions: Sequence[str] | None = None, started: Callable[[Mapping[str, Any]], None] | None = None,
               go: threading.Event | None = None, finished: threading.Event | None = None,
               release: threading.Event | None = None, copies: int | None = None) -> dict[str, Any]:
    """Every benchmark on the native model: the reference adapter at the first precision of
    ``accuracy_precisions`` and mode of ``native_modes`` it serves (torch.compile, else eager in its place). The
    adapter runs as up to ``native_replicas`` (environment) copies that fit on the GPU, each answering one
    problem at a time: the answers do not change, its model-call times are then not comparable."""
    from .runner import accuracy_precisions, first_native

    def answer(attempt: Any) -> dict[str, Any]:
        tag = f"{attempt.mode}-{attempt.precision}"
        count = copies or native_copies(environment)
        with serving_replicas(environment, dict(model), "reference", out / f"absolute-native-server-{tag}",
                              count=count, mode=attempt.mode, precision=attempt.precision, python=python,
                              compile_fallback=attempt.compile_fallback, keep_artifacts=keeps_artifacts(model),
                              mps_env=mps_env) as service:
            try:
                if started is not None:  # the copies hold their memory, idle: the other side may size its own
                    started(service)
                while go is not None and not go.wait(1):  # the other side's copies are starting
                    cancel.check()
                if attempt.mode == "compile":
                    _prepare_and_run_compile_probe(
                        environment, service, model,
                        lambda: select_compile_probes(model, plans, service, probe_request),
                        out=service.get("out") or (out / f"absolute-native-server-{tag}"),
                    )
                elif probe_request is not None:
                    _probe(service, model["operation"], probe_request)
                runs = {item["suite"]: run_side(environment, service, model, item, plans[item["suite"]],
                                                out / f"absolute-native-{tag}")
                        for item in model["absolute"]}
                for name, side in runs.items():
                    answers = side.get("observations") or side.get("records") or {}
                    if side.get("failed") and not any(answers.values()):
                        raise RuntimeError(f"{name}: no successful native responses "
                                           f"({next(iter(side['failed'].values()))})")
                # A compiled run that left problems unanswered (a request timed out while it compiled, say) answers
                # again in eager mode; an incomplete eager run is returned (fewer copies may then answer it).
                if attempt.mode == "compile" and (gap := incomplete(model, plans, runs)):
                    raise RuntimeError(f"incomplete under torch.compile: {gap}")
            finally:  # sharing an MPS daemon, no copy leaves while the other side's copies still answer
                if finished is not None:
                    finished.set()
                while release is not None and not release.wait(1):
                    cancel.check()
        return {"runs": runs, "replicas": service["replicas"], "mps": bool(service.get("mps"))}

    native, attempt = first_native(
        model["reference"],
        answer,
        precisions=precisions if precisions is not None else accuracy_precisions(model["reference"]),
    )
    return {"backend": "reference", "precision": attempt.precision, "mode": attempt.mode, **native,
            **({"compile_fallback": attempt.compile_fallback} if attempt.compile_fallback else {}),
            **({"fallback_from": attempt.precision_fallback} if attempt.precision_fallback else {})}


def native_copies(environment: Environment) -> int:
    return 1 if environment.values.get("smoke") else int(environment.values.get("native_replicas") or 1)


def run_native_alone(environment: Environment, model: Mapping[str, Any], python: str, plans: Mapping[str, Sequence],
                     out: Path, probe_request: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The native side on its own (no overlap, or it failed there). When its copies ran out of GPU memory on
    some problems (a large input on each of several copies at once), it answers again as half as many copies,
    down to one, each attempt in a directory of its own."""
    copies, reduced = native_copies(environment), []
    while True:
        where = out / f"native-{copies}-copies" if reduced else out
        native = run_native(environment, model, python, plans, where, probe_request, copies=copies)
        started = int(native.get("replicas") or copies)  # fewer may have fit the GPU
        gap = incomplete(model, plans, native["runs"])
        if not gap or started == 1 or "out of memory" not in gap.lower():
            return {**native, **({"copies_reduced": "; ".join(reduced)[:600]} if reduced else {})}
        reduced.append(f"{started} copies: {gap}"[:300])
        copies = max(1, started // 2)


def incomplete(model: Mapping[str, Any], plans: Mapping[str, Sequence], runs: Mapping[str, Any]) -> str | None:
    """Why one side's Acc runs did not answer every problem (failed or missing requests, a suite not run), or
    None. Wrong answers are answers: only what never came back counts."""
    for item in model["absolute"]:
        side = runs.get(item["suite"])
        if side is None:
            return f"{item['suite']}: not run"
        if side.get("failed"):
            return f"{item['suite']}: {next(iter(side['failed'].values()))}"
        answered = side.get("observations") if "observations" in side else side.get("records")
        for name, found in (answered or {}).items():
            beyond = len((side.get("rejected") or {}).get(name) or {})  # out of scope: not a missing answer
            if len(found) + beyond < len(plans[item["suite"]]):
                return f"{item['suite']} ({name}): {len(found)} of {len(plans[item['suite']])} answered"
        if not answered:
            return f"{item['suite']}: no answers"
    return None


def overlapped_acc(environment: Environment, model: Mapping[str, Any], python: str, plans: Mapping[str, Sequence],
                   out: Path, probe_request: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Both sides' Acc answers at once (environment ``acc_overlap``), under one MPS daemon: the native copies start
    at the first native precision, sized alone, and wait idle; TRTMC's copies then start, sized against what is
    left with the native copies' growth held back; then both sides answer concurrently. Each copy answers one
    request at a time, so the answers are each side's own. Returns the native side or its error and TRTMC's runs
    with its copies or its error (an incomplete side is an error): the caller lets that side answer alone. No copy
    of either side stops before both sides have answered (a client leaving the shared MPS server stalled the other
    side's copies on GB300). An interrupt cancels the native side's work before the daemon stops."""
    import contextvars
    from .runner import accuracy_precisions
    from .services import REPLICA_GROWTH, mps

    result: dict[str, Any] = {}
    ready, go, native_copies = threading.Event(), threading.Event(), {}
    native_finished, release = threading.Event(), threading.Event()

    def up(service: Mapping[str, Any]) -> None:
        native_copies.update(replicas=int(service.get("replicas") or 1), footprint=service.get("footprint_mib") or 0)
        ready.set()

    with mps(environment, out / "acc-mps") as shared:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            # The native side's servers and runs in a directory of the overlap's own: a fallback run keeps them.
            native_ctx = contextvars.copy_context()
            native = pool.submit(native_ctx.run, run_native, environment, model, python, plans, out / "acc-overlap", probe_request,
                                 mps_env=shared, precisions=accuracy_precisions(model["reference"])[:1], started=up, go=go,
                                 finished=native_finished, release=release)

            def native_answered() -> None:  # a client leaving the shared MPS server can stall the others' work
                while not (native_finished.wait(1) or native.done() or cancel.EVENT.is_set()):
                    pass

            while not ready.wait(1) and not native.done():
                pass
            reserve = int((REPLICA_GROWTH - 1) * native_copies.get("footprint", 0) * native_copies.get("replicas", 0))
            try:
                with serving_replicas(environment, dict(model), "trtmc", out / "acc-overlap" / "candidate-acc",
                                      count=int(environment.values.get("candidate_replicas") or 1),
                                      keep_artifacts=keeps_artifacts(model), mps_env=shared,
                                      reserve_mib=reserve) as service:
                    go.set()
                    try:
                        candidate = run_candidate(environment, service, model, plans, out / "acc-overlap")
                    except BaseException as error:
                        if not isinstance(error, Exception):  # an interrupt: the native side stops too
                            cancel.EVENT.set()
                        raise
                    finally:  # TRTMC's copies stay until the native side has answered too, then both sides stop
                        try:
                            native_answered()
                        except BaseException:  # an interrupt during this wait: both sides stop, briefly
                            cancel.EVENT.set()
                            raise
                        finally:
                            release.set()
                    gap = incomplete(model, plans, candidate)
                    if gap:
                        result["candidate_error"] = f"incomplete: {gap}"
                    else:
                        result["candidate"] = candidate
                        result["copies"] = {"candidate_replicas": int(service.get("replicas") or 1),
                                            "candidate_mps": bool(service.get("mps"))}
            except Exception as error:  # noqa: BLE001 - TRTMC then answers on its own, after the native side
                result["candidate_error"] = f"{type(error).__name__}: {error}"[:1500]
            go.set()  # the native side answers even when TRTMC could not start
            release.set()
            try:
                native_result = native.result()
                gap = incomplete(model, plans, native_result["runs"])
                if gap:
                    result["native_error"] = f"incomplete: {gap}"
                else:
                    result["native"] = native_result
            except Exception as error:  # noqa: BLE001 - the native side then runs on its own
                result["native_error"] = f"{type(error).__name__}: {error}"[:1500]
        except BaseException:
            cancel.EVENT.set()  # the native side's AIPerf runs and server starts stop now
            raise
        finally:
            pool.shutdown(wait=True)  # its servers stopped before the daemon does
            cancel.EVENT.clear()
    return result


def run_candidate(environment: Environment, service: Mapping[str, Any], model: Mapping[str, Any],
                  plans: Mapping[str, Sequence], out: Path) -> dict[str, Any]:
    return {item["suite"]: run_side(environment, service, model, item, plans[item["suite"]], out / "absolute-trtmc",
                                    capacity=True)
            for item in model["absolute"]}


def precision_gate(item: Mapping[str, Any], native_precision: str | None,
                   candidate_precision: str | None) -> Mapping[str, Any]:
    """The item with its mismatched-precision tolerance when the native model ran at another precision."""
    if (native_precision and candidate_precision and native_precision != candidate_precision
            and item.get("mismatched_precision_gate")):
        return {**item, "gate": dict(item["mismatched_precision_gate"]),
                "precision_note": f"native {native_precision} vs TRTMC {candidate_precision}: "
                                  "the mismatched-precision tolerance applies"}
    return item


def entries(model: Mapping[str, Any], plans: Mapping[str, Sequence], candidate: Mapping[str, Any],
            native: Mapping[str, Any], native_error: str | None, candidate_replicas: int = 1,
            candidate_mps: bool = False, concurrent_sides: bool = False) -> list[dict[str, Any]]:
    results = []
    runs = native.get("runs") or {}
    for item in model["absolute"]:
        problems = plans[item["suite"]]
        if not problems:  # nothing to compare: not a score of zero on either side
            length = model.get("candidate", {}).get("max_sequence_length")
            results.append({**error_entry(item, 0, f"no {item['suite']} problem fits the bundle"
                                          + (f"'s {length}-token sequence length" if length else "")),
                            "candidate_replicas": candidate_replicas, "candidate_mps": candidate_mps})
            continue
        item = precision_gate(item, native.get("precision"), model.get("candidate", {}).get("precision"))
        if native_error or item["suite"] not in runs:
            results.append({**error_entry(item, len(problems), f"native side: {native_error or 'not run'}"),
                            "candidate_replicas": candidate_replicas, "candidate_mps": candidate_mps})
        else:
            entry = judge_in_capacity(item, problems, candidate[item["suite"]], runs[item["suite"]])
            if item.get("precision_note"):
                entry["notes"] = [*entry.get("notes", []), item["precision_note"]]
            if native.get("compile_fallback"):
                entry["notes"] = [*entry.get("notes", []), "native torch.compile failed; eager answered in its "
                                  f"place: {str(native['compile_fallback'])[:200]}"]
            entry["native"] = {"backend": native.get("backend"), "precision": native.get("precision"),
                               "mode": native.get("mode", "eager"),
                               "replicas": native.get("replicas", 1), "mps": bool(native.get("mps")),
                               **({"compile_fallback": native["compile_fallback"]} if native.get("compile_fallback")
                                  else {}),
                               **({"fallback_from": native["fallback_from"]} if native.get("fallback_from") else {}),
                               **({"copies_reduced": native["copies_reduced"]} if native.get("copies_reduced") else {})}
            concurrent = [f"{side} ran as {copies} concurrent copies" for side, copies in
                          (("native", native.get("replicas", 1)), ("TRTMC", candidate_replicas)) if copies > 1]
            concurrent += ["both sides answered at once"] if concurrent_sides else []
            if concurrent and entry.get("workload_perf", {}).get("pairs"):
                perf = entry["workload_perf"]
                note = perf.get("note") or f"{'; '.join(concurrent)}: model-call times are not comparable"
                entry["workload_perf"] = {**perf, "light": "white", "note": note}
            entry["candidate_replicas"], entry["candidate_mps"] = candidate_replicas, candidate_mps
            if concurrent_sides:
                entry["sides_concurrent"] = True
            results.append(entry)
    return results


def candidate_entries(environment: Environment, service: Mapping[str, Any], model: Mapping[str, Any], out: Path, *,
                      plans: Mapping[str, Sequence], native: Mapping[str, Any],
                      native_error: str | None) -> list[dict[str, Any]]:
    """TRTMC's answers on the candidate server (or its copies: ``service["replicas"]``), judged against the
    native ones (errors become entries, so the Perf measurement still runs)."""
    copies = {"candidate_replicas": int(service.get("replicas") or 1), "candidate_mps": bool(service.get("mps"))}
    try:
        candidate = run_candidate(environment, service, model, plans, out)
    except Exception as error:  # noqa: BLE001 - the entries carry the failure
        return [{**error_entry(item, len(plans[item["suite"]]), f"TRTMC side: {type(error).__name__}: {error}"),
                 **copies} for item in model["absolute"]]
    return entries(model, plans, candidate, native, native_error, **copies)
