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

import functools
import hashlib
import json
import re
import shutil
import statistics
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import cancel, execution, gold_metrics, noninferiority
from .aiperf_runner import run_aiperf
from .config import ConfigError, Environment
from .judge import CPU_REFERENCE_TIMING, light
from .services import serving_replicas
from .suites import SELECTION_SEED, build_suite, request_sha

WORKLOAD_MARGIN_PERCENT = 5.0
# A request answers within seconds; whole-benchmark runs of large native models take hours.
RUN_TIMEOUT_S = 12 * 3600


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
    environ = {"HF_DATASETS_CACHE": str(environment["hf_datasets_cache"]),
               # One selection per settings: the plan's, read back by both sides' AIPerf runs.
               "TRTMC_ACCURACY_CACHE": str(Path(environment["hf_datasets_cache"]) / "trtmc-accuracy-selections"),
               "TRTMC_ACCURACY_TOKEN_LIMIT": str(model["candidate"]["max_sequence_length"]),
               # The chat route counts the prompt as rendered (else a 128-token allowance when the tokenizer has
               # no template); plain completions add at most a BOS token.
               "TRTMC_ACCURACY_TEMPLATE_MARGIN": "128" if item.get("endpoint") == "chat" else "8",
               "TRTMC_ACCURACY_SEED": str(SELECTION_SEED),
               "TRTMC_ACCURACY_TOKENIZER": tokenizer_source(model)[0]}
    revision = pinned_revision(*tokenizer_source(model))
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
        if item.get("truncate_tokens"):  # the same text on both sides, whatever each side's own cut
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

    tok_name, tok_rev = tokenizer_source(model)
    retention.note_checkpoint_repo_touched(tok_name, revision=tok_rev)
    chosen = problems(item["plugin"], item.get("tasks"), int(item.get("n_shots", 0)),
                      selection_environment(environment, model, item))
    return [{"task": problem.task, "gold": problem.ground_truth} for problem in chosen]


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
    result = []
    for sample in samples:
        request = dict(sample["request"])
        if isinstance(request.get("prompt"), str):
            ids = tokenizer(request["prompt"], add_special_tokens=False)["input_ids"]
            if len(ids) > limit:
                request["prompt"] = tokenizer.decode(ids[:limit], skip_special_tokens=True)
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
    run = run_aiperf(environment, out, ["--endpoint-type", "trtmc_task",
                                        *_targets(service, f"/v1/tasks/{model['operation']}"), "--input-file", str(inputs), "--custom-dataset-type", "single_turn",
                                        "--dataset-sampling-strategy", "sequential",
                                        "--request-count", str(len(problems))], timeout_s=run_timeout(environment, model))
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
        run = run_aiperf(environment, out / f"{item['suite']}-{name}", _arguments(model, item, service, count, seed),
                         env=selection_environment(environment, model, item), timeout_s=run_timeout(environment, model))
        side = plugin_side(run, problems, capacity=capacity)
        for key in ("records", "exit", "timings", "rejected", "failed"):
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
        identity = metadata.get("conversation_id")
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
    if rejected:
        side["rejected"] = rejected
    if failed:
        side["failed"] = failed_reason(failing, len(failed))
    return side


def unanswered(record: Mapping[str, Any]) -> bool:
    """A request without an answer (an HTTP or transport failure). An HTTP 200 with empty content (AIPerf's
    InvalidInferenceResultError) is an answer: AIPerf grades it, as a wrong one."""
    if record.get("status") != 200:
        return True
    error = record.get("error")
    return bool(error) and not (isinstance(error, Mapping) and error.get("type") == "InvalidInferenceResultError")


# Words of TRTMC's prompt-length rejections (the near-capacity request's search).
CAPACITY_WORDS = ("exceed", "capacity", "exhaust")
# TRTMC's rejection of an input beyond the bundle's shipped capacity: exceeding its prompt or cache length or an
# input limit ("prompt exceeds the prefill profile", "exceeds the model's fixed KV cache capacity", "exceeded its
# fixed cache length", "exceeds the bundle's single-segment limit"), not any other rejected request.
CAPACITY_LIMIT = re.compile(r"\b(exceed|exhaust)\w*\b.*\b(prefill profile|kv ?cache|cache length|max_length|max_seq_len"
                            r"|max_input_duration|segment limit|engine capacity)", re.IGNORECASE)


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
                position = indices[metadata["conversation_id"]] if indices is not None else int(metadata["session_num"])
                found[position] = {"model_call_ms": float(timing["model_call_ms"]),
                                   "prompt_tokens": usage.get("prompt_tokens"),
                                   "completion_tokens": usage.get("completion_tokens"),
                                   **({"reference_device": timing["reference_device"]} if timing.get("reference_device") else {})}
    return found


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
                mine[index] = {"passed": False, "unparsed": True, "actual": NO_ANSWER}
                missed.add(index)
        records[name] = mine
    if not missed:
        return dict(candidate), None
    filled = {**candidate, "records": {**(candidate.get("records") or {}), **records}}
    return filled, _unanswered_note(len(missed), candidate)


def _correct(record: Mapping[str, Any] | None) -> bool | None:
    return None if record is None else bool(record.get("passed"))


def _paired(problems: Sequence[Mapping[str, Any]], candidate: Mapping[int, Any],
            native: Mapping[int, Any]) -> dict[str, Any]:
    counts = Counter()
    per_task: dict[str, Counter] = defaultdict(Counter)
    examples = []
    for index, problem in enumerate(problems):
        mine, theirs = _correct(candidate.get(index)), _correct(native.get(index))
        if mine is None or theirs is None:
            counts["missing_trtmc" if mine is None else "missing_native"] += 1
            continue
        key = {(True, True): "both_correct", (True, False): "trtmc_only", (False, True): "native_only",
               (False, False): "both_wrong"}[(mine, theirs)]
        counts[key] += 1
        per_task[problem["task"]][key] += 1
        counts["trtmc_unparsed"] += bool(candidate[index].get("unparsed"))
        counts["native_unparsed"] += bool(native[index].get("unparsed"))
        if key == "native_only" and len(examples) < 5:
            examples.append({"sample_id": f"{problem['task']}/{index}",
                             "explanation": f"native correct, TRTMC wrong (gold {str(problem['gold'])[:80]!r})",
                             "actual": str(candidate[index].get("actual"))[:200],
                             "expected": str(native[index].get("actual"))[:200]})
    return {"counts": dict(counts), "per_task": per_task, "examples": examples}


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


def judge_corpus(item: Mapping[str, Any], problems: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any],
                 native: Mapping[str, Any]) -> dict[str, Any]:
    """The entry of a corpus metric (WER, chrF, Spearman, mAP): both sides' statistic and the bootstrap
    outcome."""
    expected = len(problems)
    mine = gold_metrics.answered(item["metric"], problems, candidate["observations"]["greedy"])
    theirs = gold_metrics.answered(item["metric"], problems, native["observations"]["greedy"])
    missed = sorted(set(theirs) - set(mine)) if item["metric"] in EMPTY_ANSWERS else []
    mine = {**mine, **{index: dict(EMPTY_ANSWERS[item["metric"]]) for index in missed}}
    paired = len(set(mine) & set(theirs))
    entry: dict[str, Any] = {"suite": item["suite"], "source": "absolute", "benchmark": item["metric"],
                             "endpoint": "trtmc_task", "expected_samples": expected, "samples": paired, "passed": None,
                             "gate": dict(item["gate"]),
                             "aiperf_exit": {"trtmc": candidate["exit"], "native": native["exit"]}}
    if paired < expected:
        entry["status"], entry["reasons"] = "error", [f"{expected - paired} of {expected} problems lack a usable output "
                                                      "on one side"]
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
    missed = [index for index in native_usable if not usable(mine.get(index))]  # TRTMC's misses: outside it
    paired = [index for index in native_usable if index not in missed]
    entry: dict[str, Any] = {"suite": item["suite"], "source": "absolute", "benchmark": item["metric"],
                             "endpoint": "trtmc_task", "expected_samples": expected, "samples": len(native_usable),
                             "gate": dict(item["gate"]), "aiperf_exit": {"trtmc": candidate["exit"], "native": native["exit"]}}
    if len(native_usable) < expected:
        return {**entry, "passed": None, "status": "error",
                "reasons": [f"{expected - len(native_usable)} of {expected} problems lack a usable native output"]}
    results = [(index, *compare(mine[index], theirs[index], item["gate"])) for index in paired]
    results += [(index, False, NO_ANSWER) for index in missed]
    unreadable = [reason for _, ok, reason in results if ok is None]
    if unreadable:  # an output missing or unreadable is missing evidence, never a failure
        return {**entry, "passed": None, "status": "error",
                "reasons": [f"{len(unreadable)} of {expected} outputs lack readable evidence ({unreadable[0][:200]})"]}
    failures = [{"sample_id": problems[index].get("sample_id", str(index)), "explanation": reason}
                for index, ok, reason in results if not ok]
    allowed = _tolerated_outliers(item["gate"], compare, mine, theirs, results, expected) if failures else None
    if allowed is not None:  # single-sample outliers of one precision, each within the relaxed outlier gate
        entry.update(passed=expected - len(failures), required_passes=expected - allowed, failures=[],
                     outliers=failures[:10], status="pass", reasons=[],
                     notes=[f"{len(failures)} of {expected} outputs outside the tolerance but within the outlier gate "
                            f"(at most {allowed} allowed)"])
        return entry
    entry.update(passed=expected - len(failures), required_passes=expected, failures=failures[:5],
                 status="pass" if not failures else "fail",
                 reasons=[f"{len(failures)} of {expected} outputs outside the tolerance"] if failures else [])
    return entry


def _tolerated_outliers(gate: Mapping[str, Any], compare: Callable, mine: Mapping[int, Any], theirs: Mapping[int, Any],
                        results: Sequence[tuple[int, bool | None, str]], expected: int) -> int | None:
    """How many outliers the gate's ``outliers`` policy (``max_fraction`` of the problems, each within
    ``outliers.gate`` merged over the gate) allows, when every output outside the tolerance is such an
    outlier; None otherwise. A missing answer is never an outlier, and a systematic error fails as before."""
    policy = gate.get("outliers")
    if not policy:
        return None
    failed = [(index, reason) for index, ok, reason in results if not ok]
    allowed = int(float(policy["max_fraction"]) * expected)
    if len(failed) > allowed:
        return None
    relaxed = {**{key: value for key, value in gate.items() if key != "outliers"}, **dict(policy.get("gate") or {})}
    if any(reason == NO_ANSWER or compare(mine[index], theirs[index], relaxed)[0] is not True
           for index, reason in failed):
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
    paired = [_paired(problems, candidate["records"][name], native["records"].get(name, {})) for name in repetitions]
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
    return entry


def rejected(side: Mapping[str, Any]) -> dict[int, str]:
    """The problems a side's backend rejected as beyond the bundle's capacity, in any repetition."""
    return {index: reason for found in (side.get("rejected") or {}).values() for index, reason in found.items()}


def _kept(side: Mapping[str, Any], keep: Sequence[int]) -> dict[str, Any]:
    """``side`` with only the problems ``keep`` (old indices), renumbered in that order."""
    new = {old: index for index, old in enumerate(keep)}
    renumbered = {key: {name: {new[old]: value for old, value in found.items() if old in new}
                        for name, found in (side.get(key) or {}).items()}
                  for key in ("records", "observations", "timings") if key in side}
    return {**side, **renumbered, "rejected": {}}


# Corpus metrics whose rows refer to each other (sentence pairs, a query and its documents): a row cannot leave alone.
STRUCTURED_METRICS = {"sts_spearman", "retrieval_ndcg", "retrieval_ndcg10"}
# Fixed-input custom family parity suites where every required sample must run (capacity rejections fail, never omit).
STRICT_PARITY_METRICS = {"family_parity"}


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
        return {**entry, "out_of_capacity": len(beyond), "notes": [*entry.get("notes", []), note]}
    if item.get("metric") in STRICT_PARITY_METRICS:
        entry = judge(item, problems, candidate, native)
        # Do not set out_of_capacity here: timing coverage must not treat rejected parity samples as excluded.
        return {**entry, "capacity_rejections": len(beyond), "notes": [*entry.get("notes", []), note]}
    keep = [index for index in range(len(problems)) if index not in beyond]
    note += " and are left out on both sides"
    if not keep:
        return {**error_entry(item, len(problems), f"every problem exceeds the bundle's capacity: {note}"),
                "out_of_capacity": len(beyond)}
    entry = judge(item, [problems[index] for index in keep], _kept(candidate, keep), _kept(native, keep))

    def original(sample_id: str) -> str:  # a right/wrong entry's task/index: the request's own index
        task, _, index = str(sample_id).rpartition("/")
        return f"{task}/{keep[int(index)]}" if "counts" in entry and task and index.isdigit() else sample_id

    failures = [{**failure, "sample_id": original(failure.get("sample_id", ""))} for failure in entry.get("failures", [])]
    return {**entry, **({"failures": failures} if "failures" in entry else {}), "out_of_capacity": len(beyond),
            "notes": [*entry.get("notes", []), note]}


def error_entry(item: Mapping[str, Any], expected: int, error: str) -> dict[str, Any]:
    return {"suite": item["suite"], "source": "absolute", "benchmark": item.get("plugin") or item.get("metric"),
            "status": "error",
            "samples": 0, "expected_samples": expected, "passed": None, "gate": dict(item["gate"]),
            "error": error[:800]}


def _probe(service: Mapping[str, Any], operation: str, request: Mapping[str, Any], timeout_s: float = 3600) -> None:
    import urllib.error
    import urllib.request

    call = urllib.request.Request(f"{service['url']}/v1/tasks/{operation}", data=json.dumps({"request": request}).encode(),
                                  headers={"Content-Type": "application/json"})

    def send() -> None:  # the whole exchange, an error body included, inside the cancellable wait
        try:
            urllib.request.urlopen(call, timeout=timeout_s).read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"probe rejected: {error.read().decode(errors='replace')[-400:]}") from error

    cancel.wait_for(send)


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
    ``timing_precisions`` and mode of ``native_modes`` it serves (torch.compile, else eager in its place). The
    adapter runs as up to ``native_replicas`` (environment) copies that fit on the GPU, each answering one
    problem at a time: the answers do not change, its model-call times are then not comparable."""
    from .runner import first_native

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
                if probe_request is not None:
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

    native, attempt = first_native(model["reference"], answer, precisions=precisions)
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
    from .runner import timing_precisions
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
                                 mps_env=shared, precisions=timing_precisions(model["reference"])[:1], started=up, go=go,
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
