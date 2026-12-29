# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI and official-reference E2E for vibevoice.

Each case builds the bundle from the original checkpoint, synthesizes speech
with the native ``generate-audio`` command and runs Transformers'
``VibeVoiceForConditionalGeneration.generate`` on the same tensors with the
same noise: the family's documented noise stream (seeded by ``--seed``) is
injected into the reference's diffusion and voice-prompt sampling. The oracle
compares the two syntheses frame by frame and transcribes the native audio
with the declared Whisper checkpoint; the family's C and C++ SDK consumers
then synthesize from the same bundle. With ``TRTMC_E2E_ARTIFACT_DIR`` set, the
evidence report shows the script, the voice prompt, the native and reference
audio, the transcript and every check as a ``reference_comparison``.
"""

from __future__ import annotations

import fnmatch
import json
import os
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "vibevoice"
TASKS = frozenset({"text_to_speech"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"
ASR_REPOSITORY = "openai/whisper-large-v3-turbo"
TOKENIZER_REPOSITORY = "Qwen/Qwen2.5-1.5B"
# GB300 calibration: the two prompts were 95 and 163 Hz. Across six turns
# (native, BF16 and FP32), the correct prompt was closer by at least 47 Hz;
# swapping the inputs made the wrong prompt closer by 68 Hz on all six turns.
DIALOGUE_MIN_PROMPT_PITCH_GAP_HZ = 50.0
DEFAULT_THRESHOLDS = {
    # float32: the early frames follow the reference to float32 rounding. The
    # autoregressive sampler amplifies the remaining 1e-7 differences, so the
    # syntheses then part gradually (measured: at least 84 dB per frame over the
    # first 12 frames, falling to 57 dB by the 16th frame, a loud one). Every one
    # of the first frames must match.
    "fp32_matched_frames": 12,
    "fp32_min_frame_snr_db": 60.0,
    # bfloat16: rounding moves the sampler onto another trajectory after a few
    # frames, in the official pipeline too (its bfloat16 and float32 runs part
    # after 4-13 frames). Measured: the first 4 frames agree with the official
    # bfloat16 synthesis at 26-33 dB. The native output also may not stray from
    # the float32 reference much further than the official bfloat16 synthesis
    # does.
    # Length: the official bfloat16 length moves with the GPU's rounding as well
    # (dialogue: 52 and 43 frames on two GPU models, against 58 in float32; all
    # say the whole script), so the native length is compared with the span of
    # the official bfloat16 and float32 lengths. Measured on 18 healthy GB300
    # single-speaker builds against [45, 47]: 45-59 frames (ratio up to 1.2553,
    # all zero word errors and clean EOS); across 10 seeds on the same prompt,
    # official bfloat16 vs float32 reaches 1.2885 (52 vs 67). Defective
    # controls: late burst 1.3226 (41 vs [31, 31]), half-cut dialogue 1.4333,
    # dropped second sentence 1.4516 (31 frames), half-cut single 1.8750 (24
    # frames), broken guidance 5.6250 (8 frames).
    # Quantized bundles leave the official bfloat16/float32 trajectory within
    # the first frames (checked teacher-forced instead), so their free-running
    # length draws from the prompt's full prosodic distribution. Measured on
    # GB300 against seed=42's [45, 47] span: 50 healthy FP8 syntheses across 5
    # builds span 40-60 frames (ratio up to 1.2766), the healthy FP8 synthesis
    # reported in #4096 reached 65 frames (1.3830, zero word errors, clean
    # EOS), and across 21 seeds official float32 itself spans 42-68 frames
    # (1.4468; official bf16 vs fp32 reaches 1.4130 on seed 16, all zero word
    # errors). Defective FP8 controls on GB300: dropped second sentence 1.6071
    # (28 frames), doubled speech 1.7660 (83 frames), half-cut 1.8750 (24
    # frames), broken guidance 6.4286 (7 frames), non-stopping 8.5106 (400
    # frames).
    "bf16_prefix_frames": 4,
    "bf16_min_prefix_snr_db": 20.0,
    "bf16_max_drift_excess_db": 6.0,
    "bf16_max_frame_count_ratio": 1.30,
    "quantized_max_frame_count_ratio": 1.50,
    "max_asr_edit_distance": 0.2,
    "min_rms": 0.005,
}


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    named = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
    if not selected and model_filters & named:
        # Pytest skips an empty parametrization, so an explicit selection of this
        # family that names no case would test nothing and still pass.
        raise pytest.UsageError(
            f"the {FAMILY} E2E selection matches no testcase: "
            f"--e2e-model {sorted(model_filters)}, --e2e-testcase {sorted(testcase_filters)}"
        )
    return sorted(selected), True


def _testcase_selection_matches(testcase_filters: set[str], collected: set[str]) -> bool:
    """A testcase-only selection must name an E2E case collected in the session (any family)."""
    return not testcase_filters or bool(testcase_filters & collected)


def _collected_e2e_cases(items) -> set[str]:
    """The case_name of every collected ``test_*e2e`` item, of any family; an ordinary
    test with a case_name parameter runs no inference and owns no testcase."""
    return {
        item.callspec.params["case_name"]
        for item in items
        if fnmatch.fnmatchcase(getattr(item, "originalname", ""), "test_*e2e")
        and getattr(item, "callspec", None) is not None
        and "case_name" in item.callspec.params
    }


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = (
            names
            if enabled
            else [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        )
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


# The files each input needs; an offline snapshot is complete only for what it lists.
_ALLOW = {
    "checkpoint": ("*.json", "*.safetensors"),
    TOKENIZER_REPOSITORY: ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
    ASR_REPOSITORY: ("*.json", "*.safetensors", "*.txt"),
}


def _snapshot(repo_id: str, revision: str | None, allow: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_files_only=True,
                allow_patterns=list(allow),
            )
        )
    except Exception as error:  # noqa: BLE001 - surfaced as the missing input
        raise AssertionError(
            f"selected {FAMILY} E2E requires the cached snapshot {repo_id}"
        ) from error


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    return _snapshot(manifest["hf_id"], manifest.get("hf_revision"), _ALLOW["checkpoint"])


def _dependency(manifest: dict, repo_id: str) -> Path:
    matches = [item for item in manifest["hf_dependencies"] if item.get("repo_id") == repo_id]
    assert len(matches) == 1, f"selected {FAMILY} E2E requires one {repo_id} dependency"
    return _snapshot(repo_id, matches[0].get("revision"), _ALLOW[repo_id])


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    from tensorrt_model_connect import BuildRequest, build

    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            max_sequence_length=manifest.get("max_sequence_length"),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )


def _thresholds(case_name: str) -> dict:
    values = dict(DEFAULT_THRESHOLDS)
    path = THRESHOLD_ROOT / f"{case_name}.json"
    if path.is_file():
        values.update(json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"])
    return values


def _generate(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    text: str,
    output: Path,
    *,
    seed: int,
    max_new_tokens: int,
    voice_prompts: list[str],
) -> dict:
    command = [
        str(binary),
        "generate-audio",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        text,
        "--output",
        str(output),
        "--seed",
        str(seed),
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if voice_prompts:
        command += ["--set", "voice_prompts=" + json.dumps(voice_prompts)]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        v for v in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if v
    )
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, env=env, timeout=3600
    )
    record_evidence("commands", {"argv": command})
    record_evidence("native_run", {"stdout": completed.stdout, "stderr": completed.stderr[-4000:]})
    payload = [
        json.loads(line[line.find("{") :]) for line in completed.stdout.splitlines() if "{" in line
    ][-1]
    assert output.is_file()
    return payload


def _read_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32", always_2d=False)
    assert rate == 24000 and np.asarray(samples).ndim == 1
    return np.asarray(samples, dtype=np.float32)


def _write_audio(path: Path, samples: np.ndarray) -> Path:
    """Float32 24 kHz mono WAV, the format the native CLI writes."""
    import soundfile as sf

    sf.write(path, np.asarray(samples, dtype=np.float32), 24000, subtype="FLOAT")
    return path


def _turns(text: str) -> list[tuple[int, str]]:
    from families.vibevoice.tests.host_fixtures import _turns as parse

    return [(int(speaker), body) for speaker, body in parse(text)]


@contextmanager
def _injected_noise(seed: int, voice_frames: list[int], latent_size: int):
    """Feed the reference the family's noise stream in the family's draw order."""
    import torch

    from families.vibevoice.tests.reference import NoiseStream

    stream = NoiseStream(seed)
    voice_scales, voice_noise = [], []
    for frames in voice_frames:
        voice_scales.append(stream.normal())
        voice_noise.append(stream.normals(frames * latent_size).reshape(frames, latent_size))
    original_randn, original_randn_like = torch.randn, torch.randn_like
    calls = {"frames": 0}

    def randn(*size, **kwargs):
        shape = (
            tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        )
        if shape == (len(voice_frames),) and voice_frames:
            return torch.tensor(voice_scales, dtype=torch.float32).to(
                device=kwargs.get("device"), dtype=kwargs.get("dtype") or torch.float32
            )
        if len(shape) == 2 and shape[0] == 2 and shape[1] == latent_size:
            calls["frames"] += 1
            values = np.zeros(shape, dtype=np.float32)
            values[0] = stream.normals(latent_size)
            return torch.from_numpy(values)
        raise AssertionError(f"unexpected reference randn{shape}")

    def randn_like(tensor, **kwargs):
        batch, frames, width = tensor.shape
        values = np.zeros((batch, frames, width), dtype=np.float32)
        for index, noise in enumerate(voice_noise):
            values[index, : noise.shape[0]] = noise
        return torch.from_numpy(values).to(
            device=tensor.device, dtype=kwargs.get("dtype") or tensor.dtype
        )

    torch.randn, torch.randn_like = randn, randn_like
    try:
        yield calls
    finally:
        torch.randn, torch.randn_like = original_randn, original_randn_like


def _reference(
    model_dir: Path,
    tokenizer_dir: Path,
    precision: str,
    text: str,
    *,
    seed: int,
    max_new_tokens: int,
    voice_prompts: list[Path],
    capture: dict | None = None,
) -> np.ndarray:
    """The official synthesis; ``capture`` (a dict) also receives the engine inputs and
    outputs of the generation (``_capture_engine_calls``)."""
    import torch

    from families.vibevoice.tests import reference

    # TF32 stays off from loading to generation and comes back as it was, also after an error.
    with reference.tf32_off():
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        model = reference.load_reference(model_dir, dtype, "cuda")
        hooks = [] if capture is None else _capture_engine_calls(model, capture)
        # The model is released from here on, whatever fails: the processor, the voices, the
        # inputs or the generation.
        try:
            processor = reference.reference_processor(tokenizer_dir, 3200)
            turns = _turns(text)
            voices = {index: _read_audio(path) for index, path in enumerate(voice_prompts)}
            conversation = []
            seen = set()
            for speaker, body in turns:
                content = [{"type": "text", "text": body}]
                if speaker in voices and speaker not in seen:
                    content.append({"type": "audio", "audio": voices[speaker]})
                    seen.add(speaker)
                conversation.append({"role": str(speaker), "content": content})
            inputs = processor.apply_chat_template(
                conversation,
                tokenize=True,
                return_dict=True,
                add_generation_prompt=True,
                return_tensors="pt",
                processor_kwargs={"sampling_rate": 24000},
            )
            inputs = inputs.to("cuda")
            if "input_values" in inputs:
                inputs["input_values"] = inputs["input_values"].to(dtype)
            frames = [int(np.ceil(len(voices[index]) / 3200)) for index in sorted(voices)]
            with (
                torch.no_grad(),
                _injected_noise(seed, frames, model.config.audio_config.hidden_size),
            ):
                audio = model.generate(**inputs, max_new_tokens=max_new_tokens)
        finally:
            for hook in hooks:
                hook.remove()
            del model
            torch.cuda.empty_cache()
    assert audio[0] is not None, "reference generated no speech"
    return audio[0].float().cpu().numpy().reshape(-1)


def _capture_engine_calls(model, capture: dict) -> list:
    """Record what the language model and the diffusion head see in one generation.

    ``capture["lm"]`` gets the calls of the conditional sequence (the one that holds
    the prompt; its cache object identifies it) as (input rows, final hidden row);
    ``capture["head"]`` gets every diffusion-head call as (noisy latent, timesteps,
    condition, prediction).
    """
    capture.update(lm=[], head=[])
    sequences: list[int] = []

    def language_model(module, args, kwargs, output):
        cache = id(kwargs.get("past_key_values"))
        if not sequences:
            sequences.append(cache)
        if cache == sequences[0]:
            capture["lm"].append(
                (
                    kwargs["inputs_embeds"].detach().clone(),
                    output.last_hidden_state[:, -1].detach().float().clone(),
                )
            )

    def diffusion_head(module, args, kwargs, output):
        names = ("noisy_images", "timesteps", "condition")
        inputs = list(args) + [kwargs[name] for name in names[len(args) :]]
        capture["head"].append(
            tuple(value.detach().clone() for value in inputs) + (output.detach().float().clone(),)
        )

    return [
        model.model.language_model.register_forward_hook(language_model, with_kwargs=True),
        model.model.diffusion_head.register_forward_hook(diffusion_head, with_kwargs=True),
    ]


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _quantized_fidelity(bundle: Path, model_dir: Path, capture: dict) -> dict:
    """Teacher-forced error of the bundle's language model and diffusion head.

    The engines take exactly the inputs the official BF16 generation gave its
    modules (``_capture_engine_calls``): the language model runs the conditional
    sequence as the runtime does (prompt chunks on the prefill profile, one row per
    step on the decode profile, the rows of every step appended to the cache), the
    head runs every denoising call. Returns the mean relative error of the final
    hidden row and the mean SNR of the predictions against the official outputs.
    """
    import tensorrt as trt
    import torch

    from families.vibevoice import config as config_module
    from families.vibevoice.lm_engine import DECODE_PROFILE, PREFILL_PROFILE
    from families.vibevoice.model import rope_inverse_frequencies

    cfg = config_module.load(model_dir)
    contract = json.loads(_read_section(bundle, "runtime.json"))
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.Stream()
    placeholder = torch.zeros(16, device="cuda")
    types = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}

    def contexts(name: str, profiles: tuple[int, ...]):
        engine = runtime.deserialize_cuda_engine(_read_section(bundle, name))
        result = []
        for profile in profiles:
            context = engine.create_execution_context()
            context.set_optimization_profile_async(profile, stream.cuda_stream)
            result.append(context)
        return engine, result

    def run(engine, context, inputs: dict) -> dict:
        for name, tensor in inputs.items():
            context.set_input_shape(name, tuple(tensor.shape))
            address = tensor.data_ptr() if tensor.numel() else placeholder.data_ptr()
            context.set_tensor_address(name, address)
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(context.get_tensor_shape(name)),
                    dtype=types[engine.get_tensor_dtype(name)],
                    device="cuda",
                )
                context.set_tensor_address(name, outputs[name].data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs

    inverse = torch.from_numpy(rope_inverse_frequencies(cfg))

    def rope(start: int, count: int):
        angles = torch.arange(start, start + count, dtype=torch.float32)[:, None] * inverse
        angles = torch.cat([angles, angles], dim=-1).double()
        return angles.cos().float().cuda(), angles.sin().float().cuda()

    lm, (prefill, decode) = contexts("lm.plan", (PREFILL_PROFILE, DECODE_PROFILE))
    chunk = int(contract["prefill_chunk"])
    empty = torch.empty(1, 0, cfg.num_kv_heads, cfg.head_dim, dtype=torch.bfloat16, device="cuda")
    cache = {
        f"past_{kind}_{layer}": empty
        for layer in range(cfg.num_layers)
        for kind in ("key", "value")
    }
    position, errors = 0, []
    for rows, expected in capture["lm"]:
        rows = rows.to(torch.bfloat16)
        for start in range(0, rows.shape[1], chunk):
            part = rows[:, start : start + chunk].contiguous()
            count = part.shape[1]
            cos, sin = rope(position, count)
            context = prefill if count > 1 else decode
            out = run(
                lm, context, {"inputs_embeds": part, "rope_cos": cos, "rope_sin": sin, **cache}
            )
            for name in cache:
                present = out[name.replace("past_", "present_")]
                cache[name] = torch.cat([cache[name], present], 1).contiguous()
            position += count
        hidden = out["hidden"].float().reshape(-1)
        expected = expected.reshape(-1).to(hidden.device)
        errors.append(float((hidden - expected).norm() / expected.norm()))
    head, (context,) = contexts("diffusion_head.plan", (0,))
    snrs = []
    for noisy, steps, condition, expected in capture["head"]:
        velocity = run(
            head,
            context,
            {
                "noisy_latent": noisy.float().contiguous(),
                "timestep": steps.float().reshape(-1).contiguous(),
                "condition": condition.to(torch.bfloat16).contiguous(),
            },
        )["velocity"]
        snrs.append(_snr_db(velocity.cpu().numpy(), expected.cpu().numpy()))
    assert errors and snrs, "the official generation made no language-model or head call"
    return {
        "lm_steps": len(errors),
        "head_calls": len(snrs),
        "lm_hidden_rel_error": float(np.mean(errors)),
        "head_velocity_snr_db": float(np.mean(snrs)),
    }


def _normalized(text: str) -> str:
    kept = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(kept.split())


def _edit_distance(actual: str, expected: str) -> float:
    actual, expected = _normalized(actual).split(), _normalized(expected).split()
    previous = list(range(len(expected) + 1))
    for row, word in enumerate(actual, start=1):
        current = [row]
        for column, target in enumerate(expected, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (word != target),
                )
            )
        previous = current
    return previous[-1] / max(len(expected), 1)


def _whisper(manifest: dict):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_dir = _dependency(manifest, ASR_REPOSITORY)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    return model, processor


def _transcribe(audio: np.ndarray, manifest: dict) -> str:
    import torch
    from scipy.signal import resample_poly

    model, processor = _whisper(manifest)
    try:
        resampled = resample_poly(audio, 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz for Whisper
        features = processor(
            resampled, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        features = {
            key: (
                value.to("cuda", torch.float16) if value.is_floating_point() else value.to("cuda")
            )
            for key, value in features.items()
        }
        with torch.inference_mode():
            generated = model.generate(
                **features, language="en", task="transcribe", max_new_tokens=440
            )
        return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    finally:
        del model
        torch.cuda.empty_cache()


def _transcribe_words(audios: list[np.ndarray], manifest: dict) -> list[list[dict]]:
    import torch
    from scipy.signal import resample_poly
    from transformers import AutomaticSpeechRecognitionPipeline

    model, processor = _whisper(manifest)
    asr = None
    try:
        asr = AutomaticSpeechRecognitionPipeline(
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
        )
        return [
            asr(
                resample_poly(audio, 2, 3).astype(np.float32),
                return_timestamps="word",
                generate_kwargs={"language": "en", "task": "transcribe", "max_new_tokens": 440},
            )["chunks"]
            for audio in audios
        ]
    finally:
        del asr, model
        torch.cuda.empty_cache()


def _median_pitch_hz(audio: np.ndarray) -> float:
    """Estimate F0 from the first strong autocorrelation peak in voiced windows."""
    rate = 8000
    stride = 3  # 24 kHz to 8 kHz
    samples = audio[: audio.size // stride * stride].reshape(-1, stride).mean(axis=1)
    window = int(0.04 * rate)
    min_lag, max_lag = rate // 400, rate // 70
    if samples.size < window + max_lag + 1:
        raise AssertionError("audio is too short to estimate voice pitch")
    frames = np.lib.stride_tricks.sliding_window_view(samples, window + max_lag + 1)[:: window // 2]
    rms = np.sqrt(np.mean(frames[:, :window] ** 2, axis=1))
    pitches = []
    for frame in frames[rms > 0.08 * rms.max()]:
        candidates = np.lib.stride_tricks.sliding_window_view(frame, window)
        centered = candidates - candidates.mean(axis=1, keepdims=True)
        energy = np.linalg.norm(centered, axis=1) * np.linalg.norm(centered[0])
        corr = np.divide(
            np.einsum("ij,j->i", centered, centered[0]),
            energy,
            out=np.zeros_like(energy),
            where=energy > 0,
        )
        interior = corr[min_lag : max_lag + 1]
        peaks = np.flatnonzero(
            (interior > corr[min_lag - 1 : max_lag])
            & (interior >= corr[min_lag + 1 : max_lag + 2])
            & (interior >= max(0.55, 0.9 * interior.max()))
        )
        if peaks.size:
            pitches.append(rate / (min_lag + int(peaks[0])))
    assert pitches, "no voiced frames to estimate voice pitch"
    return float(np.median(pitches))


def _dialogue_turns(
    words: list[dict], lines: tuple[str, str], samples: int
) -> tuple[tuple[str, str], int]:
    assert len(words) >= 2, "Whisper did not find both dialogue turns"
    # Find the word split with the fewest transcript edits across both lines.
    # Among equally good splits, prefer the largest measured pause.
    tokens = [word["text"].strip() for word in words]
    lengths = [len(_normalized(line).split()) for line in lines]
    candidates = []
    for index in range(1, len(tokens)):
        texts = (" ".join(tokens[:index]), " ".join(tokens[index:]))
        edits = sum(
            round(_edit_distance(text, line) * length)
            for text, line, length in zip(texts, lines, lengths, strict=True)
        )
        end, start = words[index - 1]["timestamp"][1], words[index]["timestamp"][0]
        pause = (
            start - end
            if end is not None and start is not None and np.isfinite([end, start]).all()
            else -np.inf
        )
        candidates.append((edits, -pause, index, texts))
    _, _, index, texts = min(candidates)
    end, start = words[index - 1]["timestamp"][1], words[index]["timestamp"][0]
    assert end is not None and start is not None and np.isfinite([end, start]).all(), (
        "Whisper did not timestamp the dialogue turn boundary"
    )
    boundary = round((end + start) * 0.5 * 24000)
    assert 0 < boundary < samples, "dialogue turn boundary is outside the waveform"
    return texts, boundary


@pytest.mark.parametrize(
    ("filler", "expected", "seconds"),
    [(True, "Welcome um", 1.0), (False, "Welcome", 0.7)],
)
def test_dialogue_turn_boundary_uses_pause_for_equal_edits(filler, expected, seconds) -> None:
    words = [{"text": "Welcome", "timestamp": (0.0, 0.4)}]
    if filler:
        words.append({"text": "um", "timestamp": (0.5, 0.6)})
    words.append({"text": "Thanks", "timestamp": (1.4 if filler else 1.0, 1.6)})
    texts, boundary = _dialogue_turns(words, ("Welcome", "Thanks"), 48000)
    assert texts == (expected, "Thanks")
    assert boundary == round(seconds * 24000)


def _dialogue_checks(
    syntheses: dict[str, np.ndarray],
    pitch_hz: list[float],
    turns: list[tuple[int, str]],
    manifest: dict,
    max_edit_distance: float,
) -> tuple[list[dict], dict]:
    (first, first_text), (second, second_text) = turns
    words = _transcribe_words(list(syntheses.values()), manifest)
    checks = []
    details = {}
    for (name, audio), timed_words in zip(syntheses.items(), words, strict=True):
        try:
            texts, split = _dialogue_turns(timed_words, (first_text, second_text), audio.size)
        except AssertionError as error:
            label = f"{name} turn boundary"
            details[name] = {"error": str(error)}
            checks.append(_check(label, label, "contract", False, "==", True))
            continue
        details[name] = {"transcripts": texts, "boundary_seconds": split / 24000, "pitch_hz": {}}
        for speaker, text, line, segment in zip(
            (first, second),
            texts,
            (first_text, second_text),
            (audio[:split], audio[split:]),
            strict=True,
        ):
            label = f"{name} Speaker {speaker + 1}"
            checks.append(
                _check(
                    f"{label} transcript",
                    f"{label} word edit distance",
                    "contract",
                    _edit_distance(text, line),
                    "<=",
                    max_edit_distance,
                )
            )
            try:
                pitch = _median_pitch_hz(segment)
            except AssertionError as error:
                details[name]["pitch_hz"][speaker + 1] = {"error": str(error)}
                label = f"{label} voice pitch"
                checks.append(_check(label, label, "contract", False, "==", True))
                continue
            details[name]["pitch_hz"][speaker + 1] = pitch
            checks.append(
                _check(
                    f"{label} voice",
                    f"{label} voice is closer to its own prompt pitch",
                    "contract",
                    abs(pitch - pitch_hz[speaker]) < abs(pitch - pitch_hz[1 - speaker]),
                    "==",
                    True,
                )
            )
    return checks, {"prompt_pitch_hz": pitch_hz, "syntheses": details}


def _snr_db(actual: np.ndarray, expected: np.ndarray) -> float:
    noise = float(np.sum((actual.astype(np.float64) - expected) ** 2))
    signal = float(np.sum(expected.astype(np.float64) ** 2))
    return float("inf") if noise == 0.0 else 10.0 * np.log10(max(signal, 1e-30) / noise)


def _frame_snr_db(actual: np.ndarray, expected: np.ndarray, frames: int) -> list[float]:
    return [
        _snr_db(
            actual[index * 3200 : (index + 1) * 3200], expected[index * 3200 : (index + 1) * 3200]
        )
        for index in range(min(frames, actual.size // 3200, expected.size // 3200))
    ]


# Identical audio has an infinite SNR; the evidence report needs finite numbers.
_SNR_RECORD_CAP_DB = 300.0


def _length_span_ratio(native_frames: int, official_frames: tuple[int, int]) -> float:
    """How far the native length lies outside the span of the official lengths.

    ``official_frames`` are the lengths of the official bfloat16 and float32
    syntheses; 1.0 or less means the native length lies inside their span.
    """
    low, high = min(official_frames), max(official_frames)
    return max(native_frames / high, low / native_frames)


def _recorded_db(value: float) -> float:
    return min(float(value), _SNR_RECORD_CAP_DB)


def _report_json(report: dict) -> str:
    def scalar(value):
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return str(value)
        return value

    fields = {
        name: [scalar(item) for item in value] if isinstance(value, list) else scalar(value)
        for name, value in report.items()
    }
    return json.dumps(fields, allow_nan=False)


def _check(name: str, label: str, scope: str, actual, operator: str, expected) -> dict:
    passed = {
        "==": actual == expected,
        ">=": actual >= expected,
        "<=": actual <= expected,
    }[operator]
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": bool(passed),
    }


def _assert_contract(
    native: np.ndarray,
    references: dict[str, np.ndarray],
    text: str,
    manifest: dict,
    thresholds: dict,
    *,
    records: tuple[dict, dict],
    truncated: bool = False,
    prompt_pitch_hz: list[float] | None = None,
) -> dict:
    """Compare the native synthesis with the reference and record every check.

    ``records`` are the evidence records of the native and the reference
    synthesis (with their audio files); the transcripts are added to them.
    Every value is computed before the first assertion, so the evidence report
    shows the whole comparison even when a check fails.
    """
    native_record, reference_record = records
    assert native.size > 0 and native.size % 3200 == 0 and np.isfinite(native).all()
    # So is every reference: an empty one would leave an empty prefix to compare (an infinite
    # SNR, no drift) and widen the span of the official lengths.
    for name, audio in references.items():
        assert audio.size > 0 and audio.size % 3200 == 0 and np.isfinite(audio).all(), (
            f"the Transformers {name} reference is not whole frames of finite samples"
        )
    precision = manifest["precision"]
    expected = references[precision]
    rms = float(np.sqrt(np.mean(native**2)))
    report = {"native_frames": native.size // 3200, "reference_frames": expected.size // 3200}
    checks = [_check("min_rms", "Native RMS", "contract", rms, ">=", thresholds["min_rms"])]
    if precision == "fp32":
        # The frames both syntheses have, at most the required number: a shorter synthesis
        # fails the frame count check or the required number, and the frame checks and their
        # labels cover what was compared.
        required = int(thresholds["fp32_matched_frames"])
        frames = min(required, report["native_frames"], report["reference_frames"])
        report["frame_snr_db"] = _frame_snr_db(native, expected, frames)
        report["frame_rms"] = [
            float(np.sqrt(np.mean(expected[index * 3200 : (index + 1) * 3200] ** 2)))
            for index in range(frames)
        ]
        report["prefix_snr_db"] = _snr_db(native[: frames * 3200], expected[: frames * 3200])
        checks += [
            _check(
                "frame_count",
                "Frames, native against Transformers",
                "independent_reference",
                report["native_frames"],
                "==",
                report["reference_frames"],
            ),
            _check(
                "matched_frames",
                "Frames compared with Transformers",
                "independent_reference",
                frames,
                ">=",
                required,
            ),
            _check(
                "min_frame_snr_db",
                f"Lowest SNR of the first {frames} frames against Transformers, dB",
                "independent_reference",
                _recorded_db(min(report["frame_snr_db"], default=0.0)),
                ">=",
                thresholds["fp32_min_frame_snr_db"],
            ),
        ]
    else:
        # The prefix all three syntheses have, at most the required number of frames; fewer
        # than required fail the prefix check.
        required = int(thresholds["bf16_prefix_frames"])
        prefix = min(native.size, expected.size, references["fp32"].size, required * 3200)
        report["fp32_reference_frames"] = references["fp32"].size // 3200
        report["frame_count_ratio"] = _length_span_ratio(
            report["native_frames"],
            (report["reference_frames"], report["fp32_reference_frames"]),
        )
        report["prefix_snr_db"] = _snr_db(native[:prefix], expected[:prefix])
        report["native_vs_fp32_prefix_snr_db"] = _snr_db(
            native[:prefix], references["fp32"][:prefix]
        )
        report["official_bf16_vs_fp32_prefix_snr_db"] = _snr_db(
            expected[:prefix], references["fp32"][:prefix]
        )
        excess = _recorded_db(report["official_bf16_vs_fp32_prefix_snr_db"]) - _recorded_db(
            report["native_vs_fp32_prefix_snr_db"]
        )
        max_frame_count_ratio = thresholds[
            "quantized_max_frame_count_ratio"
            if _quantized(manifest)
            else "bf16_max_frame_count_ratio"
        ]
        checks += [
            _check(
                "frame_count_ratio",
                "Native length outside the span of the Transformers bf16 and fp32 lengths",
                "independent_reference",
                report["frame_count_ratio"],
                "<=",
                max_frame_count_ratio,
            ),
            _check(
                "prefix_frames",
                "Prefix frames compared with Transformers bf16 and fp32",
                "independent_reference",
                prefix // 3200,
                ">=",
                required,
            ),
        ]
        if not _quantized(manifest):
            # A quantized bundle leaves the official trajectory within the first frames; its
            # engines are checked teacher-forced instead (_assert_quantized_fidelity).
            checks += [
                _check(
                    "prefix_snr_db",
                    f"SNR of the first {prefix // 3200} frames against Transformers bf16, dB",
                    "independent_reference",
                    _recorded_db(report["prefix_snr_db"]),
                    ">=",
                    thresholds["bf16_min_prefix_snr_db"],
                ),
                _check(
                    "drift_excess_db",
                    "Drift from Transformers fp32 beyond that of Transformers bf16, dB",
                    "independent_reference",
                    excess,
                    "<=",
                    thresholds["bf16_max_drift_excess_db"],
                ),
            ]
    turns = _turns(text)
    spoken = " ".join(body for _, body in turns)
    if truncated:
        # max_new_tokens ends the speech before the script does (a long prompt that
        # needs chunked prefill): the native speech must say what the reference's says.
        report["reference_transcript"] = _transcribe(expected, manifest)
        spoken = report["reference_transcript"]
        checks.append(
            _check(
                "truncated_frame_count",
                "Frames, native against Transformers",
                "independent_reference",
                report["native_frames"],
                "==",
                report["reference_frames"],
            )
        )
    report["transcript"] = _transcribe(native, manifest)
    report["asr_edit_distance"] = _edit_distance(report["transcript"], spoken)
    checks.append(
        _check(
            "asr_word_edit_distance",
            "Word edit distance of the Whisper transcript against the "
            + ("reference's transcript" if truncated else "script"),
            "independent_reference" if truncated else "contract",
            report["asr_edit_distance"],
            "<=",
            thresholds["max_asr_edit_distance"],
        )
    )
    # All six GB300 calibration turns had zero word errors. Apply the existing
    # script limit to each line so one speaker cannot hide errors in the other.
    dialogue_checks = []
    if prompt_pitch_hz is not None:
        dialogue_checks, report["dialogue"] = _dialogue_checks(
            {"Native": native, **{f"Transformers {name}": audio for name, audio in references.items()}},
            prompt_pitch_hz,
            turns,
            manifest,
            thresholds["max_asr_edit_distance"],
        )
    record_evidence("native", {**native_record, "transcript": report["transcript"]})
    if truncated:
        record_evidence(
            "reference", {**reference_record, "reference_text": report["reference_transcript"]}
        )
    record_evidence(
        "reference_comparison",
        {
            "label": f"Transformers VibeVoice generation ({precision}) fed the same noise",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_record["audio"],
            "reference": reference_record["audio"],
            "checks": checks + dialogue_checks,
        },
    )
    record_evidence("compare", report)
    assert rms >= thresholds["min_rms"], _report_json(report)
    if precision == "fp32":
        assert native.size == expected.size, f"frame counts differ: {_report_json(report)}"
        assert frames >= required, (
            f"{frames} frames compared, {required} required: {_report_json(report)}"
        )
        assert min(report["frame_snr_db"]) >= thresholds["fp32_min_frame_snr_db"], _report_json(
            report
        )
    else:
        assert report["frame_count_ratio"] <= max_frame_count_ratio, _report_json(report)
        assert prefix // 3200 >= required, (
            f"{prefix // 3200} prefix frames compared, {required} required: {_report_json(report)}"
        )
        if not _quantized(manifest):
            assert report["prefix_snr_db"] >= thresholds["bf16_min_prefix_snr_db"], _report_json(
                report
            )
            assert excess <= thresholds["bf16_max_drift_excess_db"], _report_json(report)
    if truncated:
        assert report["native_frames"] == report["reference_frames"], _report_json(report)
    assert report["asr_edit_distance"] <= thresholds["max_asr_edit_distance"], _report_json(report)
    failures = [check["label"] for check in dialogue_checks if not check["passed"]]
    assert not failures, f"{', '.join(failures)}: {_report_json(report)}"
    return report


def _quantized(manifest: dict) -> bool:
    return manifest.get("quantization") not in (None, "none")


def _assert_quantized_fidelity(bundle: Path, model_dir: Path, capture: dict, thresholds: dict):
    """The quantized engines stay within the case's bounds of the official bfloat16 modules,
    teacher-forced on the inputs of the official generation."""
    fidelity = _quantized_fidelity(bundle, model_dir, capture)
    checks = [
        _check(
            "lm_hidden_rel_error",
            "Language model: mean relative error of the final hidden row, teacher-forced",
            "independent_reference",
            fidelity["lm_hidden_rel_error"],
            "<=",
            thresholds["quantized_max_lm_rel_error"],
        ),
        _check(
            "head_velocity_snr_db",
            "Diffusion head: mean SNR of the prediction, teacher-forced, dB",
            "independent_reference",
            fidelity["head_velocity_snr_db"],
            ">=",
            thresholds["quantized_min_head_snr_db"],
        ),
    ]
    record_evidence("quantized_fidelity", {**fidelity, "checks": checks})
    print(f"quantized fidelity: {fidelity}")
    failures = [check["label"] for check in checks if not check["passed"]]
    assert not failures, f"{', '.join(failures)}: {json.dumps(fidelity)}"
    return fidelity


def _assert_sdk_consumers(runtime_root: Path, bundle: Path) -> None:
    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        v for v in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if v
    )
    for language in ("c", "cpp"):
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        record_evidence(f"sdk_{language}", {"stdout": completed.stdout})
        assert "all checks passed" in completed.stdout, completed.stdout


def test_noise_injection_follows_the_family_draw_order() -> None:
    torch = pytest.importorskip("torch")
    from families.vibevoice.tests.reference import NoiseStream

    expected = NoiseStream(5)
    scale = expected.normal()
    voice = expected.normals(3 * 4).reshape(3, 4)
    frame = expected.normals(4)
    with _injected_noise(5, [3], 4):
        assert float(torch.randn(1)[0]) == scale
        assert np.array_equal(torch.randn_like(torch.zeros(1, 5, 4))[0, :3].numpy(), voice)
        assert np.array_equal(torch.randn(2, 4)[0].numpy(), frame)


def _contract(
    monkeypatch,
    precision: str,
    native: int,
    reference: int,
    fp32: int = 0,
    *,
    quantization: str | None = None,
):
    """(the checks ``_assert_contract`` records, the AssertionError it raises or None) for
    synthetic audio of the given frame counts.

    The syntheses share their samples, so every frame they all have matches, and the
    transcription is stubbed to say the script: only the frame counts can fail the contract.
    The checks are recorded before its first assertion.
    """
    recorded: dict = {}
    script = "Hello there."
    monkeypatch.setitem(globals(), "_transcribe", lambda audio, manifest: script)
    monkeypatch.setitem(globals(), "record_evidence", recorded.setdefault)
    signal = 0.1 * np.random.default_rng(3).standard_normal(max(native, reference, fp32) * 3200)
    signal = signal.astype(np.float32)
    references = {precision: signal[: reference * 3200]}
    if fp32:
        references["fp32"] = signal[: fp32 * 3200]
    manifest = {"precision": precision}
    if quantization is not None:
        manifest["quantization"] = quantization
    error = None
    try:
        _assert_contract(
            signal[: native * 3200],
            references,
            script,
            manifest,
            dict(DEFAULT_THRESHOLDS),
            records=({"audio": Path("native.wav")}, {"audio": Path("reference.wav")}),
        )
    except AssertionError as caught:
        error = caught
    checks = recorded["reference_comparison"]["checks"]
    return {check["name"]: check for check in checks}, error


def test_bf16_length_is_judged_against_the_official_length_span(monkeypatch) -> None:
    # Dialogue: native 61 frames, official bfloat16 43 and float32 58, all three saying the
    # whole script; against the official bfloat16 length alone (61 / 43 = 1.42) it would fail.
    checks, error = _contract(monkeypatch, "bf16", native=61, reference=43, fp32=58)
    assert error is None
    assert checks["frame_count_ratio"]["actual"] == pytest.approx(61 / 58)
    # A synthesis cut to half its length (43 / 30 = 1.43), or two and a half times as long,
    # fails the gate, and only that check.
    for native in (30, 150):
        checks, error = _contract(monkeypatch, "bf16", native=native, reference=43, fp32=58)
        assert error is not None, native
        assert [name for name, check in checks.items() if not check["passed"]] == [
            "frame_count_ratio"
        ], native


def test_bf16_single_length_calibration_accepts_healthy_tail_and_rejects_defects(
    monkeypatch,
) -> None:
    # Healthy unconditioned single-speaker tail (59 frames vs official [45, 47]: 1.2553)
    # passes the calibrated 1.30 bound while truncation and runaway defects still fail.
    checks, error = _contract(monkeypatch, "bf16", native=59, reference=45, fp32=47)
    assert error is None
    assert checks["frame_count_ratio"]["actual"] == pytest.approx(59 / 47)
    # Truncation (half-cut 24, dropped second sentence 31, below lower bound 34) and
    # runaway / non-stopping tails (above upper bound 62, runaway 120) fail only length.
    for native in (24, 31, 34, 62, 120):
        checks, error = _contract(monkeypatch, "bf16", native=native, reference=45, fp32=47)
        assert error is not None, native
        assert [name for name, check in checks.items() if not check["passed"]] == [
            "frame_count_ratio"
        ], native


def test_quantized_length_calibration_accepts_healthy_tail_and_rejects_defects(
    monkeypatch,
) -> None:
    # A quantized bundle leaves the official bf16/fp32 trajectory in the first frames, so
    # healthy syntheses draw from the prompt's full prosodic length distribution (#4096: 65
    # frames -> 1.3830, official fp32 across 21 seeds up to 68 -> 1.4468).
    for native in (65, 40, 60, 68):
        checks, error = _contract(
            monkeypatch, "bf16", native=native, reference=45, fp32=47, quantization="fp8"
        )
        assert error is None, native
        assert checks["frame_count_ratio"]["expected"] == pytest.approx(1.50)
        assert "prefix_snr_db" not in checks
        assert "drift_excess_db" not in checks
    # Defective controls (broken guidance 7, half-cut 24, dropped second sentence 28, below
    # lower bound 29, above upper bound 71, doubled speech 83, runaway 400) fail only length.
    for native in (7, 24, 28, 29, 71, 83, 400):
        checks, error = _contract(
            monkeypatch, "bf16", native=native, reference=45, fp32=47, quantization="fp8"
        )
        assert error is not None, native
        assert [name for name, check in checks.items() if not check["passed"]] == [
            "frame_count_ratio"
        ], native
    # Unquantized bf16 keeps its tighter 1.30 bound (65 frames still fails).
    for quantization in (None, "none"):
        checks, error = _contract(
            monkeypatch, "bf16", native=65, reference=45, fp32=47, quantization=quantization
        )
        assert error is not None, quantization
        assert checks["frame_count_ratio"]["expected"] == pytest.approx(1.30)
        assert [name for name, check in checks.items() if not check["passed"]] == [
            "frame_count_ratio"
        ], quantization


def test_bf16_failure_prints_the_complete_report_as_json(monkeypatch) -> None:
    _, error = _contract(monkeypatch, "bf16", native=41, reference=31, fp32=31)
    assert error is not None
    report = json.JSONDecoder().raw_decode(str(error).removeprefix("AssertionError: "))[0]
    assert report == {
        "native_frames": 41,
        "reference_frames": 31,
        "fp32_reference_frames": 31,
        "frame_count_ratio": 41 / 31,
        "prefix_snr_db": "inf",
        "native_vs_fp32_prefix_snr_db": "inf",
        "official_bf16_vs_fp32_prefix_snr_db": "inf",
        "transcript": "Hello there.",
        "asr_edit_distance": 0.0,
    }


@pytest.mark.parametrize("prompt_fault", [None, "empty", "partial", "nonfinite"])
def test_voice_clone_uses_a_prompt_independent_of_the_native_bundle(
    monkeypatch, tmp_path, prompt_fault
) -> None:
    pytest.importorskip("soundfile")
    case_name = "vibevoice-1.5b-voice-clone"
    _, _, case = CASES[case_name]
    voice = np.full(4 * 3200, 0.1, dtype=np.float32)
    native_voice = np.full_like(voice, 0.2)
    reference_calls = []
    native_calls = []

    def reference(
        model_dir, tokenizer_dir, precision, text, *, seed, max_new_tokens, voice_prompts
    ):
        reference_calls.append((precision, text, seed, tuple(voice_prompts)))
        if voice_prompts:
            np.testing.assert_array_equal(_read_audio(voice_prompts[0]), voice)
        elif prompt_fault == "empty":
            return voice[:0]
        elif prompt_fault == "partial":
            return voice[:-1]
        elif prompt_fault == "nonfinite":
            invalid = voice.copy()
            invalid[0] = np.nan
            return invalid
        return voice

    def generate(
        binary, runtime_root, bundle, text, output, *, seed, max_new_tokens, voice_prompts
    ):
        native_calls.append((text, seed, tuple(voice_prompts)))
        if voice_prompts:
            np.testing.assert_array_equal(_read_audio(Path(voice_prompts[0])), voice)
        _write_audio(output, voice if voice_prompts else native_voice)
        return {}

    monkeypatch.setitem(globals(), "_model_dir", lambda manifest: tmp_path)
    monkeypatch.setitem(globals(), "_dependency", lambda manifest, name: tmp_path)
    monkeypatch.setitem(globals(), "_runtime", lambda: (tmp_path, tmp_path))
    monkeypatch.setitem(globals(), "_build", lambda *args: None)
    monkeypatch.setitem(globals(), "_generate", generate)
    monkeypatch.setitem(globals(), "_reference", reference)
    monkeypatch.setitem(globals(), "_assert_sdk_consumers", lambda *args: None)
    monkeypatch.setitem(globals(), "_transcribe", lambda *args: _turns(case["text"])[0][1])

    if prompt_fault:
        with pytest.raises(
            AssertionError, match="voice prompt is not whole frames of finite samples"
        ):
            test_official_checkpoint_e2e(case_name, tmp_path)
        assert native_calls == []
        return

    test_official_checkpoint_e2e(case_name, tmp_path)

    prompt = tmp_path / "voice.wav"
    assert native_calls == [(case["text"], case["seed"], (str(prompt),))]
    assert reference_calls == [
        ("fp32", case["voice_text"], case["voice_seed"], ()),
        ("bf16", case["text"], case["seed"], (prompt,)),
        ("fp32", case["text"], case["seed"], (prompt,)),
    ]


@pytest.mark.parametrize(
    "fault",
    [None, "native", "bf16", "fp32", "transcript", "missing", "same", "mixed", "seed", "timing"],
)
def test_dialogue_checks_the_second_speaker_in_every_synthesis(
    monkeypatch, tmp_path, fault
) -> None:
    pytest.importorskip("soundfile")
    case_name = "vibevoice-1.5b-dialogue"
    case = {
        "text": "Speaker 1: Welcome to the show.\nSpeaker 2: Thank you for coming.",
        "seed": 7,
        "max_new_tokens": 700,
        "dialogue_voice_prompts": [
            {"text": "A sample of the first voice.", "seed": 3},
            {"text": "A sample of the second voice.", "seed": 42},
        ],
    }
    if fault == "missing":
        case["dialogue_voice_prompts"].pop()
    if fault == "mixed":
        case["voice_text"], case["voice_seed"] = "Other prompt.", 8
    if fault == "seed":
        case["dialogue_voice_prompts"][1]["seed"] = 42.5
    _, manifest, _ = CASES[case_name]
    monkeypatch.setitem(CASES, case_name, (tmp_path, manifest, case))
    time = np.arange(8 * 3200) / 24000
    low, high = [0.1 * np.sin(2 * np.pi * hz * time).astype(np.float32) for hz in (120, 240)]
    correct = np.concatenate((low, high))
    repeated = np.concatenate((low, low))
    words = [
        {"text": word, "timestamp": (start, start + 0.18)}
        for start, word in zip(
            [0.05, 0.25, 0.45, 0.65, 1.10, 1.30, 1.50, 1.70],
            "Welcome to the show. Thank you for coming.".split(),
            strict=True,
        )
    ]
    if fault == "transcript":
        # One wrong word passes the 8-word script gate and fails the 4-word turn gate.
        words[-1]["text"] = "listening."

    def check_prompts(paths):
        assert len(paths) == 2
        for path, samples in zip(paths, (low, high), strict=True):
            np.testing.assert_array_equal(_read_audio(Path(path)), samples)

    def reference(
        model_dir, tokenizer_dir, precision, text, *, seed, max_new_tokens, voice_prompts
    ):
        if text == case["text"]:
            check_prompts(voice_prompts)
            return repeated if precision == fault else correct
        assert precision == "fp32" and not voice_prompts
        return {3: low, 42: low if fault == "same" else high}[seed]

    def generate(
        binary, runtime_root, bundle, text, output, *, seed, max_new_tokens, voice_prompts
    ):
        check_prompts(voice_prompts)
        # Simulate native ignoring the second supplied prompt.
        _write_audio(output, repeated if fault == "native" else correct)
        return {}

    monkeypatch.setitem(globals(), "_model_dir", lambda manifest: tmp_path)
    monkeypatch.setitem(globals(), "_dependency", lambda manifest, name: tmp_path)
    monkeypatch.setitem(globals(), "_runtime", lambda: (tmp_path, tmp_path))
    monkeypatch.setitem(globals(), "_build", lambda *args: None)
    monkeypatch.setitem(globals(), "_generate", generate)
    monkeypatch.setitem(globals(), "_reference", reference)
    monkeypatch.setitem(globals(), "_assert_sdk_consumers", lambda *args: None)
    monkeypatch.setitem(
        globals(),
        "_turns",
        lambda text: [(0, "Welcome to the show."), (1, "Thank you for coming.")],
    )
    monkeypatch.setitem(globals(), "_transcribe", lambda *args: " ".join(w["text"] for w in words))
    timed_words = [words, words, words[:1] if fault == "timing" else words]
    monkeypatch.setitem(globals(), "_transcribe_words", lambda *args: timed_words)
    evidence = {}
    monkeypatch.setitem(globals(), "record_evidence", evidence.setdefault)

    if fault is None:
        test_official_checkpoint_e2e(case_name, tmp_path)
    elif fault == "missing":
        with pytest.raises(AssertionError, match="one voice prompt for each normalized speaker"):
            test_official_checkpoint_e2e(case_name, tmp_path)
    elif fault == "same":
        with pytest.raises(AssertionError, match="prompts must have clearly different voices"):
            test_official_checkpoint_e2e(case_name, tmp_path)
    elif fault == "mixed":
        with pytest.raises(AssertionError, match="cannot combine clone and dialogue prompts"):
            test_official_checkpoint_e2e(case_name, tmp_path)
    elif fault == "seed":
        with pytest.raises(AssertionError, match="invalid dialogue voice prompt"):
            test_official_checkpoint_e2e(case_name, tmp_path)
    elif fault == "timing":
        with pytest.raises(AssertionError, match="Transformers fp32 turn boundary"):
            test_official_checkpoint_e2e(case_name, tmp_path)
        failures = [
            check["name"] for check in evidence["reference_comparison"]["checks"] if not check["passed"]
        ]
        assert failures == ["Transformers fp32 turn boundary"]
        details = evidence["compare"]["dialogue"]["syntheses"]
        assert "Whisper did not find both dialogue turns" in details["Transformers fp32"]["error"]
        assert set(details["Native"]["pitch_hz"]) == {1, 2}
    else:
        # The identical prefix, length, expected words and comparable RMS all pass.
        check = "word edit distance" if fault == "transcript" else "voice"
        with pytest.raises(AssertionError, match=f"Speaker 2 {check}"):
            test_official_checkpoint_e2e(case_name, tmp_path)


def test_frame_checks_name_the_frames_they_compare(monkeypatch) -> None:
    # bfloat16: four prefix frames are required, three exist on every side; the length lies
    # inside the official span, so only the required prefix fails.
    checks, error = _contract(monkeypatch, "bf16", native=3, reference=4, fp32=3)
    assert "3 prefix frames compared, 4 required" in str(error)
    assert [name for name, check in checks.items() if not check["passed"]] == ["prefix_frames"]
    assert checks["prefix_snr_db"]["label"] == (
        "SNR of the first 3 frames against Transformers bf16, dB"
    )
    # float32: a reference shorter than the native output fails the frame count, after the
    # frame checks have compared the frames both have.
    checks, error = _contract(monkeypatch, "fp32", native=5, reference=4)
    assert "frame counts differ" in str(error)
    assert not checks["frame_count"]["passed"]
    assert checks["min_frame_snr_db"]["label"] == (
        "Lowest SNR of the first 4 frames against Transformers, dB"
    )


def test_float32_needs_every_required_frame(monkeypatch) -> None:
    # Two identical four-frame syntheses agree on every frame they have, but twelve are
    # required: only the count of compared frames fails.
    checks, error = _contract(monkeypatch, "fp32", native=4, reference=4)
    assert "4 frames compared, 12 required" in str(error)
    assert [name for name, check in checks.items() if not check["passed"]] == ["matched_frames"]
    checks, error = _contract(monkeypatch, "fp32", native=12, reference=12)
    assert error is None and checks["matched_frames"]["actual"] == 12


def test_every_reference_must_be_whole_finite_frames(monkeypatch) -> None:
    # Without this, an empty official bfloat16 synthesis compares an empty prefix (an infinite
    # SNR and no drift) and passes the length check against the float32 length alone.
    monkeypatch.setitem(globals(), "_transcribe", lambda audio, manifest: "Hello there.")
    monkeypatch.setitem(globals(), "record_evidence", lambda key, value: value)
    whole = (0.1 * np.random.default_rng(5).standard_normal(58 * 3200)).astype(np.float32)
    broken = whole.copy()
    broken[7] = np.nan
    for name, bf16, fp32 in (
        ("an empty bf16 reference", whole[:0], whole),
        ("an empty fp32 reference", whole, whole[:0]),
        ("a partial frame", whole[:-1], whole),
        ("a NaN sample", broken, whole),
    ):
        try:
            _assert_contract(
                whole,
                {"bf16": bf16, "fp32": fp32},
                "Hello there.",
                {"precision": "bf16"},
                dict(DEFAULT_THRESHOLDS),
                records=({"audio": Path("native.wav")}, {"audio": Path("reference.wav")}),
            )
        except AssertionError as error:
            assert "is not whole frames of finite samples" in str(error), name
        else:
            raise AssertionError(f"{name} passed the contract")


def _failing_reference() -> None:
    _reference(
        Path("model"),
        Path("tokenizer"),
        "fp32",
        "Hello.",
        seed=1,
        max_new_tokens=1,
        voice_prompts=[],
    )


def test_the_reference_restores_the_tf32_settings(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from families.vibevoice.tests import reference

    during = []

    def failing_load(*args, **kwargs):
        during.append((torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32))
        raise RuntimeError("no checkpoint")

    monkeypatch.setattr(reference, "load_reference", failing_load)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    original = torch.get_float32_matmul_precision()
    # "medium" reads as TF32 on, as "high" does: only its precision string tells them apart.
    torch.set_float32_matmul_precision("medium")
    try:
        with pytest.raises(RuntimeError, match="no checkpoint"):
            _failing_reference()
        assert during == [("highest", False)]
        assert torch.get_float32_matmul_precision() == "medium"
        assert torch.backends.cudnn.allow_tf32
        with reference.tf32_off():
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(original)


def test_the_reference_model_is_released_when_its_setup_fails(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from families.vibevoice.tests import reference

    released = []

    def failing_processor(*args, **kwargs):
        raise RuntimeError("no processor")

    monkeypatch.setattr(reference, "load_reference", lambda *args, **kwargs: object())
    monkeypatch.setattr(reference, "reference_processor", failing_processor)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    with pytest.raises(RuntimeError, match="no processor"):
        _failing_reference()
    assert released == [True]


class _Options:
    def __init__(self, model=None, testcase=None) -> None:
        self.values = {"--e2e-model": model, "--e2e-models-file": None, "--e2e-testcase": testcase}

    def getoption(self, name: str):
        return self.values[name]


def test_an_explicit_selection_that_matches_nothing_fails() -> None:
    with pytest.raises(pytest.UsageError, match="matches no testcase"):
        _selected_cases(_Options(model=[FAMILY], testcase=["vibevoice-1.5b-singel"]))
    with pytest.raises(pytest.UsageError, match="matches no testcase"):
        _selected_cases(
            _Options(model=["vibevoice-1.5b-single"], testcase=["vibevoice-1.5b-dialogue"])
        )
    # A selection of another family still skips this file.
    assert _selected_cases(_Options(model=["qwen"])) == ([], True)
    assert _selected_cases(_Options(testcase=["qwen-case"])) == ([], True)
    assert _selected_cases(_Options(model=[FAMILY], testcase=["vibevoice-1.5b-single"])) == (
        ["vibevoice-1.5b-single"],
        True,
    )


def test_a_testcase_selection_names_a_collected_case(request) -> None:
    model_filters, testcase_filters = _filters(request.config)
    if not model_filters:
        collected = _collected_e2e_cases(request.session.items)
        assert _testcase_selection_matches(testcase_filters, collected), (
            f"--e2e-testcase {sorted(testcase_filters)} matches no collected E2E case"
        )
    assert not _testcase_selection_matches({"vibevoice-1.5b-singel"}, {"vibevoice-1.5b-single"})
    assert _testcase_selection_matches({"vibevoice-1.5b-single"}, {"vibevoice-1.5b-single"})
    assert _testcase_selection_matches(set(), set())


def test_only_e2e_items_own_a_testcase() -> None:
    def item(name: str, case: str) -> SimpleNamespace:
        return SimpleNamespace(originalname=name, callspec=SimpleNamespace(params={"case_name": case}))

    items = [
        item("test_official_checkpoint_e2e", "vibevoice-1.5b-single"),
        item("test_parse_case", "vibevoice-1.5b-dialogue"),
        item("test_other_family_e2e", "qwen-case"),
        SimpleNamespace(originalname="test_official_checkpoint_e2e"),
    ]
    assert _collected_e2e_cases(items) == {"vibevoice-1.5b-single", "qwen-case"}


def test_word_edit_distance_is_case_and_punctuation_blind() -> None:
    assert _edit_distance("Hello, WORLD!", "hello world") == 0.0
    assert _edit_distance("hello there world", "hello world") == 0.5


def test_unconditioned_fp32_long_prompt_reaches_checkpoint_resolution(monkeypatch, tmp_path):
    name = "vibevoice-1.5b-fp32-long-prompt"
    _, _, case = CASES[name]
    turns = []
    for line in case["text"].splitlines():
        speaker, body = line.split(":", 1)
        turns.append((int(speaker.split()[-1]) - 1, body.strip()))
    assert case["truncated"] and {speaker for speaker, _ in turns} == {0, 1}

    def checkpoint(_manifest):
        raise RuntimeError("checkpoint resolution reached")

    monkeypatch.setitem(globals(), "_turns", lambda _: turns)
    monkeypatch.setitem(globals(), "_model_dir", checkpoint)
    with pytest.raises(RuntimeError, match="checkpoint resolution reached"):
        test_official_checkpoint_e2e(name, tmp_path)


def _voice_prompt_specs(case_name: str, case: dict) -> tuple[list[dict], bool]:
    dialogue = case_name == "vibevoice-1.5b-dialogue" or "dialogue_voice_prompts" in case
    if dialogue:
        specs = case.get("dialogue_voice_prompts")
        speakers = [speaker for speaker, _ in _turns(case["text"])]
        assert not {"voice_text", "voice_seed"}.intersection(case), (
            "cannot combine clone and dialogue prompts"
        )
        assert not case.get("truncated"), "dialogue voice prompts require complete turns"
        assert (
            isinstance(specs, list) and len(specs) == 2 and sorted(speakers) == [0, 1]
        ), "the dialogue requires one voice prompt for each normalized speaker"
    elif "voice_text" in case or "voice_seed" in case:
        specs = [{"text": case.get("voice_text"), "seed": case.get("voice_seed")}]
    else:
        return [], False
    label = "dialogue" if dialogue else "clone"
    for prompt in specs:
        assert (
            isinstance(prompt, dict)
            and prompt.keys() == {"text", "seed"}
            and isinstance(prompt["text"], str)
            and prompt["text"].strip()
            and type(prompt["seed"]) is int
            and 0 <= prompt["seed"] < 2**64
        ), f"invalid {label} voice prompt: {prompt!r}"
    return specs, dialogue


@pytest.mark.parametrize("seed", [True, 3.5])
def test_clone_prompt_seed_is_an_integer(seed) -> None:
    with pytest.raises(AssertionError, match="invalid clone voice prompt"):
        _voice_prompt_specs("vibevoice-1.5b-voice-clone", {"voice_text": "Hello.", "voice_seed": seed})


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    prompt_specs, dialogue = _voice_prompt_specs(case_name, case)
    model_dir = _model_dir(manifest)
    tokenizer_dir = _dependency(manifest, TOKENIZER_REPOSITORY)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root = _runtime()
    bundle = tmp_path.parent / manifest["bundle"]
    if not bundle.is_file():
        with evidence_stage("build"):
            _build(model_dir, bundle, manifest)
    voice_prompts: list[Path] = []
    prompt_pitch_hz = []
    # Generate the prompts in the FP32 reference so the engine under test
    # cannot change its own input. All syntheses use the same ordered WAVs.
    with evidence_stage("reference"):
        for index, prompt in enumerate(prompt_specs):
            prompt_audio = _reference(
                model_dir,
                tokenizer_dir,
                "fp32",
                prompt["text"],
                seed=prompt["seed"],
                max_new_tokens=int(case["max_new_tokens"]),
                voice_prompts=[],
            )
            assert (
                prompt_audio.size > 0
                and prompt_audio.size % 3200 == 0
                and np.isfinite(prompt_audio).all()
            ), "the Transformers FP32 voice prompt is not whole frames of finite samples"
            filename = f"voice_{index + 1}.wav" if dialogue else "voice.wav"
            voice_prompts.append(_write_audio(tmp_path / filename, prompt_audio))
            if dialogue:
                prompt_pitch_hz.append(_median_pitch_hz(prompt_audio))
    if dialogue:
        assert abs(prompt_pitch_hz[0] - prompt_pitch_hz[1]) >= DIALOGUE_MIN_PROMPT_PITCH_GAP_HZ, (
            f"dialogue prompts must have clearly different voices: F0 {prompt_pitch_hz} Hz"
        )
    output = tmp_path / "native.wav"
    with evidence_stage("native"):
        payload = _generate(
            binary,
            runtime_root,
            bundle,
            case["text"],
            output,
            seed=int(case["seed"]),
            max_new_tokens=int(case["max_new_tokens"]),
            voice_prompts=[str(path) for path in voice_prompts],
        )
    native = _read_audio(output)
    record_evidence(
        "inputs",
        {
            "prompt": case["text"],
            "seed": int(case["seed"]),
            "max_new_tokens": int(case["max_new_tokens"]),
            **({"voice_prompts": voice_prompts} if dialogue else {}),
            **({"voice_prompt": voice_prompts[0]} if "voice_text" in case else {}),
        },
    )
    native_record = {"audio": output, "frames": native.size // 3200, "cli": payload}
    record_evidence("native", native_record)
    with evidence_stage("reference"):
        # A bfloat16 case also runs the float32 reference: it bounds how far the
        # native output may drift compared with the official bfloat16 synthesis.
        precisions = ["fp32"] if manifest["precision"] == "fp32" else ["bf16", "fp32"]
        # A quantized bundle's engines are also replayed on the inputs of the official
        # bfloat16 generation (_quantized_fidelity).
        capture = {} if _quantized(manifest) else None
        references = {
            precision: _reference(
                model_dir,
                tokenizer_dir,
                precision,
                case["text"],
                seed=int(case["seed"]),
                max_new_tokens=int(case["max_new_tokens"]),
                voice_prompts=voice_prompts,
                **({"capture": capture} if capture is not None and precision == "bf16" else {}),
            )
            for precision in precisions
        }
    reference_paths = {
        precision: _write_audio(tmp_path / f"reference_{precision}.wav", audio)
        for precision, audio in references.items()
    }
    views = [
        {
            "title": (
                f"Speaker {index + 1} voice prompt (Transformers FP32)"
                if dialogue
                else "Voice prompt (Transformers FP32)"
            ),
            "audio": path,
            "caption": prompt["text"],
        }
        for index, (path, prompt) in enumerate(zip(voice_prompts, prompt_specs, strict=True))
    ]
    views.append({"title": "Native synthesis", "audio": output, "caption": case["text"]})
    views += [
        {
            "title": f"Transformers VibeVoice reference ({precision})",
            "audio": path,
            "caption": case["text"],
        }
        for precision, path in reference_paths.items()
    ]
    record_evidence("views", views)
    precision = manifest["precision"]
    reference_record = {
        "mode": "hf_transformers",
        "audio": reference_paths[precision],
        "frames": references[precision].size // 3200,
    }
    record_evidence("reference", reference_record)
    with evidence_stage("compare"):
        thresholds = record_evidence("thresholds", _thresholds(case_name))
        if capture is not None:
            # First: the replay is deterministic, the sampled audio checks are not.
            _assert_quantized_fidelity(bundle, model_dir, capture, thresholds)
        _assert_contract(
            native,
            references,
            case["text"],
            manifest,
            thresholds,
            records=(native_record, reference_record),
            truncated=bool(case.get("truncated", False)),
            prompt_pitch_hz=prompt_pitch_hz if dialogue else None,
        )
    with evidence_stage("sdk"):
        _assert_sdk_consumers(runtime_root, bundle)
