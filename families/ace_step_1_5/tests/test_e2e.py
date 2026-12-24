# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native Task CLI audio with the upstream ACE-Step 1.5 PyTorch reference."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

_ROOT = Path(__file__).parent
_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((_ROOT / "manifests").glob("*.json"))
    )
}
_CASES = {case["name"]: case for manifest in _MANIFESTS.values() for case in manifest["testcases"]}
_CASE_MANIFEST = {
    case["name"]: name for name, manifest in _MANIFESTS.items() for case in manifest["testcases"]
}
_EMPTY_LYRIC = "# Languages\nen\n\n# Lyric\n<|endoftext|>"


def _selections(cfg, option: str) -> set[str]:
    return {
        item.strip()
        for values in cfg.getoption(option, default=[]) or ()
        for item in values.split(",")
        if item.strip()
    }


def _require_selected(case_name: str, request) -> None:
    cfg = request.config
    families = _selections(cfg, "--e2e-model")
    models_file = cfg.getoption("--e2e-models-file", default=None)
    if models_file:
        families.update(
            value
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (value := line.strip()) and not value.startswith("#")
        )
    cases = _selections(cfg, "--e2e-testcase")
    if not families and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select ACE-Step 1.5 E2E explicitly")
    collected = set()
    for item in request.session.items:
        if not (getattr(item, "originalname", "") or "").endswith("e2e"):
            continue
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        case_param = callspec.params.get("case_name")
        if isinstance(case_param, str) and case_param:
            collected.add(case_param)
    own_names = {"ace_step_1_5", *_MANIFESTS, *_CASES}
    active_own = (set(_CASES) & collected) if collected else set(_CASES)
    matched_cases = {
        name
        for name in active_own
        if (not families or bool(families & {"ace_step_1_5", _CASE_MANIFEST[name], name}))
        and (not cases or name in cases)
    }
    requested_own = cases & set(_CASES)
    if (families & own_names or requested_own) and (
        not matched_cases
        or bool(requested_own - matched_cases)
        or (collected and bool(cases - collected))
    ):
        pytest.fail(
            f"ACE-Step 1.5 E2E selection matched no cases: models={sorted(families)}, "
            f"cases={sorted(cases)}"
        )
    if case_name in matched_cases:
        return
    if cases and not families and not (cases & collected):
        pytest.fail(f"ACE-Step 1.5 E2E selection matched no cases: {sorted(cases)}")
    pytest.skip(f"{case_name} was not selected")


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    metafunc.parametrize("case_name", [pytest.param(name, id=name) for name in _CASES])


def _noise(seed: int) -> np.ndarray:
    """Public seed contract using SplitMix64 (Sebastiano Vigna, 2015, public domain; see ../NOTICE)."""
    modulus = (1 << 64) - 1

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & modulus
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & modulus
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & modulus
        return (((z ^ (z >> 31)) >> 32) + 0.5) * 2.0**-32

    values = np.empty(750 * 64, dtype=np.float32)
    for i in range(0, len(values), 2):
        radius = math.sqrt(-2.0 * math.log(uniform()))
        angle = math.tau * uniform()
        values[i : i + 2] = radius * math.cos(angle), radius * math.sin(angle)
    return values.reshape(1, 750, 64)


def _format_caption(prompt: str) -> str:
    # Instruction and caption template from ACE-Music/Ace-Step1.5 (MIT; see ../NOTICE).
    return (
        "# Instruction\nFill the audio semantic mask based on the given conditions:"
        f"\n\n# Caption\n{prompt}"
        "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
        "- duration: 30 seconds\n<|endoftext|>\n"
    )


@pytest.fixture(scope="module")
def bundle_cache(tmp_path_factory):
    return {"tmp_path_factory": tmp_path_factory, "built": {}}


def _get_checkpoint_and_bundle(cache, manifest):
    if manifest["name"] not in cache["built"]:
        root = resolve_model(manifest["hf_id"], manifest["hf_revision"])
        bundle = cache["tmp_path_factory"].mktemp("ace-step-1-5-bundle") / manifest["bundle"]
        build(
            BuildRequest(
                model_dir=root,
                output_path=bundle,
                family="ace_step_1_5",
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
        cache["built"][manifest["name"]] = (root, bundle)
    return cache["built"][manifest["name"]]


def _run_checked(command, *, timeout: int) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed (exit {result.returncode}): {command}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _tokenizer_helper():
    root = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ["TRTMC_RUNTIME_ROOT"]
    return Path(root) / "test_ace_step_1_5_tokenizer"


def _require_int_list(values, name: str, expected_len: int) -> list[int]:
    if (
        not isinstance(values, list)
        or len(values) != expected_len
        or any(type(item) is not int for item in values)
    ):
        raise ValueError(f"invalid ACE-Step 1.5 tokenizer contract field: {name}")
    return values


def _caption_token_differences(
    native_contract: dict, reference_ids: list[int]
) -> tuple[list[int], int, bool, bool]:
    prompt_length = native_contract.get("prompt_length")
    if type(prompt_length) is not int or not (0 <= prompt_length <= 256):
        raise ValueError("invalid ACE-Step 1.5 tokenizer contract field: prompt_length")
    native_padded = _require_int_list(native_contract.get("prompt_ids"), "prompt_ids", 256)
    native_mask = _require_int_list(native_contract.get("condition_mask"), "condition_mask", 268)
    native_ids = native_padded[:prompt_length]
    expected_padded = reference_ids + [151643] * (256 - len(reference_ids))
    expected_mask = [0] * (12 + len(reference_ids)) + [-1] * (256 - len(reference_ids))
    padded_matches = native_padded == expected_padded
    mask_matches = native_mask == expected_mask
    differences = (
        abs(prompt_length - len(reference_ids))
        + sum(native != expected for native, expected in zip(native_ids, reference_ids))
        + sum(native != expected for native, expected in zip(native_padded, expected_padded))
        + sum(native != expected for native, expected in zip(native_mask, expected_mask))
    )
    return native_ids, differences, padded_matches, mask_matches


def _load_reference_dit(dit_dir: Path, dtype):
    from transformers.modeling_utils import PreTrainedModel

    from .reference.configuration_acestep_v15 import AceStepConfig
    from .reference.modeling_acestep_v15_turbo import AceStepConditionGenerationModel

    dit_config = AceStepConfig.from_pretrained(dit_dir, local_files_only=True)
    dit = AceStepConditionGenerationModel.from_pretrained(
        dit_dir,
        config=dit_config,
        local_files_only=True,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    for module in dit.modules():
        if "RotaryEmbedding" in type(module).__name__ and hasattr(module, "original_inv_freq"):
            PreTrainedModel._init_weights(dit, module)
    return dit


def _reference(checkpoint, prompt, seed, probe_caption, monkeypatch, record_evidence):
    import torch
    from diffusers import AutoencoderOobleck
    from transformers import AutoTokenizer, Qwen3Model

    tokenizer_ref = AutoTokenizer.from_pretrained(
        checkpoint / "Qwen3-Embedding-0.6B", local_files_only=True
    )
    native_contract = json.loads(
        _run_checked(
            [
                _tokenizer_helper(),
                checkpoint / "Qwen3-Embedding-0.6B/tokenizer.json",
                probe_caption,
                "--contract",
            ],
            timeout=30,
        ).stdout
    )
    formatted = _format_caption(prompt)
    reference_ids = tokenizer_ref(formatted, truncation=True, max_length=256).input_ids
    native_ids, token_differences, padded_matches, mask_matches = _caption_token_differences(
        native_contract, reference_ids
    )
    record_evidence(
        "caption_tokens",
        {
            "native": native_ids,
            "reference": reference_ids,
            "padded_matches": padded_matches,
            "mask_matches": mask_matches,
        },
    )

    text_encoder = Qwen3Model.from_pretrained(
        checkpoint / "Qwen3-Embedding-0.6B", local_files_only=True, dtype=torch.bfloat16
    ).to("cuda")
    text_encoder.eval()
    dit = _load_reference_dit(checkpoint / "acestep-v15-turbo", torch.bfloat16).to("cuda")
    dit.eval()
    vae = AutoencoderOobleck.from_pretrained(
        checkpoint / "vae", local_files_only=True, dtype=torch.float32
    ).to("cuda")
    vae.eval()

    silence = (
        torch.load(
            checkpoint / "acestep-v15-turbo/silence_latent.pt",
            map_location="cuda",
            weights_only=True,
        )
        .transpose(1, 2)[:, :750, :]
        .to(torch.bfloat16)
        .contiguous()
    )
    inputs = torch.from_numpy(_noise(seed)).to("cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(dit, "prepare_noise", lambda ctx, s: inputs)

    with torch.inference_mode():
        prompt_tensor = torch.tensor([reference_ids], dtype=torch.long, device="cuda")
        text_hidden = text_encoder(input_ids=prompt_tensor).last_hidden_state
        text_mask = torch.ones((1, len(reference_ids)), dtype=torch.bfloat16, device="cuda")

        lyric_ids = tokenizer_ref(_EMPTY_LYRIC).input_ids
        lyric_tensor = torch.tensor([lyric_ids], dtype=torch.long, device="cuda")
        lyric_hidden = text_encoder.get_input_embeddings()(lyric_tensor)
        lyric_mask = torch.ones((1, len(lyric_ids)), dtype=torch.bfloat16, device="cuda")

        refer_order = torch.zeros((1,), dtype=torch.long, device="cuda")
        chunk_masks = torch.ones((1, 750, 64), dtype=torch.bfloat16, device="cuda")
        is_covers = torch.zeros((1,), dtype=torch.long, device="cuda")

        generated = dit.generate_audio(
            text_hidden_states=text_hidden,
            text_attention_mask=text_mask,
            lyric_hidden_states=lyric_hidden,
            lyric_attention_mask=lyric_mask,
            refer_audio_acoustic_hidden_states_packed=silence,
            refer_audio_order_mask=refer_order,
            src_latents=silence,
            chunk_masks=chunk_masks,
            is_covers=is_covers,
            silence_latent=silence,
            seed=seed,
            infer_method="ode",
            shift=3.0,
            precomputed_lm_hints_25Hz=silence,
        )
        target_latents = generated["target_latents"]
        if tuple(target_latents.shape) != (1, 750, 64) or not bool(
            torch.isfinite(target_latents).all()
        ):
            raise ValueError(
                f"unexpected ACE-Step 1.5 reference latents: {tuple(target_latents.shape)}"
            )
        latents = target_latents.transpose(1, 2).float()
        decoded = vae.decode(latents).sample
        if tuple(decoded.shape) != (1, 2, 30 * 48000) or not bool(torch.isfinite(decoded).all()):
            raise ValueError(
                f"unexpected ACE-Step 1.5 reference VAE output: {tuple(decoded.shape)}"
            )
        pcm = decoded[0].float().cpu().numpy()

    peak = float(np.max(np.abs(pcm)))
    scale = 0.891250938 / max(peak, 1e-6)
    waveform = (pcm * scale).transpose(1, 0).astype(np.float32, copy=False)
    return waveform, token_differences


def _similarity(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    actual_norm = float(np.linalg.norm(actual))
    expected_norm = float(np.linalg.norm(expected))
    if actual_norm <= 0 or expected_norm <= 0:
        return float("nan"), float("nan")
    cosine = float(np.dot(actual, expected) / (actual_norm * expected_norm))
    relative_l2 = float(np.linalg.norm(actual - expected) / expected_norm)
    return cosine, relative_l2


def _stereo_checks(
    actual: np.ndarray, expected: np.ndarray, limits: dict[str, float]
) -> tuple[tuple[str, float, str, float, bool, str], ...]:
    cosine, relative_l2 = _similarity(actual.ravel(), expected.ravel())
    _, swapped_l2 = _similarity(actual[:, [1, 0]].ravel(), expected.ravel())
    left_cos, left_l2 = _similarity(actual[:, 0], expected[:, 0])
    right_cos, right_l2 = _similarity(actual[:, 1], expected[:, 1])
    left_cross_cos, _ = _similarity(actual[:, 0], expected[:, 1])
    right_cross_cos, _ = _similarity(actual[:, 1], expected[:, 0])
    cos_min = limits["waveform_cosine_min"]
    l2_max = limits["waveform_relative_l2_max"]
    rows = (
        ("cosine", cosine, ">=", cos_min, cosine >= cos_min),
        ("relative_l2", relative_l2, "<=", l2_max, relative_l2 <= l2_max),
        ("left_cosine", left_cos, ">=", cos_min, left_cos >= cos_min),
        ("right_cosine", right_cos, ">=", cos_min, right_cos >= cos_min),
        ("left_relative_l2", left_l2, "<=", l2_max, left_l2 <= l2_max),
        ("right_relative_l2", right_l2, "<=", l2_max, right_l2 <= l2_max),
        (
            "left_channel_cosine_margin",
            left_cos - left_cross_cos,
            ">",
            0.0,
            left_cos > left_cross_cos,
        ),
        (
            "right_channel_cosine_margin",
            right_cos - right_cross_cos,
            ">",
            0.0,
            right_cos > right_cross_cos,
        ),
        (
            "stereo_swap_l2_margin",
            swapped_l2 - relative_l2,
            ">",
            0.0,
            relative_l2 < swapped_l2,
        ),
    )
    return tuple(
        (name, value, op, limit, passed, "independent_reference")
        for name, value, op, limit, passed in rows
    )


def _compare_waveforms(
    native: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    token_differences: int,
    limits: dict[str, float],
    expected_frames: int = 30 * 48000,
) -> tuple[tuple[str, float | int, str, float | int, bool, str], ...]:
    native_frames, native_channels = int(native.shape[0]), int(native.shape[1])
    ref_frames, ref_channels = int(reference.shape[0]), int(reference.shape[1])
    native_nonfinite = int(np.size(native) - np.count_nonzero(np.isfinite(native)))
    ref_nonfinite = int(np.size(reference) - np.count_nonzero(np.isfinite(reference)))
    shapes_and_finite = (
        native.shape == reference.shape == (expected_frames, 2)
        and native_nonfinite == 0
        and ref_nonfinite == 0
    )
    actual = native.astype(np.float64)
    expected = reference.astype(np.float64)
    rms_min = limits["waveform_rms_min"]
    # Check full stereo, per-channel fidelity, and channel separation so single-channel or swap defects fail.
    checks: list[tuple[str, float | int, str, float | int, bool, str]] = [
        ("native_sample_rate", sample_rate, "==", 48000, sample_rate == 48000, "contract"),
        (
            "native_frames",
            native_frames,
            "==",
            expected_frames,
            native_frames == expected_frames,
            "contract",
        ),
        ("native_channels", native_channels, "==", 2, native_channels == 2, "contract"),
        (
            "reference_frames",
            ref_frames,
            "==",
            expected_frames,
            ref_frames == expected_frames,
            "contract",
        ),
        ("reference_channels", ref_channels, "==", 2, ref_channels == 2, "contract"),
        ("native_nonfinite", native_nonfinite, "==", 0, native_nonfinite == 0, "contract"),
        ("reference_nonfinite", ref_nonfinite, "==", 0, ref_nonfinite == 0, "contract"),
        (
            "caption_token_differences",
            token_differences,
            "==",
            0,
            token_differences == 0,
            "independent_reference",
        ),
    ]
    if native_nonfinite == 0:
        native_rms = float(np.sqrt(np.mean(actual**2)))
        checks.append(("native_rms", native_rms, ">=", rms_min, native_rms >= rms_min, "contract"))
    if ref_nonfinite == 0:
        ref_rms = float(np.sqrt(np.mean(expected**2)))
        checks.append(("reference_rms", ref_rms, ">=", rms_min, ref_rms >= rms_min, "contract"))
    if shapes_and_finite:
        checks.extend(_stereo_checks(actual, expected, limits))
    return tuple(checks)


def test_e2e(case_name, bundle_cache, request, tmp_path, monkeypatch):
    _require_selected(case_name, request)
    import soundfile as sf
    import torch

    manifest = _MANIFESTS[_CASE_MANIFEST[case_name]]
    checkpoint, bundle = _get_checkpoint_and_bundle(bundle_cache, manifest)
    case = _CASES[case_name]
    source = _ROOT / "data" / case["prompt_file"]
    prompt = source.read_text(encoding="utf-8").removesuffix("\n")
    probe_caption = tmp_path / "caption_probe.txt"
    probe_caption.write_bytes(prompt.encode("utf-8"))
    seed = case["seed"]
    threshold_file = _ROOT / "thresholds" / f"{case['name']}.json"
    limits = json.loads(threshold_file.read_text(encoding="utf-8"))["threshold_overrides"]
    record_evidence(
        "inputs", {"caption_file": probe_caption, "prompt": prompt, "seed": seed, "seconds": 30}
    )
    record_evidence("manifest", manifest)
    record_evidence("thresholds", limits)

    native_path = tmp_path / "native.wav"
    reference_path = tmp_path / "reference.wav"
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"],
            "generate-audio",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--prompt",
            prompt,
            "--set",
            f"seed={seed}",
            "--output",
            str(native_path),
        ]
        _run_checked(command, timeout=300)
        native, sample_rate = sf.read(native_path, dtype="float32", always_2d=True)
        record_evidence("native", {"audio": native_path, "sample_rate": sample_rate})
    mark_loaded()

    with evidence_stage("reference"):
        torch.cuda.empty_cache()
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        reference, token_differences = _reference(
            checkpoint, prompt, seed, probe_caption, monkeypatch, record_evidence
        )
        sf.write(reference_path, reference, 48000, subtype="FLOAT")
        record_evidence(
            "reference", {"audio": reference_path, "sample_rate": 48000, "mode": "pytorch"}
        )

    with evidence_stage("compare"):
        measurements = _compare_waveforms(native, reference, sample_rate, token_differences, limits)
        record_evidence(
            "reference_comparison",
            {
                "label": "Stereo PCM with identical initial noise",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_path,
                "reference": reference_path,
                "checks": [
                    {
                        "name": name,
                        "label": name,
                        "scope": scope,
                        "actual": value,
                        "operator": op,
                        "expected": limit,
                        "passed": passed,
                    }
                    for name, value, op, limit, passed, scope in measurements
                ],
            },
        )
        assert all(passed for _, _, _, _, passed, _ in measurements), measurements
        swapped = _compare_waveforms(
            native[:, [1, 0]], reference, sample_rate, token_differences, limits
        )
        assert not all(passed for _, _, _, _, passed, _ in swapped)
