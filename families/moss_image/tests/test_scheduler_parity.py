# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU parity tests comparing native sigma_schedule against PyTorch MOSSImageScheduler."""

from __future__ import annotations

import os
import re
import struct
import subprocess
from pathlib import Path

import pytest

_HASH_MULTIPLIER = 1315423911
_U64_MASK = (1 << 64) - 1
_CPP_TEST_PATH = Path(__file__).parent / "cpp" / "test_sampling.cpp"


def _float32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _pytorch_reference_schedules() -> tuple[dict[int, int], dict[int, list[int]]]:
    import torch

    from families.moss_image.tests.reference import _build_reference_classes

    _, _, scheduler_cls, _ = _build_reference_classes()
    scheduler = scheduler_cls(num_train_timesteps=1000, shift=5.0, training_shift=1.0)
    training = torch.linspace(1.0, 1.0 / 1000.0, 1000, dtype=torch.float32).flip(0)
    bit_to_train_idx = {_float32_bits(v): idx for idx, v in enumerate(training.tolist())}
    assert len(bit_to_train_idx) == 1000

    schedules: dict[int, list[int]] = {}
    for steps in range(1, 1001):
        scheduler.set_timesteps(steps, device="cpu")
        bits = [_float32_bits(v) for v in scheduler.sigmas.tolist()]
        assert bits[-1] == 0
        schedules[steps] = bits
    return bit_to_train_idx, schedules


def test_pytorch_scheduler_matches_cpp_fixture_checksums() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    bit_to_train_idx, schedules = _pytorch_reference_schedules()
    cpp_source = _CPP_TEST_PATH.read_text(encoding="utf-8")

    total_match = re.search(r"kExpectedTotalActiveSteps\s*=\s*(\d+);", cpp_source)
    agg_match = re.search(r"kExpectedAllStepsBitChecksum\s*=\s*0x([0-9a-fA-F]+)ULL;", cpp_source)
    assert total_match is not None and agg_match is not None

    expected_fixtures = {
        int(steps): (int(active), int(chk, 16))
        for steps, active, chk in re.findall(
            r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*0x([0-9a-fA-F]+)ULL\s*\}", cpp_source
        )
    }
    assert {1, 20, 50, 822, 907, 984, 992, 997, 1000}.issubset(expected_fixtures)

    total_active = 0
    all_steps_bit_checksum = 0
    for steps in range(1, 1001):
        bits = schedules[steps]
        active = bits[:-1]
        for b in active:
            assert b in bit_to_train_idx, f"step {steps} produced sigma outside training grid"
        total_active += len(active)

        step_chk = 0
        for idx, b in enumerate(active):
            step_chk = (step_chk * _HASH_MULTIPLIER + b + idx + 1) & _U64_MASK
            all_steps_bit_checksum = (
                all_steps_bit_checksum * _HASH_MULTIPLIER + (steps << 32) + b + 1
            ) & _U64_MASK
        if steps in expected_fixtures:
            exp_active, exp_chk = expected_fixtures[steps]
            assert len(active) == exp_active, f"active count mismatch at steps={steps}"
            assert step_chk == exp_chk, f"bit checksum mismatch at steps={steps}"

    assert total_active == int(total_match.group(1))
    assert all_steps_bit_checksum == int(agg_match.group(1), 16)


@pytest.mark.trt
def test_native_sampling_binary_matches_pytorch_scheduler_all_steps() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    native_dir_env = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not native_dir_env:
        pytest.skip("set TRTMC_NATIVE_BUILD_DIR to run native test_moss_image_sampling parity")

    native_dir = Path(native_dir_env).resolve()
    binary = (native_dir / "test_moss_image_sampling").resolve()
    assert binary.is_absolute() and binary.parent == native_dir and binary.is_file(), (
        f"missing native sampling test binary: {binary}"
    )

    completed = subprocess.run(
        [str(binary), "--dump-schedules"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]

    native_schedules: dict[int, list[int]] = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        assert len(parts) >= 4
        steps = int(parts[0])
        count = int(parts[1])
        bits = [int(tok, 16) for tok in parts[2:]]
        assert len(bits) == count
        native_schedules[steps] = bits

    assert set(native_schedules) == set(range(1, 1001))

    bit_to_train_idx, reference_schedules = _pytorch_reference_schedules()
    for steps in range(1, 1001):
        actual_bits = native_schedules[steps]
        expected_bits = reference_schedules[steps]
        assert actual_bits[-1] == 0 and expected_bits[-1] == 0
        actual_indices = [bit_to_train_idx[b] for b in actual_bits[:-1]]
        expected_indices = [bit_to_train_idx[b] for b in expected_bits[:-1]]
        assert actual_indices == expected_indices, (
            f"training index sequence mismatch at steps={steps}"
        )
        assert actual_bits == expected_bits, f"IEEE-754 float32 mismatch at steps={steps}"
