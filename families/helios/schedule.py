# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scalar coefficients for the base checkpoint's flow-matching UniPC sampler."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    sigma: float
    timestep: float
    # Corrected sample = a * previous corrected sample + b * previous x0
    #                    + c * current x0 + d * second preceding x0.
    corrector: tuple[float, float, float, float] | None
    # Output = a * corrected sample + b * current x0 + c * previous x0.
    predictor: tuple[float, float, float]


def build_schedule(steps: int, height: int, width: int) -> tuple[Step, ...]:
    if not 1 <= steps <= 100:
        raise ValueError("Helios needs between 1 and 100 denoising steps")

    # Nine latent frames, 8x spatial VAE compression and 2x2 denoiser patches.
    tokens = 9 * (height // 16) * (width // 16)
    mu = 0.5 + (tokens - 256) * (1.15 - 0.5) / (4096 - 256)
    shift = math.exp(mu)
    raw = [0.999 - 0.999 * index / steps for index in range(steps)]
    sigmas = [shift / (shift + 1.0 / sigma - 1.0) for sigma in raw] + [0.0]
    clamped = [max(sigma, 1e-8) for sigma in sigmas]
    log_snr = [math.log1p(-s) - math.log(c) for s, c in zip(sigmas, clamped, strict=True)]
    result = []
    for i, sigma in enumerate(sigmas[:-1]):
        corrector = None
        if i > 0:
            h = log_snr[i] - log_snr[i - 1]
            bh = math.expm1(-h)
            gain = -(1.0 - sigma) * bh
            current = 0.5
            older = 0.0
            if i > 1:
                ratio = (log_snr[i - 2] - log_snr[i - 1]) / h
                phi2 = bh / -h - 1.0
                b0 = phi2 / bh
                b1 = 2.0 * (phi2 / -h - 0.5) / bh
                older_weight = (b0 - b1) / (1.0 - ratio)
                older = older_weight / ratio
                current = b0 - older_weight
            corrector = (
                clamped[i] / clamped[i - 1],
                gain * (1.0 - current - older),
                gain * current,
                gain * older,
            )

        h = log_snr[i + 1] - log_snr[i]
        gain = -(1.0 - sigmas[i + 1]) * math.expm1(-h)
        previous = 0.0
        if 0 < i < steps - 1:
            ratio = (log_snr[i - 1] - log_snr[i]) / h
            previous = 0.5 / ratio
        predictor = (
            clamped[i + 1] / clamped[i],
            gain * (1.0 - previous),
            gain * previous,
        )
        result.append(Step(sigma, 1000.0 * sigma, corrector, predictor))
    return tuple(result)
