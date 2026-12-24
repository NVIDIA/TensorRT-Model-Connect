# bailing_hybrid

The native builder uses the project's shared Transformers version. Upstream
parity runs in a separate interpreter so reference dependencies cannot replace
the native build environment's packages.

The family manifest declares `reference_environment: isolated`. The standard
setup stage provisions `tests/requirements.txt` before offline validation:

```bash
MODEL=bailing_hybrid python -m tools.ci pipeline setup
```

With `TRTMC_BAILING_HYBRID_REFERENCE_PYTHON` unset, the E2E uses the prepared
interpreter under `${TRTMC_CI_STATE_DIR:-.ci}/reference/bailing_hybrid` and
validates its readiness receipt against the current reference requirements.
The builder keeps its own Transformers version. Missing or stale reference
environments fail before reference inference; E2E does not install packages.

For a manually provisioned reference, include a CUDA-enabled PyTorch
installation for the host and select that environment explicitly:

```bash
python3 -m venv /tmp/trtmc-bailing_hybrid-reference
/tmp/trtmc-bailing_hybrid-reference/bin/python -m pip install -r families/bailing_hybrid/tests/requirements.txt
export TRTMC_BAILING_HYBRID_REFERENCE_PYTHON=/tmp/trtmc-bailing_hybrid-reference/bin/python
```

Run the family E2E with the pinned checkpoint and built native runtime configured.
An explicitly selected interpreter must exist and be executable; invalid or
empty overrides fail instead of falling back to the builder's interpreter.
The reference entry point requires Transformers 4.57.6; it does not install
packages or access the network during validation. Its token/embedding comparison
criteria are unchanged. An explicit local checkpoint override is reported as
unpinned; pinned runs resolve the exact Hub snapshot in the recipe.

The native family library requires the host ICU shared libraries (`uc`, `i18n`,
and their `data` dependency), including for wheel installations. Install the
runtime package matching the wheel's ICU ABI; an Ubuntu 24.04 build uses
`libicu74`. Building from source additionally requires `libicu-dev`.

Check this family's shared library before loading a bundle. Replace the path
below with the library in the installed wheel's `bin` directory or your native
build directory:

```bash
python - /path/to/runtime/libtrtmc_model_bailing_hybrid.so <<'PYTHON'
import ctypes
import os
import sys

ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_LOCAL)
PYTHON
```

A missing or incompatible dependency raises `OSError` with the dynamic linker's
diagnostic. Install the matching host library before retrying the Bailing runtime.

## FP8 quantization

`--quantization fp8` (default `none`) quantizes the routed experts of the original BF16
checkpoint while the engines are built: the stacked gate/up and the down projection of the
128 experts in each of the 23 MoE layers run as FP8 W8A8 GEMMs. One weight scale per layer
and projection (`amax / 448`, shared by the experts) and a static input scale per layer and
projection, calibrated once on 512 cnn_dailymail samples (`calibrate_fp8_scales.py`, stored
in `fp8_activation_scales.json`). Attention, the shared experts, the dense MLP of layer 0, the
router, the embedding and `lm_head` stay FP32, like the rest of the FP32 build. FP8 weights
are never stored. inclusionAI's `Ling-3.0-tiny-fp8` uses 128x128 block weight scales with
dynamic activations, which TensorRT cannot run as an FP8 GEMM; build from the BF16 checkpoint
(a prequantized checkpoint is refused).

TensorRT 11.5, 128-token profile, FP8 against the FP32 default build:

| | B200 | B300 |
|---|---|---|
| plans | 29.4 -> 10.0 GiB | 29.4 -> 10.0 GiB |
| GPU time per decode step | 3.39 -> 2.95 ms (1.15x) | 3.30 -> 3.24 ms (1.02x) |
| native runtime, 100-token request | 1.47 -> 1.48 s and 1.79 -> 1.42 s (two jobs) | 1.99 -> 1.61 s |
| bundle load + first token | 21 -> 8 s | 30 -> 8 s |

The native runtime copies the KV and recurrent state through the host for every layer, so a
request is bound by those copies, not by the expert weights; its request times are the
difference of two processes and vary by about 20% from job to job. FP8 is not slower there.

On 24 held-out cnn_dailymail articles (3,048 teacher-forced positions) the FP8 build has a KL
divergence of 0.018 against the FP32 build (which matches the FP32 Transformers model token for
token), top-1 agreement 94.2% (B200) / 93.7% (B300) and no non-finite logit.

Measured and not used: FP8 for the KDA and MLA attention projections (alone KL 0.014), for
the shared experts and the dense MLP (alone 0.006) or the publisher's full layer list (0.041,
top-1 90%); per-expert weight scales (no better); NVFP4 weights for the experts (weight-only
already KL 0.072, 4x FP8, so it is not offered); a bf16 build (KL 0.004, plans 14.7 GiB, but
decode 0.92x on B200 and 0.95x on B300 from the added casts, so FP32 stays the default).
