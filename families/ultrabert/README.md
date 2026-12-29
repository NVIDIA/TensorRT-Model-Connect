# Vela Ultrabert backbone token features

This family implements the complete Ultrabert backbone of `vllm-sr/vela3-fast`
at revision `fa60e3aa41132c60bf05a84cabfdced39cb6d4f7` as
`text_to_token_features` on one GPU, in fp16 by default (`--precision fp32`
builds the FP32 plan). Supply pretokenized checkpoint
IDs; the result contains all final 1024-dimensional token rows.
All supplied IDs participate in bidirectional attention, including ID 0.

The graph implements all 24 layers, the configured per-layer rotary bases,
global and local attention, RMSNorm, SwiGLU, and final RMSNorm. Local windows
include positions up to 128 tokens on either side. Position IDs start at zero.
The default build profile is 1–192 tokens, bounded by the checkpoint's declared
32768-token context when changed explicitly.

The checkpoint stores the backbone under `encoder.*` alongside decision heads.
The builder uses only that prefix. The independent reference instantiates the
reviewable copy of the pinned upstream `UltrabertModel` in `tests/reference/`
and loads those same backbone tensors with `strict=True`. The eager reference
reads the checkpoint configuration and SafeTensors weights as data. Both
the builder and the validation path avoid executing Python from the model
cache. See [NOTICE](NOTICE) for the encoder source, license, and local changes.

The E2E manifests qualify CLI lengths 1, 5, 128, 129, and 192, ID 0, and
invalid inputs. A C++ SDK consumer compares 5-, 192-, and 5-token requests
on one loaded model against the independent FP32 eager reference: the FP32
case at `atol=0.001`, `rtol=0.0001`, the fp16 case with a minimum mean
per-token cosine of 0.9995 and a maximum relative L2 of 0.04 per request
(measured at least 0.99994 and at most 0.018). Vela's decision heads, adapters, document schema,
and raw text tokenization are outside this backbone Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/ultrabert/tests --e2e-model ultrabert -q
```

Install `families/ultrabert/requirements.txt` in the family environment. Set
`TRTMC_ULTRABERT_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and
`TRTMC_RUNTIME_ROOT` to the directory containing the native backend and
`libtrtmc_model_ultrabert.so`. Enable `TRTMC_BUILD_TESTS` and set
`TRTMC_NATIVE_BUILD_DIR` to the CMake build root containing
`test_ultrabert_sdk_cpp`. Without a model directory, the pinned snapshot
must be locally cached.

## Precision

In fp16 the weights, embeddings, residual stream, rotary embedding and GEMMs are
float16. The RMS norms take their statistics in float32, the attention scores,
window mask and softmax are float32, and the final norm writes float32
features, so the plan inputs and outputs, the runtime and the bundle format are
the same for both precisions. `--precision fp32` builds the previous plan (TF32
off). The publisher's own inference code runs this encoder under bf16 autocast;
fp16 tracks the FP32 model more closely than bf16, so fp16 is the default.

TensorRT 11.5.0.63, plan GPU time per call (median of 200 calls), one sequence:

| Tokens | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 192 (default maximum) | 6.35 ms | 1.25 ms (5.1x) | 6.10 ms | 1.23 ms (5.0x) |
| 128 | 5.00 ms | 1.13 ms (4.4x) | 4.63 ms | 1.11 ms (4.2x) |
| 32 | 3.33 ms | 0.96 ms (3.5x) | 3.03 ms | 0.85 ms (3.6x) |

The plan shrinks from 1444 to 725 MiB. The residual stream peaks at about 3.7e3
on WikiText-2 text (fp16 limit 65504) and no output was non-finite.

Quality against the FP32 reference encoder on 255 held-out texts (200 WikiText-2
test paragraphs and 55 router questions of the checkpoint, 31008 tokens), and with
the checkpoint's decision heads on 600 MNLI validation-matched pairs written as
three-option Vela decisions (B200 / B300):

| Check | FP32 plan | fp16 plan | PyTorch bf16 |
|---|---|---|---|
| Mean per-token cosine | 1.000000 | 0.99999 / 0.99999 | 0.99986 |
| Tokens with cosine below 0.99 | 0 | 3 / 2 | 32 |
| Mean relative L2 per text | 0.00000 | 0.0028 / 0.0026 | |
| MNLI decision accuracy (FP32 PyTorch 83.67%) | 83.67% | 83.83% / 83.67% | 83.67% |
| Same decision as FP32 PyTorch | 100% | 99.83% / 100% | 100% |

The few tokens below 0.99 (worst 0.66 to 0.86 between builds) are the same
ones PyTorch fp16 moves (3 tokens, worst 0.82): they come from the model's
16-bit sensitivity, not from the plan.

## FP8 quantization

`--quantization fp8` (with the fp16 default) runs the query, key, value and
output projections of the attention and the gate, up and down projections of
the MLP of all 24 layers as FP8 e4m3 GEMMs. No FP8 checkpoint of this model is
published, so the build quantizes the checkpoint weights itself, with one
per-tensor scale (`amax / 448`) per weight, and reads one static per-tensor
input scale per projection from `fp8_activation_scales.json`. The scales were
calibrated once with `calibrate_fp8_scales.py` (the FP32 reference encoder over
512 WikiText-2 training paragraphs and 56 router texts of the checkpoint,
largest input magnitude / 448). Two down projections whose input range is more
than 20x the median of their kind (layers 0 and 14) stay fp16, so 166 of 168
projections are FP8. The embeddings, the RMS norms, the rotary embedding,
attention and softmax stay as in the fp16 build. A model config without
calibrated scales, a quantized checkpoint and FP8 with `--precision fp32` are
rejected. The default build stays unquantized.

TensorRT 11.5.0.63, plan GPU time per call (median of 200 calls), one sequence:

| Tokens | B200 fp16 | B200 FP8 | B300 fp16 | B300 FP8 |
|---|---|---|---|---|
| 192 (default maximum) | 1.25 ms | 1.16 ms (1.08x) | 1.23 ms | 1.10 ms (1.12x) |
| 128 | 1.13 ms | 1.04 ms (1.09x) | 1.11 ms | 1.01 ms (1.10x) |
| 32 | 0.96 ms | 0.82 ms (1.17x) | 0.85 ms | 0.81 ms (1.05x) |

The plan shrinks from 725 to 421 MiB; the engine inspector shows FP8 tensors in
188 of 361 plan layers. Quality on the same held-out texts and MNLI decisions as
the fp16 check above (the same on B200 and B300):

| Check | fp16 plan | FP8 plan |
|---|---|---|
| Mean per-token cosine against FP32 | 0.99999 | 0.9978 |
| Tokens with cosine below 0.99 | 2 to 3 of 31008 | 388 of 31008 |
| Mean relative L2 per text | 0.0027 | 0.083 |
| MNLI decision accuracy (FP32 PyTorch 83.67%) | 83.67% to 83.83% | 83.50% |
| Same decision as FP32 PyTorch | 99.83% to 100% | 99.0% |

No output was non-finite. Keeping more projections in fp16 did not help: without
the down projections (144 FP8) the B200 time is 1.19 ms, the relative L2 0.078
and 99.3% of the decisions are unchanged (accuracy 83.33%); without the down and
output projections (120 FP8) 1.19 ms, 0.073 and 99.2% (83.17%).

The premerge case `vela3-fast-backbone-fp8` bounds the mean per-token cosine
(>= 0.98) and the relative L2 (<= 0.4) per request against the FP32 reference
(measured at least 0.9917 and at most 0.27). With every activation scale multiplied by 0.3 or
0.1 it fails (mean cosine down to 0.85 and 0.73, relative L2 up to 0.67 and 0.93).
