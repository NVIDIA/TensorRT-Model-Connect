# BitNet 2B 4T text generation

Native ByteLevel tokenization uses ICU. Install the ICU development package
(`libicu-dev` on Debian and Ubuntu) for a default CMake build or a build that
selects BitNet.

The supported checkpoint is `microsoft/bitnet-b1.58-2B-4T` at revision
`04c3b9ad9361b824064a1f25ea60a8be9599b127`. The builder reads Safetensors
with packed two-bit ternary projections and the published scales. It expands
the projections for BF16 (default) or FP32 TensorRT execution. Size host memory,
device memory, and engine disk space for the expanded decoder and its cache and
workspace. The packed checkpoint size alone understates those resources.

The tested profile accepts a single UTF-8 text prompt and returns greedy
generated token IDs and decoded text. Prompt tokens plus the requested new
tokens must fit within the 128-token capacity. Build the tested profile
explicitly, since the builder defaults to a 256-token capacity.

```bash
python -m pip install -r families/bitnet/requirements.txt
python -m tensorrt_model_connect build microsoft/bitnet-b1.58-2B-4T \
  --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 --family bitnet \
  --task text_generation --precision fp32 --tensor-parallel-size 1 \
  --max-sequence-length 128 --output bitnet-2b-4t.bundle
trtmc run bitnet-2b-4t.bundle \
  --prompt 'The capital of France is' --max-new-tokens 16
```

The E2E case uses the Transformers commit pinned in `tests/requirements.txt`.
Prepare the isolated reference through the repository pipeline setup with
`MODEL=bitnet` before running the selected E2E test.

## Precision

The default build is BF16; `--precision fp32` builds the FP32 decoder used in the
example above. The BF16 build stores the ternary projections and the tied
embedding table in BF16, which holds them exactly, and multiplies the projections
with BitNet's per-token integer activation codes (also exact in BF16). Only the
GEMM outputs and the language-head input round to BF16; RMS norms, attention, the
per-token rescale, the cache inputs and outputs and the logits stay FP32, so the
runtime is the same for both builds. FP16 is not offered: the integer GEMM outputs
exceed its range.

Measured with TensorRT 11.5 at the 128-token capacity (one decode step, engine
time with the cache on the GPU) and on 32 WikiText-2 test windows of 128 tokens
(4064 predicted tokens, one token per step) against FP32 Transformers:

| Build | B200 step | B300 step | Plan | KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| FP32 | 3.46 ms | 3.36 ms | 9.0 GiB | 0.0023 | 97.3% | 31.73 |
| BF16 (default) | 2.87 ms | 2.82 ms | 4.5 GiB | 0.0029 | 96.9% | 31.79 |

Transformers itself gives perplexity 31.75. The FP32 build differs from it only
because Transformers runs the window in one pass, which changes FP32 reductions
before BitNet's activation rounding.

## FP8 quantization

`--quantization fp8` (with the default `--precision bf16`) runs the q/k/v, o,
gate/up and down projections of all 30 layers as FP8 GEMMs (120 FP8 GEMM layers
in the plan, q/k/v and gate/up fused by TensorRT). No FP8 checkpoint and no
calibration are needed: the ternary weights are exact in E4M3, with the
checkpoint's per-matrix scale as the weight Dequantize scale, and BitNet's own
per-token integer activation codes in [-128, 127] are quantized with one fixed
step (128/448) that maps them onto the E4M3 range. Codes above 16 round to the
E4M3 grid; that is the only error added to the BF16 build. The GEMMs dequantize
to BF16 (FP16 overflows). The tied embedding table, the language head, norms,
attention and the cache stay as in the BF16 build, and the default build is
unchanged.

Measured as in the precision table:

| Build | B200 step | B300 step | Plan | KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| BF16 (default) | 2.87 ms | 2.82 ms | 4.5 GiB | 0.0029 | 96.9% | 31.79 |
| FP8 | 2.43 ms | 2.37 ms | 2.6 GiB | 0.0066 | 95.0% | 31.77 |

FP8 is 1.18x (B200) to 1.19x (B300) faster per decode step than BF16 and 1.42x
than FP32. A decode step runs about 400 kernels and is bound by their latency
more than by weight bytes, so halving the weights gives less than 2x. The FP8
E2E case greedy-decodes four prompts and bounds each native token's FP32 logit
gap at 2.0 (measured 0: the native tokens are the Transformers greedy tokens)
and the teacher-forced KL to FP32 Transformers at 0.03 (measured 0.0054 on B200
and B300); it fails with the activation step multiplied by 0.1 (KL 4.2) or 0.3
(KL 1.4).

NVFP4 is not built: four-bit activations would drop the checkpoint's 8-bit
activation codes, and the step time is not bound by weight bytes.
