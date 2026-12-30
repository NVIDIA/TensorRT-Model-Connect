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
