# xLSTM

This family supports `text_continuation` for the FP32 NX-AI/xLSTM-7b
checkpoint on one TensorRT device. It uses a strongly typed single-token
graph for both prefill and decode, and keeps the matrix, normalizer and
log-scale state in FP32 on the device between tokens. Each request starts
from zero recurrent state. The default build runs the projection GEMMs in
bf16 (`--precision fp32` builds the FP32 graph); see "Precision" below.

Text prefixes use the checkpoint's NFC byte-level BPE tokenizer and its
configured BOS insertion policy. Token-ID prefixes are used as supplied.
Generation is greedy, stops at the checkpoint EOS, and returns only the
generated IDs and their decoded text.

The checkpoint remains on Hugging Face under the NXAI Community License.
The family E2E tests compare generated IDs and text with the Transformers
native xLSTM reference.

## Precision

`--precision bf16` (the default) runs every projection GEMM with bf16 inputs
and weights and FP32 results: q, k, v, output gate, output projection, the
three FFN projections and the LM head. The embedding table is stored in
bf16. The input and forget gate projections, the norms, the recurrence, the
recurrent state and the residual stream stay FP32. `--precision fp32` builds
the all-FP32 graph (TF32 off).

TensorRT 11.5.0.63, engine time of one token step (prefill and decode use
the same step; host synchronized after each step, as the runtime does):

| GPU | FP32 step | bf16 step | FP32 plan | bf16 plan |
|---|---|---|---|---|
| B200 | 6.11 ms | 4.13 to 4.21 ms (1.46x) | 25.6 GiB | 12.8 GiB |
| B300 | 6.09 to 6.11 ms | 3.83 to 3.92 ms (1.57x) | 25.6 GiB | 12.8 GiB |

On 32 WikiText-2 test passages (128 tokens each, teacher-forced) the bf16
engine has mean KL 1.7e-4 against FP32 Transformers, top-1 agreement 98.7%
and perplexity 15.69 (FP32 Transformers 15.69; the FP32 engine KL is below
1e-8). The bf16 premerge cases bound the FP32 Transformers logit gap of each
generated token and the engine KL instead of requiring identical tokens.

## FP8 quantization

`--precision bf16 --quantization fp8` builds the large projections as FP8
(e4m3) GEMMs. No FP8 or NVFP4 checkpoint of xLSTM-7B exists, so the build
quantizes the original checkpoint; nothing quantized and no scale is stored.

- Quantized, in all 32 blocks: q, k, v and the output gate (one shared input
  scale), the mLSTM output projection, `proj_up_gate` and `proj_up` (one
  shared input scale) and `proj_down`. The embeddings, the input and forget
  gate projections, norms, the recurrence and the LM head stay as in bf16.
- Weights: one per-tensor scale per projection, `max(abs(weight)) / 448`,
  computed from the checkpoint during the build.
- Activations: one static per-tensor scale per projection input,
  `max(abs(input)) / 448`. The build first builds a bf16 engine of the same
  graph that also outputs the largest input of every projection, runs the
  family's calibration text (`calibration_text.txt`, 22 English, Spanish,
  German, code and SQL paragraphs written for this family, each from a zero
  state plus 16 greedy decode steps, then all of them as one sequence of about
  3,000 tokens), then builds the FP8 engine from those maxima. Calibration
  takes about one and a half minutes on top of the two engine builds.
- An input whose maximum is above 20 times the median of its kind stays in
  bf16. On xLSTM-7B this is only the `proj_down` input of the last block
  (maximum 1,062, median 8.9).

TensorRT 11.5.0.63, engine time of one token step, and quality on 32
WikiText-2 test passages (128 tokens each, teacher-forced) against FP32
Transformers (perplexity 15.69):

| GPU | Build | Step | Plan | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|---|---|---|
| B200 | bf16 | 4.13 to 4.21 ms | 12.8 GiB | 1.7e-4 | 98.7% | 15.69 |
| B200 | FP8 | 3.24 to 3.40 ms (1.24x to 1.30x) | 6.8 GiB | 0.0066 | 95.4 to 95.6% | 15.77 to 15.80 |
| B300 | bf16 | 3.83 to 3.92 ms | 12.8 GiB | 1.7e-4 | 98.7% | 15.69 |
| B300 | FP8 | 3.04 to 3.09 ms (1.25x to 1.27x) | 6.8 GiB | 0.0067 | 95.6 to 95.9% | 15.76 to 15.79 |

No output was non-finite. The loss is spread over the four kinds of input:
keeping any one kind in bf16 lowers the KL only to 0.0044 to 0.0056. The
FP8 premerge cases bound the FP32 Transformers logit gap of each generated
token (2.0) and the engine KL (0.02; measured 0.0007 to 0.0059); with every
input scale x0.1 or x0.3 the KL is 1.2 to 17 and both cases fail.

NVFP4 (FP4 weights and inputs with FP8 block scales and a per-tensor global
scale, dynamic input quantization, the remaining inputs in FP8) was measured
and is not offered: it is at most 1.10x faster than FP8 and its KL is 5 to 7
times the FP8 KL.

| GPU | NVFP4 inputs | Step vs FP8 | Plan | Mean KL | Top-1 agreement |
|---|---|---|---|---|---|
| B200 | FFN input and `proj_down` | 1.02x | 5.1 GiB | 0.048 | 89.4% |
| B200 | FFN input | 1.10x | 5.7 GiB | 0.032 | 91.4% |
| B300 | FFN input and `proj_down` | 1.02x | 5.1 GiB | 0.047 | 89.0% |
| B300 | FFN input | 1.03x | 5.7 GiB | 0.034 | 90.7% |
