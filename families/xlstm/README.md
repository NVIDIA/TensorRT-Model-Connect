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
