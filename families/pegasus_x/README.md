# PEGASUS-X

The [google/pegasus-x-large](https://huggingface.co/google/pegasus-x-large)
checkpoint provides `conditional_text_generation` with the TensorRT backend.
It accepts source text or token IDs and generates a target using greedy
decoding (fp16 engines by default, or fp32). Every supplied token ID is attended, including PAD IDs. Token ID inputs
must include any desired source EOS framing. The runtime rejects source text over
256 KiB with `std::invalid_argument` before tokenization or EOS insertion.
After tokenization the runtime truncates token IDs to the configured source
capacity and preserves EOS at the end. Generation
returns token IDs including EOS when emitted and decoded text with special
tokens removed.

The family builds batch-one engines with independent source and target
capacities. Source capacity defaults to 1,024 tokens and may be set up to
16,384. The target limit is 256 new tokens. The encoder uses staggered local
blocks and global tokens. Encoder output and decoder self-attention caches stay on the GPU. The decoder
resets its cache at the start of each request. The checkpoint is a pretrained model, and its output quality varies
with the source.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engines (TF32 off). In fp16
the projections (including the vocabulary projection), attention and ReLU run in fp16; the
embedding sums, the residual stream, the layer norms and every engine input and output (source
mask, encoder output, decoder cache, logits) stay float32, so the runtime does not change. The
16-bit attention masks saturate at -3e4 instead of -1e9.

The outputs of the attention output projections and of fc2 reach about 5.2e4 in Transformers fp32
on CNN / DailyMail articles, close to the fp16 limit of 65504. In fp16 builds their weights and
biases are stored divided by 32 (a power of two, so only the exponent changes) and the float32
residual update is multiplied back by 32.

TensorRT 11.5, 1024 source positions, an article of 686 tokens, engine time of the encoder and of
a greedy request of 64 target tokens (median of 7 rounds):

| GPU | fp32 encoder | fp16 encoder | fp32 request | fp16 request | Request speedup |
|---|---|---|---|---|---|
| B200 | 16.3 ms | 3.22 ms | 172.3 ms | 74.7 ms | 2.31x |
| B300 | 15.8 ms | 3.11 ms | 164.4 ms | 67.8 ms | 2.43x |

The encoder plan shrinks from 1160 to 630-750 MiB and the decoder plan from 1400 to 700-890 MiB
(the size depends on the GPU). Quality on 48 CNN / DailyMail test articles (up to 1024 tokens),
fp16 engines against the Transformers fp32 model (TF32 off), no non-finite output:

| Check | B200 | B300 |
|---|---|---|
| Teacher-forced next-token KL on the reference highlights, mean / max | 1e-5 / 2e-4 | 4e-5 / 4e-4 |
| Teacher-forced top-1 agreement | 99.9% | 99.5% |
| Greedy 64-token outputs equal to fp32 | 45 of 48 | 44 of 48 |

Every greedy output that differs leaves the fp32 path at a near tie: the fp32 gap between the two
best logits at that step is at most 0.02. The fp16 E2E case checks the same greedy tokens as the
fp32 case against the fp32 Transformers reference.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of this model exists on Hugging Face, so FP8 W8A8 self-quantization
of the encoder and decoder projections was measured on top of the fp16 build with TensorRT 11.5.
It is not shipped: it is not faster than fp16, FP8 in the decoder gives non-finite logits, and
every finite projection set changes the outputs much more than fp16 does.

Recipe (dense-model guideline, no official config exists): per-tensor weight scale
`max(abs(weight)) / 448`, static per-tensor input scale `max(abs(input)) / 448` over 256
CNN / DailyMail training articles run teacher-forced through Transformers fp32 (the max
calibration statistic of ModelOpt `FP8_DEFAULT_CFG`; every scale is below 4x the median of its
kind, so no projection is an outlier), fp16 Dequantize unless noted; layer norms, residual stream, attention core and vocabulary
projection unchanged. Same harness as the precision table above (48 test articles), B200 / B300:

| Projections in FP8 | Encoder ms | Request ms | KL mean / max | Top-1 | Greedy outputs equal to fp32 |
|---|---|---|---|---|---|
| none (fp16) | 3.22 / 3.11 | 74.7 / 67.8 | 1e-5 / 2e-4, 4e-5 / 4e-4 | 99.9% / 99.5% | 45 / 44 of 48 |
| all | 3.11 / 2.99 | 71.7 / 70.2 | non-finite | - | - |
| all but the attention output projections | 3.06 / 2.93 | 74.5 / 67.2 | non-finite | - | - |
| encoder q/k/v, fc1, fc2 | 3.06 / 2.95 | 74.7 / 67.8 | 2.5e-3 / 0.19, 2.4e-3 / 0.12 | 97.6% / 98.1% | 41 / 42 of 48 |
| decoder q/k/v, fc1, fc2 | 3.21 / 3.10 | 74.1 / 67.4 | non-finite (B200), 4.7e-3 / 0.11 (B300) | - / 96.7% | - / 42 of 48 |
| decoder cross-attention k/v | 3.24 / 3.13 | 73.6 / 66.6 | 7.0e-4 / 0.022, 7.1e-4 / 0.022 | 98.4% / 98.3% | 44 / 42 of 48 |
| all but the attention output projections, fp32 Dequantize | 3.10 / 2.98 | 85.5 / 78.2 | 7.6e-3 / 0.28, 7.5e-3 / 0.17 | 96.0% / 95.5% | 36 / 40 of 48 |

A request is 0.96x to 1.04x of fp16 with fp16 Dequantize and 0.87x with fp32 Dequantize: the 64
decoder steps set the time (about 1 ms each, mostly launch-bound at batch one), and FP8 shortens
only the GEMMs. With fp16 Dequantize the FP8 GEMMs of the decoder overflow fp16 (a known TensorRT
11.5 limit of FP8 GEMMs with fp16 output); fp32 Dequantize stays finite but is slower. The encoder
in FP8 also moves the encoder output far from fp32 on some tokens (worst-token cosine below 0).
Plans shrink from about 630 to 390 MiB (encoder) and from about 700 to 450 MiB (decoder, B200).
