# Pegasus

The [google/pegasus-xsum](https://huggingface.co/google/pegasus-xsum) checkpoint provides
`text_generation` (one-sentence summaries) with the TensorRT backend: a source encoder engine and a
one-token cached decoder engine, greedy decoding at batch one. The source capacity defaults to 128
tokens (`--max-sequence-length`, up to the 512 positions of the checkpoint).

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engines (TF32 off). In fp16
the projections (including the vocabulary projection), attention and ReLU run in fp16; the
embedding sums, the residual stream, the layer norms and every engine input and output (source
mask, encoder output, decoder cache, logits) stay float32, so the runtime does not change. The
16-bit attention masks saturate at -3e4 instead of -1e9.

The outputs of the attention output projections and of fc2 reach about 2.0e4 in
Transformers fp32 on news articles. In fp16 builds their weights and biases are stored divided by 8
(a power of two, so only the exponent changes) and the float32 residual update is multiplied back
by 8, which keeps them far below the fp16 limit of 65504.

TensorRT 11.5, 128 source positions, a news article truncated to 128 tokens. Engine time on
device buffers (encoder, and a greedy request of 32 target tokens), and the native runtime
request (`trtmc run`, 20 target tokens, median of 7 runs; the runtime copies the float32 decoder
cache between host and device at every step, which sets most of its time):

| GPU | Encoder fp32 / fp16 | Engine request fp32 / fp16 | Runtime request fp32 / fp16 |
|---|---|---|---|
| B200 | 2.78 / 0.51 ms | 46.1 / 30.7 ms (1.50x) | 165.1 / 156.0 ms (1.06x) |
| B300 | 2.98 / 0.47 ms | 42.1 / 26.6 ms (1.58x) | 233.2 / 222.1 ms (1.05x) |

At 512 source positions the engine request is 72.7 / 38.7 ms (1.88x, B200). The bundle shrinks
from 2.68 GB to 1.35 GB (B200) / 1.54 GB (B300).

Quality on 64 CNN / DailyMail test articles (128 source tokens), fp16 engines against the
Transformers fp32 model (TF32 off), teacher-forced on the reference highlights (up to 64 tokens),
no non-finite output (two builds per GPU):

| Check | B200 | B300 |
|---|---|---|
| Next-token KL, mean / max | 1.4e-5 - 1.6e-5 / 3e-4 - 5e-4 | 1.6e-5 - 4.1e-5 / 7e-4 - 8e-4 |
| Top-1 agreement | 99.7% - 99.9% | 99.7% - 99.8% |
| Greedy 32-token outputs equal to fp32 | 61 - 62 of 64 | 59 - 62 of 64 |

Every greedy output that differs leaves the fp32 path at a near tie (fp32 gap between the two best
logits at most 0.026). At 512 source positions (32 articles, B200): KL 1.5e-5 mean, top-1 99.7%,
32 of 32 greedy outputs equal. The encoder output of single source tokens can move further: the
worst token of the 64 articles has cosine 0.47 to 0.997 against fp32, depending on the build (the
error grows over the last encoder layers; fp32 attention scores and softmax did not change it).
The decoder numbers above include it.
The fp16 E2E case checks the same exact greedy tokens as the fp32 case against the fp32
Transformers reference.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of this model exists on Hugging Face, so FP8 W8A8 self-quantization of
the encoder and decoder projections was measured on top of the fp16 build with TensorRT 11.5. It
is not shipped: no projection set that stays finite is faster than fp16 or close to it in quality,
and FP8 in the decoder gives non-finite logits with fp16 Dequantize.

Recipe (dense-model guideline, no official config exists): per-tensor weight scale
`max(abs(weight)) / 448`, static per-tensor input scale `max(abs(input)) / 448` over 256
CNN / DailyMail training articles run teacher-forced through Transformers fp32 (the max calibration
statistic of ModelOpt `FP8_DEFAULT_CFG`), fp16 Dequantize unless noted; layer norms, residual
stream, attention core and vocabulary projection unchanged. In the attention output projections
and fc2 the fp16 divisor 8 is folded into the weight dequantize scale. The q/k/v input scale of
encoder layer 0 is 22x the median of its kind (an outlier). Same harness as the precision table
above (64 test articles, 128 source tokens, 64 target tokens teacher-forced, 32-token greedy
requests timed on device buffers), B200 / B300:

| Projections in FP8 | Request ms | KL mean / max | Top-1 | Greedy outputs equal to fp32 (of 64) |
|---|---|---|---|---|
| none (fp16) | 30.7 / 26.6 | 1.6e-5 / 3e-4, 1.6e-5 / 8e-4 | 99.9% / 99.8% | 62 / 62 |
| all | 30.9 / 28.6 | non-finite | - | - |
| all but the attention output projections | 31.2 / 27.5 | non-finite | - | - |
| same, without encoder layer 0 q/k/v | 31.0 / 32.5 | non-finite | - | - |
| decoder q/k/v, fc1, fc2 | 30.7 / 27.0 | 1.3e-2 / 0.34 (B200), non-finite (B300) | 94.8% / - | 30 / - |
| decoder q/k/v, fc1, fc2, fp32 Dequantize | 40.1 / 53.5 | 1.3e-2 / 0.44 | 96.1% / 95.5% | 31 / 27 |
| fc1 and fc2 | 31.3 / 27.5 | 3.9e-3 / 0.27 (B200), non-finite (B300) | 97.5% / - | 36 / - |
| encoder q/k/v, fc1, fc2 | 30.7 / 26.1 | 2.3e-3 / 0.11, 2.4e-3 / 0.14 | 98.2% / 98.1% | 33 / 37 |
| decoder cross-attention k/v | 30.3 / 26.9 | 1.1e-3 / 0.06, 1.1e-3 / 0.05 | 98.6% / 98.5% | 48 / 48 |
| all but the attention output projections, fp32 Dequantize | 40.3 / 52.3 | 1.4 / 13 | 52% / 51% | 0 / 0 |

No finite set is more than 2% faster than fp16 (0.50x to 1.02x): a 32-token request is 32 decoder steps of
about 1 ms each at batch one, and FP8 shortens only the GEMMs. The non-finite logits come from FP8
GEMMs with fp16 output in the decoder (a known TensorRT 11.5 limit). fp32 Dequantize is finite in
the decoder but 1.3x to 2x slower, and in the encoder it gives wrong outputs (a known TensorRT 11.5
problem of fp32 Dequantize inside an fp16 graph). Every other finite set raises the next-token KL
against fp32 from 1.4e-5 - 4.1e-5 (fp16) to 1.1e-3 - 1.3e-2 and changes 25% to 58% of the greedy
outputs. With every projection in FP8 the plans shrink from 575 to 385 MiB (encoder) and from 705 to 453
MiB (decoder, B200; B300 892 to 639 MiB). NVFP4 was not measured: FP8 already fails the quality bar and gives no speed.
