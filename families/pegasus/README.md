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
