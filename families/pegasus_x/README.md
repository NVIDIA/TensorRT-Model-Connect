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
