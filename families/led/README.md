# LED

`allenai/led-base-16384` uses the `conditional_text_generation` v1.0 Task. Rebuild older
`text_generation` bundles. The C11 and header-only C++17 clients accept a UTF-8
document or its already-tokenized source IDs, including source special tokens.
Only target tokens are returned. The encoder gives global attention to the
first source token and uses its local attention windows for the others.

The qualified batch-one profile (fp16 by default, or fp32) uses 1024 source positions. Source and
decoder capacities are enforced independently. Raw UTF-8 input is limited to
128 bytes per source position before tokenization (131,072 bytes for the
1024-position profile). This includes whitespace around special tokens. The
encoded input, including source special tokens, must fit the source positions.
Prepared IDs use the same position limit. The Task advertises the smaller of
16 and the decoder capacity as its default generation budget. The family
accepts an EOS override and an optional forced first target token. Each call
starts fresh encoder and decoder state. Greedy decoding is deterministic.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engines (TF32 off). In fp16
the projections (including the vocabulary projection), attention and GELU run in fp16; the
embedding sums, the residual stream, the layer norms, the logits and every engine input and output
(encoder memory, masks, decoder cache) stay float32, so the runtime does not change. The 16-bit
attention masks saturate at -3e4 instead of -1e9.

TensorRT 11.5, 1024 source positions, an article of 694 tokens, engine time of the encoder and of
a greedy request of 64 target tokens (median of 7 rounds):

| GPU | fp32 encoder | fp16 encoder | fp32 request | fp16 request | Request speedup |
|---|---|---|---|---|---|
| B200 | 3.45 ms | 0.56 ms | 56.6 ms | 31.6 ms | 1.79x |
| B300 | 3.33 ms | 0.56 ms | 53.9 ms | 30.9 ms | 1.75x |

The encoder plan shrinks from 403 to 204 MiB and the decoder plan from 368 to 258 MiB. Quality on
48 CNN / DailyMail test articles (up to 1024 tokens), fp16 engines against the Transformers fp32
model (TF32 off), B200 / B300, no non-finite output:

| Check | fp16 |
|---|---|
| Teacher-forced next-token KL on the reference highlights (2160 steps), mean / max | 4e-5 / 1e-3 |
| Teacher-forced top-1 agreement | 99.5% |
| Greedy 64-token outputs equal to fp32 | 48 of 48 |
| Encoder memory cosine, worst token | 0.99998 |

The fp16 E2E case checks the same greedy tokens as the fp32 case against the fp32 Transformers
reference.
