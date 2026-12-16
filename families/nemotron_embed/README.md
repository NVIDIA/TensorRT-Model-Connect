# Nemotron embedding input admission

Install the ICU runtime libraries that match the wheel build before loading
this family. The Ubuntu 24.04 build uses the `libicu74` package and the family
plugin links `libicuuc.so.74` and `libicui18n.so.74` for Unicode tokenization.

The native `text_to_embedding` task accepts one nonempty UTF-8 input with a
default, query, or document role. It adds the checkpoint's role prefix, tokenizes
the resulting text, and rejects token counts outside the built sequence profile.
The engine's sequence length limits inference tokens, not the original text size
or the cost of Unicode normalization and tokenization.

Applications exposing this SDK task to untrusted clients must enforce a raw
UTF-8 byte limit and a preprocessing-work budget before copying requests or
invoking the SDK. Choose these admission limits for the application's memory,
latency, and concurrency requirements. The native task has no configurable
request-byte budget and does not provide request cancellation during tokenization.
The public SDK serializes execution on a model handle, so expensive preprocessing
can delay other requests sharing that handle. Host admission control is required
even when a request will eventually exceed the token profile.

## Precision

The default build precision is bf16, the type stored in the checkpoint;
`--precision fp32` remains available. Linears, attention and the residual
stream run in the build precision; RMSNorm statistics, SiLU, mean pooling and
the L2 normalization run in float32, and the returned embedding is float32.
fp16 is rejected because its accuracy changed between two builds of the same
graph.

At a 256-token profile with one sequence, a full request (input copy, engine,
output copy) takes 1.48 ms (B200) and 1.37 ms (B300) in bf16, versus 11.2 ms
and 10.5 ms in fp32, with TensorRT 11.4. Against the float32 PyTorch
reference on 192 held-out WikiText queries and documents, bf16 embeddings have
cosine >= 0.99992 and the same top-1 retrieval result for every query.

## FP8 quantization

`--precision bf16 --quantization fp8` builds an FP8 (W8A8) engine from the
original BF16 checkpoint; FP8 weights are never stored. The default stays
`none`; other quantization values and FP8 with `--precision fp32` are refused,
and so is a checkpoint that is already quantized.

```
trtmc build nvidia/Nemotron-3.5-Embed-1B-BF16 -o nemotron-embed-fp8.bundle \
    --revision e24ca1e346bcc53572bd7bdc02b3e8ebf66c197c \
    --task text_to_embedding --precision bf16 --quantization fp8
```

| Part | Format |
|---|---|
| Fused q/k/v, fused gate/up and down GEMMs (41 of 48) | FP8 weight (`amax / 448` per output channel, computed at build time) and static per-tensor FP8 input scale (`fp8_activation_scales.json`) |
| Down projection of layer 2 | BF16: its input scale is about 35 times the median of the other layers (massive activation) |
| q/k/v of layers 1, 2, 3, 13 and 15, gate/up of layer 15 | BF16: the 6 GEMMs whose FP8 error moves the embeddings most |
| Attention output projections | BF16: an FP8 Quantize right after the fused attention does not build on TensorRT 11.4 |
| Embedding, norms, attention, SiLU, pooling, L2 normalization | as in the bf16 engine |

The input scales were calibrated once with `calibrate_fp8_scales.py`
(ModelOpt `FP8_DEFAULT_CFG`, max calibration) on `cnn_dailymail` 3.0.0 train
text: 256 articles with the document prompt and their highlights with the
query prompt, up to 512 tokens, and 8 sequences of 4096 and 2 of 16384 tokens.
The same tool ranks the FP8 GEMMs on 128 other articles and highlights by how
much the embeddings move against the float32 model, and keeps the top 6 in
BF16. Only Nemotron 3.5 Embed 1B
(`nemotron_embed-h2048-l16-i6144-kv8-v131072`) is calibrated; another model
config raises and names the tool.

Full request (input copy, engine, output copy), batch 1, TensorRT 11.4,
median of 9 interleaved rounds (ms):

| Profile | B200 bf16 | B200 FP8 | B300 bf16 | B300 FP8 |
|---|---|---|---|---|
| 256 tokens | 1.46 | 1.29 (1.13x) | 1.37 | 1.20 (1.14x) |
| 16384 tokens | 98.4 | 90.6 (1.09x) | 102.5 | 97.1 (1.06x) |

The plan shrinks from 2178 MB to 1530 MB. TensorRT 11.1 gives the same
speedups at 256 tokens.

Quality against the float32 PyTorch model (B200 and B300 give the same values;
the short inputs were measured on B200 only):

| Data | Measure | bf16 | FP8 |
|---|---|---|---|
| 96 WikiText-2 test paragraphs and their first sentences | cosine mean / min | 0.99998 / 0.99993 | 0.99944 / 0.99902 |
| same | top-1 retrieval equal to float32 | 100% | 100% |
| 194 short inputs (first 6 words of each paragraph, first 4 words with the query prompt, 2 manifest texts) | cosine mean / min | 0.99990 / 0.99950 | 0.99752 / 0.99119 |
| SciFact (BEIR, 300 test queries, 5183 documents, 256 tokens) | nDCG@10 (float32: 0.7385) | 0.7385 | 0.7381 |
| WikiText-2 at the 16384-token profile (3 inputs of 16384 tokens, 1 of 5461) | cosine min | 0.99999 | 0.99934 |

Short inputs lose the most: their mean pooling averages the FP8 error over
only a few tokens. This loss is small for retrieval: top-1 retrieval and
SciFact nDCG@10 do not change. With every GEMM but the massive activation in FP8 the
engine is 2% faster at 256 tokens, but the error is 1.5 times larger on the
paragraphs (cosine min 0.99842) and much larger on short inputs (cosine min
0.96882); keeping more GEMMs in BF16 helps little (12 more: short-input
cosine min 0.99084) and costs up to 8% of the speed. No non-finite
value or wrong norm on stress inputs (1 token, repeated words, digits, emoji,
CJK, special-token text, whitespace, random token IDs) and the manifest inputs.
