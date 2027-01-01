# XLM

Native masked-token vocabulary logits for `FacebookAI/xlm-mlm-en-2048`
at revision `6eb6401a142611ae90f3d6bc606b97384f1c9961`, built in fp16 by default
(`--precision fp32` builds the FP32 engine).

The family implements the noncausal English encoder, learned absolute positions,
post-residual layer normalization, exact erf GELU, and the checkpoint's dense
vocabulary head. The task is `masked_text_to_token_scores`. Its output contains
one raw-logit row per mask token, ordered by sequence position, with columns in
checkpoint vocabulary-ID order. It applies no softmax.

Supply pretokenized IDs. The checkpoint's dictionary mask is `mask_index=5`;
its generation-helper `mask_token_id=0` does not select score rows. Every supplied
token participates in attention, including ID 2. Token types and multilingual
language embeddings are not used. Raw-text tokenization is not supported.
`vocab.json` is validated against the English checkpoint vocabulary size and
reserved IDs. The declared vocabulary identity is `FacebookAI/xlm-mlm-en-2048`.
Other XLM checkpoint geometries are rejected.

The default dynamic profile covers 1–64 tokens and can be increased at build
time through `max_sequence_length` up to the 512-position checkpoint capacity.
Inputs without a mask, invalid IDs, out-of-profile lengths, causal generation,
adaptive softmax, multilingual checkpoints, and quantizations other than FP8 on fp16 are
rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/xlm/tests --e2e-model xlm -q
```

Set `TRTMC_XLM_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares all vocabulary logits
at selected mask positions against Transformers across multiple sequence lengths
and verifies position mapping and invalid requests.

## Precision

In fp16 the embeddings, residual stream, attention and GEMMs are float16; every layer
norm takes its statistics in float32, and the logits leave the engine as float32, so the
runtime and the bundle format are the same for both precisions. The hidden states of the
FP32 Transformers model stay below 80 on WikiText-2 text (fp16 limit 65504).

TensorRT 11.5.0.63, engine GPU time per call (median), one sequence:

| Sequence | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 64 tokens (default profile) | 4.00 ms | 0.58 ms | 3.87 ms | 0.68 ms |
| 512 tokens | 20.3 ms | 1.48 ms | 19.7 ms | 2.26 ms |

The plan shrinks from 2782 to 1392 MiB. Against the FP32 Transformers model on held-out
WikiText-2 test passages with 15% of the tokens masked (1107 masks at up to 64 tokens, 1185
masks at up to 512 tokens), the fp16 engine ranks the same top token at 98.7% to 99.9% of
the masks, the mean KL is at most 2e-4, the largest logit difference is 0.51, and the
masked-token accuracy stays within 0.2 points of FP32 (59.3% and 52.1%). No output was
non-finite.

## Quantization

`--quantization fp8` (with the fp16 default) builds an FP8 engine; the default stays
`--quantization none`. No FP8 or NVFP4 checkpoint of this model exists, and no scale is
stored in the repository: every scale is computed from the checkpoint while the engine
is built. The FP8 build needs `sacremoses` (`requirements.txt`) for the checkpoint's
tokenizer.

- Quantized: the attention output projection and both feed-forward projections of all
  12 layers: FP8 e4m3 weights with one per-tensor scale (`amax / 448`) and static
  per-tensor input scales; the Dequantize writes fp16.
- Kept fp16: embeddings, the query, key and value projections (quantizing them raised the
  mean KL against FP32 from 0.011 to 0.018 at 64 tokens and gave no speed), attention,
  layer norms, GELU and the vocabulary head.
- Input scales: the build first compiles the fp16 engine with one extra output per
  quantized projection input (its largest magnitude) and runs it on the English passages
  of `calibration_text.py`, tokenized with the checkpoint's tokenizer: each passage alone,
  its first 14 tokens, the passages joined to the full profile length, and copies of all
  of these with every seventh token masked. Each scale is the largest magnitude over these
  runs divided by 448. This more than doubles the build time (B200 33 -> 75 s, B300 57 ->
  122 s at 64 tokens).

TensorRT 11.5.0.63, engine GPU time per call (median), one sequence:

| Sequence | B200 fp16 | B200 FP8 | B300 fp16 | B300 FP8 |
|---|---|---|---|---|
| 64 tokens (default profile) | 0.58 ms | 0.50 ms | 0.68 ms | 0.48 ms |
| 512 tokens | 1.48 ms | 1.28 ms | 2.26 ms | 1.23 ms |

The plan shrinks from 1392 to 962 MiB (36 FP8 GEMMs). Against the FP32 Transformers model
on the held-out WikiText-2 test passages of the Precision section, the FP8 engine ranks the
same top token at 91.8% to 95.9% of the masks, the mean KL is 0.012 to 0.017, the largest
logit difference is 9.5, and the masked-token accuracy stays within 0.5 points of FP32
(58.8% to 59.2% at up to 64 tokens, 52.2% to 52.4% at up to 512). No output was
non-finite.

NVFP4 is not offered (B200, same self-quantization with E2M1 weights, e4m3 block scales
and dynamic FP4 activations): with NVFP4 on the attention output projection alone the
mean KL was 0.019, 7 times the FP8 value of that projection, and the engine was slower
than fp16; with NVFP4 on both feed-forward projections TensorRT 11.5 returned wrong logits
(the FP32 top token at 2% of the masks at up to 64 tokens, KL 0.13 at up to 512 tokens),
and the 64-token engine was slower than FP8 (0.85 ms against 0.50 ms).
