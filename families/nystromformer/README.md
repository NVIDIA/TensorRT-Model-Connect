# Nyströmformer

This family builds [uw-madison/nystromformer-512](https://huggingface.co/uw-madison/nystromformer-512)
for the `masked_text_to_token_scores` Task on TensorRT. It builds one sequence on one
device, in fp16 by default (`--precision fp32` builds the FP32 engine).

```sh
trtmc build uw-madison/nystromformer-512 -o nystromformer.bundle
trtmc encode nystromformer.bundle --task masked_text_to_token_scores \
  --text 'The capital of France is [MASK].'
```

Text requests use the checkpoint's ALBERT tokenizer. Pre-tokenized requests
provide the complete sequence. The task returns one vocabulary-logit row per
`[MASK]`, or all positions when there are no masks. The checkpoint's position
table allows 510 sequence positions plus its two reserved table rows.

The checkpoint uses full attention and a depthwise convolution on the values.
The engine runs each input at its actual length so the convolution sees the
same sequence boundary as the Transformers reference.

## Precision

In fp16 the weights, embeddings, residual stream, attention, value convolution
and GEMMs are float16; every layer norm takes its statistics in float32, and the
logits leave the engine as float32, so the runtime and the bundle format are the
same for both precisions. The hidden states stay below 13 on WikiText-2 text (fp16
limit 65504).

TensorRT 11.5.0.63, engine GPU time per call (median), one sequence:

| Sequence | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 64 tokens | 1.77 ms | 0.69 ms | 1.63 ms | 0.65 ms |
| 510 tokens | 4.69 ms | 1.12 ms | 4.61 ms | 1.00 ms |

The plan shrinks from 506 to 210 MiB. Against the FP32 Transformers model on
held-out WikiText-2 test passages with 15% of the tokens masked (1107 masks at
up to 64 tokens, 1185 masks at up to 510 tokens), the fp16 engine ranks the same
top token at 99.7% to 99.9% of the masks, the mean KL is at most 2e-5, the largest
logit difference is 0.09, and the masked-token accuracy stays within 0.2 points of
FP32 (45.0% and 55.5%). No output was non-finite.
