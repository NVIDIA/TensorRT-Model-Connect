# RoBERTa PreLayerNorm masked-language modeling

This family owns `andreasmadsen/efficient_mlm_m0.40` through the
`masked_text_to_token_scores` Task. It builds the pre-norm attention and MLP
blocks, the final encoder LayerNorm, and the complete masked-language-model
head. It returns vocabulary logits at every `<mask>` position in input order.

The engine is built for one sequence on one GPU with TensorRT, in fp16 by default
(`--precision fp32` builds the FP32 engine). The sequence
profile includes the beginning and ending tokens and defaults to 64 tokens;
`max_sequence_length` can select a larger profile within the checkpoint's
position-table capacity. Inputs over that profile, inputs without masks, and
caller-supplied padding IDs are rejected before inference. Token-ID requests
include their own special-token framing. Text requests use the checkpoint's
byte-level BPE tokenizer and add its beginning and ending tokens.

The runtime reports the checkpoint's `vocabulary_id` or the immutable Hub
snapshot identity as `repository@revision`. For a build from a local directory
outside the Hub cache, set `vocabulary_id` in `config.json` to the identifier
for that tokenizer. The original checkpoint requires PyTorch 2.10 or newer and
is read with `torch.load(weights_only=True)` on the CPU. A local
`model.safetensors` file is also accepted. Weights, tokenizer
assets, plans, and validation outputs are supplied or generated separately;
they are not included in the source tree.

## Precision

In fp16 the weights, embeddings, residual stream, attention and GEMMs are float16;
every layer norm takes its statistics in float32, and the logits leave the engine
as float32, so the runtime and the bundle format are the same for both precisions.
The residual stream reaches about 9.4e3 on WikiText-2 text (fp16 limit 65504).

TensorRT 11.5.0.63, engine GPU time per call (median), batch 1:

| Profile | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 64 tokens (default) | 3.62 ms | 0.71 ms | 3.47 ms | 0.77 ms |
| 512 tokens | 10.81 ms | 1.25 ms | 9.59 ms | 1.39 ms |

The plan shrinks from 1552 to 780 MiB. Against the FP32 Transformers model on
held-out WikiText-2 test passages with 15% of the tokens masked (1107 masks at 64
tokens, 1185 masks at 512 tokens), the fp16 engine ranks the same top token at
99.2% to 99.7% of the masks, the mean KL is at most 6e-5, the largest logit
difference is 0.10, and the masked-token accuracy stays 47.0% (64 tokens) and
22.8% (512 tokens), the same as FP32. No output was non-finite.

## Build and test

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_roberta_prelayernorm`, and
`test_roberta_prelayernorm_runtime` from the repository root. With the pinned
checkpoint cached and the native targets available:

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/path/to/build/trtmc \
TRTMC_RUNTIME_ROOT=/path/to/build \
python3 -m pytest families/roberta_prelayernorm/tests \
  --e2e-model roberta_prelayernorm -q
```

The E2E cases compare every vocabulary logit at one and multiple masked
positions with the upstream Transformers reference, for the FP32 and the fp16
bundle. Native tests cover
framing, attention-mask padding, selected-row ordering, repeated requests,
and rejection before engine execution.
