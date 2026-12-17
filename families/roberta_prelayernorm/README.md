# RoBERTa PreLayerNorm masked-language modeling

This family owns `andreasmadsen/efficient_mlm_m0.40` through the
`masked_text_to_token_scores` Task. It builds the pre-norm attention and MLP
blocks, the final encoder LayerNorm, and the complete masked-language-model
head. It returns vocabulary logits at every `<mask>` position in input order.

The initial path uses TensorRT, FP32, one sequence, and one GPU. The sequence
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
positions with the upstream Transformers reference. Native tests cover
framing, attention-mask padding, selected-row ordering, repeated requests,
and rejection before engine execution.
