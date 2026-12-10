# GLM-4 MoE

The `glm4_moe` family runs `Glm4MoeForCausalLM` checkpoints through the
`text_continuation` Task. The initial checkpoint is
[zai-org/GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air).
It uses native BF16 weights on one GPU with one sequence per request,
host-side token embedding lookup (`embed_tokens.bin`), per-layer TensorRT
engines (`layer.<n>.plan`) with in-place fixed-capacity KV caches, and a
final norm and LM-head engine (`head.plan`). Multi-token prediction (MTP)
layers outside the causal-LM path are ignored during build.

The Task accepts a raw text prefix or token IDs. For chat prompts, apply the
checkpoint's chat template before calling the Task. Set the build's
`max_sequence_length` to cover prompt plus generation length (the manifest
uses 2,048 tokens). Sampling follows the shared sampling guide over the full
model vocabulary: `temperature <= 0`, `top_p <= 0`, or default sampling
parameters (`top_k=1`, `top_p=1`, `min_p=0`) select greedy decoding; when
`top_k <= 1` and `0 < top_p < 1` (or `min_p > 0`), nucleus/min-p filtering uses
the full model vocabulary.

TensorRT engine plan sections inside a bundle are executable artifacts; load
only locally built or trusted bundles through the CLI and C/C++ SDK. See
`families/glm4_moe/NOTICE` for third-party notices.

The pinned E2E cases compare greedy token IDs and decoded text against the
BF16 Transformers reference through both the CLI and the C/C++ SDK. Run them
with the `glm4_moe` runtime plugin and the pinned checkpoint in the local
Hugging Face cache:

```sh
pytest families/glm4_moe/tests/test_e2e.py \
  --e2e-testcase glm-4.5-air-english,glm-4.5-air-chinese
```
