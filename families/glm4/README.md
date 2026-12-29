# GLM4

The `glm4` family runs the dense `Glm4ForCausalLM` decoder through the
`text_continuation` Task. The initial checkpoint is
[zai-org/GLM-Z1-32B-0414](https://huggingface.co/zai-org/GLM-Z1-32B-0414).
It uses BF16 weights on one GPU, with one sequence per request, a fixed-capacity
KV cache, and a TensorRT plan that shares weights between chunked prefill and
single-token decode.

The Task accepts a raw text prefix or token IDs. For conversation, format
the prefix with the checkpoint's chat template before calling the Task.
Set the build's maximum sequence length to the combined prompt and generation
budget you need. The manifest tests use a 2,048-token budget.

The pinned E2E cases validate greedy continuation against the BF16 Transformers
checkpoint: `glm-z1-32b-0414-chinese` enforces exact greedy token-ID and text
parity, while `glm-z1-32b-0414-english` uses a teacher-forced near-tie oracle
(every generated token must be within 0.25 logit — two BF16 ULPs at logit ~20 —
of the BF16 Transformers reference maximum over the tokenizer vocabulary, and
native text must exactly match the official tokenizer's decode of the native
token IDs). Run the cases with the GLM4 runtime plugin and the pinned
checkpoint available in the local Hugging Face cache.

```sh
pytest families/glm4/tests/test_e2e.py \
  --e2e-testcase glm-z1-32b-0414-english,glm-z1-32b-0414-chinese
```
