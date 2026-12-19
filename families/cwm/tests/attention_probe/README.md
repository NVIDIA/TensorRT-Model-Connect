# CWM attention bring-up

The fixed-shape FP32 attention graph implements CWM’s full and sliding-window
grouped-query attention. It takes projected query, key, and value tensors over a
contiguous active KV prefix, with an explicit starting position for the queries.

The initial verification covers prefill and an offset decode with synthetic
projected tensors. The family E2E tests also compare reduced-checkpoint
generation through the native SDK. The published checkpoint requires access
approval.

Architecture references

- [Meta CWM model card](https://huggingface.co/facebook/cwm#model-architecture-and-training)
- [Transformers CWM configuration](https://github.com/huggingface/transformers/blob/main/src/transformers/models/cwm/configuration_cwm.py)
