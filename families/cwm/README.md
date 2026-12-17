# CWM

The family implements the `text_continuation` SDK Task for CwmForCausalLM.
The initial profile accepts token IDs and returns greedy token IDs on a single
GPU. It loads BF16 checkpoint weights and evaluates the model in FP32 with
TensorRT. The profile supports batch size one and up to 512 context tokens.
It recomputes the prefix at each step and uses the checkpoint's full and sliding
attention schedule. Callers can use the checkpoint tokenizer before and after
the SDK call.

The family tests build a reduced CWM checkpoint and compare the native C++ SDK
with the Transformers implementation. The pinned `cwm-32b-greedy` case uses
the published checkpoint and requires approved Hugging Face access and
sufficient host memory for the FP32 reference. It runs on explicit selection.

- [Meta CWM checkpoint](https://huggingface.co/facebook/cwm)
- [Transformers CWM implementation](https://huggingface.co/docs/transformers/v5.3.0/en/model_doc/cwm)
