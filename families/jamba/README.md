# Jamba

The `ai21labs/Jamba-tiny-dev` profile exposes `text_continuation` v1.0 through the public C11 and C++17 Task SDKs. Rebuild older `text_generation` bundles to use this Task. The CLI command remains `trtmc run`.

Supply one raw UTF-8 prefix or a sequence of token IDs to get greedy continuation tokens and their decoded text. A raw prefix can contain up to 256 KiB (262,144 bytes) before tokenization, matching the default HTTP prompt limit. Each request starts with fresh attention and Mamba state. The default output budget is the smaller of 16 tokens and the sequence capacity minus one slot for the prefix or fallback BOS. A continuation bundle requires at least two sequence slots. The input and requested output must fit the bundle's sequence capacity (128 tokens for the tested FP32 profile). The checkpoint supplies the default EOS token, which can be overridden with `eos_token_id`.

For deterministic completions, `top_k=1` uses argmax. The family accepts the default temperature of 1 and the serving convention of 0. The seed accepts the legacy signed 32-bit range, defaulting to -1. Greedy decoding chooses the same token for every seed.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family.

- The only supported checkpoint, `ai21labs/Jamba-tiny-dev`, is a development
  model: its model card says it is for development, debugging and unit tests
  and should not be expected to generate high-quality text. A quality
  comparison of a quantized build on it would not say much about real Jamba
  checkpoints.
- The family loads one `model.safetensors` file and an untied `lm_head`. The
  real Jamba checkpoints are not in that form: Jamba v0.1 and Jamba 1.5 / 1.6
  Mini (52B weights) are sharded and would be about 206 GB in fp32 (the only
  precision of this family), and Jamba Reasoning 3B is sharded and ties the
  head to the embedding.
- Jamba-tiny-dev has 319M weights: 201M in the experts (8 MoE layers with
  8 experts, 2 active per token), 25M in the 8 dense MLPs, 24M in the 14 Mamba
  layers, 1.3M in the 2 attention layers, and 34M each in the embedding and the
  head. One decode step reads about 134M weights (about 0.54 GB in fp32, about
  0.07 ms at about 8 TB/s). The engine builds one-token GEMMs of width 512
  and 2048, and the expert weights are gathered per token, so most of the step
  is small kernels, the gathers and the Mamba recurrence, not weight reads.
- The FP8 recipes in this repository run on an fp16 or bf16 graph; this
  family builds fp32 only, so a 16-bit build would come first.
- NVFP4: same reasons; the gathered expert weights would also need a 4-bit
  gather path.
