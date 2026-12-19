# Falcon-H1

This family builds Falcon-H1 hybrid decoders (Mamba-2 state space blocks and
rotary attention in every layer, with the MuP multipliers of the config) for
text generation, fp32 only. The manifest uses
`tiiuae/Falcon-H1-Tiny-90M-Instruct`. Configs with the gated Mamba
normalization (`mamba_rms_norm`, used by Falcon-H1 7B and 34B), sliding
windows or scaled rotary positions are refused.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 or bf16 graph, so such a build would come first.

- The manifest checkpoint has 91M weights; 16.8M of them are the tied token
  embedding and LM head (vocabulary 32768, width 512). The 24 layers have
  width 512, MLP width 768 and a Mamba width of 768. In fp32 all weights are
  about 365 MB, about 0.05 ms to read at about 8 TB/s, so even the decode
  step gains little from smaller weights.
- Each decode step runs many small kernels per layer (the Mamba-2 short
  convolution and state update, rotary attention over the cache, RMSNorm and
  the MuP multipliers); the GEMMs have width 512 and are a small part of the
  time.
- The larger Falcon-H1 checkpoints that would profit from FP8 (7B, 34B) use
  the gated Mamba normalization, which this family does not build. No
  official FP8 or NVFP4 checkpoint of Falcon-H1 Tiny exists.
- NVFP4: 4-bit weights could save at most the weight-read time, which is
  already about 50 microseconds.
