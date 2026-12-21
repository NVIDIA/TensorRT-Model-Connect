# Decision Transformer

Owns `DecisionTransformerModel` checkpoints and the stateless
`trajectory_to_control_predictions` Task. The initial qualified checkpoint is
`edbeeching/decision-transformer-gym-hopper-medium` at
`8224ec324200b150f10287b8c8c525224e62f319` with FP32 TensorRT execution.

The caller supplies aligned `[time,11]` states, `[time,3]` actions,
`[time,1]` returns-to-go, episode timesteps, and an optional binary attention mask.
States and returns must already use the checkpoint's training normalization and
return scaling. This family does not infer normalization statistics or operate a
Gym environment. It predicts next states/returns from action tokens and actions
from state tokens, matching the upstream forward pass.

The default profile holds 20 trajectory rows (60 causal transformer tokens).
`max_sequence_length` selects the trajectory row capacity at build time.
Short inputs are left padded with zeros and a zero attention mask. Outputs keep
all original rows, including explicitly masked rows; they do not include the
internal padding. Timesteps must lie in `[0,1000)` for this checkpoint. Empty,
over-capacity, nonfinite, and fully masked requests are rejected.

The manifest validates 1, 7, and 20 rows, a timestep at 999, explicit masking and
all three output heads through the public C++ SDK against the pinned Transformers
implementation. This checks numerical inference, not policy reward in a rollout.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only.

- The checkpoint is a 6.6 MB `pytorch_model.bin` (about 1.6M fp32 weights):
  three GPT-2 layers of width 128 with one attention head and a 512-wide MLP,
  plus the state, action, return and timestep embeddings. Reading all weights
  takes well under a microsecond.
- The default profile runs 60 tokens (20 trajectory rows), so each GEMM is
  about 60 x 128 x 512. The engine call is bound by kernel launches, not by
  math or weight reads; FP8 would add Quantize kernels and save nothing.
- The outputs are continuous control values (next states, returns and
  actions) compared with Transformers at fixed tolerances; FP8 (E4M3) keeps
  3 mantissa bits and NVFP4 1 bit, a rounding error well above those
  tolerances, for no speed gain.
