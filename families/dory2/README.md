# Dory2.0 (`dory2`)

Self-contained TensorRT-Model-Connect family for **Dory2.0** (`Dory2ForCausalLM`), a looped hybrid decoder combining **Gated DeltaProduct (GDP)** linear attention (`linear_num_householder = 3`), **NoPE grouped-query full attention**, and **squared-ReLU MLPs** across an input block, a weight-shared recurrent block, and an output block.

## Validated Checkpoint

- Repository: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`
- Pinned revision: `9707c00c3ead134b9aa301a8ee568b03607e25a3`
- Task: `text_continuation`
- Precision: `bf16` (single GPU, batch size 1)

## Architecture

To preserve weight sharing across recurrent loops without duplicating recurrent-block parameters and to support adaptive test-time loop depth (`num_loops` in `1..n_recurrent_loops`) at inference time, `model.py` compiles three strongly typed dual-profile TensorRT engines:

1. `input.plan`: token embedding + input block layers (`0..n_input_layers-1`), producing device-resident `input_h [T, hidden_size]`.
2. `recurrent.plan`: loop seam entry (`loop > 0`), shared recurrent block layers (`n_input_layers..n_input_layers+n_recurrent_layers-1`), `Dory2StateUpdate`, and loop seam exit. Precomputed loop-conditioning tables cover all valid `(num_loops, loop)` pairs; the C++ runtime binds per-loop GDP and KV cache buffers for each loop iteration.
3. `output.plan`: output block layers, final RMSNorm, and last-token LM head (`FP32` logits).

Each Gated DeltaProduct layer executes through a family-owned TVM-FFI BYOK CUDA kernel (`dory2.gdp_forward_v1`) supporting dynamic sequence lengths `1..max_prefill_chunk` with:

- Causal depthwise Conv1d + SiLU over `[v_0..v_{m-1}, k_0..k_{m-1}, q]`
- Register-resident single-token decode across all `m` Householder delta-rule updates
- Exact chunked WY prefill over the virtual `T * m` sequence
- Gated group RMSNorm (`rms_norm(x * silu(gate)) * weight`)

The native C++ runtime includes a zero-dependency Tekken ByteLevel BPE tokenizer using Unicode 16.0.0 character tables (`runtime/unicode_data.h`, covered by `UNICODE_LICENSE.txt`).

## Runtime Options (`text_continuation`)

- `max_new_tokens` (`int64`, default `32`): maximum generated tokens
- `num_loops` (`int64`, default `n_recurrent_loops` = `4`): recurrent loop depth in `[1, n_recurrent_loops]`
- `temperature` (`float64`, default `1.0`): sampling temperature (`0.0` selects greedy)
- `top_k` (`int64`, default `1`), `top_p` (`float64`, default `1.0`), `min_p` (`float64`, default `0.0`), `seed` (`int64`, default `-1`)

## Build & Validate

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
  -o dory2-4b-bf16.bundle --max-sequence-length 512

build/trtmc run dory2-4b-bf16.bundle --runtime-root build \
  --prompt "January, February," --max-new-tokens 8 --temperature 0

PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/dory2/tests --e2e-model dory2 -q
```
