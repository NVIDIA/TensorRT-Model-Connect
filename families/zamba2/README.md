# Zamba2 Family

Self-contained TensorRT-Model-Connect family for `Zamba2ForCausalLM` checkpoints
(`model_type="zamba2"`), serving the `text_continuation` (`trtmc::TextContinuation`)
Task in BF16 on a single GPU.

## Architecture Summary

- Hybrid Mamba-2 + shared-transformer decoder (`layers_block_type` of `"mamba"` and `"hybrid"`).
- Shared transformer blocks (`num_mem_blocks`) are instantiated once as TensorRT constants and
  reused across hybrid layers, paired with unshared per-layer MLP LoRA adapters and unshared
  output `linear` projections.
- Each hybrid attention block concatenates `[hidden_states, original_hidden_states]`, applies
  RMSNorm, RoPE (when `use_mem_rope=true`), scaled dot-product attention with scaling
  `(attention_head_dim / 2) ** -0.5`, and GEGLU MLP (`gelu`).
- Every layer executes a Mamba-2 mixer with causal depthwise `conv1d`, overflow-safe FP32
  softplus time-step discretization, chunked FP32 SSD scan, and gated group RMSNorm.
- Native C++ runtime implements `trtmc::internal::ITextContinuation`, in-place BF16 KV caches
  for hybrid attention layers, ping-pong BF16/FP32 Mamba-2 conv/SSM states, and a native
  SentencePiece-style BPE tokenizer matching `tokenizer.json`.

## Performance

The projections run as BF16 GEMMs (FP32 accumulation, BF16 output) and the
engine is built at TensorRT builder optimization level 3. Before, the graph
cast both inputs of every GEMM to FP32 and was built at level 1. The
language-model head keeps FP32 inputs. TensorRT 11.5, `max_sequence_length` 4096, same-job medians:

| GPU | Build | Decode step at position 64 | 64-token prefill chunk | Decode (tokens/s) | Plan |
|---|---|---:|---:|---:|---:|
| B200 | before | 12.18 ms | 24.15 ms | 82.1 | 19.1 GiB |
| B200 | this build | 10.87 ms | 17.09 ms | 91.1 | 16.3 GiB |
| B300 | before | 11.98 ms | 21.94 ms | 83.9 | 19.1 GiB |
| B300 | this build | 10.62 ms | 16.60 ms | 93.2 | 16.4 GiB |

Decode tokens/s is for a request with a 32-token prompt and 128 new tokens.
On 32 held-out WikiText-2 passages (256 tokens each) the KL divergence to
Transformers BF16 stays 0.0010 and the perplexity stays 4.03.
