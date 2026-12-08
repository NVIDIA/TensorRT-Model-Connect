# Reformer (`ReformerModelWithLMHead`)

Single-GPU FP32 `text_continuation` family for Hugging Face Reformer causal language models
such as [`google/reformer-enwik8`](https://huggingface.co/google/reformer-enwik8).

## Architecture and Scope

- **Backbone**: two-stream reversible residual layers (`Y_1 = X_1 + Attn(X_2)`,
  `Y_2 = X_2 + FFN(Y_1)`) with `ReLU` feed-forward blocks, 2D axial or standard positional
  embeddings, final `2 * hidden_size` LayerNorm, and biasless LM head.
- **Attention**:
  - `local` layers: causal sliding-chunk attention over
    `[max(0, (q // local_attn_chunk_length - local_num_chunks_before) * local_attn_chunk_length), q]`
    with `K / sqrt(head_dim)` scaling.
  - `lsh` layers: exact shared-QK causal attention with length-and-dim key normalization
    (`eps=1e-6`) and diagonal self-mask `-1e5`, matching `transformers` `ReformerModelWithLMHead`
    for sequences up to `lsh_attn_chunk_length` (256 for `google/reformer-enwik8`).
- **Codec**: character/byte-level encoding (`token_id = byte + 2` for UTF-8 bytes `0..255`,
  `pad_token_id = 0`, `eos_token_id = 2`) with valid UTF-8 decoding.
- **Precision**: FP32 (`--precision fp32`), TF32 disabled, fixed-capacity single-sequence KV cache.
