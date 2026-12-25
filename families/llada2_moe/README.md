# LLaDA2 MoE

Builds `inclusionAI/LLaDA2.1-mini` as a family-owned TensorRT block diffusion
language model. The family owns partial rotary attention, query/key RMS norms,
the first dense feed-forward layer, grouped sigmoid routing with expert bias,
eight selected experts and one shared expert, and editable block decoding.
One decoder engine reuses activation storage across twenty layers. Separate
embedding and head engines complete the pipeline. TensorRT executes all learned
math, routing, expert products, normalization, logits, and confidence computation.

The public C11 and C++17 `text_continuation` v1.0 Task accepts raw UTF-8 text or pretokenized prefixes and returns the generated suffix with the original inclusive EOS. Select `use_chat_template` to apply the checkpoint’s published single-turn chat to raw text, including an optional system prompt. Token-ID callers supply the complete framed prefix. The continuation Task rejects the reserved diffusion mask in a prefix. Set `generation_mode` to `quality` or `speed` and `threshold` to override the native confidence cutoff. Previously exported `text_generation` bundles remain loadable.

The profile accepts 1–32 prompt tokens and generates 1–128 tokens in eight-token
blocks within a 160-token prefix. Greedy decoding uses the published quality
settings (confidence 0.7, editing 0.5) or speed settings (0.5, 0), with at most
sixteen post-resolution editing steps. A request-level confidence threshold can
be supplied explicitly. Generation preserves the original forward path's
four-dimensional block bias values, prompt protection, transfer policy,
post-editing termination, and inclusive EOS output. The native request stops
with an explicit error if a block cannot converge within 1024 iterations.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o llada2.bundle \
  --family llada2_moe --task text_continuation --precision bf16 \
  --max-sequence-length 160
trtmc run llada2.bundle --prompt Hello --max-new-tokens 8 --temperature 0 \
  --generation-mode quality --block-length 8 --threshold 0.7 \
  --use-chat-template false
pytest families/llada2_moe/tests --e2e-model llada2_moe
```

## Precision

The default `bf16` build runs the attention, dense, expert and shared-expert
projections as BF16 GEMMs with FP32 results. The router, the language-model head,
the residual stream, normalization, attention softmax and confidence stay FP32.
`--precision fp32` keeps every product in FP32. Both builds run the routed
experts as dense GEMMs over all 256 experts and mix them with the routing weights
(zero for unselected experts). At the 160-token profile this reads each expert
weight once per pass, instead of gathering one weight copy per token and selected
expert.

Decoder forward pass (twenty layers), TensorRT 11.5, ms:

| GPU | Rows | FP32 (old gathered experts) | BF16 | Speedup |
|---|---:|---:|---:|---:|
| B200 | 16 | 38.8 | 8.0 | 4.9x |
| B200 | 160 | 332 | 18.1 | 18.4x |
| B300 | 16 | 39.7 | 7.6 | 5.2x |
| B300 | 160 | 320 | 16.8 | 19.0x |

The decoder plan drops from 58.2 GiB to 29.1 GiB. Against the FP32 build on
masked positions, BF16 has mean KL 0.0068 to 0.0072 and 95.8 to 97.0% top-1
agreement. The public E2E prompts produce the same token IDs as the FP32 reference
for both precisions.

The published single-user chat template is available with `--use-chat-template
true`; it uses the checkpoint's literal `detailed thinking off` instruction.
Prompt capacity includes template and optional system text. The native byte BPE
preserves NFC normalization, special tokens, and byte decoding. Greedy output
is independent of the seed. Stochastic sampling, KV caching, quantization,
sharding, tools, and conversation history are outside this profile.

The manifest pins the checkpoint and reference Transformers version. Tests use
the original reviewed `configuration_llada2_moe.py` and
`modeling_llada2_moe.py` from that checkpoint. Provide their snapshot directory
through `TRTMC_LLADA2_REFERENCE_DIR` when the local weight directory excludes
source files. Raw small-model checks compare dynamic attention, dense and expert
layers, router logits and weights, exact expert selections, logits, confidence,
and token choices. Full-checkpoint tests require exact public Task and CLI token
IDs and text, frontend parity, repeated requests, and invalid-request recovery.
Native compilation requires ICU. BF16 parameters occupy about 32 GB of device memory
(FP32 about 65 GB); bundle construction also needs space for staged sections and
the final bundle.
