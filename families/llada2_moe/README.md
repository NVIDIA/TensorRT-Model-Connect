# LLaDA2 MoE

Builds `inclusionAI/LLaDA2.1-mini` as a family-owned FP32 TensorRT block diffusion
language model. The family owns partial rotary attention, query/key RMS norms,
the first dense feed-forward layer, grouped sigmoid routing with expert bias,
eight selected experts and one shared expert, and editable block decoding.
One decoder engine reuses activation storage across twenty layers. Separate
embedding and head engines complete the pipeline. TensorRT executes all learned
math, routing, expert gathers, normalization, logits, and confidence computation.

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
  --family llada2_moe --task text_continuation --precision fp32 \
  --max-sequence-length 160
trtmc run llada2.bundle --prompt Hello --max-new-tokens 8 --temperature 0 \
  --generation-mode quality --block-length 8 --threshold 0.7 \
  --use-chat-template false
pytest families/llada2_moe/tests --e2e-model llada2_moe
```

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
Native compilation requires ICU. FP32 checkpoint parameters occupy about 65 GB
of device memory; bundle construction also needs space for staged sections and
the final bundle.
