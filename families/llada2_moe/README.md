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
is independent of the seed. Stochastic sampling, KV caching, sharding, tools,
and conversation history are outside this profile.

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

## FP8 quantization

`--quantization fp8` (with the default `--precision bf16`) runs the routed
experts as FP8 GEMMs. No ModelOpt FP8 checkpoint of LLaDA2.1-mini exists, so the
experts of the original BF16 checkpoint are quantized while the engine is built;
FP8 weights are never stored. The default stays `--quantization none`.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o llada2-fp8.bundle \
  --family llada2_moe --task text_continuation --precision bf16 \
  --quantization fp8 --max-sequence-length 160
```

Recipe (W8A8, static per-tensor scales, see `quantization.py`):

- Quantized: the gate, up and down projections of all 256 routed experts in the
  19 MoE layers (about 94 % of the weights). One weight scale per layer and
  projection, `max(abs(w)) / 448`. One input scale per layer for the gate/up input
  and one for the down input, `amax / 448`, the largest input any expert of the
  layer saw (the down input over the tokens routed to the expert).
- Calibration (`calibrate_fp8_scales.py`, developer step): the BF16 model in
  PyTorch over 384 texts (192 Nemotron-Post-Training-Dataset-v1 samples, 128
  `cnn_dailymail` 3.0.0 train articles, 64 WikiText-2 train windows), each cut to
  160 tokens with the block-causal mask and half of the last block replaced by the
  mask token. Up to 21 of the 256 experts of a layer received no token (deep
  layers); the scales are shared by all experts of a layer. No input is above 20
  times the median of its kind. Scales: `fp8_activation_scales.json`.
- Not quantized: attention, the dense first layer, the shared expert, the router,
  the embedding, the language-model head and the norms.
- Graph: the FP8 expert stacks are constants followed by `Dequantize` to bf16, and
  the expert inputs go through `Quantize`/`Dequantize`; TensorRT runs the gate/up
  products of a layer as one FP8 GEMM (`[256, 2048, 1024]`) and the down products
  as another (`[256, 512, 2048]`), 38 FP8 GEMMs per pass.

Decoder forward pass (twenty layers), TensorRT 11.5.0.63, ms:

| GPU | Rows | BF16 | FP8 | Speedup |
|---|---:|---:|---:|---:|
| B200 | 16 | 7.93 | 5.82 | 1.36x |
| B200 | 160 | 18.08 | 13.79 | 1.31x |
| B300 | 16 | 7.76 | 5.62 | 1.38x |
| B300 | 160 | 17.46 | 13.47 | 1.30x |

The decoder plan drops from 29.1 GiB to 14.9 GiB. Quality against the FP32 build
on 64 held-out windows of 128 tokens (WikiText-2 test and `cnn_dailymail` 3.0.0
test, not used for calibration), positions 112 to 127 masked with probability
0.5:

| Build | KL vs FP32 (B200 / B300) | Top-1 vs FP32 | Masked-token accuracy |
|---|---|---|---|
| FP32 | - | - | 47.5 % |
| BF16 (default) | 0.0103 / 0.0109 | 93.1 % | 46.1 / 46.4 % |
| FP8 experts | 0.0266 / 0.0248 | 89.4 / 88.1 % | 47.2 / 46.2 % |

No non-finite logits. The premerge E2E case `llada2.1-mini-fp8` checks the
masked-block logits of the bundle against PyTorch FP32 on 48 prefixes of its
`kl_texts` (mean KL at most 0.04, top-1 at least 0.88; measured 0.022 / 0.92 on
B200 and 0.019 / 0.93 on B300; BF16 0.009 to 0.010 / 0.95 to 0.96) and requires
at least 75 % of the native tokens to equal the FP32 reference (all 32 did).
Activation scales multiplied by 0.3 give KL 0.086 and fail.
