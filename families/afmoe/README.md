# AFMoE

The family supports the `text_continuation` Task with the native BF16
[Trinity-Mini checkpoint](https://huggingface.co/arcee-ai/Trinity-Mini). It uses
the serialized tokenizer's single-sequence template for UTF-8 input and accepts
token IDs for callers that apply their own chat template.

The bundle contains a TensorRT engine with separate prefill and decode profiles,
a fixed-capacity BF16 KV cache, and the ByteLevel BPE tokenizer. It supports one
sequence on one GPU and a combined prompt and generation budget of up to 4,096
tokens. The builder reads the original BF16 checkpoint; quantized checkpoints
raise.

The manifest tests build the pinned checkpoint and compare native token IDs and
decoded continuation text against independent Transformers generation.

## FP8 quantization

`quantization="fp8"` (BF16 builds; the default stays `none`) quantizes the
original checkpoint while the engine is built (`quantization.py`); FP8 weights
are never stored. The recipe is the layer list of the publisher's
`arcee-ai/Trinity-Mini-FP8-Block`, whose 128x128 block weight scales and dynamic
activations TensorRT can only run as a slow weight-only Dequantize:

| Part | Precision |
|---|---|
| gate, up and down projections of the dense MLP, shared experts and all routed experts (95% of the weights) | FP8 W8A8: weight scale `amax / 448` per tensor (per expert for the routed experts), static input scale |
| q, k, v, o and output-gate projections, router, embedding, `lm_head`, norms, attention core | build precision |

The engine runs every routed expert on every row, so each decode step reads all
expert weights; FP8 halves those bytes. The input scales in
`fp8_activation_scales.json` are `max(abs(input)) / 448` (the ModelOpt
`FP8_DEFAULT_CFG` statistic) over 192 Nemotron post-training chat, code, math and
STEM conversations, at most 2048 tokens each; a routed expert sees only the
tokens routed to it, and the routed experts of a layer share the largest scale
(`calibrate_scales.py`, Transformers 5.2.0). The file is keyed by the config and
the first values of the final norm weight; other checkpoints raise.

TensorRT 11.5, 4096-row cache, a request of a 454-token prompt and 128 decode
steps; decode in the native runtime (CUDA graph), the 512-token prompt time from
the engine driven like the runtime:

| GPU | Decode BF16 / FP8 | 512-token prompt | Plan |
|---|---|---|---|
| B200 | 82.6 / 117.8 tokens/s (1.43x) | 287 / 230 ms (1.25x) | 49.5 / 27.8 GiB |
| B300 | 86.5 / 114.8 tokens/s (1.33x) | 260 / 225 ms (1.15x) | 49.4 / 27.8 GiB |

Teacher-forced on 32 held-out wikitext-2 test articles (6,144 tokens) against
Transformers BF16, the FP8 engine has a mean KL of 0.016 to 0.017 and 94.2 to
94.4% top-1 agreement (BF16 engine: 0.0063 to 0.0067 and 96.5 to 96.7%); the
perplexity is 5.56 (BF16 engine 5.51 to 5.52). No non-finite logit occurred.

NVFP4 was measured with the publisher's ModelOpt checkpoint
`arcee-ai/Trinity-Mini-NVFP4` (same layer list, weights and scales reused
bit-exact, dynamic NVFP4 activations) and is not used: decode is 1.22x to 1.23x
faster than FP8 (17.9 GiB plan), but the KL is 0.102 to 0.103, 5.9 to 6.4 times
the FP8 KL (top-1 86.6%, perplexity 6.11). A Transformers fake-quantization of
the same checkpoint gives KL 0.104 (weights alone: 0.050), so the loss comes
from the 4-bit checkpoint, not from the engine.

The builder preserves the checkpoint's license and any supplied notices in the
bundle. See [NOTICE](NOTICE) for the tokenizer split patterns' origin.
