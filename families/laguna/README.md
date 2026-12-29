# Laguna

`families/laguna` builds poolside's `LagunaForCausalLM` checkpoints (`model_type` `laguna`) into one TensorRT engine
and serves them through the `text_continuation` Task. The validated checkpoint is
[`poolside/Laguna-XS.2`](https://huggingface.co/poolside/Laguna-XS.2) at revision
`a397bde04501591d0ac3d74a5d9d0a4ec298ffb8`: 33.4 B parameters, 40 layers, 256-expert top-8 MoE, BF16.

## Build

```bash
trtmc build poolside/Laguna-XS.2 --revision a397bde04501591d0ac3d74a5d9d0a4ec298ffb8 \
  --precision bf16 --max-sequence-length 2048 -o laguna-xs-2.bundle
```

`bf16` (default) keeps the checkpoint's weights as stored; the Laguna-XS.2 engine holds 62.35 GiB of constants.
`--quantization fp8` (with `bf16`) quantizes the feed-forward blocks while the engine is built (see below); the
default is `none`.
`fp32` widens them and is meant for exact small-model parity runs. The engine has a 1..128-row prefill profile and
a one-row decode profile; every routed expert is evaluated on every row and unselected experts get weight zero. The
sliding window of the sliding-attention layers is applied inside the engine from the position IDs, so the runtime
keeps one append-only KV cache of `max_sequence_length` rows for every layer.

## Run

```bash
trtmc run laguna-xs-2.bundle --prompt "What is the largest planet in our solar system?" \
  --use-chat-template true --enable-thinking false --max-new-tokens 32
```

Config fields: `max_new_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `use_chat_template`,
`enable_thinking`, `system_prompt`. Generation stops at EOS IDs 2 (`〈|EOS|〉`) and 24 (`</assistant>`). The chat
format is the single-user-turn rendering of Laguna's `chat_template.jinja` (default system message, `<user>` /
`<assistant>` framing, `</think>` or `<think>` after the generation prompt); the builder enables it only when the
checkpoint's template contains every literal fragment of that framing (a fragment check, not a template evaluation).

## Validation

`tests/test_e2e.py` runs the checkpoint through the CLI and a logits trace, and compares the trace with transformers
FP32 on the same fed tokens. The bounds on the trace's statistics (cosine p50 / p5, relative L2 p95, top-1 agreement)
come from transformers at the bundle precision on the same tokens, run twice — eager and SDPA attention — taking for
each statistic the less favourable run: on the E2E cases these two correct BF16 implementations differ by up to 1.42 ×
in relative L2 p95, 0.020 in cosine p5 and 0.029 in top-1 agreement, and either one alone as the baseline rejects the
other on one of the cases. The margins added to that envelope (0.005, 0.03, 1.25 × + 0.02, 0.03) are of the same
order, the median cosine has an absolute floor of 0.99, and the relative bounds apply again to the positions past the
sliding window. With them, engines built from configs with the YaRN `attention_factor` set to 1.0 or without the
sliding window are rejected although they still give the expected answers, as is one with `moe_routed_scaling_factor`
1.0. Single positions are not bounded: on Laguna-XS.2 isolated BF16 positions deviate in every implementation (the
engine at one position of the beyond-window case, transformers BF16 at one of the code case), while an `fp32` build of
the same graph matches transformers FP32 on every position.

## FP8 quantization

`quantization="fp8"` quantizes the original BF16 checkpoint while the engine is built (`quantization.py`); FP8 weights
are never stored and a quantized checkpoint is refused. The recipe is the layer list of poolside's own quantized
checkpoints (`poolside/Laguna-XS.2-FP8` and `-NVFP4`); their formats (128x128 block weight scales with dynamic
activations and rotated weights, and compressed-tensors NVFP4) are not used directly:

| Part | Precision |
|---|---|
| gate, up and down projections of the dense MLP (layer 0), the shared experts and all 256 routed experts (94% of the weights) | FP8 W8A8: weight scale `amax / 448` per tensor (per expert for the routed experts), static input scale |
| q, k, v, o and output-gate projections, router, embedding, `lm_head`, norms, attention core, KV cache | build precision |

The engine runs every routed expert on every row, so each decode step reads all expert weights; FP8 halves those bytes.
The input scales in `fp8_activation_scales.json` are `max(abs(input)) / 448` (the ModelOpt `FP8_DEFAULT_CFG`
statistic) over 192 Nemotron post-training chat, code, math and STEM conversations, at most 2048 tokens each
(`calibrate_scales.py`, Transformers 5.22.2). The gate and up projections of a layer's dense MLP, shared expert and
routed experts read the same rows and share one input scale; the routed experts' down projections share the largest
input of the layer's experts, each over the tokens routed to it. The file is keyed by the config and the first values of
the final norm weight; other checkpoints raise.

TensorRT 11.5, 4096-row cache, batch 1. Decode and prompt time in the native runtime (`trtmc run`, a wikitext prompt of
about 500 tokens or one sentence and 128 new tokens, medians of 4 runs); plan size of the engine. Short prompts gain
nothing (the activation Quantize layers cost about as much as the smaller weight reads save):

| GPU | Decode BF16 / FP8 | 500-token prompt | One-sentence prompt | Plan |
|---|---|---|---|---|
| B200 | 63.2 / 99.6 tokens/s (1.58x) | 298 / 241 ms (1.24x) | 90 / 97 ms (0.92x) | 62.36 / 32.95 GiB |
| B300 | 62.2 / 83.8 tokens/s (1.35x) | 300 / 304 ms (0.99x) | 131 / 156 ms (0.84x) | 62.36 / 32.95 GiB |

Teacher-forced on 32 held-out wikitext-2 test articles (BOS plus 255 tokens; the first 64 prefilled, then 192 decode
steps each, 6,144 scored tokens) against Transformers BF16, the FP8 engine has a mean KL of 0.073 to 0.074 and 90.3 to 90.8% top-1 agreement (BF16 engine:
0.044 and 92.2 to 93.0%; this sigmoid-routed MoE already moves under BF16 rounding); the perplexity is 13.17 to 13.28
(BF16 engine 13.12 to 13.19, Transformers 13.12 to 13.14). No non-finite logit occurred. Keeping the three shared-expert
down projections whose inputs are 23 to 62 times the median scale (layers 29, 38, 39) in BF16 did not lower the KL
(0.0727), so every feed-forward projection is quantized.

The premerge E2E case `laguna-xs-2-fp8-beyond-window` (`tests/manifests/laguna-xs-2-fp8.json`) checks the answer and
bounds the teacher-forced trace against Transformers BF16 on all rows and on the rows past the sliding window
(`tests/thresholds/laguna-xs-2-fp8-beyond-window.json`: KL at most 0.15, top-1 at least 0.80, median cosine at least
0.97). Measured: KL 0.071 to 0.076 on all rows and 0.085 to 0.103 past the window; with every input scale multiplied by
0.3 the KL is 0.24 to 0.37 and the case fails.

NVFP4 was measured with poolside's `poolside/Laguna-XS.2-NVFP4` (same layer list, packed weights and block scales
reused, dynamic NVFP4 activations with the checkpoint's input scale) and is not used: decode is 1.11x (B300) to 1.18x
(B200) faster than FP8 (20.09 GiB plan), but the KL is 0.257 to 0.264, 3.5 times the FP8 KL (top-1 80.9 to 81.1%). Its
dequantized weights differ from the BF16 weights as much as a plain NVFP4 rounding of them (9.5% relative), so the loss
is the 4-bit format's, not the engine's.

## Provenance and licenses

- Model weights, tokenizer files and the chat template are poolside's, published under Apache-2.0 (the model card
  also refers to poolside's Acceptable Use Policy). Users download them separately; the repository contains none of
  them. The runtime's chat renderer, default system message and pre-tokenizer patterns reproduce that Apache-2.0
  material.
- `runtime/unicode_tables.h` holds the Unicode 16.0.0 `L*` and `N*` category ranges, derived from
  [UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt) (SHA-256
  `ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f`) and redistributed under the Unicode License v3
  in `UNICODE_LICENSE.txt`, which is installed with this family. Regenerate with the command below, then apply
  clang-format:

```bash
python families/laguna/tools/generate_unicode_tables.py UnicodeData.txt \
  families/laguna/runtime/unicode_tables.h
```

- The E2E reference and the tiny-model parity test use `transformers==5.22.2` (Laguna support starts at 5.7.0),
  `huggingface-hub==1.33.0` (transformers 5.22.2 needs at least 1.31; the pin keeps it on the 1.x line of the
  repository's images) and `accelerate`, all Apache-2.0, installed from this family's `requirements.txt`.
