# Olmo Hybrid

[Olmo Hybrid 7B](https://huggingface.co/allenai/Olmo-Hybrid-7B) is available through the `text_continuation` task. The native TensorRT backend builds and runs the BF16 base checkpoint with batch size one on a single GPU. It accepts raw text or token IDs.

The engine uses one recurrent step for each prompt and generated token. Full-attention blocks use a fixed KV cache and NoPE. Linear-attention blocks carry BF16 convolution history and FP32 gated DeltaNet state across steps. The context size is a build option and defaults to 4,096. The prompt and requested new tokens must fit together.

The tokenizer uses the checkpoint's ByteLevel BPE and special-token table. Generation covers the tokenizer's 100,278 contiguous IDs. The checkpoint pads its embedding and output matrices to 100,352 rows. Unicode character tables are distributed under [the Unicode license](UNICODE_LICENSE.txt).

E2E uses the pinned checkpoint and the CI-prepared isolated Transformers 5.8.1 environment. Dependency setup runs before networking is disabled. The offline reference subprocess checks its imported version.

## Quantization

`quantization="fp8"` (BF16 precision, the default stays `none`) quantizes the original BF16 checkpoint while the engine is built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4 checkpoint of this model is published. The recipe follows the hybrid-model guideline of ModelOpt (static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| gate, up and down projections of the 32 layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| q, k, v and output projections of the 8 full-attention layers | FP8 W8A8 |
| q, k, v, output gate and output projections of the 24 gated DeltaNet layers | FP8 W8A8 |
| gate, up and down projections of layer 31, down projection of layer 27 | BF16 (input range above 20 times the median of their kind) |
| DeltaNet `a` and `b` projections, convolutions, recurrent state, embedding, head, norms | BF16 (FP32 state) |

The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` over 192 samples of the Nemotron post-training set v1 (code, math and STEM, at most 1024 tokens each, `calibrate_scales.py`, Transformers 5.8.1). The file is keyed by the decoder config and the first values of the final norm weight; other checkpoints raise. FP8 builds turn the fused gate/up kernel off.

TensorRT 11.5, 4096-token context, a 512-token prompt and 128 generated tokens through `trtmc run` (median of 4 runs):

| GPU | Decode BF16 / FP8 | Prompt (512 tokens) | Request | Engine |
|---|---|---|---|---|
| B200 | 179 / 224 tokens/s (1.25x) | 73 / 75 ms | 784 / 642 ms (1.22x) | 13.8 / 7.8 GiB |
| B300 | 177 / 209 tokens/s (1.18x) | 151 / 157 ms | 868 / 765 ms (1.14x) | 13.8 / 7.8 GiB |

Against Transformers 5.8.1 in BF16 on 32 WikiText-2 test articles (6144 teacher-forced tokens after a 64-token prompt), the FP8 engine has a mean KL divergence of 0.0042 and 96.8% top-1 agreement on B200 and B300 (BF16 engine: 0.0002 and 99.3%); the perplexity is 5.438 against 5.417 for the BF16 engine and 5.418 for Transformers. Greedy decoding of a 32-token list continuation gives the same tokens as Transformers. A random-token prompt and a repeated-text prompt decoded greedily until the 4096-token cache is full (3096 steps each) give no non-finite logit on B200 and B300.

The FP8 E2E cases (`tests/manifests/olmo-hybrid-7b-fp8.json`) require the expected answer, every native token within 4.0 logit of the BF16 Transformers top logit, and a mean KL divergence of the engine below 0.02 along a 96-token teacher-forced continuation (FP8: 0.003 and 0.008 on B200 and B300; activation scales times 0.3: 0.046 to 0.051; times 0.1: 0.41 to 0.47).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was measured on B200 and B300 and is not offered. With the gate, up and down projections in NVFP4 and the rest in FP8, the engine is 6.2 GiB but decode is 0.99x to 1.01x of FP8 and the KL divergence is 0.029 (6.8 times FP8; 0.026 with the first and last two layers in FP8). With every quantized projection in NVFP4 the KL divergence is 0.045 and decode is 0.95x of FP8 on B300.

## Regenerate the tokenizer's Unicode tables

Use `UnicodeData.txt` and `CaseFolding.txt` from the [Unicode 16.0.0 Character Database](https://www.unicode.org/Public/16.0.0/ucd/).

1. Read the code point, name, and general category from each semicolon-delimited `UnicodeData.txt` record. Expand matching `First` and `Last` records to inclusive ranges. Collect categories starting with `L` in `kLetterRanges` and categories starting with `N` in `kNumberRanges`. Sort each set by code point and coalesce adjacent ranges.
2. Read the source, status, and target from each non-comment `CaseFolding.txt` record. Keep common (`C`) and simple (`S`) folds with a single target in `d, e, l, m, r, s, t, v`, the letters used in the tokenizer's contraction alternatives. Write the source–target pairs in source-code-point order to `kContractionFolds`.
3. Replace the three arrays in `runtime/unicode_tables.h` using hexadecimal code points and run `clang-format -i families/olmo_hybrid/runtime/unicode_tables.h` from the repository root.
