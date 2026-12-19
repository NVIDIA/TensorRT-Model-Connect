# MiniCPM-OCR

This family builds `openbmb/MiniCPM-OCR-1.0` (`MiniCPMOcrForConditionalGeneration`) for `images_text_to_text`.
A bundle holds a vision engine that encodes one image piece per call (the 27-layer SigLIP-style tower, then
`post_layernorm` and the 2 x 2 merger MLP of the checkpoint's `4x` mode), a one-token step engine of the Qwen3.5
hybrid text decoder (18 Gated DeltaNet layers and 6 gated full-attention layers with a tied LM head), the checkpoint
tokenizer and `runtime.json`. The native runtime slices, resizes and normalizes images, expands the image
placeholders and renders the chat template as the Hugging Face processor does. Batch is 1. The default precision is
FP16; FP32 is also built and validated.

## Precision

Activations are stored in the build precision. Every matrix product accumulates in FP32, and the normalizations,
softmax inputs and the Gated DeltaNet recurrence run in FP32, as the reference does. FP16 bundles therefore keep their
FP16-rounded weights as FP32 constants (about 3.8 GB; FP32 bundles about 4.8 GB). The decoder's attention is written
out as explicit operations (FP32 scores, additive mask and softmax), so FP32 and FP16 engines apply the mask the same
way.

## Validation

FP32 bundles must reproduce the greedy tokens and the text of the Transformers model run in FP32 with TF32 disabled.
FP16 bundles are checked with a teacher-forced near-tie oracle: fed the prompt and the native tokens, the FP32
reference must rank every native token within 2^-6 logits of its top logit (the official model run in FP16 departs
from its own FP32 argmax once in 2,638 tokens over 25 image / prompt pairs, by 0.00069). In every case the native
text must equal the official decoding of the native tokens.

## Quantization

`--precision fp16 --quantization fp8` builds the text decoder with FP8 (W8A8) projections from the original
checkpoint. The default stays `none`; unquantized builds are unchanged. FP8 with FP32 precision is refused.

```
trtmc build openbmb/MiniCPM-OCR-1.0 -o minicpm-ocr-1.0-fp8.bundle \
    --revision 883ca368d17335b9ce5aa6fef4d000ef0684fcaa \
    --task images_text_to_text --precision fp16 --quantization fp8
```

Recipe (no ModelOpt FP8 or NVFP4 checkpoint of MiniCPM-OCR exists):

| Part | Format |
|---|---|
| Gated DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj`; full-attention `q_proj` (query and gate halves share one input scale), `k_proj`, `v_proj`, `o_proj`; MLP `gate_proj`, `up_proj`, `down_proj` of every layer (150 projections) | FP8 weight (`amax / 448` per projection, computed at build time) and static per-tensor FP8 activation scale (`fp8_activation_scales.json`), FP16 output |
| Gated DeltaNet `in_proj_a` / `in_proj_b`, convolution and recurrence, norms, attention core, embedding and tied LM head | As in the unquantized engine |
| Vision tower and merger | As in the unquantized engine |

The activation scales were calibrated once with `calibrate_fp8_scales.py` (ModelOpt `FP8_DEFAULT_CFG`, max
calibration, the model generating up to 256 tokens with the prompt `Text Recognition:` on 64 document images from
the train splits of FUNSD, CORD-v2 and invoices-donut-data-v1). No input scale is above 20 times the median of its
kind, so no projection is kept 16-bit. Only MiniCPM-OCR-1.0 (`minicpm_ocr-h1024-l24-i3584`) is calibrated; another
model config or checkpoint raises and names the tool.

Measured with TensorRT 11.5.0.63, `max_sequence_length` 8192, batch 1, through the native runtime on 28 document
images (the 4 test fixtures and 8 test-split images each of FUNSD, CORD-v2 and invoices-donut-data-v1), up to 384 new
tokens each; FP16 and FP8 built and timed in the same job per GPU, median of 3 runs after a warm-up:

| | B200 FP16 | B200 FP8 | B300 FP16 | B300 FP8 |
|---|---|---|---|---|
| Bundle (GiB) | 3.55 | 3.10 | 3.55 | 3.09 |
| Decode (tokens/s) | 462 | 488 (1.06x) | 515 | 539 (1.05x) |
| Prefill, sum over 28 images (ms) | 1440 | 1519 (0.95x) | 1455 | 1577 (0.92x) |
| Prefill + decode + setup, sum (ms) | 19262 | 18571 (1.04x) | 17550 | 17197 (1.02x) |

Decode of this 0.8B decoder is bound by per-step overhead, so the FP8 GEMMs give a small gain. The vision engine and
the unquantized projections keep FP32 weight constants (see Precision), so the bundle shrinks by 13%.

Quality against the Transformers model run in FP32 (greedy, same 28 images; B200 / B300). Top-1 agreement and
the largest gap are teacher-forced: the FP32 reference is fed the native tokens and ranks each one against its
top logit.

| Engine | Text equal to the reference | Mean character error rate | Top-1 agreement | Largest gap (logits) |
|---|---|---|---|---|
| FP16 | 25 / 27 of 28 | 0.0003 / 0.00004 | 0.9995 / 0.9998 | 0.04 / 0.04 |
| FP8 | 15 / 14 of 28 | 0.033 / 0.024 | 0.996 / 0.995 | 3.0 / 3.9 |

The FP8 differences are near ties: about 1 token in 250 is not the reference's top-1, and the following text then
departs from the reference. No non-finite logit in any run. Quantizing only the MLP projections halves the loss
(top-1 agreement 0.998, 19 / 21 texts equal) for a smaller gain (decode 1.04x / 1.02x), so all 150 projections
are quantized.

The FP8 E2E case (`minicpm-ocr-fp8-page`) checks that the FP32 reference ranks at least 98% of the native tokens
first and every native token within 8 logits of its top logit. A build with all activation scales multiplied by
0.1 or 0.3 fails it.

## Not supported

- Video input, the `16x` downsample mode, BF16 builds, quantized derivatives of the checkpoint (AWQ, GPTQ), batch
  sizes above 1, tensor or context parallelism; the builder refuses them.
- A `tokenizer.json` that declares another normalizer, pre-tokenizer or model type than the checkpoint's; the builder
  refuses it. Tokenization follows the installed ICU's Unicode tables, so characters added in recent Unicode versions
  may tokenize differently from the reference tokenizer.
- The chat template is reproduced for this checkpoint; a derivative checkpoint with another chat template is not
  detected.
- Prefill runs the step engine once per prompt token.
