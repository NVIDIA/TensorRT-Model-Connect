# HRM-Text

The `hrm_text` family serves [sapientinc/HRM-Text-1B](https://huggingface.co/sapientinc/HRM-Text-1B) (1.18B, Apache-2.0)
through the `text_generation` Task with greedy decoding. The engine is compiled from the original safetensors: the
H/L recurrence of the two 16-layer stacks, parameterless RMS norms, gated attention, and the PrefixLM mask (the prompt
attends to itself in both directions, generated tokens are causal). The prompt carries the checkpoint's condition
tokens, for example `<|im_start|><|quad_end|><|object_ref_end|>question<|im_end|>`. Each step runs the whole
sequence window (default `max_sequence_length` 128, at most the checkpoint's 1024 positions); there is no K/V cache.

## Precision

`--precision fp16` (the default) runs the projections, attention and the LM head in fp16. The residual stream, the norm
statistics, RoPE, the attention mask and the logits stay FP32; the engine inputs and outputs are the same as for
`--precision fp32`.

Measured with TensorRT 11.5 on 48 held-out prompts (24 GSM8K questions, 24 CNN/DailyMail article openings; 64 new
tokens at the default 128-position window; quality against Transformers FP32, teacher-forced over 2447
positions; step = one engine call):

| GPU | FP32 step | fp16 step | KL mean | Top-1 | Perplexity (CNN text) |
|---|---|---|---|---|---|
| B200 | 31.4 ms | 6.9 ms (4.6x) | 2.5e-6 | 99.9% | 31.715 |
| B300 | 29.7 ms | 6.2 ms (4.8x) | 6.4e-6 | 99.96% | 31.717 |

Transformers FP32 perplexity: 31.726. The plan is half the size (4519 -> 2271 MiB). The E2E cases check that the fp16
bundle gives exactly the greedy tokens of Transformers FP32.

## Quantization

`--quantization fp8` (with `--precision fp16`) quantizes the original checkpoint while the engine is built: every
attention (q, k, v, gate, o) and MLP (gate, up, down) projection of both stacks (256 projections) runs as an FP8 (e4m3)
GEMM with a per-tensor weight scale `amax / 448` and a static per-tensor activation scale from
`fp8_activation_scales.json`. The embedding table and the LM head stay fp16. The default
stays `--quantization none`. The scales were calibrated with `calibrate_scales.py` (FP32 Transformers, max of |input|)
on 128 GSM8K questions with their answers and 128 CNN/DailyMail article openings with their continuation; other
checkpoints and model configs are refused.

Measured with TensorRT 11.5 (same prompts as above, none used for calibration):

| GPU | fp16 step | FP8 step | KL mean | Top-1 | Perplexity (CNN text) |
|---|---|---|---|---|---|
| B200 | 6.88 ms | 6.00 ms (1.15x) | 3.0e-3 | 98.2% | 31.733 |
| B300 | 6.19 ms | 5.24 ms (1.18x) | 2.6e-3 | 98.5% | 31.723 |

The plan shrinks from 2271 to 1339 MiB (-41%). No non-finite logit. Only the MLP projections: KL 1.1e-3 at 6.13 ms
(B200); the full recipe is kept for its speed. The FP8 E2E case accepts a near-tie token change, and bounds the
teacher-forced KL against Transformers FP32 on two longer prompts.
