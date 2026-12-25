# Lumina-Next

Lumina-Next provides the `text_to_image` Task for the original Lumina
Gemma + Next-DiT pipeline, with a 1024 × 1024 single-image profile. The bundle
runs the penultimate Gemma text encoder layers and the Lumina DiT in BF16,
with FP32 reductions and an FP32 SDXL VAE decoder.

Build a local snapshot and generate an image:

```bash
python -m tensorrt_model_connect build /path/to/Lumina-Next-SFT-diffusers \
  --family lumina --task text_to_image --precision bf16 -o lumina.bundle
trtmc generate-image lumina.bundle --prompt "A red lighthouse above white waves" \
  --num-steps 30 --guidance-scale 4 --seed 73 --output lighthouse.png
```

Positive captions use the Diffusers `clean_caption=False` path with Unicode
lowercasing and trimming. The empty negative prompt is the default and explicit
negative prompts preserve their text. The bundle embeds the tokenizer and
engine weights and runs offline. Obtain the checkpoint from its publisher and
observe the [Gemma terms](https://gemma.ai/resources/terms/) for the bundled
Gemma component. See [the checkpoint card](https://huggingface.co/Alpha-VLLM/Lumina-Next-SFT-diffusers)
for component provenance.

The pinned E2E case feeds the same raw initial latents, prompt and FlowMatch
parameters to the native Task and to Diffusers `LuminaPipeline`.

## FP8 quantization

`--quantization fp8` (BF16 build, one GPU) self-quantizes part of the DiT at build time
(`quantization.py`). No FP8 or NVFP4 checkpoint and no official quantization config exist
for Lumina-Next, so the recipe follows the public DiT guidelines and per-projection
measurements. FP8 weights are never stored. The default stays `--quantization none`.

| Item | Value |
|---|---|
| Quantized (W8A8, per-tensor scales) | `attn2.to_out.0` and `feed_forward.linear_2` of DiT blocks 6 to 23 (36 linears) |
| Kept BF16 | blocks 0 to 5 (input maxima up to 43000x the median of later blocks); `attn1.to_q`, `to_k`, `to_v`, `attn2.to_q`, `feed_forward.linear_1`, `linear_3` (more image error, no speed); cross-attention `to_k` / `to_v` (256 caption tokens); AdaLN, embedders, final layer; Gemma text encoder; VAE |
| Graph | `input -> Quantize -> Dequantize(bf16) -> MatMul`, weight `FP8 constant -> Dequantize(bf16)`, bias added in BF16 |
| Weight scale | `amax / 448` of the checkpoint weight, computed at build time |
| Activation scale | static, `max(abs(input)) / 448` (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 32 prompts x 30 steps x both guidance branches at 1024x1024 (`calibrate_fp8_scales.py`); stored in `fp8_activation_scales.json`, keyed by the model config and the first values of `patch_embedder.proj.bias` |
| Checks | an already-quantized checkpoint, another checkpoint, a missing or non-positive scale and other formats are refused |

Results, TensorRT 11.5.0.63, 1024x1024, 30 steps, guidance 4:

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| DiT call, ms | 148.10 | 147.61 (1.00x) | 142.67 | 141.94 (1.01x) |
| 29 native steps, s | 8.58 | 8.43 (1.02x) | 8.41 | 8.23 (1.02x) |
| DiT plan, GiB | 3.27 | 2.95 | 3.27 | 2.95 |
| LPIPS vs Diffusers, mean (max) | 0.036 (0.100) | 0.048 (0.117) | 0.030 (0.113) | 0.054 (0.180) |
| PSNR vs Diffusers, mean (min), dB | 31.52 (24.20) | 29.87 (23.89) | 32.66 (24.91) | 29.54 (22.74) |
| E2E PSNR vs Diffusers, dB | 35.63 | 32.57 | 35.08 | 32.51 |

- DiT call: one engine call (one guidance branch), median of 50. Native steps: `trtmc
  generate-image` wall time at 30 steps minus 1 step, median of 3.
- Quality: 16 held-out prompts with matched initial latents, native bundle against the
  Diffusers BF16 `LuminaPipeline` (the E2E reference). No non-finite output.
- The gain is the smaller plan, not speed: about 90% of the DiT call is strict FP32
  attention (score and value matmuls and softmax over 4096 image tokens), and the BF16
  GEMMs FP8 can replace are a small share. Quantizing more does not change that: with the q/k/v and `attn2.to_q` of
  the same blocks the plan is 2.73 GiB and 0.5% faster, at LPIPS 0.053 (B200) and 0.057
  (B300).
- Per projection group, blocks 6 to 23, 8 prompts on B300 (BF16 engine LPIPS 0.026):
  `attn2.to_out.0` 0.036, `feed_forward.linear_2` 0.039, q/k/v and `attn2.to_q` 0.060,
  `feed_forward.linear_1` and `linear_3` 0.078, all eight 0.109.

The premerge case `lumina-next-sft-1024-fp8` checks the native FP8 bundle against Diffusers
(PSNR >= 29 dB, measured 32.57 dB on B200 and 32.51 dB on B300). FP8 builds with all
activation scales x0.1 and x0.3 fail it (20.13 and 26.52 dB on B200, 20.08 and 26.11 dB
on B300).
