# MOSS-Image

MOSS-Image provides the `text_to_image` Task for the OpenMOSS-Team
`MOSSImagePipeline` (`Qwen3_5Model` text encoder + `MOSSImageTransformer`
42-layer DiT + `AutoencoderKLFlux2` VAE + `MOSSImageScheduler`), with a
1024 × 1024 single-image profile and up to 512 prompt tokens.

The bundle runs the Qwen3.5-9B language backbone (24 Gated DeltaNet layers and
8 gated full-attention layers) and the 42-layer MOSSImageTransformer in BF16,
with FP32 DeltaNet recurrence, normalization statistics, text-encoder attention
softmax, SiTU activations, sinusoidal embeddings, RoPE construction, CFG,
FlowMatch Euler updates, and an FP32 FLUX.2 VAE decoder. The DiT self-attention
is one fused BF16 TensorRT attention layer, like the reference's BF16
`scaled_dot_product_attention`; block 22, which sits inside the guidance skip
switch, keeps an FP32 matmul-softmax-matmul graph because TensorRT 11.5 cannot
build the fused attention layer inside a conditional.

Build a local snapshot and generate an image:

```bash
python -m tensorrt_model_connect build /path/to/MOSS-Image-SFT \
  --family moss_image --task text_to_image --precision bf16 -o moss_image.bundle
trtmc generate-image moss_image.bundle --prompt "A red lighthouse above white waves" \
  --num-steps 50 --guidance-scale 3 --seed 42 --output lighthouse.png
```

Prompts are formatted with the checkpoint's Qwen3.5 thinking chat template and
encoded unpadded in 64-token chunks. Classifier-free guidance (`guidance_scale != 1.0`)
defaults to skipping DiT block 22 on the negative branch, matching
`MOSSImagePipeline`'s default `uncond_skip_layers=(22,)`. The bundle embeds
`tokenizer.json` and the TensorRT engine plans and runs fully offline.

The pinned E2E case (`moss-image-sft-1024`, 20 steps, guidance scale 3.0) feeds
the same raw FP32 initial latents `(1, 128, 64, 64)`, prompt, and
`MOSSImageScheduler` parameters to the native Task and to the standalone
safetensors-only PyTorch `MOSSImagePipeline` reference.

## Quantization

`--quantization fp8` quantizes the DiT of a BF16 build; the Qwen3.5 text encoder, the DiT text
embedder and the VAE stay as they are. The default `none` builds exactly as before.

```bash
python -m tensorrt_model_connect build /path/to/MOSS-Image-SFT \
  --family moss_image --task text_to_image --precision bf16 --quantization fp8 -o moss_image-fp8.bundle
```

No ModelOpt FP8 checkpoint of MOSS-Image-SFT is published, so the BF16 checkpoint is quantized at
build time (`quantization.py`); FP8 weights are never stored.

| DiT part | `fp8` |
| --- | --- |
| `proj.ffn_up_gate` and `proj.ffn_down` of the 42 blocks | FP8 W8A8 |
| Query, key, value and output projections, attention | BF16 |
| Text embedder, time, modulation, input and final projections, norms | BF16 |

- Weights: per-tensor e4m3 with scale `amax / 448`.
- Activation scales: `data/moss-image-sft-scales.json`, the maximum of `|input|` of each
  projection over all steps of 32 prompts at 1024 x 1024 (50 steps, guidance 3.0, both guidance
  branches), divided by 448 (`calibrate_scales.py`, a developer script). No projection was above
  20x the median of its kind, the limit above which a projection would stay BF16. The file is tied
  to the model config and to the checkpoint weights; another checkpoint raises and names the
  calibration script. A checkpoint that is already quantized is refused.

Speed and size, TensorRT 11.5.0.63, builder optimization level 1. DiT call: batch 1, 64 text
tokens, median of 12 rounds of 5 calls. Image: one native-runtime request at 1024 x 1024, 50
steps, guidance 3.0 (100 DiT calls), mean of 12 prompts.

| Build | GPU | DiT call | Image | Speed-up | DiT plan | Bundle |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | B200 | 69.4 ms | 6.80 s | 1.00x | 10.09 GiB | 25.07 GiB |
| `fp8` | B200 | 57.8 ms | 5.60 s | 1.21x | 7.14 GiB | 22.11 GiB |
| `none` | B300 | 58.1 ms | 5.80 s | 1.00x | 10.09 GiB | 25.06 GiB |
| `fp8` | B300 | 47.6 ms | 4.77 s | 1.22x | 7.14 GiB | 22.11 GiB |

Quality: final images of 12 held-out prompts (not calibration prompts), 50 steps, guidance 3.0,
fixed initial latents, through the native runtime. LPIPS (AlexNet) and PSNR of `fp8` against
`none`; for scale, `none` against the PyTorch BF16 pipeline.

| Build | Against | GPU | LPIPS mean / max | PSNR mean |
| --- | --- | --- | --- | --- |
| `none` | PyTorch | B200 | 0.042 / 0.132 | 31.8 dB |
| `none` | PyTorch | B300 | 0.034 / 0.082 | 31.5 dB |
| `fp8` | `none` | B200 | 0.102 / 0.257 | 24.1 dB |
| `fp8` | `none` | B300 | 0.106 / 0.254 | 23.4 dB |

No non-finite output in any image. A flow-matching sampler turns small numeric changes into
visible changes: FP8 on any one projection kind already gives LPIPS 0.09 to 0.10. The E2E case
`moss-image-sft-1024-fp8` (20 steps, PSNR against the PyTorch reference) requires 24.5 dB; FP8
gives 26.3 to 29.0 dB (B200, three builds) and 28.8 dB (B300), and the same build with every
activation scale x0.3 or x0.1 gives 22.8 / 19.3 dB (B200) and 22.9 / 19.3 dB (B300).

Measured and not used (B300 unless noted, same prompts, LPIPS against `none`):

| Recipe | DiT call vs `none` | LPIPS |
| --- | --- | --- |
| FP8 query, key, value and feed-forward | 1.33x | 0.166 |
| FP8 query, key and value | 1.07x | 0.099 |
| FP8 query, key, value and feed-forward, blocks 0, 1, 40 and 41 BF16 | 1.29x | 0.164 |
| NVFP4 `ffn_up_gate`, FP8 `ffn_down` | 1.33x; image 1.09x of `fp8` | 0.227 (2.1x `fp8`) |
| same, B200 | 1.32x; image 1.10x of `fp8` | 0.235 (2.3x `fp8`) |
| NVFP4 feed-forward | 1.38x | 0.249 (2.4x `fp8`) |

NVFP4 is not offered: the best NVFP4 recipe is only 1.09x to 1.10x faster than `fp8` per image
and loses 2.1x (B300) to 2.3x (B200) the `fp8` LPIPS; its E2E PSNR is 22.3 dB on B300 and 19.1
dB on B200, below the x0.1 FP8 build. Builder optimization level 3 gave 1.02x to 1.03x per image
on B300 and was not adopted.
