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
