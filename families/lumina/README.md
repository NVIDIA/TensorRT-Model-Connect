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
