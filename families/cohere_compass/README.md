# Cohere Compass

The family builds CohereLabs/North-Micro-Vision-Instruct as a BF16 TensorRT
bundle for the `images_text_to_text` Task. Generation accepts one RGB image
and one user message, with deterministic greedy decoding on one GPU. The bundle
runs the decoder over the full prefix at each generation step.
Images above the 4,096-patch vision profile are resized to fit the profile.
For this checkpoint the resized image is capped at 1,048,576 pixels.

```sh
python -m tensorrt_model_connect build CohereLabs/North-Micro-Vision-Instruct \
  --precision bf16 --output north-micro-vision.bundle
trtmc run north-micro-vision.bundle --runtime-root "$TRTMC_RUNTIME_ROOT" \
  --image path/to/image.png --prompt "Describe this image." --max-new-tokens 16
```

The premerge E2E runs offline with the checkpoint pinned in the manifest.
`tests/generate_reference.py` independently reproduces the OCR and color
references with Transformers 5.16.0. Fixture licensing is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
