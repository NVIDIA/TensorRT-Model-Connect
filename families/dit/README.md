# DiT Family (`families/dit`)

Self-contained TensorRT-Model-Connect family for class-conditional Diffusion
Transformer (`DiTPipeline`) checkpoints such as
[`facebook/DiT-XL-2-256`](https://huggingface.co/facebook/DiT-XL-2-256).

## Capabilities

- **Checkpoint identity**: `model_index.json` with `_class_name == "DiTPipeline"`,
  `DiTTransformer2DModel` (`Transformer2DModel`) denoiser, `AutoencoderKL` VAE
  decoder, `DDIMScheduler`, and 1,000-class `id2label` ImageNet mapping.
- **Task**: `text_to_image` (`trtmc::TextToImage` / `trtmc_text_to_image_api_v1`).
- **Class-label conditioning**: `prompt` accepts any exact ImageNet synset alias
  from `model_index.json` `id2label` (matching `DiTPipeline.get_label_ids`) or a
  canonical class index `"0"`..`"999"`. Callers may also pass integer Config
  field `class_id`; free-form natural-language sentences outside `id2label` are
  rejected.
- **Precisions**: `fp32` (default), `bf16`, and `fp16`. Normalization statistics,
  `adaLN-Zero` conditioning/gates, pre-scaled attention scores/softmax/context,
  `SiLU`/`GELU` activations, FP16 projections/accumulations, final patch head,
  and the `AutoencoderKL` decoder execute in FP32.

## Build & Run

```bash
.venv/bin/python -m pip install --no-cache-dir -r families/dit/requirements.txt

.venv/bin/python -m tensorrt_model_connect build \
  facebook/DiT-XL-2-256 \
  --output dit-xl-2-256.bundle \
  --precision fp32

# Load only locally built or authenticated .bundle artifacts (see repository trust policy).
./build/trtmc generate-image dit-xl-2-256.bundle \
  --runtime-root ./build \
  --prompt "golden retriever" \
  --num-steps 25 \
  --guidance-scale 4.0 \
  --seed 33 \
  --output out.png
```
