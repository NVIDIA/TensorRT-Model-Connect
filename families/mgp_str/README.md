# MGP-STR

This family builds MGP-STR (`alibaba-damo/mgp-str-base`, `MgpstrForSceneTextRecognition`): a Vision Transformer patch-4 scene-text encoder paired with three parallel $A^3$ token-selection modules and character, GPT-2 BPE, and BERT WordPiece classification heads. It serves the `images_text_to_text` Task for single-image scene-text recognition without an instruction prompt.

```bash
python -m families.mgp_str.reference.prepare
CKPT_DIR="$(python - <<'PY'
from huggingface_hub import snapshot_download

print(
    snapshot_download(
        "alibaba-damo/mgp-str-base",
        revision="5d06493b6b2a8c4c023d2c030175c03be30f4202",
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "vocab.json",
            "model.safetensors",
        ],
    )
)
PY
)"
python -m tensorrt_model_connect build "$CKPT_DIR" -o mgp-str.bundle
trtmc run mgp-str.bundle --image word.png --prompt ""
```

## Contract

| Item | Behavior |
|---|---|
| Input | Exactly one user image (grayscale, RGB, or RGBA; `uint8` or `float32` in `[0, 1]`) and empty text parts. Non-empty prompts, tools, multiple images, or other roles are rejected. |
| Preprocessing | Reproduces `ViTImageProcessor` on 8-bit RGB (`32 x 128`, Pillow 13.0.0 bicubic or bilinear resize with 22-bit fixed-point weights, `1 / 255` rescaling, and optional channel normalization). |
| Decoding | Multi-granularity confidence fusion across character (`vocab.json`), BPE (`openai-community/gpt2`), and WordPiece (`google-bert/bert-base-uncased`) predictions, matching `MgpstrProcessor.batch_decode`. `token_ids` is empty because fusion selects across three distinct vocabularies. |
| Precisions | `fp16` (default), `fp32` (matching stored checkpoint weights), and `bf16`. The `fp16` build runs the encoder projections (`qkv`, `proj`, `fc1`, `fc2`), the attention, GELU, and the three classification heads in fp16; the patch embedding, residual stream, layer normalizations, $A^3$ token selection, and the output logits stay in `fp32`. `fp32` and `bf16` compute every reduction in `fp32`; `bf16` only stores the projection weights in `bf16`. |
| Build options | Single-image, single-GPU TensorRT builds (`max_batch_size=1`, `tensor_parallel_size=1`, `context_parallel_size=1`). Quantization and KV-cache options are rejected. |
| Trust boundary | Generated `.bundle` artifacts contain serialized TensorRT engine plans (executable code) and must only be loaded from trusted local builds, matching the repository-wide runtime contract. |

## Performance

TensorRT 11.5.0.63, engine GPU time per call (median), one 32 x 128 image:

| GPU | fp32 | fp16 |
|---|---|---|
| B200 | 2.41 ms | 0.60 ms |
| B300 | 2.26 ms | 0.64 ms |

The plan shrinks from 565 to 285 MiB. On the IIIT5K test set (3000 words) and the ICDAR 2013 test set (1015 words), the fp16 engine reads 95.9% and 96.6% of the words correctly (`fp32`: 95.97% and 96.45%) and returns the same text as the FP32 Transformers model for 99.9% of the images in both sets. No output was non-finite.

## Assets and Provenance

Synthetic scene-text word fixtures under `tests/data/` are generated with Pillow's built-in default font (`tests/data/generate.py`); see root `ASSET_LICENSES.md`. Third-party resampling and bundled subword-vocabulary notices are shipped in [`NOTICE`](NOTICE) (and embedded alongside `APACHE_LICENSE_2_0.txt` inside generated bundles). The `alibaba-damo/mgp-str-base` checkpoint weights are distributed by the upstream model authors under their published research-only terms and are not part of this repository.
