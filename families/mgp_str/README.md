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

## Quantization

FP8 is not offered for this checkpoint. A static FP8 engine needs one input
scale per quantized projection, measured by running the checkpoint over a
calibration set (max calibration, the statistic of ModelOpt
`FP8_DEFAULT_CFG`). The repository does not store scales computed from this
checkpoint, and the build step reads only the checkpoint directory, so it has
no calibration data to measure them. The numbers below were measured with
scales calibrated offline and are kept for a later build-time calibration.

Measured recipe: `qkv`, `proj`, `fc1` and `fc2` of every encoder block with
per-tensor FP8 weights (amax / 448) and static FP8 input scales from the first
512 word images of the IIIT5K training split; the patch embedding, layer
norms, attention, GELU, the $A^3$ token selection and the three classification
heads as in the fp16 build.

TensorRT 11.5.0.63, engine GPU time per call (median), one 32 x 128 image:

| GPU | fp16 | FP8 |
|---|---|---|
| B200 | 0.60 ms | 0.59 ms |
| B300 | 0.64 ms | 0.54 ms |

The plan shrinks from 285 to 206 MiB. On the IIIT5K test set (3000 words) and
the ICDAR 2013 test set (1015 words), against the FP32 Transformers model:

| Metric | fp16 IIIT5K | FP8 IIIT5K | fp16 ICDAR 2013 | FP8 ICDAR 2013 |
|---|---|---|---|---|
| Words read correctly (FP32: 95.97%, 96.45%) | 95.90% to 95.93% | 95.87% | 96.55% | 96.35% |
| Same text as FP32 | 99.9% | 98.6% | 99.9% | 99.3% |
| Character logits, lowest cosine | 0.9999 | 0.980 | 1.0000 | 0.974 |
| Largest logit difference, median per image | 0.54 to 0.58 | 6.5 | 0.54 to 0.57 | 6.2 |

No output was non-finite. Quantizing the three classification heads as well
gives a 153 MiB plan and 0.57 ms (B200) and 0.53 ms (B300), but only 98.5%
(IIIT5K) and 98.6% (ICDAR 2013) of the texts stay the same as FP32. NVFP4 was not tried: at one image per call the
FP8 encoder is not bound by weight reads (B200 gains 2%).

## Assets and Provenance

Synthetic scene-text word fixtures under `tests/data/` are generated with Pillow's built-in default font (`tests/data/generate.py`); see root `ASSET_LICENSES.md`. Third-party resampling and bundled subword-vocabulary notices are shipped in [`NOTICE`](NOTICE) (and embedded alongside `APACHE_LICENSE_2_0.txt` inside generated bundles). The `alibaba-damo/mgp-str-base` checkpoint weights are distributed by the upstream model authors under their published research-only terms and are not part of this repository.
