# TIPSv2

[TIPSv2](https://huggingface.co/google/tipsv2-so400m14) (Text-Image Pre-training with Spatial
awareness) is a contrastive vision-language model: a DINOv2-shaped ViT and a 27-layer text
transformer that meet at a dot product in one 1152-wide space.

The family serves three Tasks from one bundle — `image_to_embedding`, `text_to_embedding` and
`text_image_to_relevance` (the default) — and builds at `fp16` (the default) or `fp32`;
`--quantization fp8` quantizes the vision tower.

```bash
trtmc build google/tipsv2-so400m14 --task text_image_to_relevance -o tipsv2.bundle
trtmc rerank tipsv2.bundle --query "a photo of a car" --image photo.png
```

## Two engines, one space

The bundle carries a `vision.plan` and a `text.plan`. Fusing them would make every call run both
towers, which is the wrong shape for three Tasks of which two need only one tower. Neither engine
normalises its output and neither applies the temperature: the runtime owns the L2 normalisation
and the division, so what leaves an engine stays comparable with what the reference returns.

## What distinguishes this checkpoint

Each of these produces a same-shaped wrong answer if a neighbouring family's habit is carried
over.

- **No ImageNet normalisation.** The towers are trained on pixels in `[0, 1]`: resize to 448x448
  with Pillow's bilinear filter, divide by 255, stop. Subtracting a mean here moves every pixel
  and nothing loudly.
- **The register token is inserted after the position table is added**, between the class row and
  the patch rows, so it carries no position of its own. Concatenating it first reads the whole
  table off by one patch.
- **The vision MLP is the error-function GELU** (`nn.GELU()` with its default
  `approximate="none"`), not the tanh approximation that CLIP- and SigLIP-shaped towers use. The
  two agree to about 1e-3.
- **Each residual branch is multiplied by a learned LayerScale vector** before it is added. It is
  exactly one on the released so400m checkpoint, so it is a no-op there, but it is applied from
  the weights rather than assumed away.
- **The text tower has no learned position table**: the position signal is a computed sinusoid,
  sines then cosines, not interleaved.
- **The text tower's padding mask is used three times** — the attention keys, the pooled
  average, and both MLP maskings — but only the first two carry the property that the embedding
  of a prompt that fits does not depend on how much padding follows it. `tests/test_model.py`
  runs the tower over two window lengths and compares, then does it again with each of those two
  disabled: the embedding moves by 0.26 and 0.59, against 2.7e-07 with them in place. Disabling
  the MLP maskings changes nothing — nothing downstream reads a padded row — and they are kept
  because they are what the reference computes, in the one form that cannot spread a NaN.
- **The vision head count comes from the reference's factory table**, keyed on
  `(hidden_size, num_hidden_layers)`, not from `vision_config.num_attention_heads`, which the
  reference ignores. `config.py` refuses a file that disagrees with the factory rather than
  believing either one silently.

## The tokenizer

The checkpoint ships a SentencePiece **BPE** model (`tokenizer.model`, byte fallback, the
`nmt_nfkc` normalizer) and no `tokenizer.json`. `tokenizer_export.py` flattens it at build time
into one record the runtime reads without protobuf or SentencePiece: the pieces with their merge
ranks, the precompiled charsmap verbatim, and a Unicode lowercase table — the checkpoint's
tokenizer lower-cases with Python's full `str.lower()` before SentencePiece normalises, which is
not an ASCII fold. `runtime.json` records which Unicode release the table came from.

One character does not fit a table and is the reason the `Cased` and `Case_Ignorable` sets travel
with it: a word-final capital sigma lowercases to U+03C2 and every other one to U+03C3, so
`"ΟΣ".lower()` is `"ος"`. Getting it wrong changes the token ids of every Greek word that ends in
a sigma.

`tipsv2_tokenizer_check` diffs the bundle's own tokenizer against the reference SentencePiece
processor; `tests/test_e2e.py` runs it on prompts chosen for the parts an embedding comparison
cannot reach on its own (the lowercase table, NFKC, byte fallback, whitespace collapsing, a
prompt longer than the window, and text that spells a special token). It compares the tokenizer's
full output against SentencePiece's; the window limit belongs to `Pipeline::embed_text`, which
this check does not call.

## Precision

`fp16` is the default; `fp32` matches the stored checkpoint. `fp16` halves the constants; the
projections, the MLPs and the attention run at half width and these four places do not, each
because of a named failure rather than as a precaution:

- the **pooled average** of the text tower. The reference divides by `count + 1e-8`, and 1e-8 is
  below FP16's smallest normal, so in FP16 the epsilon would vanish and an all-padding prompt
  would divide zero by zero;
- the **GELU**, because `1 + erf(x)` cancels: at x = −4 the erf rounds to exactly −1 in FP16 and
  the activation returns 0 where the answer is −1.27e−4, a value FP16 represents perfectly well;
- the **layer-norm statistics**, a sum over the full 1152-wide row;
- the **engine outputs**, which are FP32 whatever the engine computed in, so the runtime's L2
  normalisation starts from the widest value the engine has.

The attention runs in FP16, and TensorRT fuses the score product, the softmax and the context
product into one kernel. The largest score measured on the checkpoint is about 1e2. The mask is
a large *finite* negative number rather than the reference's `-inf` (-6e4 in FP16), so a masked
score against a zero weight is a zero and not a NaN. An FP32 attention, which earlier builds
used, gives the same error against the reference at 3.3x the vision engine time.

TensorRT 11.5, batch 1, CUDA graph, one engine call:

| Engine | GPU | fp32 | fp16 | Speedup |
|---|---|---|---|---|
| vision (448 × 448) | B200 | 26.02 ms | 2.18 ms | 12.0x |
| vision (448 × 448) | B300 | 24.06 ms | 2.05 ms | 11.7x |
| text (64 tokens) | B200 | 4.09 ms | 1.02 ms | 4.0x |
| text (64 tokens) | B300 | 3.94 ms | 0.97 ms | 4.1x |

The plans shrink from 1579 + 1712 to 794 + 858 MiB. Against the float32 reference, the fp16
image embeddings of 128 COCO val2017 images have mean relative L2 error 0.21% (worst 0.30%), the
text embeddings of the 1,000 prompts `a photo of a {ImageNet class}.` 0.11% (worst 0.30%), and
zero-shot top-1 over those 1,000 classes on 2,999 ImageNet validation images (the first 60
classes) is 84.49%, the same as the reference (84.46% to 84.53% with the fp16 text embeddings
too); no non-finite output.

The text tower's MLP masks **select** their rows rather than multiplying by a 0/1 factor. For a
finite value the two are the same; for an overflowed one the product is a NaN that would spread
through the residual stream into every later attention.

A prompt that produces no token is refused rather than scored: the reference averages over zero
rows and returns the zero vector, which has no direction to compare. A prompt far longer than the
window can hold is refused too, rather than normalised and tokenised in full before being cut.

## FP8 quantization

`--quantization fp8` (with `--precision fp16`) quantizes the vision tower of the original
checkpoint at build time; no ModelOpt FP8 checkpoint exists for TIPSv2. The packed query, key and
value projection (three matmuls that share one input scale), the attention output projection and
both MLP projections of all 27 vision blocks get per-tensor FP8 weights (amax / 448) and static
per-tensor activation scales from `fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max
calibration over 512 COCO val2017 images; `calibrate_fp8_scales.py` regenerates it). The patch
convolution, the tables, the norms, the LayerScale, the GELU, the attention matmuls and the whole
text tower stay as in the fp16 build. The default build stays unquantized.

TensorRT 11.5, batch 1, CUDA graph, vision engine (448 × 448):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 (default) | 2.18 ms | 2.05 ms | 794 MiB |
| FP8 | 1.92 ms (1.14x) | 1.74 ms (1.18x) | 405 MiB |

Against the float32 reference, the FP8 image embeddings of 128 COCO val2017 images that
calibration did not see have mean cosine 0.9991 (worst 0.9971) and mean relative L2 error 4.4%
(worst 7.7%). Zero-shot top-1 over the 1,000 ImageNet classes on 2,999 ImageNet validation
images is 84.33% on both GPUs, against 84.49% for the reference; the top class is the
reference's on 99.0% of the images. No non-finite output. The plan inspector shows 189 FP8
layers.

The FP8 E2E case gates the image embedding at max abs 0.015 and cosine 0.995 and the logit at
0.1 (measured 5.1e-03 and 3.1e-02 on B300, 5.1e-03 and 3.6e-02 on B200); builds with every
activation scale multiplied by 0.1 or 0.3 fail it on both GPUs (image cosine 0.38 and 0.45).
NVFP4 was not built.

## Validation

`tests/test_e2e.py` compares, for each manifest case, the image embedding, both text embeddings,
the relevance logit and the zero-shot top class against the checkpoint's own Transformers code,
and runs the tokenizer diff. `tests/cpp/test_runtime.cpp` pins Pillow's bilinear resize against
values recorded from Pillow itself and the tokenizer's rules on a miniature model.

The thresholds come from measurement, not from habit. Three structural errors were built on
purpose and run through the same fp32 case, and what they cost the image embedding is what the
gate is set against:

| quantity | correct | tanh GELU | register given a position | q/v/k split |
|---|---|---|---|---|
| image embedding max abs | 1.08e-07 | 1.61e-04 | 1.52e-02 | 3.66e-01 |
| image embedding cosine | 1.0000000 | 0.9999990 | 0.9861881 | 0.2587784 |
| zero-shot top class | agrees | agrees | agrees | agrees |

So the gate is the maximum absolute difference, at 1e-5. Neither of the other two quantities
could carry it: no cosine floor one would dare set separates 0.9999990 from 1.0, and the top
class agrees even for a tower that reads its own attention projection in the wrong order.

The fp32 case is the structural gate and the fp16 case is not. A correct fp16 build already
differs from the reference by about 4e-04 - more than twice what the weakest break costs - so that
break has nothing left to show above the lowering's own noise. Measuring the same three breaks at
fp16 (then with a float32 attention) confirmed it: the GELU one landed at 3.71e-04 and **the case
passed with the break in place**.
The fp16 tolerances gate the lowering, not the graph.

`families/tipsv2/requirements.txt` pins Pillow deliberately. The runtime reproduces one resampler
coefficient for coefficient, including which axis Pillow resamples first — observable because its
intermediate is 8-bit, and a rule that changed in Pillow 13. `tests/test_model.py` recomputes the
recorded values with the installed Pillow so a drift in that pin fails there rather than in an
embedding, and the recorded cases cover both branches of the rule.

## Not implemented

- The spatial patch features that give TIPSv2 its name. The vision engine computes them — the
  final layer norm runs over the whole sequence — but only the class row is marked as an output,
  because no Task here consumes them. A family that adds `image_to_spatial_features` would mark
  the patch rows as a second output of the same engine.
- `google/tipsv2-*-dpt`, the dense-prediction siblings. They reuse these towers under depth,
  normal and segmentation heads, declare `model_type: tipsv2_dpt`, and are refused by name here.
- The B/14, L/14 and g/14 variants. Their head counts and MLP ratios come from other entries of
  the reference's factory table; `config.py` refuses a geometry it has not been measured on.
- Quantization of the text tower, and NVFP4. The checkpoint is float32 throughout and no
  quantized variant is published; FP8 of the vision tower is described above.
