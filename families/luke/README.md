# LUKE

The `luke` family runs
[studio-ousia/luke-large-finetuned-tacred](https://huggingface.co/studio-ousia/luke-large-finetuned-tacred)
through the `text_entity_pair_to_relation_scores` Task: one text, an ordered
subject and object span, and one score per TACRED relation label. The bundle
holds one engine for a 128-token word profile (8 to 512 at build time) and the
two masked entity rows.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine and `--precision fp16 --quantization fp8` an FP8 engine (see FP8
quantization). In fp16 every weight, the entity-aware attention, GELU and the
classifier run in fp16; the layer-norm statistics stay float32 and the scores
are returned as float32. Engine time at the 128-token profile, TensorRT 11.4:

| GPU | fp32 | fp16 (default) |
|---|---|---|
| B200 | 7.25 ms | 1.46 ms |
| B300 | 7.04 ms | 1.59 ms |

The plan is 826 MiB instead of 1,644 MiB. On 300 held-out entity pairs from
WikiText-2 test sentences, the fp16 scores differ from the float32
Transformers model by at most 0.046 (99th percentile 0.039), with the same top
relation for every pair; KL 7e-6. The fp16 E2E case bounds the score error at
0.1 (measured at most 0.015 on B200 and B300). One example ("Alice lives in
Paris." with Paris as the subject) is a near tie in the reference itself, and
one fp16 build picked the other relation with a 0.004 lower score, so the
fp16 and FP8 cases accept a flip within `top_class_margin` instead of an exact
top relation.

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. No FP8 checkpoint of LUKE
exists, so the recipe follows the small-encoder guideline (ModelOpt and
Edge-LLM public recipes): the encoder linears W8A8.

| Part | Precision |
|---|---|
| key/value (one shared input scale), the word-row queries `query` and `w2e_query` (one shared input scale), attention output, intermediate and output dense of the 24 layers | FP8 e4m3: weight scale per output channel (`amax / 448`, floor 2^-24), static per-tensor input scale |
| the two entity-row queries (two rows each), embeddings, layer norms, GELU, attention products and softmax, relation classifier | fp16 |

The input scales are `max(abs(input)) / 448` over 512 calibration sentences
with two capitalized entity spans from cnn_dailymail (`calibrate_fp8_scales.py`),
stored in `fp8_activation_scales.json` keyed by the model config. A scale
above 20 times the median of its kind would stay fp16 (none did).

Engine time at the 128-token profile, TensorRT 11.4:

| GPU | fp16 | FP8 | speed |
|---|---|---|---|
| B200 | 1.46 ms | 1.38 ms | 1.06x |
| B300 | 1.59 ms | 1.25 ms | 1.28x |

The plan is 516 MiB instead of 826 MiB. On the 300 held-out entity pairs the
FP8 engine picks the same relation as the float32 Transformers model for 98%
of the pairs (KL 0.004, largest probability change 0.28); no output is
non-finite on long, short and random inputs.
The FP8 E2E case bounds the score error at 1.5 and the top-relation gap at 1.0
(measured at most 0.56 and 0.41); activation scales scaled by 0.1 or 0.3 give
score errors of 8.7 and more and fail it.
