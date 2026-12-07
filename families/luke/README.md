# LUKE

The `luke` family runs
[studio-ousia/luke-large-finetuned-tacred](https://huggingface.co/studio-ousia/luke-large-finetuned-tacred)
through the `text_entity_pair_to_relation_scores` Task: one text, an ordered
subject and object span, and one score per TACRED relation label. The bundle
holds one engine for a 128-token word profile (8 to 512 at build time) and the
two masked entity rows.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine. In fp16 every weight, the entity-aware attention, GELU and the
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
