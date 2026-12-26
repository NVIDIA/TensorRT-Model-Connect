# TAPAS Base WTQ

This family builds [google/tapas-base-finetuned-wtq](https://huggingface.co/google/tapas-base-finetuned-wtq)
for the `context_question_answering` Task with one TensorRT device. The engine
builds in fp16 by default (`--precision fp32` builds the FP32 engine,
`--quantization fp8` the FP8 engine below). It implements the WTQ cell selection
and aggregation heads.

Pass the question in `question` and the UTF-8 table as a JSON string in
`context`. The table has two fields, `columns` and `rows`. Both column names
and cell values are strings. All rows have the same number of cells as the
header. Each request contains one question and one table. The runtime rejects
tables that exceed the bundle's sequence limit or the checkpoint's row or
column limits.

```json
{"columns":["City","Country"],"rows":[["Berlin","Germany"],["Paris","France"]]}
```

```bash
trtmc run tapas.bundle --prompt 'Which country is Paris in?' \
  --context '{"columns":["City","Country"],"rows":[["Berlin","Germany"],["Paris","France"]]}'
```

The result contains the selected cell text. When the checkpoint chooses an
aggregation, the result prefixes the cells with `SUM > `, `AVERAGE > `, or
`COUNT > `, matching the Transformers table question answering output. Numeric
token features cover decimal and grouped values, English number words and
ordinals. Date annotations are outside the supported preprocessing scope.

## Precision

fp16 is the default. The encoder projections, attention products, softmax and GELU run
in fp16; the embedding sum, every layer norm (statistics and affine term) and the pooler,
cell, column and aggregation heads stay fp32. The engine keeps its fp32 inputs and
outputs, so the runtime and the bundle format do not change. `--precision fp32` builds
the previous FP32 engine (TF32 off).

TensorRT 11.5, one 512-token request, engine time (median of 7 interleaved rounds of 100
runs): fp32 3.37 ms -> fp16 0.60 ms on B200 (5.6x), 3.28 -> 0.57 ms on B300 (5.8x). The
plan shrinks from 423 to 262 MiB (the embedding tables stay fp32).

Quality against Transformers fp32 on 400 WikiTableQuestions validation questions
(`bentrevett/wikitablequestions`, tables of at most 63 rows and 32 columns, encoded by
the Transformers tokenizer to 512 tokens; the scores go through the Transformers
post-processing):

| Engine | GPU | answers equal to Transformers | correct answers | largest cell / column / aggregation score error | non-finite |
|---|---|---|---|---|---|
| Transformers fp32 | | | 197 | | |
| fp32 | B200 | 400 | 197 | 0.002 / 0.0004 / 0.0002 | 0 |
| fp16 | B200 | 400 | 197 | 2.2 / 0.33 / 0.25 | 0 |
| fp16 | B300 | 399 | 197 | 7.7 / 1.3 / 1.7 | 0 |

Cell scores are divided by the checkpoint temperature (0.035), so a cell score error of
2.2 is 0.08 before that division. The fp16 E2E cases (`tapas-base-finetuned-wtq-fp16`)
check the answers and bound the engine's cell, column and aggregation scores against
Transformers at 2.0, 0.5 and 0.5 (measured 0.46, 0.03 and 0.002 on B300).

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) quantizes the original
checkpoint while the engine is built; no FP8 weights are stored. No FP8 checkpoint of
TAPAS exists, so the recipe follows the public FP8 recipes of small text encoders: every
encoder linear W8A8.

| Part | Precision |
|---|---|
| query, key, value, attention output dense, intermediate dense and output dense of all 12 layers | FP8 e4m3: per-tensor weight scale (`amax / 448`), static per-tensor input scale, fp16 Dequantize |
| embeddings, layer norms, attention products and softmax, GELU | as in the fp16 build |
| pooler, cell, column and aggregation heads | fp32 |

The input scales are `max(abs(input)) / 448` over 512 WikiTableQuestions training
questions (`calibrate_fp8_scales.py`, encoded by the Transformers tokenizer to 512 tokens
as above), stored in `fp8_activation_scales.json`. No scale is above 20 times the median
of its kind. FP8 plans are built at optimization level 3 (unquantized plans keep level 1):
level 3 makes the FP8 engine 1.07x faster on both GPUs.

TensorRT 11.5, one 512-token request, engine time: fp16 0.60 ms -> FP8 0.52 ms on B200
(1.16x), 0.57 -> 0.48 ms on B300 (1.18x). The plan is 183 MiB instead of 262 MiB; 84 of
its 98 layers are FP8 kernels.

On the 400 WikiTableQuestions validation questions above, 367 FP8 answers (91.8%) equal
the Transformers answers and 199 are correct (Transformers 197), on B200 and B300, with no
non-finite score. The largest cell score error of a question is 24 on average and 72 at
most (0.8 and 2.6 before the temperature division); the largest aggregation score error
is 28. Leaving the intermediate or the output dense, both, the output dense of layers 9
and 10, or the first and last layers in fp16 keeps 367 to 376 answers equal at 1.01x to
1.20x instead of 1.21x (B300, against the fp16 build at level 3), so every projection
stays FP8. The FP8 E2E cases (`tapas-base-finetuned-wtq-fp8`) check the answers and bound
the cell, column and aggregation score errors at 40, 5 and 2; activation scales
multiplied by 0.1 or 0.3 fail them.
