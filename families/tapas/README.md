# TAPAS Base WTQ

This family builds [google/tapas-base-finetuned-wtq](https://huggingface.co/google/tapas-base-finetuned-wtq)
for the `context_question_answering` Task with one TensorRT device. The engine
builds in fp16 by default (`--precision fp32` builds the FP32 engine). It
implements the WTQ cell selection and aggregation heads.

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
