# TAPAS Base WTQ

This family builds [google/tapas-base-finetuned-wtq](https://huggingface.co/google/tapas-base-finetuned-wtq)
for the `context_question_answering` Task with one TensorRT device and FP32
precision. It implements the WTQ cell selection and aggregation heads.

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
