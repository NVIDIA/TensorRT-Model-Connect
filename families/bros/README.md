# BROS

This family builds `naver-clova-ocr/bros-base-uncased` at revision
`0f0e83a58cde75af72e331e6a018cd5bc7ccab31` as an fp16 (default) or FP32 TensorRT
document encoder.
The public `document_tokens_to_token_and_pooled_features` v1.0 Task accepts 1 to 128 token IDs, one normalized
`[left, top, right, bottom]` page rectangle per token, and optional binary
attention masks and segment IDs. It returns each token's 768 features and the
768-element pooled vector. This base checkpoint has no entity-classification head.

Callers tokenize using the checkpoint's BERT vocabulary and repeat each word's
box for its WordPiece tokens. Special-token boxes may be zero rectangles. No
special tokens are inserted by the runtime. The family pads internally with
masked tokens, validates the complete request before execution, and removes
padding rows from returned features. Rebuild older `document_encoding` bundles
for the new Task. The token matrix and pooled vector come from the same engine
call and borrow their result handle. The Task exposes no runtime config keys.

```bash
trtmc encode-document model.bundle --input page.json
```

For example, `page.json` may contain:

```json
{"token_ids":[101,7592,102],"boxes":[[0,0,0,0],[0.1,0.1,0.3,0.2],[0,0,0,0]]}
```

The family owns learned text embeddings, sinusoidal relative box features,
attention geometry, all twelve encoder layers and pooling. It reads the legacy
checkpoint box-module names directly; the upstream test loader explicitly maps
those three names to its current module names and verifies every loaded tensor.
The obsolete unused one-dimensional frequency buffer is not part of execution.
The PyTorch state dictionary is read with `weights_only=True`.

Batch size is one. Other capacities, bf16, quantization, parallel execution,
image/video options and KV caches are rejected. GPU computation uses TensorRT
operators throughout. Select validation with:

```bash
python -m pytest families/bros/tests --e2e-model bros -q
```

Tests compare upstream intermediate tensors, every token and pooled feature on
invoice and paragraph fixtures, sensitivity to changed geometry, masks and
segments, the 128-token boundary, repeated requests, rejection recovery and the
CLI. Runtime plans and validation artifacts stay outside the source branch.

## Precision

The default build is fp16; `--precision fp32` builds the FP32 engine (TF32 off).
In fp16 the weights, embeddings, box projection, attention, GELU and pooler run
in fp16. The sinusoidal box features (angles up to `bbox_scale` radians) and the
layer-norm statistics stay float32, padding mask values are clamped to a finite
fp16 value, and the features are returned as float32, so the runtime is the
same for both precisions.

Engine time per call (128-token capacity, TensorRT 11.5, median of back-to-back
enqueues as in the runtime):

| GPU | FP32 | fp16 | Speed-up |
|---|---|---|---|
| B200 | 1.67 ms | 0.46 ms | 3.6x |
| B300 | 1.60 ms | 0.48 ms | 3.4x |

The plan is 210 MiB instead of 418 MiB. On the 100 receipts of the CORD-v2 test
split (202 requests of 6 to 128 tokens, 8,162 token rows, OCR words and boxes,
some requests with a masked token and two segments) the fp16 features differ
from the float32 Transformers model by 0.0023 to 0.0033 (median) and at most
0.019 relative L2 per token row, lowest cosine 0.9998, pooled vector at most
0.004 (four builds on B200 and B300);
PyTorch in fp16 gives 0.0095 and 0.086. No output was non-finite. The fp16 E2E
case bounds the largest element error at 0.1, the relative L2 error of every
token row at 0.05 and the pooled vector at 0.02 (measured at most 0.013, 0.009 and 0.003 on B200 and B300);
the FP32 case keeps its bounds.
