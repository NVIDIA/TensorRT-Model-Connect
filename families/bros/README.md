# BROS

This family builds `naver-clova-ocr/bros-base-uncased` at revision
`0f0e83a58cde75af72e331e6a018cd5bc7ccab31` as an FP32 TensorRT document encoder.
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

Batch size is one. Other capacities, FP16, quantization, parallel execution,
image/video options and KV caches are rejected. GPU computation uses TensorRT
operators throughout. Select validation with:

```bash
python -m pytest families/bros/tests --e2e-model bros -q
```

Tests compare upstream intermediate tensors, every token and pooled feature on
invoice and paragraph fixtures, sensitivity to changed geometry, masks and
segments, the 128-token boundary, repeated requests, rejection recovery and the
CLI. Runtime plans and validation artifacts stay outside the source branch.
