# ColQwen2 retrieval

This family owns `vidore/colqwen2-v1.0-hf`, revision
`ddc07d2317c80f75fc742b7362ee9ad1912908f9`, through the
`IMultiVectorRetrieval` Task and `trtmc retrieve-embeddings`.

The FP32 profile supports one 224×224 RGB document image or a text query,
with at most 128 tokens including the published prompt and augmentation tokens.
Raw query text is limited to 16 KiB before tokenization.
It returns every normalized 128-dimensional token vector. The family implements
Qwen2-VL temporal patch projection, spatial rotary vision attention, patch
merging, causal text decoding and projection through TensorRT. CPU preprocessing
and NFC byte BPE belong to this family. Native execution requires no Python.

Queries receive the processor's `Query: ` prefix, ten padding-token augmentation
buffers, and a final newline. Images receive the published visual prompt.
The upstream retrieval forward inserts image features before calling the VLM
with `inputs_embeds`; its default rotary positions are sequential for both modes.
This family follows that published behavior. Larger images, batching, custom
position IDs, sharding, quantization and generation are outside the first profile.

```sh
trtmc retrieve-embeddings model.bundle --query "What does this chart show?"
trtmc retrieve-embeddings model.bundle --image document.png
TRTMC_RUNTIME_ROOT=/path/to/native/runtime \
TRTMC_NATIVE_BUILD_DIR=/path/to/native/build \
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colqwen2/tests --e2e-model colqwen2 -q
```

Point `TRTMC_RUNTIME_ROOT` at the directory containing `trtmc` and the runtime
libraries. Build `test_colqwen2_e2e` with `TRTMC_BUILD_TESTS=ON` in
`TRTMC_NATIVE_BUILD_DIR`. Set `TRTMC_BINARY` if the executable is stored outside
the runtime directory.

Tests check native preprocessing and query/document tokenization, every loaded
checkpoint parameter, small-model layer outputs, all token vectors, late
interaction scores, repeated requests, invalid requests and both CLI inputs.
These checks establish implementation parity; they make no dataset retrieval
accuracy or performance claim. The JPEG fixture is a family-local copy of the
repository's CLIP test image.
