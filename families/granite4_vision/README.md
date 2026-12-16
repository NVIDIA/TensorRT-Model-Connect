# Granite Vision 4.1

This family owns `ibm-granite/granite-vision-4.1-4b`, revision
`37d591f06319e8f1638b5adcf58bdf50e0f84f7a`, through the public C11 and C++17 `images_text_to_text` v1.0 Task and `trtmc run --image`. Supply one user message with the image followed by ordinary text. The image may use packed uint8 RGB or float32 RGB in [0,1]. The result owns the decoded text and newly generated IDs after the model is released. The builder accepts the earlier `vision_language_generation` Task name explicitly, and those bundles remain loadable.

The first profile uses FP32 and one 384×384 RGB image. The encoded prefix
(including image and chat-template tokens) and requested greedy output share a
512-token capacity. The family applies the published one-turn chat template and its default system
message to the supplied prompt. The published processor produces two identical
views at this size. All four layerwise and four spatial Q-Former projectors,
image newline packing, eight deepstack injections and scaled Granite decoder
run through TensorRT. CPU image conversion and byte BPE are family owned.
The existing template and thinking flags always leave the published one-turn format in place. Custom system messages, tag expansion, larger or nonsquare images, sampling, sharding and quantization
are outside this profile. Native execution requires no Python or PyTorch.

Install the family requirements and test requirements and cache the pinned
checkpoint or set `TRTMC_GRANITE4_VISION_MODEL_DIR` to its local directory.
Configure the native project with `TRTMC_BUILD_TESTS=ON`. Build `trtmc`,
`trtmc_backend_trt`, `trtmc_model_granite4_vision`, `granite4_vision_e2e`,
`granite4_vision_tokenizer`, and `granite4_vision_preprocess`. Set
`TRTMC_RUNTIME_ROOT` to the directory containing the runtime libraries and
CLI. If the test helpers or CLI live elsewhere, set `TRTMC_NATIVE_BUILD_DIR`
or `TRTMC_BINARY` respectively. Then run:

```sh
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/granite4_vision/tests --e2e-model granite4_vision -q
```

The selected checkpoint test checks every loaded parameter, native preprocessing
and tokenization against Transformers, all eight routes with small deterministic
models, exact generated tokens and text on real and synthetic images, repeated
requests, rejected requests and CLI behavior. It makes no throughput or semantic
accuracy claim. The JPEG fixture is a family-local copy of the repository image
used by the existing CLIP tests.

The standard benchmark uses a lossless copy of the original generated checkerboard and its existing question.
