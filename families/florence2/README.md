# Florence-2 Base

This family builds the original Microsoft Florence-2 Base checkpoint for one
image and the explicit `<CAPTION>` prompt. It uses two TensorRT engines
and greedy decoding with the checkpoint's special tokens and trigram rule.
The decoder uses the growing prefix, with a capacity of 32 tokens by default.

```sh
trtmc run florence-2-base.bundle --image picture.jpg --prompt '<CAPTION>'
```

The engines build in FP16 by default; `--precision fp32` keeps the FP32
engines. The engine inputs and outputs (pixels, encoder states, logits) stay
FP32. An FP16 build exports the modules on the GPU.

Measured with TensorRT 11.5 (one request through the C SDK, street fixture,
14 tokens, including preprocessing):

| GPU | FP32 | FP16 | Speedup |
|---|---|---|---|
| B200 | 47.8 ms | 25.6 ms | 1.9x |
| B300 | 59.1 ms | 34.1 ms | 1.7x |

The encoder runs 4.3x to 4.8x faster and a decoder step 2.5x to 2.6x faster;
the bundle shrinks from 887 to 524 MiB. On 200 COCO validation images the FP16
captions equal the Transformers FP32 captions on 95% to 98.5% of the images,
the next token under teacher forcing agrees on 99.6% to 99.9% of the steps
(mean KL at most 3e-5), and no logit is non-finite.

The checkpoint must include the original `model.safetensors`, processor and
tokenizer files. The exporter translates the parameter keys and requires
strict loading. It uses the built-in Transformers implementation.

The checkpoint test reads the pinned Microsoft snapshot and its three reference
Python files from the local Hugging Face cache. `TRTMC_FLORENCE2_MODEL_DIR` can
point directly to that snapshot. Run the following setup to install the reference
dependencies in a separate interpreter. For an existing interpreter with the
same requirements, set `TRTMC_FLORENCE2_REFERENCE_PYTHON` to its path.

```sh
MODEL=florence2 python -m tools.ci pipeline setup
pytest families/florence2/tests --e2e-testcase florence-2-base-caption
```

The street and person fixtures come from the repository's YOLOv5 and Sapiens2
tests. The test compares captions and generated token IDs through the native
CLI and public C and C++ SDKs, including repeated requests on the same model,
for the FP16 and the FP32 build (`--e2e-testcase florence-2-base-fp16-caption`).
