# Florence-2 Base

This family builds the original Microsoft Florence-2 Base checkpoint for one
image and the explicit `<CAPTION>` prompt. It uses two FP32 TensorRT engines
and greedy decoding with the checkpoint's special tokens and trigram rule.
The decoder uses the growing prefix, with a capacity of 32 tokens by default.

```sh
trtmc run florence-2-base.bundle --image picture.jpg --prompt '<CAPTION>'
```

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
CLI and public C and C++ SDKs, including repeated requests on the same model.
