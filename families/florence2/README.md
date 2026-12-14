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

For the local checkpoint test, set `TRTMC_FLORENCE2_MODEL_DIR` to the pinned
Microsoft snapshot, including its three reference Python files. Set
`TRTMC_FLORENCE2_REFERENCE_PYTHON` to a separate Python interpreter with
`transformers==4.51.3`, `timm`, `Pillow==13.0.0`, PyTorch and safetensors. The test uses
that interpreter offline to run Microsoft's original implementation.

```sh
pytest families/florence2/tests --e2e-testcase florence-2-base-caption
```

The street and person fixtures come from the repository's YOLOv5 and Sapiens2
tests. The test compares captions and generated token IDs through the native
CLI and public C and C++ SDKs, including repeated requests on the same model.
