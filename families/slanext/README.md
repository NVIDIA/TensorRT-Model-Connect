# SLANeXt wired

This family builds [PaddlePaddle/SLANeXt_wired_safetensors](https://huggingface.co/PaddlePaddle/SLANeXt_wired_safetensors)
at revision `d97b77b5078951c313807747f77ec07beab07e4e` for
`images_text_to_text` with TensorRT, fp16 by default (FP32 with
`--precision fp32`). Provide one wired table
image and an empty prompt. The output is the HTML structure of the table, with
empty cells. Cell text recognition requires a separate OCR model.

The encoder resizes the longest image side to 512 pixels and pads the remaining
area after normalization. The SLA head decodes greedily for up to 501 steps.
The engine uses FP32 for layer normalization statistics and the recurrent state.

## Precision

| Build | Vision encoder | Structure decoder (attention cell, GRU, generator) |
|---|---|---|
| `--precision fp16` (default) | fp16, layer-norm statistics in FP32 | FP32 |
| `--precision fp32` | FP32, TF32 off | FP32 |

The encoder outputs stay FP32 in both builds, so the decoder and the native runtime
are the same. Measured with TensorRT 11.5 (encoder: median of 200 runs; request:
encoder plus the greedy loop with a host round trip per step, median for the two
test tables of 16 and 17 tokens; 64 synthetic wired tables and the two test tables
compared with Transformers 5.16.1 FP32):

| Item | FP32 | fp16 (default) |
|---|---|---|
| B200 encoder | 6.67 ms | 1.49 ms (4.5x) |
| B300 encoder | 6.38 ms | 1.53 ms (4.2x) |
| B200 request, 16 / 17 tokens | 8.16 / 8.25 ms | 3.02 / 3.11 ms (2.7x) |
| B300 request, 16 / 17 tokens | 8.25 / 8.38 ms | 3.44 / 3.55 ms (2.4x) |
| Encoder plan (decoder plan 8.5 MiB in both) | 344 MiB | 173 to 174 MiB |
| Greedy token IDs equal to Transformers FP32 | 66 / 66 | 66 / 66 |
| Encoder feature error vs the FP32 engine (relative L2, mean / largest) | - | 0.0044 / 0.0057 |

No non-finite value in either precision.

Populate the Hugging Face cache and run the pinned end-to-end cases
(FP32 and fp16 manifests, two tables each; both must reproduce the FP32 Transformers
tokens exactly) with the local CLI and runtime installed:

```bash
hf download PaddlePaddle/SLANeXt_wired_safetensors --revision d97b77b5078951c313807747f77ec07beab07e4e
TRTMC_BINARY=/path/to/trtmc TRTMC_RUNTIME_ROOT=/path/to/runtime \
  PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
    families/slanext/tests --e2e-model slanext -q
```

See the repository's [asset licenses](../../ASSET_LICENSES.md) for fixture provenance.

The checked-in reference outputs were generated in FP32 with Transformers 5.16.1.
The E2E binds each reference to the checkpoint revision and the input file sent to
the CLI.

To regenerate a reference, create a separate Python environment with compatible
PyTorch and torchvision builds and Pillow, then install the family reference
requirements and call `reference(checkpoint, image)` from
`families.slanext.tests.reference`. Pass the pinned local snapshot and the
fixture path.

```bash
python -m pip install -r families/slanext/tests/requirements.txt
```
