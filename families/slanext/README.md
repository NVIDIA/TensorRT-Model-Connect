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

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) quantizes the two MLP
projections (`mlp.lin1`, `mlp.lin2`) of the 12 vision encoder blocks; everything else
is as in the fp16 build, and the structure decoder stays FP32. No FP8 checkpoint of
SLANeXt is published, so the original checkpoint is quantized while the engine is
built: per-tensor weight scale `amax / 448`, static per-tensor input scales from
`fp8_activation_scales.json` (max of `abs(input)` / 448 over 160 synthetic wired
tables, written by `calibrate_fp8_scales.py`), fp16 Dequantize. FP8 weights are never
stored. The plan has 24 FP8 GEMMs.

| Item (TensorRT 11.5) | fp16 (default) | FP8, MLP | FP8, MLP and attention projections |
|---|---|---|---|
| B200 encoder | 1.49 ms | 1.45 ms (1.03x) | 1.62 ms (0.92x) |
| B300 encoder | 1.53 ms | 1.37 ms (1.12x) | 1.38 ms (1.11x) |
| B200 request, 16 / 17 tokens | 3.02 / 3.11 ms | 2.97 / 3.06 ms | 3.15 / 3.24 ms |
| B300 request, 16 / 17 tokens | 3.44 / 3.55 ms | 2.81 / 2.90 ms | 3.30 / 3.42 ms |
| Encoder plan | 173 MiB | 120 MiB | 95 MiB |
| Greedy token IDs equal to Transformers FP32 (66 tables) | 66 / 66 | 66 / 66 | 66 / 66 |
| Encoder feature error vs the FP32 engine, mean / largest | 0.0044 / 0.0057 | 0.025 / 0.037 | 0.033 / 0.046 |

Request times include a host round trip per decoder step and vary by a few tenths of
a millisecond between runs; the encoder times are the stable comparison. The
attention projections are not quantized because that made the B200 encoder slower
than fp16. The FP8 E2E cases also bound the encoder feature error against the
Transformers FP32 backbone (at most 0.08; measured 0.020 to 0.022 on B200 and B300), because the clean
test tables keep their exact tokens even with badly scaled activations: with all
input scales times 0.3 the error is 0.13 to 0.15 and times 0.1 it is 0.65, and both
fail.
The reference backbone output and its resized input image are stored in
`tests/references/encoder_features.npz` (Transformers 5.16.1, written with
`tests/reference.py`), so the cases also run with Transformers versions that do not
have SLANeXt.

Populate the Hugging Face cache and run the pinned end-to-end cases
(FP32, fp16 and FP8 manifests, two tables each; all must reproduce the FP32
Transformers tokens exactly) with the local CLI and runtime installed:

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
