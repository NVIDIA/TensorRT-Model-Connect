# SLANeXt wired

This family builds [PaddlePaddle/SLANeXt_wired_safetensors](https://huggingface.co/PaddlePaddle/SLANeXt_wired_safetensors)
at revision `d97b77b5078951c313807747f77ec07beab07e4e` for
`images_text_to_text` with unquantized FP32 TensorRT. Provide one wired table
image and an empty prompt. The output is the HTML structure of the table, with
empty cells. Cell text recognition requires a separate OCR model.

The encoder resizes the longest image side to 512 pixels and pads the remaining
area after normalization. The SLA head decodes greedily for up to 501 steps.
The engine uses FP32 for attention, layer normalization, and recurrent state.

Populate the Hugging Face cache and run the two pinned end-to-end cases with
the local CLI and runtime installed:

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
