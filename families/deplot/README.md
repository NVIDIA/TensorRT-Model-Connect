# Deplot

This family builds `google/deplot` revision
`6e76d62430da16986be3426bae32301fb9115397` for chart-to-table generation
through the public `images_text_to_text` v1.0 Task. Rebuild older
`vision_language_generation` bundles. Each call takes a single user message with
one chart image and one text part. The text may be empty.

The supported question is the published instruction:
`Generate underlying data table of the figure below:`. An empty prompt selects
that instruction. The builder renders its header once with the upstream Arial
font at revision `7f29c3755a0de4c552c4b474cef01d10eb3d5e8b` of
`ybelkada/fonts`. The bundle contains the rendered RGB pixels; the font stays
in the ordinary Hugging Face asset cache.

The native runtime owns header composition, Pillow-compatible bicubic byte
resizing, per-image normalization, floating bilinear antialiasing, and the
2048-patch grid. The encoder and cached decoder plans own Pix2Struct math,
including row/column embeddings, unscaled attention, RMS normalization,
gated tanh GELU, and decoder relative-position buckets. All GPU math uses
TensorRT. Input pixels are interleaved RGB floats in `[0, 1]`.

Each call returns generated text and token IDs, including a generated EOS.
The omitted token limit is the smaller of 128 and decoder capacity. A positive
`max_new_tokens` overrides that limit and `eos_token_id` overrides the stop token.

The selected profile uses FP32, batch size one, tensor parallel size one,
2048 patches, and a 256-token decoder capacity. Alternate questions and
quantization are outside this profile. Install `requirements.txt` and
`tests/requirements.txt`, build `trtmc`, `trtmc_model_deplot`, `test_deplot_sdk_cpp`, and
`deplot_preprocess`, and set `TRTMC_RUNTIME_ROOT` to that native build directory.
The test uses the `trtmc` executable in that build directory by default. Set
`TRTMC_BINARY` to the executable path when using a separate CLI installation.
Set `TRTMC_DEPLOT_MODEL_DIR` to the pinned local checkpoint. Cache the pinned
font before an offline build.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/deplot/tests --e2e-model deplot -q
```

Tests compare all small-model encoder values, decoder logits, and cache states
against Transformers 5.3.0 at `5e-5` absolute and relative tolerance. Every
real-image patch value must match upstream preprocessing within `2e-5`.
The benchmark asset `tests/data/sales.png` is the first repository-generated
sales chart produced by the existing `_charts` test fixture.
Two procedural charts must retain their data values and produce exactly the
upstream greedy token IDs and text. Repeat requests, the empty-prompt default,
and rejection recovery use the same loaded native Task. Pillow 13.0.0 pins
header rendering and byte-resize behavior.
