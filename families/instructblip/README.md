# InstructBLIP Flan-T5 XL

This family implements `Salesforce/instructblip-flan-t5-xl` revision
`bf9bd58cb3bb06e88c03b80f9cc346b90094bc6d` through the public
`images_text_to_text` v1.0 Task. Pass one user message with an RGB image and
its text instruction. The result owns the generated text and target token IDs.
Rebuild older `vision_language_generation` bundles for this Task.

The encoder plan owns the vision transformer, instruction-conditioned
Q-Former, language projection, T5 encoder, and decoder cross-attention keys
and values. The decoder plan owns one greedy token step and its self-attention
caches. The family runtime owns both tokenizers, RGB preprocessing, request
validation, cache reset, EOS handling, and text decoding. Input pixels are
interleaved RGB floats in `[0, 1]`; the family applies the checkpoint's square
224-pixel bicubic resize and CLIP normalization.

The supported profile is FP32, one image per request, batch size one, tensor
parallel size one, up to 64 Q-Former instruction tokens, and 128 encoder
positions including 32 image-query positions. The default decoder capacity
is 128 tokens. Quantization, other language-model backbones, and alternate
image framing are outside this profile.

Install `requirements.txt` and `tests/requirements.txt`. Transformers 4.52.4
preserves this checkpoint's distinct embedding and output matrices; the
reference uses unmodified upstream models with eager FP32 attention. Build
the `trtmc_backend_trt`, `trtmc_model_instructblip`, `instructblip_e2e` and
`trtmc` targets. Set `TRTMC_RUNTIME_ROOT` to the runtime directory and
`TRTMC_INSTRUCTBLIP_MODEL_DIR` to the pinned local checkpoint. If the test
executables are staged separately, set `TRTMC_NATIVE_BUILD_DIR` to their
build directory. Set `TRTMC_BINARY` to use an existing CLI executable.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/instructblip/tests --e2e-model instructblip -q
```

The selected E2E compares every small-model encoder boundary, decoder logits,
and cache value at `5e-5` absolute and relative tolerance. The real checkpoint
must produce exactly the upstream token IDs and text for different images
and instructions. Native tokenization includes Unicode, unknown, special,
and empty inputs; Pillow preprocessing must agree within `2e-6`. Repeated
requests and rejection recovery use the same loaded native Task.
