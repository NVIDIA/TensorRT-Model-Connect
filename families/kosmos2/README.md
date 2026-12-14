# KOSMOS-2

This owner builds `microsoft/kosmos-2-patch14-224` revision
`e91cfbcb4ce051b6a55bfb5f96165a3bbf5eb82c` for FP32 image-conditioned greedy
text generation. It implements the CLIP vision encoder, feature normalization,
latent cross-attention projection and causal text decoder in TensorRT. Both
inner attention normalization and feed-forward normalization are retained.
The language head uses the checkpoint's tied embedding weights.

The native `IVisionLanguageGeneration` Task accepts HWC RGB floats in [0,1].
It applies the checkpoint's legacy square 224×224 Pillow bicubic resize and
CLIP normalization. Tokenization retains the exact pretrained unigram model,
normalization data, image placeholders, added grounding tokens and decoding
cleanup. SentencePiece and ICU are native build/runtime dependencies. Python
is needed only to build and validate a bundle.

The default sequence capacity is 256, including the image prefix, prompt and
new tokens. The decoder recomputes the causal sequence for each greedy step.
All request buffers are local and overflow is rejected without truncation.
Sampling, chat templates, tensor parallelism and quantization are unsupported.
Generated grounding tags and patch-index tokens remain in the returned text;
the Task does not invent a structured detection result from them.

```bash
trtmc build /path/to/kosmos-2-patch14-224 -o kosmos2.bundle \
  --family kosmos2 --task vision_language_generation --precision fp32 \
  --max-sequence-length 256
trtmc run kosmos2.bundle --runtime-root /path/to/runtime --image image.png \
  --prompt '<grounding> An image of' --max-new-tokens 8
```

Tests use the unmodified Transformers 5.3.0 FP32 eager model. Small model
checks compare vision, projection, image injection, sinusoidal positions,
each decoder layer and logits at 5e-5 absolute/relative tolerance. The real
checkpoint requires exact generated token IDs and decoded text for multiple
images/prompts, repeats, rejection recovery and CLI execution. Native image
processing and multilingual tokenization are checked independently. The photo
fixture is a family-owned copy of the repository's existing detector fixture.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m tools.model_ci validate
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON -DTRTMC_BUILD_FAMILIES=kosmos2
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_kosmos2 \
  kosmos2_e2e kosmos2_tokenizer kosmos2_preprocess
TRTMC_RUNTIME_ROOT="$PWD/build" TRTMC_NATIVE_BUILD_DIR="$PWD/build" \
  TRTMC_BINARY="$PWD/build/trtmc" PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kosmos2/tests --e2e-model kosmos2 -q
```

Stage the pinned snapshot in the local Hub cache and prepare the isolated
Transformers reference through the repository pipeline setup with
`MODEL=kosmos2` before running the E2E command.
