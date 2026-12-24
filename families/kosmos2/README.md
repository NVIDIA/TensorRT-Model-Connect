# KOSMOS-2

This owner builds `microsoft/kosmos-2-patch14-224` revision
`e91cfbcb4ce051b6a55bfb5f96165a3bbf5eb82c` for image-conditioned greedy text
generation in fp16 (default) or FP32. It implements the CLIP vision encoder, feature normalization,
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
  --family kosmos2 --task vision_language_generation --max-sequence-length 256
trtmc run kosmos2.bundle --runtime-root /path/to/runtime --image image.png \
  --prompt '<grounding> An image of' --max-new-tokens 8
```

## Precision

`--precision fp16` (default) runs the weights, projections, GELU and residual
stream in fp16; the layer-norm statistics, the image-feature L2
normalization, the attention scores, mask and Softmax, and the engine inputs
and outputs stay FP32, so the runtime and bundle contract are the same for
both precisions. `--precision fp32` builds the FP32 engines (TF32 off).

TensorRT 11.5, GPU time, FP32 -> fp16 (B200 / B300): vision encoder
6.26 -> 1.02 / 5.98 -> 0.94 ms, one decoder step (the whole 256-position
sequence) 15.6 -> 2.00 / 15.0 -> 2.24 ms, a 32-token request 505 -> 65 /
487 -> 73 ms (7.8x / 6.7x); the plans take 3.1 / 3.4 GiB instead of 6.2 GiB.
On 48 held-out ImageNet validation photos with grounding and detailed-caption
prompts (1,672 teacher-forced positions along the FP32 model's greedy output)
the fp16 engines have KL 5.5e-5 / 8.0e-5 against the FP32 model, top-1
agreement 99.7% / 99.6% and no non-finite logit; 44 / 43 of the 48
free-running captions are identical and 96.6% / 94.9% of the FP32 grounding
boxes are reproduced (same phrase, IoU >= 0.5).

## Validation

Tests use the unmodified Transformers 5.3.0 FP32 eager model. Small model
checks compare vision, projection, image injection, sinusoidal positions,
each decoder layer and logits at 5e-5 absolute/relative tolerance. The real
FP32 checkpoint case requires exact generated token IDs and decoded text for
multiple images/prompts, repeats, rejection recovery and CLI execution. The
fp16 case requires every generated token to be within 1.0 of the FP32 model's
largest logit given the same image, prompt and earlier tokens. Native image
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
