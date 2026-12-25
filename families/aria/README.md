# Aria Family

Self-contained TensorRT-Model-Connect family for [rhymes-ai/Aria](https://huggingface.co/rhymes-ai/Aria) (`AriaForConditionalGeneration`), serving `images_text_to_text`.

## Architecture

- **Vision + Projector engine (`vision.plan`)**: `Idefics3VisionModel` (27-layer ViT, patch size 14, 980x980 or 490x490 padded input with patch attention mask and bucketized 2D position embeddings) followed by `AriaProjector` (cross-attention resampler mapping 4900 patches to 256 visual tokens or 1225 patches to 128 visual tokens, plus two-layer GELU MLP).
- **Language decoder engine (`decoder.plan`)**: single-token `AriaTextForCausalLM` (28-layer RoPE self-attention + Mixture-of-Experts with 64 routed top-6 SwiGLU experts and 2 shared SwiGLU experts, BF16 default or FP32).
- **Native runtime (`trtmc_model_aria`)**: Pillow-matched bicubic image preprocessing, bucketized vision position IDs, SentencePiece BPE tokenizer with Aho-Corasick added-token matching, Aria chat template formatting, KV-cache management, and sampling through `IImagesTextToText`.

## Test Assets

See [`ASSET_LICENSES.md`](../../ASSET_LICENSES.md) for the provenance and license of `tests/data/test_img.png`.

## FP8 / NVFP4 quantization study (not shipped)

The decoder stays BF16. No ModelOpt FP8 or NVFP4 checkpoint of `rhymes-ai/Aria` exists on the Hub (the community FP8 export uses dynamic per-token activations in the compressed-tensors format, which TensorRT cannot consume), so the study quantized the BF16 checkpoint at build time. Only the language model was quantized; the vision tower, projector, router, embeddings, `lm_head` and norms stayed BF16.

Measured with TensorRT 11.5.0.63, default build (capacity 4096, decoder optimization level 1). Speed is the time of one decoder step (the decoder runs one token per step for prefill and decode). Quality is against the Hugging Face BF16 model: KL and top-1 agreement on 24 held-out text windows (WikiText-2, CNN/DailyMail, 256 tokens) and 16 COCO image prompts (32 answer tokens, Hugging Face greedy answer teacher-forced), plus exact match of the greedy answers. Activation scales came from 64 COCO image prompts and 64 CNN/DailyMail windows. No NaN in any build.

| Build | Plan size | Step B200 | Step B300 | Text KL | Image KL | Text top-1 | Greedy answers equal |
|---|---|---|---|---|---|---|---|
| BF16 (default) | 46.8 GiB | 11.96 ms | 11.59 ms | 0.0035 | 0.0011 | 0.968 | 7/16 |
| FP8 routed experts (W8A16) | 25.5 GiB | 15.07 ms (0.79x) | 14.88 ms (0.78x) | 0.0056 | 0.0019 | 0.962 | 5/16 |
| FP8 routed experts + attention + shared experts (W8A8) | 24.1 GiB | 14.83 ms (0.81x) | 14.59 ms (0.79x) | 0.0141 | 0.0047 | 0.943 | 5/16 |
| NVFP4 routed experts (W4A16) | 17.5 GiB | 16.13 ms (0.74x) | 15.75 ms (0.74x) | 0.0265 | 0.0082 | 0.926 | 1/16 |

Why it is not shipped:

- Every quantized build is slower than the BF16 default on both GPUs. The routed experts are picked per token with a Gather; TensorRT refuses a Gather on FP8 / FP4 constants, so the graph dequantizes the whole expert stack and gathers from it. TensorRT fuses this into one dequantize+gather kernel that writes a BF16 copy of the six picked experts, and that kernel is about twice as slow as the BF16 gather it replaces (0.22 ms against 0.11 ms per layer on B200). Optimization level 3 (15.01 ms on B200) and turning off quantize propagation (15.35 ms on B300) did not help; re-quantizing the gathered experts for an FP8 GEMM does not build ("Could not find any implementation"), and a dynamic Slice of an FP8 constant is refused.
- The step is dominated by attention, not by the weights: the attention over the full 4096-row cache takes about 0.23 ms per layer (about half of the step), and it is the same in all builds. So even a fast FP8 expert path would gain little at batch 1.
- Quality: W8A8 attention and shared experts add more KL (0.0141, 4x the BF16 engine) for 2 % speed; NVFP4 experts give 4.7x the FP8 KL.
