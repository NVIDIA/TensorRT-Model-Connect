# Unlimited-OCR

The native FP32 TensorRT family accepts one RGB image and a user instruction through `images_text_to_text`. It encodes the aspect-preserving global view, adds local tiles for images longer than 640 pixels on either side, and combines the projected rows with the checkpoint's learned image separators. The decoder retains the prompt and uses the checkpoint's sliding window for generated tokens.

The E2E test builds the pinned Baidu checkpoint and runs the public native CLI on three labelled printed documents. It compares the recognized text, region type, and box overlap with a fresh Transformers reference. The receipt exercises local tiling.

## Quantization

`quantization="fp8"` (with the default `fp32` precision) stores the routed expert weights of the decoder as FP8 (E4M3), computed from the bf16 checkpoint at build time; there is no published FP8 or NVFP4 checkpoint of Unlimited-OCR. Each of the gate, up and down expert stacks of a layer has one scale (`amax / 448` over all 64 experts). TensorRT cannot gather FP8 constants, so the stack is dequantized in front of the per-token expert gather (weight-only FP8, activations stay FP32). The vision engines, attention, the layer-0 MLP, the shared experts, the router, norms, embedding and `lm_head` are unchanged. A quantized checkpoint, `nvfp4` and other values are refused.

```bash
trtmc build baidu/Unlimited-OCR -o unlimited-ocr-fp8.bundle --quantization fp8
```

TensorRT 11.5, native CLI, 24 held-out document pages (up to 512 new tokens, 9883 tokens), quality against Transformers FP32 teacher-forced over the same tokens:

| Build | B200 request | B300 request | Decoder plan | Bundle | Top-1 | KL |
|---|---|---|---|---|---|---|
| FP32 (default) | 5.39 s | 5.27 s | 10.3 GiB | 13.9 GiB | 99.92 % | 1e-5 |
| FP8 routed experts | 6.15 s (0.88x) | 6.28 s (0.84x) | 3.6 GiB | 7.2 GiB | 99.41 % | 6.0e-4 |

The FP8 build is about half the size and slightly slower: a decode step works on one row, and the fused dequantize and gather of the FP8 expert stacks takes longer than gathering FP32 weights. The three E2E fixtures give the same text and boxes as FP32; in free running, 2 of the 24 pages stay identical to FP32 and the mean character edit distance is 5 %.

Measured and not used:

- FP8 activations (W8A8) on the dense projections (attention q/k/v/o, layer-0 MLP, shared experts): KL 7.4e-3, top-1 98.34 %, no faster, and the receipt box of the E2E test moves (IoU 0.86).
- NVFP4 routed experts (W4A16, dequantized in front of the gather): 2.1 GiB decoder plan, but KL 1.0e-2 (17x FP8) and a slower decode step than FP8. With NVFP4 dense projections too, KL 1.4e-2.
- An FP16 decoder is faster (4.60 s / 4.47 s per page) and keeps KL at 7e-5, but one of the E2E boxes moved in one B200 build, so the default stays FP32.
