# BlenderBot Small 90M

This family runs [facebook/blenderbot_small-90M](https://huggingface.co/facebook/blenderbot_small-90M) through the native `conditional_text_generation` Task. It accepts a prompt or source token IDs and returns generated text and token IDs. Use the official PyTorch checkpoint at revision `bbf60f5f68fd8789ac04bd1c20712233f3dc899f`.

Install the [family build dependency](requirements.txt) into the builder environment before building. The runtime bundle embeds the checkpoint's BPE vocabulary and merges. Inference needs only the bundle, the family library, and the TensorRT backend.

```bash
python -m pip install -r families/blenderbot_small/requirements.txt
trtmc build facebook/blenderbot_small-90M --revision bbf60f5f68fd8789ac04bd1c20712233f3dc899f --output blenderbot-small.bundle
trtmc run blenderbot-small.bundle --prompt "My dog loves going to the park. Do you have any pets?" --max-new-tokens 48
```

The TensorRT builder targets one GPU and one request at a time. FP16 is the default precision; `--precision fp32` builds the original FP32 graph. In FP16 the projections, attention matrix products and LM head run in FP16, while LayerNorm, softmax, GELU, residual adds and the logits run in FP32. An encoder plan computes the source representation once. A causal decoder plan consumes that representation and the accumulated output prefix. Both source and output are bounded by the bundle's `max_sequence_length`, up to the checkpoint's 512 positions. The runtime rejects inputs above the bound.

Generation is deterministic greedy decoding with the checkpoint's decoder start, minimum length, repeated n-gram restriction, and forced EOS. The Hub generation defaults use beam search. Set `num_beams=1`, `do_sample=False`, and the same `max_new_tokens` when comparing with Transformers. The result includes EOS when one is generated, excludes the initial decoder start token, and omits special tokens from decoded text.

## Quantization

The builder accepts only `quantization="none"`. FP8 was measured and is not shipped: it is not faster and it changes the next-token choice too often. No ModelOpt FP8 or NVFP4 checkpoint of this model exists, so the measurement quantized the FP16 build itself: per-tensor FP8 weights (`amax / 448`) and static per-tensor FP8 inputs calibrated on 24 other prompts, on every encoder and decoder projection (`q`, `k`, `v`, `out_proj`, `fc1`, `fc2`) or on `fc1` and `fc2` only. Embeddings, attention matrix products and the LM head stayed FP16.

Measured with TensorRT 11.5.0.63, max sequence length 128, 32 prompts teacher-forced along the Transformers FP32 greedy answer (783 positions):

| Build | KL mean B200 / B300 | Top-1 B200 / B300 | Engines | 48-token request B200 / B300 |
|---|---|---|---|---|
| FP16 (default) | 2.5e-6 / 6.7e-6 | 99.9% / 99.5% | 225 MiB | 65.2 / 89.0 ms |
| FP8, all projections | 1.1e-2 / 1.1e-2 | 92.1% / 92.1% | 169 MiB | 65.9 / 91.5 ms |
| FP8, `fc1` and `fc2` | 6.1e-3 / 6.1e-3 | 94.3% / 94.4% | 193 MiB | 68.3 / 91.4 ms |

The request time is the encoder plus 48 decoder runs over the growing prefix (the decoder has no KV cache), driven from Python. The model is small, so the GEMMs are a small part of the time and the request is no faster in FP8. NVFP4 is not offered.
