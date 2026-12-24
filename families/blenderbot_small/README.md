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
