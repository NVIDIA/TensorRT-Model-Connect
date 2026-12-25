# Language Perceiver

This family implements `deepmind/language-perceiver` at revision
`47a1ba43d8198ea10cf9a158fce114953e9441a1` as
`masked_text_to_token_scores` on one GPU, in fp16 by default (see
[Precision](#precision)). Supply pretokenized
Perceiver byte IDs: the vocabulary has 262 entries, bytes use IDs 6–261,
and `[MASK]` is ID 3. All supplied positions, including ID 0, participate
in attention. Raw text tokenization is outside this runtime path.

The graph embeds input IDs and positions, cross-attends 256 learned latents
to the inputs, applies all 26 latent self-attention layers, and decodes
learned position queries against the latents. Decoder queries are independent,
so only requested masked positions are evaluated. The tied input embedding
table projects decoder features to vocabulary logits. LayerNorm uses the
reference modules' epsilon of `1e-5`.

The native Task returns dense logits for masked positions with original
token indices and vocabulary identity `deepmind/language-perceiver`.
The default sequence profile is 1–64 tokens; builders may request up to
the 2048 learned input positions. The manifest qualifies lengths 1, 5, 13,
32, and 64, multiple masks, ID 0, and repeated invocation against the full
independent Transformers FP32 decoder: the fp32 case `language-perceiver` at
`atol=0.001`, `rtol=0.0001`, the fp16 case `language-perceiver-fp16` at
`atol=0.3` plus the same top-1 byte wherever the reference's top-1 margin is
wider than `0.6`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/perceiver/tests --e2e-model perceiver -q
```

Set `TRTMC_PERCEIVER_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_perceiver.so`. The test uses locally cached
checkpoint files when the model directory is omitted.

## Precision

The default precision is fp16: embeddings, projections, attention, GELU and
the vocabulary projection run in fp16, and every LayerNorm computes its
statistics in fp32. The engine still reads int32 IDs and writes fp32 logits,
so the runtime and the bundle format are the same for both precisions.
`--precision fp32` builds the float32 graph with TF32 off.

The 256 latents set the work of every request, so the time does not depend on
the number of input tokens (1 to 64). Engine call as the runtime makes it
(enqueue to completion, no CUDA graph), TensorRT 11.5, both precisions in one
job per GPU:

| GPU | fp32 | fp16 | Speedup | Plan |
|---|---|---|---|---|
| B200 | 4.36 ms | 1.24 ms | 3.5x | 769 -> 388 MiB |
| B300 | 4.13 ms | 1.29 ms | 3.2x | 770 -> 391 MiB |

Quality against Transformers FP32 on 800 windows of the wikitext-103 test
split (64 and 24 bytes with `[CLS]` and `[SEP]`; 400 with whole words masked,
4025 masked bytes; 400 with random bytes masked, 3000 masked bytes), same
top-1 byte and mean KL divergence of the byte distribution:

| Model | Whole words masked | Random bytes masked |
|---|---|---|
| fp16 engine (8 builds, B200 and B300) | 99.1% to 99.6%, KL 4e-5 to 6e-5 | 99.0% to 99.5%, KL 6e-4 to 3.5e-3 |
| Transformers fp16 | 99.7%, KL 2e-5 | 99.7%, KL 2e-4 |
| Transformers bf16 | 96.9%, KL 1.3e-3 | 96.5%, KL 1.2e-2 |

No output is non-finite; the largest hidden-state value on the calibration
text is about 1400. bf16 engines lose more (96% same top-1 byte), so the
default is fp16. Kernel choice differs between fp16 builds and moves the
random-byte KL within the range above; float32 attention scores do not narrow
it.
