# Language Perceiver

This family implements `deepmind/language-perceiver` at revision
`47a1ba43d8198ea10cf9a158fce114953e9441a1` as
`masked_text_to_token_scores` in FP32 on one GPU. Supply pretokenized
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
independent Transformers FP32 decoder at `atol=0.001`, `rtol=0.0001`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/perceiver/tests --e2e-model perceiver -q
```

Set `TRTMC_PERCEIVER_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_perceiver.so`. The test uses locally cached
checkpoint files when the model directory is omitted.
