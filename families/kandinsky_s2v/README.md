# Kandinsky S2V CLIP prompt token features

This family builds the complete `text_encoder_2` CLIP prompt component of
`kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers`, revision
`80c7440ba6ff1b70223989772e300c4ab9bfbe3a`, for `text_to_token_features`.
It implements all 12 causal attention/QuickGELU blocks, token and position
embeddings, learned normalization and the final normalization in FP32.
The Task returns one 768-dimensional row per supplied token ID, up to 77
positions, without implicit masking of padding IDs. Tokenization is external.

The pipeline's speech encoder, video transformer, scheduler and video VAE
are outside this prompt-feature slice. Root `modular_model_index.json`
identifies this family; the builder also verifies the exact component classes.
Generic metadata discovery reads that standard Diffusers modular identity
when `model_index.json` is absent.

The direct native Task test compares pinned `CLIPTextModel` outputs against
unmodified Transformers 5.2 at lengths 1, 5, 32 and 77, then repeats a short
request, using `atol=0.001`, `rtol=0.0001`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kandinsky_s2v/tests --e2e-model kandinsky_s2v -q
```

Set `TRTMC_KANDINSKY_S2V_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`
to the pinned pipeline root and native build.
