# RFD4-Proteina atom37 structure decoder

This family builds the complete local-latent decoder from
`nvidia/RFD4-Proteina-Diffusers`, revision
`92fc3ae50e336b2ec59c713c19cfd43e5d3e923b`, for
`molecular_document_to_structure` in FP32. It includes all 12 adaptive
attention/transition blocks, input features and the residue, coordinate and
atom-presence heads. Protein classes 1–21 and their exact atom37 slot labels
come from the published vocabulary. Native postprocessing preserves backbone
CA positions, applies sequence conditions and atom masks, and emits mmCIF
coordinates in Angstrom. Confidence is absent for this decoder.

The input encoding is `json`, with a single prepared protein chain:

```json
{
  "format": "rfd4-proteina-local-latents-v1",
  "ca_coors_nm": [[0.0, 0.0, 0.0]],
  "z_latent": [[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]],
  "condition_sequence": [0]
}
```

`ca_coors_nm` and the 32-dimensional local latents have the same residue
count. Sequence value zero lets the decoder choose a residue; values 1–21
fix the published protein class. All residues are real, emitted, supported
protein tokens. The default native profile spans 1–64 residues. Other token
types, fixed context groups, CIF feature preparation, the VAE encoder and
the stochastic flow sampler are outside this decoder slice. There are no
runtime Config keys. Output metadata includes residue classes, emission and
atom masks alongside the mmCIF structure.

The direct native Task test compares all decoded coordinates, residue types
and masks against unmodified Diffusers 0.43 `RFD4ProteinaAutoencoder.decode`
for 1, 7, 32 and 64 residues plus a repeated short profile. FP32 coordinate
acceptance is `atol=0.001`, `rtol=0.0001` in nanometers; discrete outputs must
match exactly. Checkpoint tensors are strictly loaded by the reference.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rfd4_proteina/tests --e2e-model rfd4_proteina -q
```

Set `TRTMC_RFD4_PROTEINA_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`
to the pinned pipeline root and native build.

## Why the decoder stays FP32

The decoder is built in FP32 with TF32 disabled. Reduced precision was
measured on TensorRT 11.5.0.63 (B200 and B300, batch 1, the four profile
configurations 1, 7, 32 and 64 residues, each plan in its own CUDA graph,
median of 9 interleaved rounds) and none of the variants holds the
`atol=0.001` nm coordinate acceptance of this family:

| Variant | Time, 1 to 64 residues (ms) | Max coordinate error (nm) | Residue classes equal | Atom masks equal |
|---|---|---|---|---|
| FP32 (shipped) | 1.50 to 1.77 | 0.000017 | 1.00 | 1.00 |
| FP32 with TF32 | 1.44 to 1.70 | 0.000036 | 1.00 | 1.00 |
| fp16 GEMM islands | 0.54 to 0.61 | 0.021 to 0.046 | 0.92 to 1.00 | 0.92 to 1.00 |
| FP8 all linears | 0.59 to 0.70 | 0.20 | 0.58 | 0.42 |
| FP8 attention projections only | - | 0.144 | 0.92 | - |
| FP8 block projections only | - | 0.133 | 0.75 | - |
| FP8 transition projections only | 1.14 to 1.25 | 0.066 | 0.75 | - |

Reference: unmodified Diffusers 0.43 `RFD4ProteinaAutoencoder.decode` in
FP32 on the same inputs, 12 fixtures.

FP8 is 2.4x to 2.9x faster than FP32 but its coordinate error is 66x to 200x
the acceptance, and the discrete outputs flip: on the full-FP8 build only 58%
of the residue classes and 42% of the atom masks match the reference, so the
emitted structures are different molecules. Restricting FP8 to one group of
projections keeps most of the error and loses most of the speed, because the
decoder spends its time in 768-wide GEMMs over 1 to 64 residues, where
quantize and dequantize cost as much as the GEMM. No FP8 or NVFP4 checkpoint
and no official quantization config exist for this model, and the activation
range of the latent conditioning is wide: 28 of the calibrated projection
inputs of the output heads are exactly zero for an unconditioned document, so
a static per-tensor scale cannot cover both cases.

A 16-bit default is not shipped for the same reason: fp16 GEMM islands are
2.8x faster but reach 0.021 to 0.046 nm of coordinate error, 21x to 46x the
acceptance, and flipped the residue classes of 1 of the 12 fixtures.
