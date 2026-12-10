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
