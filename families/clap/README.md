# CLAP

This family builds the text tower of CLAP (`laion/clap-htsat-fused` in the
manifests) for the `text_to_embedding` task: a RoBERTa encoder, the CLS pooler,
the two-layer projection and L2 normalisation, one prompt of up to 128 tokens
per call. The audio tower is not built.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the previous
fp32 engine (TF32 off). In fp16 the layer norms take their statistics in fp32,
the padding penalty is finite (-3e4) and the projection and the normalisation
run in fp32. Batch 1, 128-token profile, TensorRT 11.4:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 1.482 | 0.337 | 4.4x | 480.3 / 241.7 |
| B300 | 1.421 | 0.371 | 3.8x | 480.3 / 243.0 |

On 1000 held-out AudioCaps test captions (`d0rj/audiocaps`) the fp16
embeddings have a cosine of 0.99999 or more with PyTorch fp32, and ESC-50
zero-shot classification of 400 clips (`ashraq/esc50`, PyTorch audio
embeddings, `This is a sound of <class>.` prompts embedded by the engine)
gives 86.0% to 86.25% against 86.0% for PyTorch, the same class for 99.75% to
100% of the clips; no non-finite output on
long, repeated and empty prompts.
