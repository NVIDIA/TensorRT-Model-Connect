# Hunyuan Video

Builds `FastVideo/FastHunyuan-diffusers` as a family-owned TensorRT video
pipeline (bf16 by default, `--precision fp32` for fp32 engines). The family owns Llama text features, CLIP pooled conditioning, token
refinement, the dual-stream and single-stream video transformer, flow-matching
Euler updates, and causal video VAE decoding. Native tokenizers preserve the
published prompt template, its 95-position crop, CLIP normalization, special
tokens, and byte BPE behavior within the declared text profile.

The initial profile produces five 64×64 RGB frames. Conditioning uses sixteen
positions after the Llama prompt template, with 111 total Llama positions and
77 CLIP positions. Prompts accept printable ASCII plus tabs and line breaks;
HTML entities must also resolve within that character set. Longer or unsupported
inputs fail explicitly. Generation supports 1–8 steps and embedded guidance
from one through twenty, defaulting to two steps and guidance six. True
classifier-free guidance and negative prompts are outside this profile.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o fast-hunyuan.bundle \
  --family hunyuan_video --task image_generation \
  --max-sequence-length 16 --image-height 64 --image-width 64 --video-num-frames 5
trtmc generate-video fast-hunyuan.bundle --prompt 'A red ball bounces.' \
  --num-steps 2 --guidance-scale 6 --height 64 --width 64 \
  --seed 337 --output video-frames
pytest families/hunyuan_video/tests --e2e-model hunyuan_video
```

The existing `IImageGeneration` Task returns a five-frame `ImageResult` in THWC
order. The CLI writes five PNG frames. A nonnegative seed reproduces native
Gaussian latent generation; seed minus one uses fresh entropy. To replay the
same initial state across implementations, supply 2048 finite float32 values
in `[1,16,2,8,8]` layout with `--initial-latents-raw`.

The manifests pin the checkpoint, Diffusers, Transformers, and text-normalization
versions. The reference uses the original pipeline with every component in
FP32. Raw component checks compare Llama layers, CLIP layers, text refinement,
conditioning, dual blocks, single blocks, and causal VAE stages at 5e-5 absolute
and relative tolerance. Full-checkpoint tests compare every frame sample at
0.0005 absolute and relative tolerance for the fp32 build (the bf16 case states its
own per-sample and mean bounds), then check exact native repeats,
invalid-request recovery, seeded generation, and CLI frame output.

Native compilation requires ICU. Quantization, KV caching, parallel sharding,
variable frame geometry, image conditioning, and longer or non-ASCII text
profiles are outside this implementation. Large plans stream into the bundle
without an additional in-memory serialized copy. Bundle publication consumes
completed staging sections while preserving atomic destination replacement.

## Precision

The default build is bf16: the linear layers of the Llama and CLIP text encoders
and of the transformer, and the VAE convolutions and attention projections, run
as bf16 products from bf16 weights; norms, attention, positional math, the flow
step and every engine input and output stay fp32. `--precision fp32` builds the
previous fp32 engines (TF32 off). TensorRT 11.5, one request with the default
two steps (Llama, CLIP, two transformer calls, two flow steps and the VAE):

| GPU | fp32 ms | bf16 ms | bf16 vs fp32 | bundle GiB fp32 / bf16 |
|---|---|---|---|---|
| B200 | 128.66 | 23.55 | 5.5x | 75.1 / 38.6 |
| B300 | 123.87 | 23.19 | 5.3x | 75.1 / 38.6 |

Against the PyTorch fp32 pipeline on 12 held-out prompts (1 to 8 steps, 60
frames): bf16 LPIPS (AlexNet) 0.0012 to 0.0014 per video on average, PSNR 45.6
to 46.0 dB, largest pixel error 0.10 to 0.11 on the [0, 1] scale; the fp32 build
stays within 4e-5. No non-finite output.
