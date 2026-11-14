# Hunyuan Video

Builds `FastVideo/FastHunyuan-diffusers` as a family-owned FP32 TensorRT video
pipeline. The family owns Llama text features, CLIP pooled conditioning, token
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
  --family hunyuan_video --task image_generation --precision fp32 \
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

The manifest pins the checkpoint, Diffusers, Transformers, and text-normalization
versions. The reference uses the original pipeline with every component in
FP32. Raw component checks compare Llama layers, CLIP layers, text refinement,
conditioning, dual blocks, single blocks, and causal VAE stages at 5e-5 absolute
and relative tolerance. Full-checkpoint tests compare every frame sample at
0.0005 absolute and relative tolerance, then check exact native repeats,
invalid-request recovery, seeded generation, and CLI frame output.

Native compilation requires ICU. Quantization, KV caching, parallel sharding,
variable frame geometry, image conditioning, and longer or non-ASCII text
profiles are outside this implementation. Large plans stream into the bundle
without an additional in-memory serialized copy. Bundle publication consumes
completed staging sections while preserving atomic destination replacement.
