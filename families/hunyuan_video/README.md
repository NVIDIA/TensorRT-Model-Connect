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

Native compilation requires ICU. KV caching, parallel sharding,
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

## Quantization

`--quantization fp8` (with the default bf16 precision) runs most transformer
projections as FP8 GEMMs; the default stays `--quantization none`. No ModelOpt
FP8 checkpoint exists for this model, so the build quantizes the original
weights per tensor (`amax / 448`) and reads static input scales from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py`
(max of the input over every step of 36 prompts at this profile). FP8 covers
the image and text q, k, v and both feed-forward projections of dual-stream
blocks 2 to 17 and q, k, v, the MLP input and the output projection of
single-stream blocks 2 to 37. The first and last two blocks of each stack, the
adaLN modulation, the dual-stream attention output projections, the token
refiner, the embedders, the final layer, the text encoders and the VAE stay
bf16. FP8 weights are never stored.

TensorRT 11.5, one request with the default two steps, against the bf16 build:

| GPU | bf16 ms | FP8 ms | FP8 vs bf16 | transformer engine GiB bf16 / FP8 |
|---|---|---|---|---|
| B200 | 23.55 | 20.97 | 1.12x | 23.9 / 17.0 |
| B300 | 23.19 | 20.91 | 1.11x | 23.9 / 17.0 |

Against the PyTorch fp32 pipeline on 12 held-out prompts (1 to 8 steps), FP8
has LPIPS (AlexNet) 0.0037 to 0.0042 per video against 0.0012 to 0.0014 for
bf16, PSNR 38.4 dB, largest pixel error 0.19; no non-finite output. Quantizing
the same projections in every block is not faster and has about 3x that LPIPS;
adding the modulation projections gains about 4% at about 6x the LPIPS.
NVFP4 (the same projections, or only the feed-forward projections with FP8
attention) is not faster than FP8 here and has LPIPS 0.05 to 0.06, so it is
not offered.
