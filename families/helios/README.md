# Helios-Base

`helios` builds [BestWishYsh/Helios-Base](https://huggingface.co/BestWishYsh/Helios-Base)
for the `video_text_to_future_video` Task. A request provides 33 RGB history
frames at the built resolution and a text prompt. The Task returns one 33-frame
future window at 24 fps, with a zero-length conditioning prefix.

The default bundle profile is 384 × 640 with 512 text tokens. Build profiles
accept dimensions divisible by 64, at least 128 pixels per side, and up to
245,760 pixels per frame. The UMT5 encoder and denoiser use BF16. The Wan VAE
and host latent sampling operate in float32.

```sh
trtmc build BestWishYsh/Helios-Base \
  --revision 5c50b6bc90eae9bd815d2a50b0c9877e3fd2cf88 \
  --task video_text_to_future_video --precision bf16 --output helios-base.bundle
```

Load the bundle with the C++ SDK and acquire
`model.task<trtmc::VideoTextToFutureVideo>()`. Pass RGB frame views and, when
available, their timestamps. Configure `num_steps`, `seed`, `guidance_scale`
and `negative_prompt` through the Task configuration fields.

Pass normalized UTF-8 prose to the prompt fields. Supply decoded characters
for HTML entities, repair legacy-encoding corruption, and omit tokenizer
control literals.


## FP8 quantization

`--quantization fp8` quantizes the BF16 denoiser at build time: the self-attention `q`, `k`,
`v`, the cross-attention `q` and both feed-forward projections of blocks 3 to 36 (the
first and last three of the 40 blocks stay BF16). Weights use a per-tensor `amax / 448` scale; activations use static per-tensor
scales from `fp8_activation_scales.json`, calibrated once by `calibrate_fp8_scales.py` on four
public driving and street clips at the default profile. The default stays
`--quantization none`.

```sh
trtmc build BestWishYsh/Helios-Base \
  --revision 5c50b6bc90eae9bd815d2a50b0c9877e3fd2cf88 \
  --task video_text_to_future_video --precision bf16 --quantization fp8 \
  --output helios-base-fp8.bundle
```

Speed is one denoiser evaluation at the default profile with TensorRT 11.5:

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| Denoiser evaluation | 449.7 ms | 344.9 ms (1.30x) | 515.0 ms | 426.5 ms (1.21x) |
| Denoiser plan | 27377 MiB | 19393 MiB | 27377 MiB | 19394 MiB |

On three B300 continuations (50 steps, guidance 5) the FP8 videos have a mean
LPIPS of 0.045 against the BF16 engine; the BF16 engine has 0.025 against
Diffusers. The FP8 E2E case reaches 31.7 dB (B200) and 32.2 dB (B300) video
PSNR against Diffusers (BF16: 34.8 dB on B300). NVFP4 of the feed-forward projections was 1.07-1.10x
faster than FP8 but had 2.5x the FP8 LPIPS, so it is not offered.
