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
