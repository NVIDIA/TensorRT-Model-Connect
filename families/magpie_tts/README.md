# MagpieTTS

This family builds `nvidia/magpie_tts_multilingual_357m` (a NeMo `.nemo`
archive) for `text_to_speech`: a text encoder engine (6 layers), an
autoregressive decoder engine (12 layers with KV cache and cross-attention,
8 codebook tokens per frame) and a NanoCodec engine that turns codes into a
22 kHz waveform. The native runtime prefills the baked speaker context, then
runs two decoder passes per frame (conditioned and unconditioned, for
classifier-free guidance). The manifests build fp32; fp16 is also supported,
and FP8 on the fp16 build (`quantization=fp8`, see "FP8 quantization").

## Speech Task SDK

The bundle supports `text_to_speech` and `streaming_text_to_speech` v1.0.
Both accept a UTF-8 transcript, with the language omitted or set to `en`.
This native profile uses its baked English IPA tokenizer and the first stored
speaker context. The NeMo checkpoint also supports other languages and speaker
indices. [Pinned model card](https://huggingface.co/nvidia/magpie_tts_multilingual_357m/blob/34d7e40da85cabc97f92198889b65cea27bc7fd1/README.md)

The complete result owns mono Float32 PCM at 22,050 Hz. The streaming callback
receives ordered chunks at the same rate. Returning false stops delivery at that
chunk. In tensor-parallel execution a stopped rank continues the decoder work
needed by its peers. A subsequent request can reuse the same model. The
`max_new_tokens` budget counts codec frames. Omitting it selects 128, and an
explicit nonpositive value selects 512. Both are limited by the remaining
decoder cache. `seed` selects the native sampler seed and `chunk_frames`
sets the streaming delivery interval (32 codec frames by default). The codec
holds back four frames for context, then releases the remaining samples at
the end of the stream, including when it ends at a chunk boundary. During a
distributed load, ranks share their initial sampler seed so an unseeded call
also produces one consistent sequence.

Existing `audio_generation` bundles retain their original CLI and support
the two public Tasks. The `trtmc generate-audio` command writes a WAV file
for ordinary synthesis and raw Float32 PCM for `--stream true`.

The [intelligibility contract](reference/intelligibility.json) selects the
200 English SeedTTS sentences, the Whisper checkpoint revision, and the
corpus word error rate gate for qualification.

## Decoding

Keep the default `greedy: false` in `runtime.json` (top-k sampling,
temperature 0.6, top-k 80, classifier-free guidance 2.5). Greedy decoding
(`greedy: true`, argmax of every codebook) is less accurate for this model,
also in the reference implementation. On 13 test sentences
(whisper-large-v3-turbo WER against the text):

| Decoding | NeMo reference | Native runtime (TensorRT 11.4, B200 and B300) |
|---|---|---|
| Sampling (default) | 1.2% | 2.35% |
| Greedy | 9.4% (10.0% to 11.2% without guidance) | 9.4% |

Many top-2 logit margins are below 0.05, so greedy picks follow small numeric
differences: two NeMo greedy runs on the same GPU already give different
codes. The native greedy loop is deterministic (two runs give bit-identical
audio). It uses the same decode attention mask, attention-prior update and
EOS rules as the sampling loop and checks EOS after every frame.

fp16 bundles compute the NanoCodec length masks in fp32. Sample positions
reach 512 x 1024, above the fp16 limit (65504), and an fp16 mask turned the
audio into NaN from frame 63 on.

## Context prefill

The decoder plan has two optimization profiles: profile 0 for the one-frame
decoder step and profile 1 for a block of up to 110 frames (the baked speaker
context). The native runtime runs each phase in its own execution context: it
writes the first 109 context frames into the conditioned and unconditioned KV
caches with one profile-1 call each, then runs the last context frame and all
generated frames through the profile-0 context. Before, it ran all 110 context
frames one step at a time, twice, and ran every decoder step in the profile-1
context. Tensor-parallel bundles keep the one-step path.

Measured with the native runtime, fp32 manifest bundle, TensorRT 11.4, seed 42,
median of 15 interleaved runs of each sentence (5 rounds of 3), one process per
variant and round after one warm-up request. Time is to the full waveform
(encoder, decoder and codec). Sentences: short (48 frames), medium (91 frames)
and long (295 to 309 frames, the premerge prompt).

| GPU | Sentence | Before | Batched prefill only | This change | Speedup |
|---|---|---|---|---|---|
| B200 | short | 895 ms | 335 ms | 302 ms | 2.97x |
| B200 | medium | 1132 ms | 572 ms | 509 ms | 2.22x |
| B200 | long | 2255 ms | 1770 ms | 1496 ms | 1.51x |
| B300 | short | 861 ms | 328 ms | 309 ms | 2.79x |
| B300 | medium | 1088 ms | 558 ms | 521 ms | 2.09x |
| B300 | long | 2242 ms | 1730 ms | 1580 ms | 1.42x |

"Batched prefill only" keeps the decoder step in the profile-1 context. The
context prefill (both caches) goes from 572 ms to 11 ms (B200) and from 550 ms
to 11 ms (B300). The two decoder passes of a frame go from 5.33 to 4.67 ms
(B200) and from 5.12 to 4.83 ms (B300) when the step runs in its own profile.
TensorRT 11.1 (B300): 2.84x, 2.10x and 1.42x.

Output: with the default sampling, 11 of 13 test sentences give bit-identical
audio, and all 13 whisper-large-v3-turbo transcripts are identical to the
one-step path (WER 2.35% for both). The other sentences change because a few
logits differ in the last bits and a sample flips. No non-finite samples.

## Cross-attention K and V

The cross-attention K and V of a decoder layer depend only on the encoder
output (2048 padded rows). Single-GPU bundles carry a `cross_kv.plan` that
applies each layer's memory LayerNorm and K and V projections to the encoder
output, with the same ops and dtypes as the decoder used. The runtime runs it
once per request for the text and once for the classifier-free-guidance null
text, and binds the per-layer K and V rows to the decoder's `cross_k_<i>` and
`cross_v_<i>` inputs, which now have shape [2048, 128] (xa_n_heads x
xa_d_head) in the layer's compute dtype. Before, every decoder step normalized
and projected all 2048 rows in every layer. Padded rows are zero in both
cases. Bundles without `cross_kv.plan` (built before this change, and
tensor-parallel bundles) keep the old inputs and path. The decoder with
projected inputs is stored as `decoder.cross_kv.plan` instead of
`decoder.plan`, so a runtime from before this change stops at load with
`bundle section is missing or empty: decoder.plan` instead of binding the raw
encoder output to it.

Same measurement as "Context prefill" (TensorRT 11.4, fp32 manifest bundle):

| GPU | Sentence | Before (prefill change only) | This change | Speedup | vs one-step prefill |
|---|---|---|---|---|---|
| B200 | short | 302 ms | 276 ms | 1.09x | 3.24x |
| B200 | medium | 509 ms | 464 ms | 1.10x | 2.44x |
| B200 | long | 1496 ms | 1341 ms | 1.12x | 1.68x |
| B300 | short | 309 ms | 287 ms | 1.08x | 3.00x |
| B300 | medium | 521 ms | 486 ms | 1.07x | 2.24x |

The two decoder passes of a frame go from 4.67 to 4.17 ms (B200) and from
4.83 to 4.44 ms (B300); fp16 bundles: 2.93 to 2.65 ms and 2.83 to 2.64 ms. On
B300 the long sentence ends at 295 frames instead of 309 (one sample flips),
so its time is not compared. TensorRT 11.1 (B300): 4.84 to 4.52 ms per frame.
The fp32 decoder plan is 394 MiB instead of 403 MiB, plus 9 MiB for
`cross_kv.plan`. The runtime's cross-attention buffers take 50 MiB instead of
302 MiB.

Output: all 13 whisper-large-v3-turbo transcripts are identical (WER 2.35%),
no non-finite samples. On B300, 12 of 13 sentences give bit-identical audio.
On B200, 12 of 13 have the same length and differ by at most 1.1e-3 (the
codec plan of the separately built bundle picks other kernels).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint at build
time. The default build is unchanged (fp32, no quantization). FP8 with fp32, with
`fp32_layers`, with tensor parallelism and with an already quantized checkpoint
(scale or amax tensors) is refused, and so is a model config without calibrated
scales.

```sh
trtmc build nvidia/magpie_tts_multilingual_357m -o magpie-tts-357m-fp8.bundle \
    --revision 34d7e40da85cabc97f92198889b65cea27bc7fd1 \
    --task audio_generation --precision fp16 --quantization fp8 --max-sequence-length 512
```

### Recipe

No FP8 or NVFP4 checkpoint of MagpieTTS exists and no official quantization
config exists for it. Each quantized projection is built as
`input -> Quantize -> Dequantize(fp32) -> MatMul <- Dequantize(fp32) <- FP8 weight`,
and the result is cast back to fp16.

| Choice | Decision |
|---|---|
| Quantized (101 projections) | encoder `w_q`, `w_k`, `w_v` (6 layers); decoder self-attention `w_q`, `w_k`, `w_v`, cross-attention `cross_w_q`, `cross_w_o` and the feed-forward `w_fc1`, `w_fc2` (12 layers), except layer 5 `w_fc2` |
| fp16 | self-attention output projections (an FP8 Quantize right after the fused attention does not compile on TensorRT 11.4), cross-attention K/V (computed once per sentence in the cross K/V plan, no time to gain), layer 5 `w_fc2` (outlier: input scale 24x the median, above the 20x rule), the encoder convolution feed-forward, embeddings, norms, the output projection, the NanoCodec |
| Weight scale | per tensor, amax / 448, at build time (FP8 weights are not stored) |
| Activation scale | static, per tensor: max(abs(input)) / 448 recorded while the fp32 engines synthesize 64 LibriSpeech validation transcripts with the runtime's loop (`openslr/librispeech_asr` revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`); stored in `fp8_activation_scales.json`, keyed by the model config |
| Dequantize type | fp32: with fp16 Dequantize outputs the FP8 GEMM can overflow fp16 once an output exceeds about 65504 x input scale x weight scale |
| Build option | TensorRT's fused dual-GEMM pattern is turned off when the TensorRT build lists it |

### Results

TensorRT 11.4.0.106, B200 / B300, native runtime (`trtmc generate-audio`), 100
LibriSpeech `clean/test` transcripts (40 to 160 characters; calibration used the
validation split), same seed per sentence. Speed is the CLI wall time including
the bundle load, divided by the audio length (median); WER is from
`openai/whisper-large-v3-turbo` against the text.

| Bundle | ms per second of audio | vs fp32 | bundle (MiB) | WER vs text | sentences with WER above 0.5 | non-finite audio |
|---|---|---|---|---|---|---|
| fp32 (default) | 534 / 525 | - | 981 | 1.73% / 1.73% | 0 / 0 | 0 |
| fp16 | 405 / 420 | 1.32x / 1.25x | 532 | 1.38% / 1.44% | 0 / 0 | 0 |
| FP8 | 408 / 420 | 1.31x / 1.25x | 449 | 1.56% / 1.44% | 0 / 0 | 0 |

The speedup over the fp32 default comes from the fp16 build; FP8 is 0.99x to
1.00x of fp16 end to end and makes the bundle 16% smaller (54% against fp32).

Decoder agreement with the original-precision (fp32) engines, teacher-forced on
the greedy codes of the fp32 decoder (120 frames, 8 codebooks, prompt of the E2E
case; B200 and B300, four builds): codebook top-1 agreement 0.778 to 0.789 and
mean KL 0.018 for FP8, against 0.993 and below 0.0001 for fp16 (on the prompt of the fp16
case). FP8 changes about one in
five codebook choices: the audio stays as intelligible as fp16 (WER above), but it
is not the same model output. No non-finite logit.

### Test

The premerge case `magpie-tts-357m-fp8` runs the FP8 bundle through the native
runtime with the family's audio check (Whisper transcript within a normalized edit
distance of 0.15 of the prompt), then runs the bundle's encoder, cross K/V and
decoder plans from Python, teacher-forced against fp32 engines built from the
checkpoint: codebook top-1 agreement at least 0.65 and mean KL at most 0.06.

| Build | Edit distance | Top-1 | Mean KL | Result |
|---|---|---|---|---|
| FP8 | 0.03 | 0.778 to 0.789 | 0.018 | pass |
| activation scales x0.1 | 0.97 | - | - | fail (audio check) |
| activation scales x0.3 | 0.03 | 0.337 | 0.49 | fail (teacher-forced check) |
| activation scales x3 | 0.03 | 0.791 | 0.016 | pass (larger scales only lose resolution near zero in e4m3) |

The audio check alone does not catch the x0.3 build; the teacher-forced check does.

### NVFP4

NVFP4 was built for the same projections, with dynamic activation quantization
in blocks of 16. It is slower than fp16 at batch 1 (1.132 vs 1.091 ms per step
on B300, TensorRT 11.1). The dynamic quantize kernels add 0.17 to 0.25 ms per
step, and the GEMMs are too small to gain from 4-bit weights.

## Findings of the FP8 study (not quantization)

Two changes would make synthesis much faster, but they are not part of this
study:

- The decoder engine has a batched prefill profile (profile 1). The runtime
  did not use it: it ran the 110 context frames one step at a time, twice
  (conditioned and unconditioned). This was 55% to 75% of the time of a short
  or medium sentence. In the study, the batched profile prefilled 110 rows in
  1.46 ms (fp16, B300). The sequential path took about 358 ms. The fp16 KV
  cache matched to a relative error of 6e-4. The runtime now uses it (see
  "Context prefill").
- The cross-attention K and V projections of the 2048 padded encoder rows were
  recomputed in every decoder step. Computing them once per sentence in a
  separate engine (0.11 ms) makes the step 13% faster (1.091 to 0.953 ms, CUDA
  graph, B300, TensorRT 11.1). Single-GPU bundles now do this (see
  "Cross-attention K and V").

With FP8, the batched prefill and the sequential prefill disagree more: KV
relative error 3.8% (fp16: 0.06%). The activation scales are static, so this is
not explained. It was not reduced to a TensorRT repro.
