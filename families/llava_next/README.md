# LLaVA-NeXT Mistral

This family supports [LLaVA-NeXT Mistral 7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf)
through the `images_text_to_text` Task. Build an unquantized FP16 bundle for
one GPU. The context profile supports up to 4096 total tokens and must reserve
room for the AnyRes image features and the generated answer.

A request supplies one user message with a contiguous float32 RGB image in
`[0, 1]` followed by a nonempty question. Generation is greedy. The vision
engine projects the penultimate CLIP patch states. The runtime builds the
global view and tiled views, removes spatial padding, inserts learned newline
features and places the packed rows in the Mistral prompt. A single
strongly typed decoder serves both prompt processing and subsequent tokens.
It keeps compact, per-layer grouped-query keys and values on the GPU.

The CLIP, projector and decoder projections run as FP16 GEMMs with FP32
accumulation, like the Transformers FP16 model. RMS normalization, the
attention scores and softmax, the SwiGLU gate product and the logits stay in
FP32. Compared with FP32 projection GEMMs (TF32 off), this makes a request
(five vision tiles, a 2370-row prompt and 64 generated tokens, TensorRT 11.4)
3.3x faster on B200 and 3.1x faster on B300; a decode step takes 10.0 ms on
B200 and 10.7 ms on B300 instead of 35.2 and 34.1 ms. The engines hold FP16
weights, so the vision and decoder plans shrink from 25.4 to 14.3 GiB. Against the FP32
Transformers model on 6176 teacher-forced held-out tokens, the mean KL
divergence is 0.00004 with 99.8% top-1 agreement. The largest decoder
projection input seen in calibration is about 920, far below the FP16 limit.

The offline test manifest compares native answers and generated token IDs
with the pinned Transformers checkpoint. Fixture provenance is documented
in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Quantization

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  llava-hf/llava-v1.6-mistral-7b-hf \
  --revision 2424fdd47412fccc66d91719126b420e9fbd7065 \
  --precision fp16 --quantization fp8 --output llava-next-fp8.bundle
```

No FP8 or NVFP4 checkpoint of this model exists, so `--quantization fp8`
quantizes the original FP16 checkpoint while it builds the decoder engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe follows the dense-text and VLM guidelines of ModelOpt (language
model only, static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 32 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| `down_proj` of layer 1 (input scale 25 times the median of its kind) | FP16 |
| CLIP tower, projector, image newline, embedding, head, norms, attention core | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 384 COCO validation images with questions and
teacher-forced news and Wikipedia answers (`calibrate_scales.py`). The file is
keyed by the decoder config and the first values of the final norm weight;
other checkpoints raise and point to the calibration tool. The attention is
explicit (FP32 scores, softmax, matmul), so the FP8 Quantize in front of the
attention output projection builds on TensorRT 11.4. The Dequantize writes
FP16 like the unquantized GEMMs; the fused gate/up kernel is turned off.

TensorRT 11.4, same request as above, all variants of a GPU built and timed in
one job (medians of 7 interleaved rounds):

| GPU | Decode step FP16 / FP8 | Prompt FP16 / FP8 | Request FP16 / FP8 | Plans FP16 / FP8 |
|---|---|---|---|---|
| B200 | 9.99 / 8.34 ms (1.20x) | 211 / 200 ms (1.06x) | 916 / 801 ms (1.14x) | 14.3 / 7.9 GiB |
| B300 | 10.67 / 8.30 ms (1.29x) | 203 / 192 ms (1.05x) | 948 / 794 ms (1.19x) | 14.3 / 7.9 GiB |

Against the FP16 Transformers model on 26 held-out COCO images with
questions and teacher-forced answers (6176 tokens; the calibration images and
texts are not reused), the FP8 engine has a mean KL divergence of 0.0044 to
0.0046 and 96.4% to 96.5% top-1 agreement (FP16 engine: 0.00004 and 99.7%).
No non-finite logit occurred in these runs, in 14 greedy captions, or in
noise, black and white images decoded until the 4096-row context was full.

The FP8 E2E cases (`manifests/llava-next-mistral-7b-fp8.json`) require the
expected answer, every native token within 4.0 logit of the FP16 Transformers
top logit when the model is forced through the native tokens, and a mean KL
divergence of the decoder engine below 0.008 on a 64-token teacher-forced
image description (FP8: 0.0016 to 0.0023; activation scales times 0.3: 0.025;
times 0.1: 6.2 to 6.7).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6)
was measured on B300 and is not used: with the MLP in NVFP4 and the attention
in FP8 the decode step is as fast as FP8 (8.35 ms) at 6.6 times the FP8 KL
(0.029); with all projections in NVFP4 it is 1.09x faster than FP8 (7.64 ms)
at 10 times the FP8 KL (0.046).
