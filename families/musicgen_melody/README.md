# MusicGen Melody Family

Native TensorRT text-to-audio support for
[`facebook/musicgen-melody`](https://huggingface.co/facebook/musicgen-melody)
(`MusicgenMelodyForConditionalGeneration`), serving the `text_to_audio` Task
(`trtmc::TextToAudio`) and `generate-audio` CLI.

## Architecture

MusicGen Melody combines three components:

- **Text encoder (`text.plan`)**: T5-base encoder (12 layers, `d_model=768`) +
  `enc_to_dec_proj` (`768 -> 1536`), running in FP32.
- **Decoder (`decoder.plan`)**: 48-layer causal decoder-only Transformer
  (`hidden_size=1536`, 24 heads, `ffn_dim=6144`, 4 delayed codebooks, vocab
  2048). Unlike standard MusicGen (cross-attention), MusicGen Melody prepends
  projected chroma conditioning (`chroma_length=235`, using the null one-hot
  chroma `[1, 0, ..., 0]` for text-only generation) and projected text states
  directly in front of the delayed audio token embeddings before adding
  sinusoidal positional embeddings.
- **Audio codec (`codec.plan`)**: 32 kHz mono non-causal EnCodec decoder (4
  codebooks, 2-layer LSTM, upsampling ratios `[8, 5, 4, 4]`, 640 samples/frame),
  running in FP32.

## Precision

`precision="fp16"` (default) executes interior decoder self-attention linear
projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) in FP16 and the interior
MLP (`fc1 -> GELU -> fc2`) in BF16 (FP32 accumulation; FP16 risks pre-GELU
overflow and loses accuracy in the 6144-wide down projection), while keeping
decoder edge layers `(0, 1, 46, 47)`, all LayerNorms, attention
scores/masks/softmax, residual additions, embeddings, and codebook logits in
FP32, with TF32 enabled for the decoder only. The decoder is built at TensorRT
optimization level 3. The T5 text encoder (`text.plan`) and EnCodec decoder
(`codec.plan`) always build in FP32 with TF32 disabled. `precision="fp32"`
builds an all-FP32 decoder with TF32 disabled.

TensorRT 11.5, decoder step (one forward of the 2 x (235 + 64 + length) rows),
FP32 MLP (previous `fp16` build) against the BF16 MLP; guided-score KL and top-1
agreement against FP32 Transformers under teacher forcing on its greedy tokens,
8 prompts:

| GPU | `max_sequence_length` | Step, FP32 MLP | Step, BF16 MLP | Speedup | KL | Top-1 agreement |
|---|---|---|---|---|---|---|
| B200 | 54 | 7.79 ms | 6.35 ms | 1.23x | 0.00002 -> 0.00054 | 100.0% -> 99.7% |
| B200 | 256 | 13.88 ms | 11.59 ms | 1.20x | 0.00014 -> 0.00055 | 99.9% -> 99.7% |
| B300 | 54 | 7.80 ms | 7.08 ms | 1.10x | 0.00016 -> 0.00045 | 99.6% -> 99.4% |
| B300 | 256 | 13.55 ms | 12.77 ms | 1.06x | 0.00014 -> 0.00037 | 99.9% -> 99.8% |

A request runs `max_sequence_length - 1` decoder steps. The decoder plan shrinks
from 4.4 to 2.8 GiB. No output was non-finite. An FP16 MLP ran at the same speed
with more error (KL 0.00078 vs 0.00045 at length 54 on B300), and BF16 attention
projections added error (KL 0.0010 to 0.0044) without a speed gain.

## FP8 quantization

`quantization="fp8"` (with the default `precision="fp16"`) stores the `fc1` and
`fc2` weights of all 48 decoder layers as FP8 (e4m3) with one per-tensor scale,
`max(abs(weight)) / 448`, computed from the original checkpoint on every build;
FP8 weights are never stored. Each of these projections runs as
`FP8 weight -> Dequantize (BF16) -> MatMul` with the BF16 activation
(weight-only, W8A16), so no activation is quantized and nothing is calibrated or
stored. The edge-layer MLPs also run in BF16 in this build. The attention
projections, attention, norms, embeddings, codebook heads, the T5 text encoder
and EnCodec stay as in the `fp16` build. No FP8 or NVFP4 checkpoint of MusicGen
Melody exists.

TensorRT 11.5, measured as in the precision table:

| GPU | `max_sequence_length` | Step, `fp16` | Step, FP8 | Speed | KL `fp16` / FP8 | Top-1 `fp16` / FP8 |
|---|---|---|---|---|---|---|
| B200 | 54 | 6.35 ms | 7.00 ms | 0.91x | 0.00054 / 0.0016 | 99.7% / 99.0% |
| B200 | 256 | 11.59 ms | 12.46 ms | 0.93x | 0.00055 / 0.0017 | 99.7% / 99.5% |
| B300 | 54 | 7.08 ms | 7.59 ms | 0.93x | 0.00045 / 0.0021 | 99.4% / 98.8% |
| B300 | 256 | 12.77 ms | 13.71 ms | 0.93x | 0.00037 / 0.0039 | 99.8% / 99.5% |

The decoder plan shrinks from 2.8 to 1.9 GiB. The step is 7% to 10% slower:
TensorRT dequantizes the FP8 weights in their own kernels before the BF16 GEMMs.
No output was non-finite. The FP8 E2E case bounds the teacher-forced KL mean at
0.01 (measured 0.0023 on B200, 0.0022 on B300) and top-1 agreement at 95%
(98.75%, 98.5%); with the weight Dequantize scales multiplied by 0.1 or 0.3 the
KL mean is 7.3 or 6.5 and the case fails.

Not used (measured on the same data):

| Variant | Step vs `fp16` (B200 / B300, length 54 and 256) | KL | Top-1 |
|---|---|---|---|
| FP8 activations and weights (W8A8), `fc1` + `fc2` | 1.06x, 1.06x / 1.25x, 1.22x | 0.026 to 0.038 | 94.5% to 97.8% |
| W8A8, `fc1` only | not timed against `fp16` | 0.011 to 0.019 | 96.1% to 98.5% |
| W8A8, attention output only | not timed against `fp16` | 0.008 to 0.014 | 97.6% to 98.9% |
| W8A8, q/k/v (length 54, B300) | not timed against `fp16` | 0.34 | 89.5% |
| W8A16, all decoder projections | 0.73x, 0.81x / 0.76x, 0.84x | 0.0053 to 0.0075 | 98.1% to 99.1% |

W8A8 used static per-tensor input scales, `max(abs(input)) / 448` over 16
calibration prompts measured during the build. A fake-quantized PyTorch model
gives the same losses (MLP input rounding alone KL 0.040, q/k/v input rounding
0.55, MLP or q/k/v weights alone 0.0014 to 0.0018), so the loss comes from
rounding the activations to FP8, not from the scales or from TensorRT. NVFP4
was not built: fake-quantized NVFP4 MLP weights alone give KL 0.018 (10x the
FP8 weight-only build) and NVFP4 MLP activations and weights 0.42.

## Build and Run

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(
    BuildRequest(
        model_dir=Path("/path/to/facebook-musicgen-melody"),
        output_path=Path("musicgen-melody-fp16.bundle"),
        family="musicgen_melody",
        task="text_to_audio",
        precision="fp16",
        max_sequence_length=54,
    )
)
```

`max_sequence_length` includes the 4 delayed BOS/EOS positions (default 256;
accepted range `[11, 1504]`; 54 produces 50 codec frames = 1.0 s of 32 kHz mono
audio). Prompts must fit within 64 T5 tokens including EOS.

Build the native targets `trtmc`, `trtmc_backend_trt`,
`trtmc_model_musicgen_melody`, `test_musicgen_melody_tokenizer_config`,
`test_musicgen_melody_sdk_c`, and `test_musicgen_melody_sdk_cpp`, then run:

```bash
build/trtmc generate-audio musicgen-melody-fp16.bundle \
  --runtime-root build \
  --prompt "A mellow jazz piano with soft drums." \
  --set do_sample=false --set guidance_scale=3.0 \
  --output musicgen-melody.wav
```

Runtime config options: `do_sample` (default `true`), `seed` (default `0`),
`guidance_scale` (default `3.0`, `>= 1.0`), `top_k` (default `50`, `0` selects
full vocabulary), `temperature` (default `1.0`, `> 0`). Melody-audio
conditioning (audio-to-audio) is outside the `text_to_audio` Task contract.

## Validation

The E2E tests resolve the pinned checkpoint from the local offline Hugging Face
cache (`HF_HUB_CACHE`) or an explicit `TRTMC_MUSICGEN_MELODY_MODEL_DIR`
override, and require `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and
`TRTMC_NATIVE_BUILD_DIR` to point to the built native targets:

```bash
export TRTMC_BINARY="$PWD/build/trtmc"
export TRTMC_RUNTIME_ROOT="$PWD/build"
export TRTMC_NATIVE_BUILD_DIR="$PWD/build"
# Optional: export TRTMC_MUSICGEN_MELODY_MODEL_DIR="/path/to/facebook-musicgen-melody"
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/musicgen_melody/tests --e2e-model musicgen_melody -q
```

Upstream weights are released under CC-BY-NC-4.0; consult the
[model card](https://huggingface.co/facebook/musicgen-melody).
