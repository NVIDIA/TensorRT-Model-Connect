# GLM4

The `glm4` family runs the dense `Glm4ForCausalLM` decoder through the
`text_continuation` Task. The initial checkpoint is
[zai-org/GLM-Z1-32B-0414](https://huggingface.co/zai-org/GLM-Z1-32B-0414).
It uses BF16 weights (or FP8 decoder projections, see Quantization) on one GPU,
with one sequence per request, a fixed-capacity KV cache, and a TensorRT plan that
shares weights between chunked prefill and single-token decode.

The Task accepts a raw text prefix or token IDs. For conversation, format
the prefix with the checkpoint's chat template before calling the Task.
Set the build's maximum sequence length to the combined prompt and generation
budget you need. The manifest tests use a 2,048-token budget.

The pinned E2E cases validate greedy continuation against the BF16 Transformers
checkpoint: `glm-z1-32b-0414-chinese` enforces exact greedy token-ID and text
parity, while `glm-z1-32b-0414-english` uses a teacher-forced near-tie oracle
(every generated token must be within 0.25 logit — two BF16 ULPs at logit ~20 —
of the BF16 Transformers reference maximum over the tokenizer vocabulary, and
native text must exactly match the official tokenizer's decode of the native
token IDs). Run the cases with the GLM4 runtime plugin and the pinned
checkpoint available in the local Hugging Face cache.

```sh
pytest families/glm4/tests/test_e2e.py \
  --e2e-testcase glm-z1-32b-0414-english,glm-z1-32b-0414-chinese
```

## Quantization

```sh
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  zai-org/GLM-Z1-32B-0414 --revision 8eb2858992c1f749e2a6d4075455decc2484722d \
  --precision bf16 --quantization fp8 --max-sequence-length 2048 --output glm-z1-fp8.bundle
```

No FP8 or NVFP4 checkpoint of GLM-Z1-32B-0414 in a format this path can read
exists, so `--quantization fp8` quantizes the original BF16 checkpoint while it
builds the engine (`quantization.py`); FP8 weights are never stored. The default
stays `none`. The recipe follows the dense-text guidelines of ModelOpt (static
per-tensor scales, max calibration, every decoder projection):

| Part | Precision |
|---|---|
| q, k, v, o, packed gate/up and down projections of the 61 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| Layer 0 down and layer 1 o projections (input scale 287x and 164x the median of their kind) | BF16 |
| Token embedding, language-model head, norms, attention products | BF16 (statistics, scores and Softmax FP32) |

The input scales in `fp8_activation_scales.json` are the largest absolute
projection inputs (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 160 chat
conversations of Nemotron post-training v1 (code, math, STEM) in the checkpoint's
chat template, cut to 1,024 tokens, divided by 448 (`calibrate_scales.py`, a
developer tool). A scale more than 20 times the median of its projection kind
keeps that projection BF16. Another checkpoint or model config raises and asks
for calibration: GLM-4-32B-0414 shares the model config, so the entry also stores
the first values of the final norm weight. The attention is explicit (FP32
scores, Softmax and products), so the attention output projection quantizes too.
The Dequantize writes BF16 like the unquantized GEMMs.

TensorRT 11.5, 2,048-token cache, GPU time of the engine driven like the native
runtime (a request is a 64-token prompt chunk and 127 decode steps):

| GPU | Decode step at 128 / 2,000 cache rows, BF16 -> FP8 | Request BF16 -> FP8 | Plan BF16 -> FP8 |
|---|---|---|---|
| B200 | 14.48 -> 8.41 ms (1.72x) / 15.82 -> 9.72 ms (1.63x) | 1861 -> 1084 ms (1.72x) | 60.7 -> 32.3 GiB |
| B300 | 13.11 -> 8.53 ms (1.54x) / 14.30 -> 9.71 ms (1.47x) | 1686 -> 1105 ms (1.53x) | 60.7 -> 32.3 GiB |

Quality, teacher-forced on 32 held-out conversations of the same source (not
used for calibration, 7,572 tokens) against the BF16 Transformers model: the FP8
engine has a mean KL divergence of 0.0053 (B200) / 0.0052 (B300) and 97.7% /
97.8% top-1 agreement (BF16 engine: 4.1e-4 / 3.9e-4 and 99.5% / 99.3%);
perplexity 3.639 / 3.639 (BF16 engine 3.645 / 3.645); no logit is non-finite.
Activation scales times 0.3 give a KL of 0.21 (top-1 87.3%).

The premerge FP8 cases (`tests/manifests/glm-z1-32b-0414-fp8.json`) require every
generated token to be within 3.0 logits of the BF16 Transformers maximum,
teacher-forced on the native tokens. Over 12 short prompts the FP8 engine stays at
or below 1.0 logit; the two chosen prompts give 0.0 with FP8 and 12.9 / 12.5 with
activation scales times 0.3.

NVFP4 was measured and is not offered: with the packed gate/up and down
projections in NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input
scale / 6) and the attention projections in FP8, the decode step at 128 cache
rows is 0.92x (B200, 9.18 ms) / 0.94x (B300, 9.10 ms) the FP8 step, the plan is
21.8 GiB, and the KL is 5.6x the FP8 KL (0.030 / 0.029, top-1 93.6% / 93.7%).
