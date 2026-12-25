# VaultGemma

This family implements the `text_continuation` task for
[google/vaultgemma-1b](https://huggingface.co/google/vaultgemma-1b).
It builds a single-GPU TensorRT engine in BF16 with batch size one and a maximum
context of 1,024 tokens. The runtime supports greedy continuation from text or
from VaultGemma token IDs. Text prefixes receive the tokenizer's BOS token.

## FP8 quantization study (not shipped)

FP8 was measured with TensorRT 11.5 and is not offered: it changes the model output more than
a small amount. No FP8 or NVFP4 checkpoint of this model is published, so the study quantized
the BF16 checkpoint while the engine was built: the q, k, v, output, gate, up and down
projections of the 26 layers as FP8 W8A8 (per-tensor weight scale `amax / 448`, BF16
Dequantize), with static per-tensor input scales from ModelOpt `FP8_DEFAULT_CFG` max
calibration over 192 samples of the Nemotron post-training set v1 (at most 1024 tokens each).
The input range of the layer 25 down projection is above 20 times the median of its kind, so it
stayed BF16. The embedding (also the tied head), the attention scores and the norms stay BF16.

Quality against Transformers 5.2.0 in BF16 on 32 WikiText-2 test articles (6144 teacher-forced
tokens after a 64-token prompt), the same on B200 and B300:

| Build | Mean KL | Top-1 agreement | Perplexity | 32-token greedy continuation |
|---|---|---|---|---|
| Transformers BF16 | 0 | 100% | 100.2 | reference |
| BF16 engine | 0.0014 | 97.3% to 97.8% | 100.2 | 32 / 32 tokens equal |
| FP8, all projections | 0.043 | 86% | 105.9 | first 16 tokens equal |
| FP8 without the output projection | 0.039 | 86% | 104.5 | first 7 tokens equal |
| FP8 gate and up projections only | 0.021 | 90% | 102.3 to 102.5 | first 12 to 16 tokens equal |

Decode speed of the engine (TensorRT Python runner, 1024-token cache, 512-token prompt, 128
tokens, median of 4 runs), BF16 / FP8 all projections / FP8 without the output projection (FP8 gate and up only: 1.06x on B200, 0.99x on B300):

| GPU | Decode (tokens/s) | Engine |
|---|---|---|
| B200 | 464 / 520 (1.12x) / 530 (1.14x) | 1.95 / 1.26 / 1.29 GiB |
| B300 | 517 / 519 (1.00x) / 547 (1.06x) | 2.49 / 1.81 / 1.84 GiB |

No recipe keeps the quality near the BF16 engine: the loss is spread over all projection
kinds, and a PyTorch simulation gives the same size of loss from FP8 weights alone (KL 0.022),
from FP8 activations alone (0.021) and with per-channel weight scales (0.042 with both), so
TensorRT runs the math faithfully. Smaller (clipped) input scales are worse (times 0.7: KL
0.21). The engine has no non-finite logit with FP8 (random-token and repeated-text prompts
decoded until the cache is full). NVFP4 was not measured.
