# NanoChat

This family builds the BF16 [Chinese BabyLM NanoChat d22 step 10000 checkpoint](https://huggingface.co/l0ulan/chinese-babylm-nanochat-d22-step10000) at revision `7945c2a48ea4b4555509616b6942116782ef6295` for the `text_continuation` Task.

```bash
python -m tensorrt_model_connect build l0ulan/chinese-babylm-nanochat-d22-step10000 \
  --revision 7945c2a48ea4b4555509616b6942116782ef6295 --output nanochat.bundle
trtmc run nanochat.bundle --runtime-root /opt/trtmc/lib \
  --prompt '春天来了，公园里的花' --max-new-tokens 8 --temperature 0
```

The decoder recomputes the prefix at each step and supports one sequence on one device with up to 1024 input positions. The runtime prepends the beginning-of-sequence token to raw text. Token-ID requests are passed as supplied. The checkpoint is a base language model for plain continuation. The builder reads the weights with PyTorch's weights-only loader and extracts ranked byte vocabulary from the tokenizer artifact.

## FP8 quantization study (not shipped)

`quantization="fp8"` is not offered: FP8 is barely faster than the BF16
engine and loses too much quality on text outside the training corpus.
Measured with TensorRT 11.5 on B200 and B300, BF16 checkpoint quantized while
the engine is built (no FP8 checkpoint of this model exists).

Recipe: W8A8 with a per-tensor weight scale `amax / 448` and a static
per-tensor input scale (max calibration) on the q, k, v, attention output, MLP
up and MLP down projections of all 22 layers; embeddings, value embeddings,
gates, head and norms stay BF16. The FP8 GEMMs build and run with no
non-finite logit.

Speed against the BF16 engine (prefix recomputed at each step, as in the
runtime; requests of a 20-token and a 512-token prompt plus 64 tokens):

| GPU | 20 + 64 tokens BF16 / FP8 | 512 + 64 tokens | Step at 1024 positions | Engine |
|---|---|---|---|---|
| B200 | 120.9 / 114.7 ms (1.05x) | 402.5 / 387.9 ms (1.04x) | 12.38 / 11.93 ms (1.04x) | 2147 / 1652 MiB |
| B300 | 121.5 / 118.1 ms (1.03x) | 385.6 / 377.0 ms (1.02x) | 11.85 / 11.58 ms (1.02x) | 2147 / 1652 MiB |

Quality against the PyTorch BF16 reference, teacher-forced on 24 greedy
continuations (128 tokens) of new prompts, 16 Chinese Wikipedia articles and
16 documents of the training corpus (B300; KL is
KL(reference || engine) per token):

| Engine | New text KL / top-1 / perplexity | Wikipedia KL / top-1 | Corpus KL / top-1 |
|---|---|---|---|
| BF16 | 0.006 / 95.6% / 3.72 (reference 3.71) | 0.005 / 96.1% | 0.0002 / 99.9% |
| FP8, six projections | 0.120 / 82.3% / 4.20 | 0.107 / 83.8% | 0.005 / 99.6% |
| FP8, MLP only | 0.051 / 88.0% / 3.92 | 0.053 / 88.7% | 0.002 / 99.7% |
| FP8, MLP only, first and last 2 layers BF16 | 0.040 / 88.2% / 3.83 | 0.043 / 89.3% | 0.002 / 99.7% |

Each projection kind alone already costs quality on new text: MLP down KL
0.019 (perplexity 3.78), attention output 0.025 (3.79), MLP up 0.042 (3.87),
q, k and v 0.060 (3.92). The loss does not come from the calibration data: scales from 512 corpus
documents, 64 corpus documents, the model's own sampled continuations, short
prompts only or random tokens give the same KL within 13%. The MLP-only
recipe still adds 3.6% to 5.7% perplexity on new text and is not faster
(1.00x for the 512-token request on both GPUs).

NVFP4 (block 16, input scale from the same calibration) is worse: MLP NVFP4
with FP8 attention has 6.6x the FP8 KL on 40 corpus sequences (0.111 vs 0.017)
and the short request is 0.76x of FP8 on B300; NVFP4 on all six projections
has 19x.
