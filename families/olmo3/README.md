# Olmo 3

This family runs [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
through the `text_continuation` Task on one TensorRT GPU. The default precision
is BF16. The runtime accepts raw text, token IDs, or single-turn chat without tools.

The decoder uses full-width Q/K RMS normalization, post-attention and
post-MLP RMS normalization, and YaRN rotary embeddings. Each attention layer
uses the checkpoint's full or sliding causal mask. One engine serves chunked
prefill and single-token decode. The configured sequence capacity includes the
prompt and generated tokens.

The native tokenizer implements the checkpoint's Split and ByteLevel BPE
pipeline. Its character ranges and contraction folds come from [Unicode
16.0.0](https://www.unicode.org/Public/16.0.0/ucd/) under the accompanying
Unicode license. To regenerate them, place `UnicodeData.txt` and
`CaseFolding.txt` from that release in one directory and run:

```sh
python families/olmo3/tests/test_unicode_tables.py <ucd-directory> families/olmo3/runtime/unicode_tables.h
clang-format -i families/olmo3/runtime/unicode_tables.h
```


Run the pinned checkpoint cases with `pytest families/olmo3/tests/test_e2e.py
--e2e-model olmo3` after staging the Hugging Face snapshot and building
`trtmc`, `trtmc_backend_trt`, and `trtmc_model_olmo3`.

## Quantization

`quantization="fp8"` (BF16 precision, the default stays `none`) quantizes the
original BF16 checkpoint while the engine is built (`quantization.py`); FP8
weights are never stored. No ModelOpt FP8 checkpoint of this model exists. The
recipe follows the dense-text guideline of ModelOpt (static per-tensor scales,
max calibration):

| Part | Precision |
|---|---|
| q, k, v, gate, up and down projections of the 32 layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| attention output projection | BF16 (TensorRT 11.4 cannot compile an FP8 Quantize after the fused attention) |
| embedding, head, QK norms, post-attention and post-feed-forward norms | BF16 |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 384 conversations of the Nemotron post-training set v1
and 128 cnn_dailymail articles (`calibrate_scales.py`, Transformers 5.2.0, at
most 1024 tokens each). The file is keyed by the decoder config and the first
values of the final norm weight; other checkpoints raise. FP8 engines are
built at optimization level 3 (BF16 engines keep level 1) with the fused
gate/up kernel off.

TensorRT 11.4, 4096-token cache, decode step under a CUDA graph at cache row
600, a 512-token prompt in 128-row chunks, and a request of that prompt plus
128 generated tokens (medians of 7 interleaved rounds):

| GPU | Decode BF16 / FP8 | Prompt (512 tokens) | Request | Engine |
|---|---|---|---|---|
| B200 | 5.91 / 5.19 ms (1.14x) | 27.8 / 24.4 ms (1.14x) | 917 / 813 ms (1.13x) | 13.6 / 8.5 GiB |
| B300 | 5.87 / 5.08 ms (1.16x) | 27.1 / 23.3 ms (1.16x) | 906 / 793 ms (1.14x) | 13.6 / 8.5 GiB |

Against Transformers 5.2.0 in BF16 on 40 held-out Nemotron conversations and
news articles (9449 teacher-forced tokens; none used for calibration), the FP8
engine has a mean KL divergence of 0.017 and 94.3% top-1 agreement (BF16
engine: 0.0011 and 98.7%); the perplexity of the held-out answers is 11.71
against 11.60 for the BF16 engine and Transformers. No non-finite logit
occurred in these runs or in random-token and repeated-text prompts decoded
until the 4096-row cache was full.

The FP8 E2E cases (`tests/manifests/olmo-3-7b-instruct-fp8.json`) require the
expected answer, every native token within 4.0 logit of the BF16 Transformers
top logit, and a mean KL divergence of the engine below 0.04 along a 96-token
teacher-forced answer (FP8: 0.010 to 0.014; activation scales times 0.3: 0.16
to 0.26; times 0.1: 1.8 to 1.9).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was
measured on B300 and is not used: it is not faster than FP8 (decode 0.97x with
the MLP in NVFP4, 0.99x with all six projections) and has 7.2 to 8.8 times the
FP8 KL.
