# Evolla

`westlake-repl/Evolla-10B-hf` implements `protein_text_to_text` with TensorRT SaProt encoding, learned sequence compression and autoregressive language generation. Native execution owns the structure-aware vocabulary, BPE tokenization, the published protein-expert prompt template and greedy generation. It retains all pretrained aligners and their learned attention/feed-forward gates.

The profile accepts one protein of 1–254 residues and one ASCII question. Amino acids are case insensitive: the 20 canonical residues, `X` and `#` are accepted; unknown pairs use the published unknown token. Optional aligned structural tokens use the `foldseek-3di` encoding and its 20-symbol alphabet plus `#`. Missing structure means one unknown `#` per residue. Length mismatches and unsupported symbols/encodings are rejected. Protein encoding pads to 256 tokens with its attention mask.

The language context is at most 512 tokens; the initial formatted question must fit 384 tokens. `max_new_tokens` is 1–128 (default 128). Greedy decoding stops at the checkpoint EOS token or the requested limit. Returned token IDs include a generated EOS; displayed text omits special tokens. Dynamic KV caching, sampling, batches and media inputs are unsupported; `--quantization fp8` is described below. Each decoding step recomputes the text prefix and reuses the compressed protein features.

The checkpoint contains one obsolete absolute-position table. The official rotary protein encoder does not use it; all actual model parameters must load without missing or mismatched weights. Compact eight-head K/V projections are retained and expanded only for attention against the 32 query heads.

Install `requirements.txt` and build with `trtmc build CHECKPOINT --family evolla --task protein_text_to_text --output model.bundle`. Set `TRTMC_EVOLLA_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`, then select `pytest families/evolla/tests --e2e-model evolla` for complete native SDK generation against the pinned original Transformers model.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_evolla_sdk_cpp`, `trtmc_model_evolla`, and `trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries.

## Precision

`--precision fp16` (the default) runs the language model in fp16. `--precision fp32` keeps the previous FP32
engines. The SaProt protein encoder stays FP32 in both builds, and so do the engine inputs and outputs: the protein
engine writes FP32 features and the language engine FP32 logits, so the native runtime and the bundle contract are
unchanged. No FP32 island is needed inside the language model.

The fp16 body is worth the whole request: every decoding step recomputes the text prefix through all 32 layers, so
the 10 B parameters are read once per token. TensorRT 11.5, one GPU per job, the premerge insulin case (109
residues, 36 prompt tokens, 48 generated tokens), GPU time of the protein engine plus the 48 language calls, median
of 3 timed calls per step:

| Build | B200 request | B300 request | Protein engine | Plans (protein + language) |
|---|---|---|---|---|
| fp32 (previous default) | 1773 ms | 2039 ms | 11.96 / 11.45 ms | 2.80 + 35.9 GiB |
| fp16 (new default) | 255 ms (7.0x) | 259 ms (7.9x) | 11.98 / 11.46 ms | 2.80 + 18.0 GiB |

Quality, same case, teacher-forced on the FP32 engine's 48 answer tokens (B300): the fp16 logits have a cosine of
0.99996 or more against the FP32 logits, a mean KL of 2.8e-5 (at most 2.0e-4), a largest absolute logit difference
of 0.155 and 97.9% top-1 agreement. The one flip is step 34, where the FP32 margin between the first and second
token is 0.022 logit (median margin 3.56). Greedy decoding therefore follows the FP32 answer until a near-tie: the
free-running fp16 answer of this case is identical to the FP32 answer on B200 and agrees for its first 34 of 48
tokens on B300, then continues with an equally valid sentence. Both premerge proteins produced finite logits at
every step, and so did a 128-token generation (the maximum the profile takes).

The premerge fp16 cases (`tests/manifests/evolla-10b-fp16.json`) therefore compare the leading
`exact_prefix_tokens` (16) generated tokens with the FP32 Transformers reference instead of the whole answer, and
the FP32 cases keep the exact comparison. 16 leaves 2x headroom over the 34 tokens measured on the GPU where the
answers diverge at all.

## Quantization

`--quantization fp8` (with `--precision fp16`) makes the 224 q, k, v, o, gate, up and down projections of the 32
language decoder layers FP8 W8A8; the default stays `none`. No FP8 or NVFP4 checkpoint of Evolla exists, so the build
quantizes the original checkpoint (`quantization.py`); FP8 weights are never stored. The recipe follows the
dense-text guidelines of ModelOpt (static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| Language q, k, v, o, gate, up, down projections | FP8: weight scale `amax / 448`, static input scale, fp16 Dequantize |
| Layer 1 and layer 31 down projections (input scale 59x and 27x the median of their kind) | fp16 |
| SaProt protein encoder, sequence compressor, protein aligners, embedding, language-model head, norms | unchanged |

The input scales in `fp8_activation_scales.json` are the largest absolute projection inputs (the ModelOpt
`FP8_DEFAULT_CFG` max statistic) over 128 SwissProt proteins (30–254 residues, Pfam train split) with eight
question templates in the published prompt template, through the FP32 Transformers model while it generates 64
answer tokens, divided by 448 (`calibrate_fp8_scales.py`, a developer tool). A scale more than 20 times the median
of its projection kind keeps that projection fp16. Another checkpoint or model config raises and asks for
calibration; the table entry also stores the first values of the final norm weight, so a fine-tune of the same
model config is refused too.

TensorRT 11.5, the premerge insulin case (36 prompt tokens, 48 generated tokens). GPU time is the protein engine
plus the 48 language calls (median of 3 timed calls per step). Each step changes the input shape, so each call also
has host setup; the Python-driven request below reads the argmax back after every step like the native runtime:

| GPU | GPU time fp16 -> FP8 | Request incl. host setup fp16 -> FP8 | Host setup per step | Language plan |
|---|---|---|---|---|
| B200 | 244 -> 197 ms (1.24x) | 249 -> 258 ms (0.96x) | 2.9 -> 3.9 ms | 18.0 -> 11.6 GiB |
| B300 | 252 -> 201 ms (1.25x) | 261 -> 315 ms (0.83x) | 4.2 -> 6.1 ms | 18.0 -> 11.6 GiB |

The FP8 GEMMs are faster, but the FP8 plan has more layers and its per-step host setup grows by 35–45%, which takes
back most of the gain while every step recomputes the prefix. FP8 is offered for its 35% smaller language plan.

Quality, teacher-forced on the FP32 Transformers greedy answers (48 tokens) of 32 held-out SwissProt proteins
(Pfam test split, not used for calibration): mean KL 0.0127 (B200) / 0.0130 (B300) and 96.7% / 96.5% top-1
agreement (fp16: 3.0e-5 / 1.2e-4 and 99.8% / 99.6%); no logit is non-finite. Free-running, the FP8 answers of the
premerge cases follow the FP32 reference for their first 34 (insulin) and 24 / 26 (lysozyme, B200 / B300) tokens.
The FP8 cases (`tests/manifests/evolla-10b-fp8.json`) therefore compare `exact_prefix_tokens` 12 (2x headroom).
Activation scales times 0.3 (KL 0.76, top-1 76.5%) diverge after 5 and 10 tokens, and times 0.1 at the first
token, so both fail these cases.
