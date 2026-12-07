# BigBird-RoBERTa

The `big_bird` family runs the masked-language-model head of
[google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)
through the `text_prediction_positions_to_token_scores` Task. The caller
tokenizes the prompt with the checkpoint's tokenizer, supplies the token IDs
and the positions to score, and receives one row of vocabulary logits per
position, in request order.

The TensorRT bundle supports one sequence at a time, with up to 4,096 tokens. It
builds in fp16 by default; `--precision fp32` builds the float32 engine and
`--precision fp16 --quantization fp8` an FP8 engine (see FP8 quantization).
Supply a row-major square blocked-attention matrix with a one for any
additional query/key pair to exclude. An all-zero matrix uses the model's native
attention pattern. An optional attention mask excludes padding keys and optional
segment IDs select the checkpoint's two token-type embeddings.

Sequences of up to 704 tokens use full attention, matching the checkpoint's
Transformers fallback. Longer sequences use the reference's eval-mode block
connectivity over dense TensorRT score matrices, with the repeated global-block
entries accounted for in the softmax.

## Precision

The default fp16 engine keeps the graph of the float32 engine: the embeddings,
the layer norms, the attention products and softmax and the masked-token head
run in fp16; the attention bias and the logits stay float32 at the engine
boundary. Engine time on TensorRT 11.4 at 128, 512 and 4,096 tokens (16, 64 and 64
prediction rows), against the float32 engine:

| GPU | 128 tokens | 512 tokens | 4,096 tokens |
|---|---|---|---|
| B200 | 1.55 -> 0.41 ms | 4.02 -> 0.70 ms | 78.8 -> 9.7 ms |
| B300 | 1.48 -> 0.39 ms | 3.86 -> 0.67 ms | 76.0 -> 9.3 ms |

The plan is 319 MiB instead of 636 MiB. Quality against the float32
Hugging Face model on 8,548 masked WikiText-2 test tokens (64 sequences of 512
tokens and 6 of 4,096): masked-token accuracy 49.30% (fp16) and 49.31% (fp32
engine and Hugging Face), top-1 agreement 99.5%, KL 4e-5. The fp16 E2E cases
bound the logit error at 0.25 (measured at most 0.035 on B200 and 0.073 on B300).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. No FP8 checkpoint of BigBird
exists, so the recipe follows the small-encoder guideline (ModelOpt and
Edge-LLM public recipes): every encoder linear W8A8.

| Part | Precision |
|---|---|
| query, key, value (one shared input scale), attention output dense, intermediate dense, output dense of the 12 layers | FP8 e4m3: weight scale per output channel (`amax / 448`, floor 2^-24), static per-tensor input scale |
| embeddings, layer norms, GELU, attention products and softmax, masked-token head (transform and tied decoder) | fp16 |

The input scales are `max(abs(input)) / 448` over the calibration text
(`calibrate_fp8_scales.py`: 160 cnn_dailymail articles of 512 tokens and 8
sequences of 4,096 tokens, 15% `[MASK]`), stored in
`fp8_activation_scales.json` keyed by the model config. A scale above 20 times
the median of its kind would stay fp16 (none did). An unknown model config, a
missing scale or an already quantized checkpoint is refused.

TensorRT 11.4, engine time against the fp16 default (128 / 512 / 4,096 tokens):

| GPU | fp16 | FP8 | speed |
|---|---|---|---|
| B200 | 0.42 / 0.71 / 9.73 ms | 0.39 / 0.70 / 9.57 ms | 1.07x / 1.02x / 1.02x |
| B300 | 0.39 / 0.67 / 9.31 ms | 0.36 / 0.68 / 9.29 ms | 1.06x / 0.98x / 1.00x |

The plan is 239 MiB instead of 319 MiB. On the 8,548 masked WikiText-2 test
tokens, masked-token accuracy is 48.8% to 49.2% (B200, B300) against 49.3% for
fp16 and the float32 reference, top-1 agreement with the reference 93%, KL
0.017; no output is non-finite on random, repeated and all-`[MASK]` inputs.
The FP8 E2E cases bound the logit-row cosine at 0.998 and the row KL at 0.01
(measured at least 0.9994 and at most 0.004 on B200 and B300); activation
scales scaled by 0.1 or 0.3 fail them.
