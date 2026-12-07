# BigBird-RoBERTa

The `big_bird` family runs the masked-language-model head of
[google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)
through the `text_prediction_positions_to_token_scores` Task. The caller
tokenizes the prompt with the checkpoint's tokenizer, supplies the token IDs
and the positions to score, and receives one row of vocabulary logits per
position, in request order.

The TensorRT bundle supports one sequence at a time, with up to 4,096 tokens. It
builds in fp16 by default; `--precision fp32` builds the float32 engine.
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
