# BigBird-RoBERTa

The `big_bird` family runs the masked-language-model head of
[google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)
through the `text_prediction_positions_to_token_scores` Task. The caller
tokenizes the prompt with the checkpoint's tokenizer, supplies the token IDs
and the positions to score, and receives one row of vocabulary logits per
position, in request order.

The TensorRT bundle supports one sequence at a time in FP32, with up to 4,096
tokens. Supply a row-major square blocked-attention matrix with a one for any
additional query/key pair to exclude. An all-zero matrix uses the model's native
attention pattern. An optional attention mask excludes padding keys and optional
segment IDs select the checkpoint's two token-type embeddings.

Sequences of up to 704 tokens use full attention, matching the checkpoint's
Transformers fallback. Longer sequences use the reference's eval-mode block
connectivity over dense TensorRT score matrices, with the repeated global-block
entries accounted for in the softmax.
