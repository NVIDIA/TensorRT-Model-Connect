# Nyströmformer

This family builds [uw-madison/nystromformer-512](https://huggingface.co/uw-madison/nystromformer-512)
for the `masked_text_to_token_scores` Task on TensorRT. It uses FP32 and one device.

```sh
trtmc build uw-madison/nystromformer-512 --precision fp32 -o nystromformer.bundle
trtmc encode nystromformer.bundle --task masked_text_to_token_scores \
  --text 'The capital of France is [MASK].'
```

Text requests use the checkpoint's ALBERT tokenizer. Pre-tokenized requests
provide the complete sequence. The task returns one vocabulary-logit row per
`[MASK]`, or all positions when there are no masks. The checkpoint's position
table allows 510 sequence positions plus its two reserved table rows.

The checkpoint uses full attention and a depthwise convolution on the values.
The engine runs each input at its actual length so the convolution sees the
same sequence boundary as the Transformers reference.
