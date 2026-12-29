# Zamba

This TensorRT family supports greedy text continuation for
[Zyphra/Zamba-7B-v1](https://huggingface.co/Zyphra/Zamba-7B-v1)
(`ZambaForCausalLM`). The family takes either a UTF-8 text prefix or token IDs
through the public `TextContinuation` Task. The build uses BF16 weights, one GPU,
one sequence at a time, and a fixed sequence capacity up to 4,096 tokens.

The engine uses one token step for both prompt ingestion and generation. It
keeps a convolution history and an FP32 recurrent state per Mamba v1 layer.
Hybrid layers share the transformer's weights and each use their own K/V cache.
The bundle contains the TensorRT plan, fixed state dimensions, and tokenizer.

The premerge case compares generated IDs and text against Hugging Face
Transformers for the pinned BF16 checkpoint.

## Performance

The engine is built at TensorRT builder optimization level 3. Against level 1
(TensorRT 11.5, `max_sequence_length` 4096, one decode step at position 64,
same-job medians), the step takes 8.39 -> 7.61 ms on B200 and 7.53 -> 7.10 ms
on B300, and a request with a 32-token prompt and 128 new tokens decodes 117 ->
128 tokens/s (B200) and 128 -> 135 tokens/s (B300). The logits do not move:
held-out KL to Transformers BF16 is 0.0010 at both levels. The build takes
about 20 s longer.

## FP8

`quantization="fp8"` quantizes the BF16 checkpoint while the engine is built
(W8A8, per-tensor scales, see `quantization.py`). FP8 GEMMs replace the Mamba
`in_proj` and `out_proj` of every layer, the output `linear` of every hybrid
layer, and the shared transformer's q, k, v, o, gate, up and down projections.
Each run of the shared transformer has its own static activation scale and all
runs read one FP8 weight. The activation scales come from
`fp8_activation_scales.json` (`calibrate_scales.py`, max calibration over 256
English text samples of up to 1,024 tokens). The `out_proj` inputs of layers 73
and 75 have outliers (amax above 20 times the median), so these two stay BF16.
The default build stays unquantized.

TensorRT 11.5, `max_sequence_length` 4096, one decode step at position 64 and a
request with a 32-token prompt and 128 new tokens, same-job medians:

| GPU | Build | Step (ms) | Decode (tokens/s) | Speedup |
|---|---|---:|---:|---:|
| B200 | default (BF16) | 7.23 | 135 | 1.00x |
| B200 | FP8 | 5.70 | 170 | 1.27x |
| B300 | default (BF16) | 7.13 | 137 | 1.00x |
| B300 | FP8 | 5.46 | 177 | 1.30x |

The plan shrinks from 13.9 GiB to 7.7 GiB. On 32 held-out WikiText-2 passages
(256 tokens each), the KL divergence to Transformers BF16 goes from 0.0010 to
0.0124, top-1 agreement is 95.0%, and perplexity goes from 5.266 to 5.286.
The FP8 premerge case checks the answer of both SDKs, the BF16 logit gap of
each generated token and the KL along a teacher-forced continuation.

NVFP4 of the same projections (block-16 FP4 weights and activations) is not
offered: its decode step is no faster than FP8 (5.82 ms on B200, 5.56 ms on
B300) and its KL to BF16 is 0.099, eight times the FP8 KL (top-1 agreement 87%).
