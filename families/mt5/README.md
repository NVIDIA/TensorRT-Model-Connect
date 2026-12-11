# mT5

This family builds `MT5ForConditionalGeneration` checkpoints
(`google/mt5-small` in the manifest) for `conditional_text_generation` at batch 1, as an
encoder engine and a decoder engine with a KV cache. Decoding is
greedy only (`--top-k 1`). Precision is fp32 only. `--max-sequence-length`
(default 256) sets both the encoder input and the decoder cache capacity. The
published `google/mt5-small` checkpoint is pretrained only, so it fills
`<extra_id_N>` sentinels.

```bash
python -m tensorrt_model_connect build google/mt5-small \
  --revision 73fb5dbe4756edadc8fbe8c769b0a109493acf7a --max-sequence-length 128 \
  -o mt5-small.bundle
trtmc run mt5-small.bundle --prompt "The capital of France is <extra_id_0>." \
  --max-new-tokens 24 --top-k 1
python -m pytest families/mt5/tests --e2e-model mt5 -q
```

Rebuild older `text_generation` bundles for the new `conditional_text_generation`
v1.0 Task. A UTF-8 source or source token IDs condition a fresh decoder sequence.
Raw text accepts `use_chat_template=false` (the default). The family rejects
`true` because mT5 uses plain source text. Before tokenization, the raw source
may contain up to 64 UTF-8 bytes per encoder position, including whitespace.
The family appends the bundle EOS when needed. The encoded source, including
EOS, must fit the encoder profile. The result contains generated target IDs
(including a generated EOS) and decoded text.

`max_new_tokens` defaults to the smaller of 128 and decoder cache capacity.
Task metadata reports this value, and a nonpositive override selects it.
`eos_token_id` overrides the target stop token. Greedy decoding accepts
`temperature=1`, `top_k=1`, `top_p=1` and `min_p=0`. Each call resets the
internal decoder cache.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. Of the about 300M parameters of mt5-small, the shared
embedding and the separate `lm_head` (250112 x 512 each) hold about 256M; the
8 encoder and 8 decoder layers hold about 44M. The `t5` FP8 recipe leaves the
embedding and `lm_head` unquantized, so here it would cover only the small
layers (decoder layers: about 100 MB in fp32, about 0.013 ms per step at about
8 TB/s). The family builds fp32 only, so an fp16 or bf16 build would come
first. The closest measured precedent is `t5`: its large FP8 speedups (t5-3b
decoder step 2.59x on B200, 2.30x on B300) were against fp32 GEMMs at about
10x this size, and NVFP4 was not tried there because t5-3b is not bound by
weight reads.
