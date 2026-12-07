# MiniCPM3-4B text generation

The supported checkpoint is `openbmb/MiniCPM3-4B` at revision
`d6b14ddaefdb11c624dd75c3c779549bc90b08cb`. The native profile supports
single-request FP32 TensorRT greedy generation for raw prompts.

In a TensorRT and CUDA environment with Model Connect installed, run

```sh
hf download openbmb/MiniCPM3-4B --revision d6b14ddaefdb11c624dd75c3c779549bc90b08cb --local-dir minicpm3-4b
trtmc build minicpm3-4b -o minicpm3-4b.bundle --family minicpm3 \
  --task text_generation --precision fp32 --max-sequence-length 128
trtmc run minicpm3-4b.bundle --prompt "The capital of France is" --max-new-tokens 16
```

The checkpoint's Python reference uses Transformers 4.41.2. Prepare the
isolated reference with the repository pipeline setup step and
`MODEL=minicpm3` before selecting the family E2E test. The test verifies
the pinned model code, configuration, tokenizer files, and weight bytes in its
private working copy before loading the reference. A local checkpoint override
must contain those same files. Both the reference and native builder use the
verified copy.
