# BitNet 2B 4T text generation

Native ByteLevel tokenization uses ICU. Install the ICU development package
(`libicu-dev` on Debian and Ubuntu) for a default CMake build or a build that
selects BitNet.

The supported checkpoint is `microsoft/bitnet-b1.58-2B-4T` at revision
`04c3b9ad9361b824064a1f25ea60a8be9599b127`. The builder reads Safetensors
with packed two-bit ternary projections and the published scales. It expands
the projections for FP32 TensorRT execution. Size host memory, device memory,
and engine disk space for the expanded FP32 decoder and its cache and workspace.
The packed checkpoint size alone understates those resources.

The tested profile accepts a single UTF-8 text prompt and returns greedy
generated token IDs and decoded text. Prompt tokens plus the requested new
tokens must fit within the 128-token capacity. Build the tested profile
explicitly, since the builder defaults to a 256-token capacity.

```bash
python -m pip install -r families/bitnet/requirements.txt
python -m tensorrt_model_connect build microsoft/bitnet-b1.58-2B-4T \
  --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 --family bitnet \
  --task text_generation --precision fp32 --tensor-parallel-size 1 \
  --max-sequence-length 128 --output bitnet-2b-4t.bundle
trtmc run bitnet-2b-4t.bundle --runtime-root build \
  --prompt 'The capital of France is' --max-new-tokens 16
```

The E2E case uses the Transformers commit pinned in `tests/requirements.txt`.
Prepare the isolated reference through the repository pipeline setup with
`MODEL=bitnet` before running the selected E2E test.
