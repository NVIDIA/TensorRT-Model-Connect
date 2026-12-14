# BitNet 2B 4T text generation

Native ByteLevel tokenization uses ICU. Install the ICU development package
(`libicu-dev` on Debian and Ubuntu) for a default CMake build or a build that
selects BitNet.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity still applies to both raw text and prepared token IDs.

The supported checkpoint is `microsoft/bitnet-b1.58-2B-4T` at revision
`04c3b9ad9361b824064a1f25ea60a8be9599b127`. The builder reads Safetensors
with packed two-bit ternary projections and the published scales. It expands
the projections for FP32 TensorRT execution. Size host memory, device memory,
and engine disk space for the expanded FP32 decoder and its cache and workspace.
The packed checkpoint size alone understates those resources.

The `text_continuation` v1.0 Task accepts a single UTF-8 prefix or vocabulary token IDs and returns greedy
generated token IDs and decoded text. Prompt tokens plus the requested new
tokens must fit within the 128-token capacity. Build the tested profile
explicitly, since the builder defaults to a 256-token capacity. Rebuild older
`text_generation` bundles for the public C11 and C++17 SDKs. Token IDs pass through
unchanged, and an empty prefix uses the bundle BOS. Decoding defaults to 16 new
tokens and stops on any declared EOS token. A single `eos_token_id` can override
that list. A generated EOS is included in the returned token IDs. Both `auto`
and `raw` generation modes select greedy decoding. It requires `top_k=1`,
`repetition_penalty=1`, and disabled chat templating and boxed-answer stopping.
Temperature, probability cutoffs and seed do not change the greedy argmax.

```bash
python -m pip install -r families/bitnet/requirements.txt
python -m tensorrt_model_connect build microsoft/bitnet-b1.58-2B-4T \
  --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 --family bitnet \
  --task text_continuation --precision fp32 --tensor-parallel-size 1 \
  --max-sequence-length 128 --output bitnet-2b-4t.bundle
trtmc run bitnet-2b-4t.bundle \
  --prompt 'The capital of France is' --max-new-tokens 16
```

The E2E case uses the Transformers commit pinned in `tests/requirements.txt`.
Prepare the isolated reference through the repository pipeline setup with
`MODEL=bitnet` before running the selected E2E test.
