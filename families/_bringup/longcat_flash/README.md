# LongCat2 NVFP4 expert bring-up

The checkpoint loader uses the publisher's Safetensors index to locate the
packed FP4 weights, FP8 block scales, and calibration scales for any routed
expert. It supports projections split across shards. The TensorRT tests compare
the gate, up, and down projections with an independent PyTorch implementation
of FP4 decoding and FP8 scale arithmetic.

Run the source tests with
`python -m pytest families/_bringup/longcat_flash/tests -q`. To also run the
published-weight tests, set `TRTMC_LONGCAT2_EXPERT_SNAPSHOT` to a directory
containing the pinned revision's `config.json`,
`model.safetensors.index.json`, and `model-00001-of-00173.safetensors`.
The native comparisons require a GPU with NVFP4 support.

Full checkpoint generation still needs the router and identity experts, MLA
and DSA attention, over-embedding, and native Task integration.

- [Pinned LongCat2 NVFP4 checkpoint](https://huggingface.co/wangbo981016/longcat2.0-nvfp4/tree/a2300564a665d7ab15740860bb8905039e84e100)
