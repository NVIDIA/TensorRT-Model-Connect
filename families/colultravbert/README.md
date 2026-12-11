# ColUltraVBERT

`athrael-soju/ColUltraVBERT` supplies image-document relevance through `text_image_to_relevance`. The FP32 TensorRT path includes SigLIP, the normalized pixel-shuffle connector, all 24 UltraBERT layers with their distinct full/sliding attention and rotary positions, the 768-dimensional Dense head, token normalization, and native MaxSim scoring.

The initial profile accepts one square UInt8 RGB document with side 1–4096 and one ASCII query of at most 8192 input bytes and 512 processed tokens. The publisher’s tile cap selects 2560 pixels for square images: 25 local tiles and one global tile, each 512 pixels. All 1734 document tokens and ten query augmentation tokens participate in scoring. Image placeholders in query text are rejected. This profile uses one GPU, no KV cache, and no quantization.

Build with `trtmc build CHECKPOINT --family colultravbert --task text_image_to_relevance --precision fp32 --output model.bundle`. Install `requirements.txt` for build and reference dependencies. Production inference uses the family DSO and public SDK; Python is used only for building and independent tests. Select `pytest families/colultravbert/tests --e2e-model colultravbert` with `TRTMC_COLULTRAVBERT_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_NATIVE_BUILD_DIR` set. Set `TRTMC_COLULTRAVBERT_MODEL_DIR` to the snapshot directory named
`486d2f2f1cf9b1cb23b250b0a04dc43a38971e80` or a symlink to it. The pinned
publisher SentenceTransformers reference is loaded locally with its audited custom configuration, model and processor code. Full comparisons cover two different document/query pairs and every preprocessed image pixel.
