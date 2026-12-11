# Evolla

`westlake-repl/Evolla-10B-hf` implements `protein_text_to_text` with complete FP32 TensorRT SaProt encoding, learned sequence compression and autoregressive language generation. Native execution owns the structure-aware vocabulary, BPE tokenization, the published protein-expert prompt template and greedy generation. It retains all pretrained aligners and their learned attention/feed-forward gates.

The profile accepts one protein of 1–254 residues and one ASCII question. Amino acids are case insensitive: the 20 canonical residues, `X` and `#` are accepted; unknown pairs use the published unknown token. Optional aligned structural tokens use the `foldseek-3di` encoding and its 20-symbol alphabet plus `#`. Missing structure means one unknown `#` per residue. Length mismatches and unsupported symbols/encodings are rejected. Protein encoding pads to 256 tokens with its attention mask.

The language context is at most 512 tokens; the initial formatted question must fit 384 tokens. `max_new_tokens` is 1–128 (default 128). Greedy decoding stops at the checkpoint EOS token or the requested limit. Returned token IDs include a generated EOS; displayed text omits special tokens. Dynamic KV caching, sampling, quantization, batches and media inputs are unsupported. Each decoding step recomputes the text prefix and reuses the compressed protein features.

The checkpoint contains one obsolete absolute-position table. The official rotary protein encoder does not use it; all actual model parameters must load without missing or mismatched weights. Compact eight-head K/V projections are retained and expanded only for attention against the 32 query heads.

Install `requirements.txt` and build with `trtmc build CHECKPOINT --family evolla --task protein_text_to_text --precision fp32 --output model.bundle`. Set `TRTMC_EVOLLA_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`, then select `pytest families/evolla/tests --e2e-model evolla` for complete native SDK generation against the pinned original Transformers model.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_evolla_sdk_cpp`, `trtmc_model_evolla`, and `trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries.
