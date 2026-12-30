# ModernVBERT V-SPLADE retrieval

This family implements [V-SPLADE Quality](https://huggingface.co/naver/v-splade-quality)
with TensorRT on one GPU. It returns a 50,368-element vector indexed by the
checkpoint's base vocabulary. Zero entries correspond to absent terms. The
query and document use the same vocabulary and can be scored by dot product.

The document encoder merges SigLIP image tokens into ModernBERT and applies
SPLADE term expansion and max pooling. The `query` role sums the checkpoint's
static weights for repeated query tokens. Text embeddings default to the
`document` role. Image-plus-text embeddings treat the supplied text as part
of the document.

```bash
python -m tensorrt_model_connect build naver/v-splade-quality \
  --revision 99bdc93f42460e595b2fb1e78b96edd44e898441 -o v-splade.bundle
trtmc embed v-splade.bundle --task image_to_embedding --image document.png
trtmc embed v-splade.bundle --task image_text_to_embedding --image document.png --text 'Archived copy'
trtmc embed v-splade.bundle --task text_to_embedding --role query --text 'signed forms'
```

The BF16 plans run every GEMM (projections, attention products and the sparse
head) on BF16 inputs with FP32 accumulation, and promote normalization,
attention scores and softmax, and the sparse head reduction to FP32. The sequence profile defaults to 1,536 tokens.
The supported Tasks accept one input at a time. Image views and their size
follow the checkpoint's Idefics3 processor configuration.

Validation compares the public Task results against PyTorch and the pinned
checkpoint, covering image, joint, text document and query requests.

Image inputs are limited to 32 Mi pixels before tiling. Text requests, including
image captions, are limited to 1 MiB of UTF-8 before tokenization. Both limits
apply to native Task calls.

## FP8 quantization study (not shipped)

Measured with TensorRT 11.5 against the BF16 default build, on one 17-tile page
(17 vision calls and a 1152-token document) and on 100 held-out DocVQA pages
(`vidore/docvqa_test_subsampled`) scored with their questions against the FP32
PyTorch reference. The FP8 build quantized every SigLIP q/k/v/out, fc1 and fc2
and every ModernBERT Wqkv, Wo, Wi and MLP Wo projection (156 of 160; 4 outlier
inputs stayed BF16) with per-tensor weight scales from the BF16 weights and
static activation scales calibrated (max) on 100 other DocVQA pages and their
questions. The patch convolution, connector, attention products and sparse
head stayed as in the default build.

| Build | Page B200 | Page B300 | Plans | Document cosine mean / min | nDCG@5 | Top-1 agreement |
|---|---|---|---|---|---|---|
| BF16 (default) | 17.7 ms | 16.1 ms | 552 MiB | 0.9992 / 0.993 | 0.582 | 0.96 |
| FP8 | 16.9 ms (1.05x) | 15.1 ms (1.07x) | 374 MiB | 0.973 / 0.909 | 0.591 | 0.81 |

The reference scores nDCG@5 0.586. Subsets on B200 (page time, mean cosine):
ModernBERT only 1.00x, 0.987; SigLIP only 1.04x, 0.984; without the MLP down
projections 1.02x, 0.978; inputs above 4x the median of their kind kept BF16
1.04x, 0.975. FP8 is not shipped: it is at most 7% faster, while the sparse
document vectors move by 18 to 23% relative L2 (BF16: 4%) and the top-ranked
page of the reference changes for 5 to 19% of the questions; nDCG@5 on 100
questions stays within its noise.
