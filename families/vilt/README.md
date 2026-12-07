# ViLT

This family builds `ViltForQuestionAnswering` (`dandelin/vilt-b32-finetuned-vqa`
in the manifests) as one engine for the `images_text_to_text` task: one image,
resized by the runtime to the checkpoint size and placed on a 640 x 640 canvas
with a patch mask, and one question of up to 40 tokens; the answer is the
label with the highest logit.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the previous
fp32 engine (TF32 off). In fp16 the layer norms take their statistics in fp32,
the padding penalty is finite (-3e4) and the logits leave the engine in fp32.
Batch 1, TensorRT 11.4:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 2.967 | 0.637 | 4.7x | 450.0 / 228.7 |
| B300 | 2.854 | 0.658 | 4.3x | 450.0 / 230.0 |

On 600 held-out VQAv2 validation questions (`lmms-lab/VQAv2`, odd rows of the
first validation shard; the engine and PyTorch fp32 get the same resized
image), the fp16 engine gives the PyTorch answer for every question (VQA
accuracy 86.0% for both); no non-finite output on noise, black and white
images and a 40-token question.
