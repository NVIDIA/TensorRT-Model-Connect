# EXAONE 4.5

This family builds the LG AI Research [EXAONE 4.5 33B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B)
vision-language model for the `images_text_to_text` Task. It uses the checkpoint
weights in BF16 and runs one sequence per GPU. The builder emits a vision plan
and one decoder plan shared by chunked prefill and greedy decode. Runtime
accepts user images and ordinary user, system, and assistant text. The bundle
supports up to 8,192 sequence positions and 4,096 vision patches per image.

The checkpoint is distributed separately under the
[EXAONE AI Model License Agreement 1.2 - NC](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/blob/570aa4b15a4f45ba1133072b45f50198f6e3b4fd/LICENSE).

## Runtime prerequisites

The release wheel uses host ICU libraries compatible with the wheel build.
For a wheel built on Ubuntu 24.04, install the `libicu74` package on the host.
Source builds also require the ICU development package (`libicu-dev`).
