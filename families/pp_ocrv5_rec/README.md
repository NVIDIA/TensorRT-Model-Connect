# PaddleOCRv5 server recognition

Implements `PaddlePaddle/PP-OCRv5_server_rec_safetensors` at revision
`542979d7cc3791732bb12af35313a6840952d79f`. The checkpoint declares
`pp_ocrv5_server_rec`; its HGNet-v2 backbone and recognition head are built
as one FP32 TensorRT engine. The family owns aspect-preserving antialiased bilinear resize,
RGB channel preservation, normalization, right padding and greedy CTC decoding.

Use the `images_text_to_text` Task with one user image and empty text. Results
contain recognized text and the collapsed nonblank character IDs from the
checkpoint vocabulary. Prompts, history, tools and multiple images are rejected.
RGB UInt8 or Float32 `[0,1]` inputs are accepted. The 48x320 profile accepts
images whose width/height ratio is at most 320/48; wider images are rejected.
Input preprocessing does not crop or stretch the text into that profile.

The manifest checks two generated text-line fixtures through the public SDK
against Transformers 5.20.2, requiring exact recognized text and character IDs.
Native tests cover RGB normalization, right padding, float validation and CTC
blank/duplicate handling, including repeated and Unicode characters.
