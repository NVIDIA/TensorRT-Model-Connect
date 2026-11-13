# UVDoc document rectification

Implements `PaddlePaddle/UVDoc_safetensors` at revision
`bfa6aad03b549c7e2cf89cefd2fb02ba3bef2ae4` using one FP32 TensorRT mesh predictor.
The family owns RGB rescaling, BGR predictor input, aligned-corner bilinear
resizing, learned mesh interpolation and zero-padded bilinear image sampling.

Use `images_text_to_image_edit` with one document image, empty text and no
initial latents. Outputs are RGB `[0,1]` at the original image dimensions.
The learned predictor always consumes 712x488 pixels; input image dimensions
may differ. UInt8 RGB and finite Float32 `[0,1]` RGB are accepted.
Text instructions, multiple images, unsupported precision and distributed builds
are rejected.

Two family E2E cases compare portrait and landscape rectification through the
public SDK with the complete Transformers 5.20.2 reference, including its final
pixel conversion. Native geometry tests cover identity, center and out-of-image
meshes, predictor channel order and aligned-corner resizing.
