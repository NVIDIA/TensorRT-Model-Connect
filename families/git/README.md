# GIT image captioning

The GIT native WordPiece tokenizer uses ICU for Unicode normalization and
character handling. Install the ICU development package (for example,
`libicu-dev` on Ubuntu) before configuring a build that includes the GIT
family. The default all-family build includes GIT.

The caption Task accepts RGB images up to 8192 pixels per side. Its default output limit is the smaller of 16 and the number of decoder positions remaining after the start token.

The `images_text_to_text` v1.0 Task takes one user message with one RGB image
and one raw WordPiece caption text part. Pass an empty string for unprefixed captioning. Pass contiguous interleaved
float32 RGB in [0, 1] or UInt8 RGB. The result owns the newly generated token
IDs and caption text. The default token limit is the smaller of 16 and the
text capacity minus one; an EOS override selects a different stop token.
Rebuild older `vision_language_generation` bundles for this Task. The benchmark image
`tests/data/sign.png` is rendered from the original synthetic sign in the family E2E.
