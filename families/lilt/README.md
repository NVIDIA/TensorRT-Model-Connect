# LiLT

LiLT RoBERTa EN Base returns one text feature vector per token for a document.
The `DocumentWordsToTokenFeatures` Task accepts caller-supplied words in
reading order and their XYXY pixel boxes. The original image dimensions define
the coordinate system. LiLT's text and layout streams use token IDs and
normalized boxes, and the encoder has no image-pixel input.

The family supports the Transformers `LiltModel` base architecture on TensorRT
in FP32, with one document per request and a fixed sequence profile of up to
512 positions. An overlength request reports an error. Output rows include
special tokens and padding, identified by their token-to-word mapping.

The family tests compare token and box preprocessing with the Hugging Face
tokenizer and compare native features with Transformers at the pinned
checkpoint revision.
