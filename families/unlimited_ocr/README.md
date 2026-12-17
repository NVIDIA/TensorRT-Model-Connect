# Unlimited-OCR

The native FP32 TensorRT family accepts one RGB image and a user instruction through `images_text_to_text`. It encodes the aspect-preserving global view, adds local tiles for images longer than 640 pixels on either side, and combines the projected rows with the checkpoint's learned image separators. The decoder retains the prompt and uses the checkpoint's sliding window for generated tokens.

The E2E test builds the pinned Baidu checkpoint and runs the public native CLI on three labelled printed documents. It compares the recognized text, region type, and box overlap with a fresh Transformers reference. The receipt exercises local tiling.
