# OWL-ViT

The native `image_text_to_boxes` task accepts dotted text prompts, with one
text-engine inference per non-empty phrase. Each request supports at most
64 phrases and 65,536 bytes of prompt text in total. Duplicate phrases count
toward the phrase limit; empty dotted segments do not. The byte limit includes
separators and whitespace.

Source RGB images support at most 16,777,216 pixels, with neither side exceeding
8,192 pixels. For contiguous float32 RGB this bounds the caller image to
192 MiB and the source-sized RGB-byte scratch buffer to 48 MiB. Source dimensions
are checked before byte-count multiplication, pixel reads, or scratch allocation.
The same limits apply to the standalone native preprocessing entry point.

The runtime rejects requests over either limit before image preprocessing,
tokenization, or engine execution. Accepted phrases retain the existing
tokenization and truncation to the built text profile. These limits bound
preprocessing and phrase-dependent work for one request; callers remain
responsible for deployment-level scheduling and admission.
