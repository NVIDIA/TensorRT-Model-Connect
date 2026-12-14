# Inkling

The family builds the BF16 Inkling checkpoint into a TensorRT bundle. The
native SDK accepts one image, one audio clip, and a text instruction in order.
The initial profile accepts an 80 by 120 RGB image and up to 20 seconds of
16 kHz PCM. It generates a greedy text response.

The media engine computes Inkling dMel bins and image/audio embeddings. The
decoder uses local and full relative attention with persistent convolution and
KV state. The selected experts are read from the bundle on demand.

The official-checkpoint E2E compares native SDK tokens with a layer-streamed
Transformers reference using the same image and audio inputs.
