# xLSTM

This family supports `text_continuation` for the FP32 NX-AI/xLSTM-7b
checkpoint on one TensorRT device. It uses a strongly typed single-token
graph for both prefill and decode, and keeps the matrix, normalizer and
log-scale state in FP32 on the device between tokens. Each request starts
from zero recurrent state.

Text prefixes use the checkpoint's NFC byte-level BPE tokenizer and its
configured BOS insertion policy. Token-ID prefixes are used as supplied.
Generation is greedy, stops at the checkpoint EOS, and returns only the
generated IDs and their decoded text.

The checkpoint remains on Hugging Face under the NXAI Community License.
The family E2E tests compare generated IDs and text with the Transformers
native xLSTM reference.
