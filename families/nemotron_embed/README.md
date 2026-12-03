# Nemotron embedding input admission

The native `text_to_embedding` task accepts one nonempty UTF-8 input with a
default, query, or document role. It adds the checkpoint's role prefix, tokenizes
the resulting text, and rejects token counts outside the built sequence profile.
The engine's sequence length limits inference tokens, not the original text size
or the cost of Unicode normalization and tokenization.

Applications exposing this SDK task to untrusted clients must enforce a raw
UTF-8 byte limit and a preprocessing-work budget before copying requests or
invoking the SDK. Choose these admission limits for the application's memory,
latency, and concurrency requirements. The native task has no configurable
request-byte budget and does not provide request cancellation during tokenization.
The public SDK serializes execution on a model handle, so expensive preprocessing
can delay other requests sharing that handle. Host admission control is required
even when a request will eventually exceed the token profile.

## Precision

The default build precision is bf16, the type stored in the checkpoint;
`--precision fp32` remains available. Linears, attention and the residual
stream run in the build precision; RMSNorm statistics, SiLU, mean pooling and
the L2 normalization run in float32, and the returned embedding is float32.
fp16 is rejected because its accuracy changed between two builds of the same
graph.

At a 256-token profile with one sequence, a full request (input copy, engine,
output copy) takes 1.48 ms (B200) and 1.37 ms (B300) in bf16, versus 11.2 ms
and 10.5 ms in fp32, with TensorRT 11.4. Against the float32 PyTorch
reference on 192 held-out WikiText queries and documents, bf16 embeddings have
cosine >= 0.99992 and the same top-1 retrieval result for every query.
