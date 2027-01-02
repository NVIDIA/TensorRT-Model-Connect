# Gemma native Task SDK

Install the family reference dependencies with
`python -m pip install -r families/gemma/requirements.txt` to load Gemma 4
checkpoints in the Hugging Face parity tests.

Text-only Gemma checkpoints build with `text_continuation` as their primary
Task. A UTF-8 prefix can use the checkpoint chat template. A native token-ID
prefix is already formatted and is passed to the decoder directly. Both
requests return only the newly generated token IDs, decoded text and phase
timings. The default token budget is 128, subject to the compiled cache size.
Previously built bundles keep their stored primary Task. Rebuild them with
`text_continuation` to change default CLI dispatch. The family continues to
accept the explicit `text_generation` build alias.

The public Task accepts up to 256 KiB of UTF-8 text per request, including the system prompt and all media message text. The token capacity still applies after formatting.

The native Task exposes `stop_on_boxed_answer` and `stop_check_interval`
for dataset evaluation. When enabled, the decoder checks newly generated text
at the selected interval. It stops after a nonempty, balanced `\boxed{...}`
answer or a completed `Final answer:` line. A plain answer that still ends
at the current token boundary can continue until a newline or the checkpoint EOS.

For example, build a text bundle with `trtmc gemma build MODEL -o gemma.bundle`
and use `trtmc run gemma.bundle --prompt "Hello" --max-new-tokens 8`. C11
callers request the `text_continuation` v1 table. C++17 callers use
`model.task<trtmc::TextContinuation>()`.

Gemma4 bundles retain their checkpoint- and provider-specific image and audio
Tasks. Query the loaded bundle for its available Tasks and configuration
fields. The optional Edge provider accepts text strings on its continuation
route.
