# BitNet 2B 4T text generation

Native ByteLevel tokenization uses ICU. Install the ICU development package
(`libicu-dev` on Debian and Ubuntu) for a default CMake build or a build that
selects BitNet.

The E2E case uses the Transformers commit pinned in `tests/requirements.txt`.
Prepare the isolated reference through the repository pipeline setup with
`MODEL=bitnet` before running the selected E2E test.
