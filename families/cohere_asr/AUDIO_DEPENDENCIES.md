# Cohere Arabic reference dependencies

This is a clean resolution of the three direct audio requirements (first
three rows) and their 25 transitive dependencies for CPython 3.12 on Linux
x86-64, glibc 2.39, with the development image's NumPy constraint. The
links point to the PyPI release files. The inventory uses each wheel's
`METADATA`, license files and active `Requires-Dist` entries without extras.
It describes the review environment. The earlier GPU run did not capture a
wheel lock. Other platforms and subsequent resolutions can differ.

The reference imports these packages for audio processing, waveform I/O
and tokenization. The family does not ship these wheels or link them into
the native runtime. The test process also uses the base environment's
PyTorch, Transformers and TensorRT stack.

| Wheel | Package license | Direct dependencies |
| --- | --- | --- |
| [`librosa-0.11.0-py3-none-any.whl`](https://pypi.org/project/librosa/0.11.0/#files) | ISC | audioread, numba, numpy, scipy, scikit-learn, joblib, decorator, soundfile, pooch, soxr, typing-extensions, lazy-loader, msgpack |
| [`soundfile-0.13.1-py2.py3-none-manylinux_2_28_x86_64.whl`](https://pypi.org/project/soundfile/0.13.1/#files) | BSD-3-Clause | cffi, numpy |
| [`sentencepiece-0.2.3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/sentencepiece/0.2.3/#files) | Apache-2.0 | None |
| [`audioread-3.1.0-py3-none-any.whl`](https://pypi.org/project/audioread/3.1.0/#files) | MIT | None |
| [`certifi-2026.11.20-py3-none-any.whl`](https://pypi.org/project/certifi/2026.11.20/#files) | MPL-2.0 | None |
| [`cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`](https://pypi.org/project/cffi/2.1.1/#files) | MIT-0 | pycparser |
| [`charset_normalizer-3.5.3-cp312-cp312-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl`](https://pypi.org/project/charset-normalizer/3.5.3/#files) | MIT | None |
| [`cloudpickle-3.1.3-py3-none-any.whl`](https://pypi.org/project/cloudpickle/3.1.3/#files) | BSD-3-Clause | None |
| [`decorator-5.3.2-py3-none-any.whl`](https://pypi.org/project/decorator/5.3.2/#files) | BSD-2-Clause | None |
| [`idna-3.22-py3-none-any.whl`](https://pypi.org/project/idna/3.22/#files) | BSD-3-Clause | None |
| [`joblib-1.6.0-py3-none-any.whl`](https://pypi.org/project/joblib/1.6.0/#files) | BSD-3-Clause | cloudpickle |
| [`lazy_loader-0.6-py3-none-any.whl`](https://pypi.org/project/lazy-loader/0.6/#files) | BSD-3-Clause | packaging |
| [`llvmlite-0.50.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/llvmlite/0.50.0/#files) | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | None |
| [`msgpack-1.2.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/msgpack/1.2.4/#files) | Apache-2.0 | None |
| [`narwhals-2.31.0-py3-none-any.whl`](https://pypi.org/project/narwhals/2.31.0/#files) | MIT | None |
| [`numba-0.68.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/numba/0.68.1/#files) | BSD-2-Clause | llvmlite, numpy |
| [`numpy-2.4.6-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/numpy/2.4.6/#files) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | None |
| [`packaging-26.4-py3-none-any.whl`](https://pypi.org/project/packaging/26.4/#files) | Apache-2.0 OR BSD-2-Clause | None |
| [`platformdirs-4.16.0-py3-none-any.whl`](https://pypi.org/project/platformdirs/4.16.0/#files) | MIT | None |
| [`pooch-1.9.0-py3-none-any.whl`](https://pypi.org/project/pooch/1.9.0/#files) | BSD-3-Clause | platformdirs, packaging, requests |
| [`pycparser-3.12-py3-none-any.whl`](https://pypi.org/project/pycparser/3.12/#files) | BSD-3-Clause | None |
| [`requests-2.34.2-py3-none-any.whl`](https://pypi.org/project/requests/2.34.2/#files) | Apache-2.0 | charset-normalizer, idna, urllib3, certifi |
| [`scikit_learn-1.10.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/scikit-learn/1.10.0/#files) | BSD-3-Clause | numpy, scipy, joblib, narwhals, threadpoolctl |
| [`scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/scipy/1.18.1/#files) | BSD-3-Clause | numpy |
| [`soxr-1.2.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`](https://pypi.org/project/soxr/1.2.0/#files) | LGPL-2.1-or-later | numpy |
| [`threadpoolctl-3.8.0-py3-none-any.whl`](https://pypi.org/project/threadpoolctl/3.8.0/#files) | BSD-3-Clause | None |
| [`typing_extensions-4.16.0-py3-none-any.whl`](https://pypi.org/project/typing-extensions/4.16.0/#files) | PSF-2.0 | None |
| [`urllib3-2.8.1-py3-none-any.whl`](https://pypi.org/project/urllib3/2.8.1/#files) | MIT | None |

## Bundled components and redistribution

- SoundFile's BSD license covers the wrapper. Its wheel contains
  `_soundfile_data/libsndfile_x86_64.so` (libsndfile 1.2.2) and
  `_soundfile_data/COPYING` (LGPL 2.1). The binary also identifies
  FLAC 1.4.3, Opus 1.4, libVorbis 1.3.7 and LAME 3.100. These are
  embedded version strings. Review the [libsndfile 1.2.2 sources](https://github.com/libsndfile/libsndfile/tree/1.2.2)
  and codec notices before packaging it.
- The soxr wheel carries `COPYING.LGPL`, `LICENSE-libsoxr.txt`
  (LGPL-2.1-or-later) and the separate PFFFT notice in `LICENSE-PFFFT.txt`.
- NumPy and SciPy include OpenBLAS (BSD-3-Clause), libgfortran
  (GPL-3.0-or-later WITH GCC-exception-3.1) and libquadmath
  (LGPL-2.1-or-later). SentencePiece and
  scikit-learn include libgomp (GPL with GCC Runtime Library Exception).
  Consult the wheel notices and [GCC runtime terms](https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html).
  SentencePiece declares Apache-2.0 in its metadata but the wheel has no
  standalone license file. Its upstream project publishes the
  [license](https://github.com/google/sentencepiece/blob/master/LICENSE).
- Preserve the additional notices shipped with Numba and llvmlite,
  including LLVM's exception. Certifi's CA bundle is MPL-2.0.

These package declarations do not clear redistribution of native libraries.
Keep the dependencies external. Before distributing a wheel set or image,
review the original notices, source availability, replacement and relinking
requirements and any applicable exceptions with the open-source reviewers.
