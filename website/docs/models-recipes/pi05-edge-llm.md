---
title: Pi0.5 action chunks with Edge-LLM
---

import Link from '@docusaurus/Link';

<Link to="/models-recipes/model-recipes/families/lerobot-pi05">Pi0.5 model reference</Link>

The generic LeRobot builder and the openpi family command accept some of the
same weights, but produce different action contracts. Select the openpi policy
explicitly. For example, LIBERO generates ten 7-dimensional robot actions:

~~~sh
trtmc lerobot_pi05 build lerobot/pi05_libero_base -o libero.bundle \
  --pi05-policy-config pi05_libero --precision fp16 \
  --edge-builder-python /path/to/edge-env/bin/python
trtmc inspect libero.bundle
~~~

Edge execution requires Model Connect's Pi0.5 C++ add-on **for the same Edge release as the Python builder**;
installing the Python wheel alone is not sufficient. In a
[Model Connect source build](../getting-started/source-build.md), select
`-DTRTMC_ENABLE_EDGELLM=ON -DTRTMC_EDGELLM_POLICY_SDK=ON`
to provision or validate the native 0.12.1 policy components. Rebuild any
0.12.0 engines before using the 0.12.1 runner. If the add-on is absent
or the eligible Edge build fails, the family warns and builds the same openpi
policy with native TensorRT. It does not switch to LeRobot preprocessing.
The bundle's sections distinguish Edge (`edge_llm.json`) from native
(`prefix.plan` and `denoise.plan`).

At inference, use the C++ `trtmc::ImagesStateTextToActionChunk` task with
named camera images, robot state and an instruction. The
[family recipe](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/lerobot_pi05/README.md#selecting-the-openpi-contract)
lists the policy-specific inputs and horizons, offline assets, and the
independent LIBERO reference. The recorded-frame comparison is a numerical
validation, not a closed-loop robot evaluation.

## 0.12.1 recorded-action results

Each policy was rebuilt on an NVIDIA A100 (SM80, CUDA 13.3, TensorRT
11.4.0.106). The Edge column used the 0.12.1 Python builder and C++ runner;
the native column used the same checkpoint and policy with no Edge add-on
installed. Each result covers one recorded observation and fixed initial
noise, compared with the independent openpi FP32 action chunk.

| Policy | Action shape | Native max absolute error | Edge max absolute error |
| --- | --- | ---: | ---: |
| `pi05_libero` | 10 × 7 | 0.000615 (pass) | 0.000524 (pass) |
| `pi05_droid` | 15 × 8 | 0.005367 (accuracy miss) | 0.001400 (pass) |
| `pi05_aloha` | 50 × 14 | 0.002353 (pass) | 0.001817 (pass) |

A pass means both the family checks and the upstream comparator passed
(cosine ≥ 0.99999 and maximum absolute error ≤ 0.005 for the comparator).
An accuracy miss means build and inference succeeded, but the recorded
actions missed a gate. Those configurations remain runnable, not qualified.
The 20 repeated inferences per bundle are repeats of the same input, not
20 independent observations or a closed-loop success rate.

## Recorded action comparisons (0.12.0)

Each row compares FP16 robot actions with independent FP32 reference actions
on **one fixed observation per policy**. Both Model Connect routes used the
same images, state, instruction, and initial noise for a given policy.

| Policy | Action shape | Native max absolute error | Edge max absolute error |
| --- | --- | ---: | ---: |
| `pi05_libero` | 10 × 7 | 0.000681 | 0.000849 |
| `pi05_droid` | 15 × 8 | 0.002371 | 0.002263 |
| `pi05_aloha` | 50 × 14 | 0.002264 | 0.001726 |

For DROID and ALOHA, the conversion from the pinned video frames to RGB
reproduced the original reference pixels exactly on both x86 and ARM.
The comparisons do not cover other episodes or closed-loop performance.
