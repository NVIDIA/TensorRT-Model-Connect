/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useState} from 'react';
import CodeBlock from '@theme/CodeBlock';
import styles from './styles.module.css';

function shellQuote(value) {
  return "'" + value.replaceAll("'", "'\\''") + "'";
}

function defaults(layout) {
  return {
    layout,
    gpu: layout === 'drive' ? '110' : 'auto',
    customSm: '',
    sdkRoot: '/opt/tensorrt',
    cudaRoot: '/usr/local/cuda',
    includeDir: '',
    library: '',
  };
}

function buildCommand({layout, gpu, customSm, sdkRoot, cudaRoot, includeDir, library}) {
  let include = '"/usr/include/$(gcc -print-multiarch)"';
  let runtime = '"/usr/lib/$(gcc -print-multiarch)/libnvinfer.so"';
  if (layout === 'archive') {
    include = shellQuote(`${sdkRoot}/include`);
    runtime = shellQuote(`${sdkRoot}/lib/libnvinfer.so`);
  } else if (layout === 'drive') {
    include = '/usr/include/aarch64-linux-gnu';
    runtime = '/usr/lib/aarch64-linux-gnu/libnvinfer.so.11.0.1';
  }
  const sm = gpu === 'custom' ? customSm.replace('.', '') : gpu;
  return [
    'build=$(mktemp -d build-trt-XXXXXX) && cmake -S . -B "$build"',
    '-DCMAKE_BUILD_TYPE=Release',
    `-DCMAKE_CUDA_COMPILER=${shellQuote(`${cudaRoot}/bin/nvcc`)}`,
    `-DCMAKE_CUDA_ARCHITECTURES=${gpu === 'auto' ? 'native' : sm}`,
    `-DTRTMC_TRT_INCLUDE_DIR=${includeDir ? shellQuote(includeDir) : include}`,
    `-DTRTMC_TRT_LIBRARY=${library ? shellQuote(library) : runtime}`,
    '-DTRTMC_BUILD_FAMILIES= -DTRTMC_ENABLE_BYOK=OFF -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF',
    '&& cmake --build "$build" --parallel 4 --target trtmc_backend_trt',
  ].join(' ');
}

export default function TensorRTBuildSelector() {
  const [settings, setSettings] = useState(() => defaults('packages'));
  const {layout, gpu, customSm, sdkRoot, cudaRoot, includeDir, library} = settings;
  function update(key, value) {
    setSettings(previous => ({...previous, [key]: value}));
  }

  function changeLayout(layout) {
    setSettings(previous => ({...defaults(layout), cudaRoot: previous.cudaRoot, sdkRoot: previous.sdkRoot}));
  }

  const paths = [cudaRoot, ...(layout === 'archive' ? [sdkRoot] : []), ...[includeDir, library].filter(Boolean)];
  const invalidPath = paths.some(path => !path.startsWith('/') || /[\x00-\x1f\x7f]/.test(path));
  const invalidSm = gpu === 'custom' && !/^(?:[1-9]\d{1,2}|[1-9]\d?\.\d)$/.test(customSm);

  return (
    <section className={styles.selector} aria-label="TensorRT wrapper build command">
      <div className={styles.controls}>
        <label>TensorRT installation
          <select value={layout} onChange={e => changeLayout(e.target.value)}>
            <option value="packages">Debian / Ubuntu packages</option>
            <option value="archive">Extracted SDK archive</option>
            <option value="drive">DRIVE OS 7.2.5 · TensorRT 11.0.1</option>
          </select>
        </label>
        <label>Target GPU
          <select value={gpu} onChange={e => update('gpu', e.target.value)}>
            <option value="auto">Detect local GPUs (CMake 3.24+)</option>
            <option value="110">Thor (SM110)</option>
            <option value="103">GB300 (SM103)</option>
            <option value="custom">Enter compute capability</option>
          </select>
        </label>
        {layout === 'archive' && <label>Extracted SDK directory
          <input value={sdkRoot} onChange={e => update('sdkRoot', e.target.value)} />
        </label>}
        {gpu === 'custom' && <label>GPU compute capability
          <input value={customSm} placeholder="e.g. 8.9 or 89" aria-invalid={invalidSm}
            onChange={e => update('customSm', e.target.value)} />
        </label>}
      </div>
      <details className={styles.paths}>
        <summary>Customize SDK paths</summary>
        <div className={styles.controls}>
          <label>CUDA toolkit directory
            <input value={cudaRoot} onChange={e => update('cudaRoot', e.target.value)} />
          </label>
          <label>TensorRT include directory
            <input value={includeDir} placeholder={layout === 'archive' ? sdkRoot + '/include' : 'Package default'}
              onChange={e => update('includeDir', e.target.value)} />
          </label>
          <label>TensorRT runtime library
            <input value={library} placeholder={layout === 'archive' ? sdkRoot + '/lib/libnvinfer.so' : 'Package default'}
              onChange={e => update('library', e.target.value)} />
          </label>
        </div>
      </details>
      {invalidPath || invalidSm ? <p role="status">
        {invalidPath ? 'Enter an absolute path for each SDK location.' : 'Enter the GPU compute capability, for example 8.9 or 89.'}
      </p> : <CodeBlock language="bash" title="Build command">{buildCommand(settings)}</CodeBlock>}
    </section>
  );
}
