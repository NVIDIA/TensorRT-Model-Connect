/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useId, useState} from 'react';
import {ArrowDown, Minus, Plus} from 'lucide-react';
import styles from './styles.module.css';

const parts = {
  app: {
    name: 'Application',
    role: 'Asks for a result',
    title: 'The application depends on a Task.',
    detail: 'A Task defines the request and result. For example, an app that asks for a text embedding sends a string and receives a vector. It can use another family that handles the same Task without importing that family’s code.',
    files: 'The C++ SDK wraps the C API in libtrtmc_c.so.1. Some existing CLI commands use the runtime Task interface directly.',
  },
  family: {
    name: 'Model family',
    role: 'Handles the request',
    title: 'The family implements a Task and uses a backend.',
    detail: 'The family prepares the input, asks a backend to run the model and interprets the output. It only needs to know which operations the backend offers.',
    files: 'libtrtmc_model_<family>.so exports trtmc_create_family. The runtime supplies a BundleReader and an IBackend through FamilyContext.',
  },
  backend: {
    name: 'GPU backend',
    role: 'Runs the engine',
    title: 'The backend implements the engine interface.',
    detail: 'The TensorRT backend knows how to load and execute a compiled engine. It accepts tensors from the family. It does not need to know what the input text or the returned numbers mean.',
    files: 'libtrtmc_backend_trt.so implements IBackend and creates ITrtModule instances. It links to TensorRT and CUDA.',
  },
  shared: {
    name: 'Model Connect interfaces',
    role: 'Define how the parts work together',
    title: 'The shared code depends on no particular family.',
    detail: 'Model Connect defines the operations that the components use. The loader learns which implementations to open from the bundle when the application loads a model.',
    files: 'libtrtmc_runtime.so loads libraries. libtrtmc_core.so provides shared bundle and tensor operations. Neither links to a particular family.',
  },
};

export default function RuntimeDependencies() {
  const [selected, setSelected] = useState(null);
  const id = useId();
  const part = parts[selected];

  function block(key) {
    const active = key === selected;
    const Toggle = active ? Minus : Plus;
    return (
      <button
        className={styles.block}
        type="button"
        aria-controls={id}
        aria-expanded={active}
        onClick={() => setSelected(active ? null : key)}
      >
        <strong>{parts[key].name}</strong>
        <span>{parts[key].role}</span>
        <Toggle size={16} aria-hidden="true" />
      </button>
    );
  }

  return (
    <figure className={styles.diagram} aria-label="Code dependencies in Model Connect">
      <figcaption>Each arrow means “depends on”. Select a block to see its interfaces and libraries.</figcaption>
      <div className={styles.parts}>
        {['app', 'family', 'backend'].map((key) => (
          <div key={key}>
            {block(key)}
            <ArrowDown size={26} aria-hidden="true" />
          </div>
        ))}
      </div>
      {block('shared')}
      <div className={styles.detail} id={id} hidden={!part} aria-live="polite">
        {part && (
          <>
            <strong>{part.title}</strong>
            <p>{part.detail}</p>
            <details key={selected}>
              <summary>Show the library names</summary>
              {part.files}
            </details>
          </>
        )}
      </div>
    </figure>
  );
}
