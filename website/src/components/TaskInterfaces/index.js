/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useState} from 'react';
import {Search} from 'lucide-react';
import data from '@generated/task-interfaces.json';
import styles from './styles.module.css';

const source = (path) =>
  `https://github.com/NVIDIA/TensorRT-Model-Connect/blob/${data.revision}/${path}`;

export default function TaskInterfaces() {
  const [query, setQuery] = useState('');
  const words = query.toLowerCase().trim().split(/\s+/);
  const matches = data.interfaces.filter(({id, name, label, topic}) => {
    const text = [id, name, label, topic].join(' ').toLowerCase();
    return words.every((word) => text.includes(word));
  });
  return (
    <section className={styles.index} aria-label="Shared Task interfaces">
      <label className={styles.search}>
        <Search size={19} aria-hidden="true" />
        <input
          type="search"
          aria-label="Search Task IDs and interfaces"
          placeholder="Try audio or masked text"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </label>
      <p role="status">{matches.length} of {data.interfaces.length} shared Task IDs</p>
      {matches.length === 0 ? (
        <p>Try a shorter term or a word from the input or result. Check the source paths below for related operations.</p>
      ) : (
        <div className={styles.results} tabIndex={0} role="region" aria-label="Matching interfaces">
          {matches.map(({id, header, name, cppHeader, cHeader, sdk, example}) => (
            <div className={styles.row} key={id}>
              <div>
                <code>{id}</code>
                <a href={source(header)}>{name}</a>
              </div>
              <div className={styles.links}>
                {sdk ? (
                  <>
                    <a href={source(cppHeader)} title={sdk} aria-label={`C++ SDK for ${id}`}>C++ SDK</a>
                    <a href={source(cHeader)} aria-label={`C SDK for ${id}`}>C SDK</a>
                  </>
                ) : <span>Legacy runtime</span>}
                {example && <a href={source(example)} aria-label={`Call example for ${id}`}>Example</a>}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
