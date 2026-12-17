/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import {PencilLine, RotateCcw} from 'lucide-react';

const labels = {
  prompt: 'Prompt',
  text: 'Text',
  context: 'Context',
  image: 'Image path',
  audio: 'Audio path',
  query: 'Query',
  document: 'Document',
  input: 'Input file',
  left: 'Left image',
  right: 'Right image',
  record: 'JSON record',
  state: 'State file',
  frame: 'Frame path',
};
const editable =
  /--(prompt|text|context|image|audio|query|document|input|left|right|record|state|frame) ("[^"]*"|'[^']*'|[^\s'"]+)/g;

function quoteShell(value) {
  return "'" + value.replaceAll("'", "'\"'\"'") + "'";
}

export function customize(step, edits = {}) {
  const fields = [];
  const syntax = step.syntax.replace(editable, (original, key, raw) => {
    const initial = /^['"]/.test(raw) ? raw.slice(1, -1) : raw;
    if (!initial) return original;
    const index = fields.length;
    const value = edits[index] ?? initial;
    fields.push({key, index, initial, value});
    return value === initial ? original : '--' + key + ' ' + quoteShell(value);
  });
  return {...step, fields, syntax};
}

export function EditInputs({step, update}) {
  if (!step.fields?.length) return null;
  const changed = step.fields.some((field) => field.value !== field.initial);
  return (
    <details className="mh-edit">
      <summary>
        <PencilLine size={14} /> {changed ? 'Edit inputs · modified' : 'Edit inputs'}
      </summary>
      <div className="mh-edit-fields">
        {step.fields.map((field) => (
          <label key={field.index}>
            {labels[field.key]}
            {step.fields.filter((f) => f.key === field.key).length > 1 ? ' ' + (field.index + 1) : ''}
            <input
              type="text"
              value={field.value}
              onChange={(e) => update(field.index, e.target.value)}
              spellCheck="false"
            />
          </label>
        ))}
        {changed && (
          <button className="mh-link" onClick={() => update(null)}>
            <RotateCcw size={13} /> Restore example
          </button>
        )}
      </div>
    </details>
  );
}
