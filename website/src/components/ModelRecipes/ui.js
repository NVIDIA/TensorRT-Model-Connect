/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {createContext, useContext, useEffect, useRef, useState} from 'react';
import {ArrowUpRight, Check, ChevronDown, Copy, Search, X} from 'lucide-react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {source, previewFor} from './data';

export const Router = createContext(null);
export const useRoute = () => useContext(Router);
export const Jump = Link;
export function Repo({path, children, className = ''}) {
  return (
    <a href={source(path)} className={'mh-ext ' + className} target="_blank" rel="noreferrer">
      {children} <ArrowUpRight size={14} aria-hidden="true" />
    </a>
  );
}
export function Artwork({recipe, detail = false}) {
  const example = useBaseUrl('/img/model-hub/examples/' + recipe.preview + '.webp');
  if (!recipe.preview) return null;
  const {alt, label} = previewFor(recipe);
  return (
    <figure className="mh-art" data-example={recipe.preview}>
      <img
        key={recipe.preview}
        src={example}
        alt={'Illustration of ' + label.toLowerCase() + '. ' + alt}
        title={'Task illustration. ' + alt}
        width="960"
        height="450"
        decoding="async"
      />
      {detail && <figcaption>Task illustration</figcaption>}
    </figure>
  );
}
export function SearchBox({value, onChange, placeholder, id, shortcut = false}) {
  const ref = useRef(null);
  useEffect(() => {
    if (!shortcut) return;
    const onKey = (event) => {
      if (
        event.key === '/' &&
        !event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        !event.target.closest('input, textarea, [contenteditable="true"]')
      ) {
        event.preventDefault();
        ref.current?.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [shortcut]);
  return (
    <div className="mh-search">
      <Search size={19} aria-hidden="true" />
      <input
        ref={ref}
        type="search"
        autoComplete="off"
        aria-label={placeholder}
        id={id}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
      {value ? (
        <button
          aria-label="Clear search"
          className="mh-icon"
          onClick={() => {
            onChange('');
            ref.current.focus();
          }}
        >
          <X size={17} />
        </button>
      ) : (
        shortcut && <kbd>/</kbd>
      )}
    </div>
  );
}
export function Picker({label, value, onChange, children, className = ''}) {
  return (
    <div className={'mh-picker ' + className}>
      <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
        {children}
      </select>
      <ChevronDown aria-hidden="true" size={16} />
    </div>
  );
}

export function CopyButton({value, label = 'Copy', name, className = ''}) {
  const [status, setStatus] = useState('');
  const timer = useRef();
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    setStatus('');
  }, [value]);
  async function copy() {
    let result = 'Copied';
    try {
      await navigator.clipboard.writeText(value);
    } catch {
      const input = document.createElement('textarea');
      input.value = value;
      input.style.cssText = 'position:fixed;opacity:0;top:0;left:0;';
      document.body.appendChild(input);
      const active = document.activeElement;
      input.select();
      try {
        if (!document.execCommand('copy')) result = 'Select code to copy';
      } catch {
        result = 'Select code to copy';
      }
      input.remove();
      active?.focus({preventScroll: true});
    }
    setStatus(result);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setStatus(''), 2100);
  }
  return (
    <button className={'mh-copy ' + className} aria-label={status || name || label} onClick={copy}>
      {status === 'Copied' ? <Check size={15} /> : <Copy size={15} />}{' '}
      <span aria-live="polite">{status || label}</span>
    </button>
  );
}

// Break shell commands at option boundaries. Quoted prompts remain intact.
export function shellLines(value) {
  if (value.length < 82 || value.includes('\n')) return value;
  const words = value.match(/(?:[^\s'"]+|"[^"]*"|'[^']*')+/g) || [];
  const chunks = [];
  for (const word of words) {
    if (!chunks.length || word.startsWith('--')) chunks.push(word);
    else chunks[chunks.length - 1] += ' ' + word;
  }
  const lines = [chunks.shift()];
  for (const flag of chunks) {
    const prev = lines[lines.length - 1];
    if (
      lines.length > 1 &&
      prev.length + flag.length < 66 &&
      !flag.startsWith('--output ') &&
      !flag.startsWith('--revision ')
    ) {
      lines[lines.length - 1] += ' ' + flag;
    } else {
      lines.push('  ' + flag);
    }
  }
  return lines.join(' \\\n');
}
function Tokens({value}) {
  return value
    .split(/("(?:[^"\\]|\\.)*"|'[^']*'|--[A-Za-z][\w-]*|\btrtmc(?:-[a-z-]+)?\b|\bpython\b|\\\n)/g)
    .map((part, i) => {
      if (i % 2 === 0) return part;
      const type = part.startsWith('-')
        ? 'flag'
        : /['"]/.test(part[0])
          ? 'value'
          : part.startsWith('\\')
            ? 'slash'
            : 'bin';
      return (
        <span className={'mh-' + type} key={i}>
          {part}
        </span>
      );
    });
}
export function Code({syntax, language = 'bash', name}) {
  const show = language === 'bash' ? shellLines(syntax) : syntax;
  return (
    <div className="mh-code">
      <CopyButton value={show} name={'Copy ' + (name || 'code')} />
      <pre tabIndex={0}>
        <code>{language === 'bash' ? <Tokens value={show} /> : show}</code>
      </pre>
    </div>
  );
}
export function Empty({query, clear}) {
  return (
    <div className="mh-empty">
      <Search size={26} />
      <h3>{query ? 'No results for “' + query + '”' : 'No matching results'}</h3>
      <p>Try a different search or remove a filter.</p>
      <button className="mh-button" onClick={clear}>
        Clear all
      </button>
    </div>
  );
}
