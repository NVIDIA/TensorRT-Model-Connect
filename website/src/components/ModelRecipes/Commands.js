/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React, {useMemo} from 'react';
import {
  ArrowRight,
  Box,
  ChartColumn,
  CirclePlay,
  Eye,
  FlaskConical,
  Layers3,
  Mic,
  Network,
  Server,
  Terminal,
  Text,
  WandSparkles,
} from 'lucide-react';
import {commandPath, commands, homePath, matchText, profileByName, recipePath} from './data';
import {Code, Empty, Jump, Picker, SearchBox, useRoute} from './ui';
import {argName, describe, Options} from './Options';

const icons = {
  'Getting started': CirclePlay,
  'Family commands': Layers3,
  Vision: Eye,
  Language: Text,
  Audio: Mic,
  Generation: WandSparkles,
  Robotics: Network,
  Scientific: FlaskConical,
  Serving: Server,
  Benchmarking: ChartColumn,
};
const groups = Object.keys(icons);
const all = Object.entries(commands).sort(([a, first], [b, second]) => {
  const order = groups.indexOf(first.group) - groups.indexOf(second.group);
  if (order !== 0) return order;
  return first.group === 'Getting started' ? 0 : a.localeCompare(b);
});
const searchData = new Map(
  all.map(([id, c]) => [
    id,
    [id, c.title, c.note, c.group, ...c.args.map((arg) => argName(arg) + ' ' + describe(arg))].join(' '),
  ]),
);
export default function Commands() {
  const {route, change} = useRoute();
  const query = route.searchParams.get('q') || '';
  const group = route.searchParams.get('group') || '';
  const results = useMemo(() => {
    const candidates = all.filter(([, c]) => !group || group === c.group);
    const needle = query.trim().replace(/\s+/g, ' ').toLowerCase();
    if (!needle) return candidates;
    const exact = candidates.filter(([id]) => id === needle);
    if (exact.length) return exact;
    const names = candidates.filter(([id]) => matchText(id, needle));
    if (names.length) return names;
    return candidates.filter(([id]) => matchText(searchData.get(id), needle));
  }, [query, group]);
  function update(text, category) {
    const onOverview = route.searchParams.get('view') === 'commands';
    const params = new URLSearchParams();
    if (onOverview) params.set('view', 'commands');
    if (text) params.set('q', text);
    if (category) params.set('group', category);
    change((onOverview ? homePath : commandPath) + (params.size ? '?' + params : ''), {replace: true});
  }
  return (
    <div className="mh-wrap mh-directory mh-command-directory">
      <aside className="mh-filter mh-groups" aria-label="Command groups">
        <div className="mh-filter-title">
          <strong>
            <Terminal size={17} /> Command groups
          </strong>
        </div>
        <div className="mh-facet">
          {['', ...groups].map((name) => {
            const Icon = icons[name] || Box;
            return (
              <button
                key={name}
                className={'mh-domain-name' + (group === name ? ' is-active' : '')}
                aria-pressed={group === name}
                onClick={() => update('', name)}
              >
                <Icon size={16} />
                <span>{name || 'All commands'}</span>
                <small>{all.filter(([, c]) => !name || c.group === name).length}</small>
              </button>
            );
          })}
        </div>
      </aside>
      <section className="mh-results">
        <div className="mh-results-head">
          <h1>{group || 'All commands'}</h1>
          <span aria-live="polite">
            {results.length} of {all.length} commands
          </span>
        </div>
        <div className="mh-tools">
          <SearchBox
            id="command-search"
            placeholder="Search commands, flags or actions"
            value={query}
            onChange={(s) => update(s, group)}
            shortcut
          />
          <Picker
            label="Command group"
            className="mh-mobile-group"
            value={group}
            onChange={(v) => update('', v)}
          >
            <option value="">All commands</option>
            {groups.map((g) => (
              <option key={g}>{g}</option>
            ))}
          </Picker>
        </div>
        {!results.length && <Empty query={query} clear={() => update('', '')} />}
        {results.map(([id, c], i) => {
          const sample = profileByName.get(c.example);
          return (
            <React.Fragment key={id}>
              {(!i || results[i - 1][1].group !== c.group) && !group && (
                <h3 className="mh-command-group">{c.group}</h3>
              )}
              <article className="mh-command-item">
                <header>
                  <h3>{id}</h3>
                  {sample && (
                    <Jump to={recipePath(sample)}>
                      Model recipe <ArrowRight size={14} />
                    </Jump>
                  )}
                </header>
                <p>{c.note}</p>
                <Code syntax={c.syntax} name={id} />
                <Options step={{id, syntax: c.syntax}} />
              </article>
            </React.Fragment>
          );
        })}
      </section>
    </div>
  );
}
