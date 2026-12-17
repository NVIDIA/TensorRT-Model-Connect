/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useMemo, useRef, useState} from 'react';
import {
  ArrowRight,
  AudioLines,
  Bot,
  ChartNoAxesCombined,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Dna,
  Eye,
  Layers3,
  LayoutGrid,
  List,
  PanelsTopLeft,
  SlidersHorizontal,
  Star,
  Text,
  X,
} from 'lucide-react';
import {
  activeTasks,
  domains,
  formatType,
  homePath,
  matchText,
  models,
  parallel,
  previewFor,
  recipePath,
  recipeTasks,
  recipes,
  searchable,
  taskLabel,
  tasks,
  unique,
} from './data';
import {Artwork, Empty, Jump, Picker, SearchBox, useRoute} from './ui';

const domainIcon = {
  Audio: AudioLines,
  Biology: Dna,
  'Computer Vision': Eye,
  Multimodal: Layers3,
  'Natural Language Processing': Text,
  Recommendation: Star,
  Robotics: Bot,
  'Time Series': ChartNoAxesCombined,
  'Molecular Modeling': Dna,
};
const taskGroups = domains.map((category) => ({
  category,
  icon: domainIcon[category] || PanelsTopLeft,
  tasks: activeTasks
    .filter((t) => tasks[t].category === category)
    .sort((a, b) => taskLabel(a).localeCompare(taskLabel(b))),
}));
const facets = [
  {
    id: 'precision',
    label: 'Precision',
    values: unique(recipes.map((r) => r.build.precision)).sort(),
    title: formatType,
    read: (r) => r.build.precision,
  },
  {
    id: 'quantization',
    label: 'Quantization',
    values: ['fp8', 'nvfp4', 'int4_awq', 'w8a16', 'none'],
    title: (x) => (x === 'none' ? 'No quantization' : formatType(x)),
    read: (r) => r.build.quantization || 'none',
  },
  {
    id: 'devices',
    label: 'Parallelism',
    values: unique(recipes.map(parallel)).sort(),
    title: (x) => x,
    read: parallel,
  },
  {
    id: 'execution',
    label: 'Inference',
    values: ['CLI example', 'API or family runner'],
    title: (x) => x,
    read: (r) => (r.runs.length ? 'CLI example' : 'API or family runner'),
  },
];
const pageSize = 12;
const plural = (n, s) => n.toLocaleString('en-US') + ' ' + s + (n === 1 ? '' : 's');

function DomainFilter({domain, filters, toggle}) {
  const {category, tasks: items, icon: Icon} = domain;
  const [expanded, setExpanded] = useState(items.some((t) => filters.task.includes(t)));
  const active = filters.domain.includes(category);
  return (
    <div className="mh-domain">
      <div className="mh-domain-main">
        <button
          className={'mh-domain-name' + (active ? ' is-active' : '')}
          aria-pressed={active}
          onClick={() => toggle('domain', category)}
        >
          <Icon size={16} strokeWidth={1.8} />
          <span>{category}</span>
          {active && <Check size={14} />}
        </button>
        <button
          className="mh-icon"
          aria-label={'Show ' + category + ' tasks'}
          aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}
        >
          {expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
        </button>
      </div>
      {expanded && (
        <div className="mh-task-choices">
          {items.map((task) => (
            <label className="mh-choice" key={task}>
              <input
                type="checkbox"
                checked={filters.task.includes(task)}
                onChange={() => toggle('task', task)}
              />
              <span>
                {taskLabel(task)}
                {items.filter((t) => taskLabel(t) === taskLabel(task)).length > 1 && <small>{task}</small>}
              </span>
            </label>
          ))}
        </div>
      )}
    </div>
  );
}

function Filters({filters, toggle, clear, count}) {
  return (
    <aside className="mh-filter" aria-label="Filter models">
      <div className="mh-filter-title">
        <strong>
          <SlidersHorizontal size={17} /> Filters
        </strong>
        <button className="mh-link" onClick={clear} disabled={!count}>
          Clear all
        </button>
      </div>
      <div className="mh-facet">
        <h3>Domain &amp; task</h3>
        {taskGroups.map((domain) => (
          <DomainFilter domain={domain} key={domain.category} filters={filters} toggle={toggle} />
        ))}
      </div>
      {facets.map((f) => (
        <details key={f.id} className="mh-facet" open>
          <summary>
            {f.label}
            <ChevronDown size={16} />
          </summary>
          {f.values.map((x) => (
            <label key={x} className="mh-choice">
              <input type="checkbox" checked={filters[f.id].includes(x)} onChange={() => toggle(f.id, x)} />
              {f.title(x)}
            </label>
          ))}
        </details>
      ))}
    </aside>
  );
}

function ModelCard({model, variants, list}) {
  const first = variants[0];
  const {label, description} = previewFor(first);
  const names = unique(variants.flatMap((r) => r.runs.map((c) => c.id?.split(' ').pop()))).filter(Boolean);
  const action = names.length ? names.slice(0, 2).join(' / ') : 'API';
  return (
    <Jump
      className={'mh-card' + (list ? ' is-list' : '')}
      to={recipePath(first)}
      aria-label={model.title + ', ' + label + ', ' + plural(variants.length, 'recipe') + ', view commands'}
      aria-description={previewFor(first).alt}
    >
      <Artwork recipe={first} />
      <div className="mh-card-copy">
        <div className="mh-card-owner">{model.owner}</div>
        <h3>{model.title}</h3>
        <p>{description}</p>
        <div className="mh-card-tags">
          <span className="mh-tag">{label}</span>
          <span className="mh-variants">{plural(variants.length, 'recipe')}</span>
        </div>
      </div>
      <div className="mh-card-action">
        <span>View commands</span>
        <ArrowRight size={16} />
        {list && <small>{names.length ? 'trtmc ' + action : 'SDK / native API'}</small>}
      </div>
    </Jump>
  );
}

export default function Catalog({defaultTask}) {
  const {route, change} = useRoute();
  const params = route.searchParams;
  const query = params.get('q') || '';
  const sort = params.get('sort') || 'recommended';
  const list = params.get('layout') === 'list';
  const filters = {};
  for (const key of ['domain', 'task', ...facets.map((f) => f.id)]) filters[key] = params.getAll(key);
  if (defaultTask && !filters.task.length) filters.task = [defaultTask];
  const selected = Object.entries(filters).flatMap(([key, values]) => values.map((value) => [key, value]));
  const count = selected.length;
  const dialog = useRef(null);
  const top = useRef(null);
  const groups = useMemo(() => {
    const filtered = [];
    for (const model of models) {
      const variants = model.variants.filter((r) => {
        if (query && !matchText(searchable.get(r.name), query)) return false;
        if (
          filters.domain.length &&
          !recipeTasks(r).some((t) => filters.domain.includes(tasks[t]?.category))
        )
          return false;
        if (filters.task.length && !recipeTasks(r).some((t) => filters.task.includes(t))) return false;
        return facets.every((f) => !filters[f.id].length || filters[f.id].includes(f.read(r)));
      });
      if (variants.length) filtered.push({model, variants});
    }
    const compare = (a, b) =>
      a.model.title.localeCompare(b.model.title, 'en', {numeric: true, sensitivity: 'base'});
    if (sort === 'az') filtered.sort(compare);
    if (sort === 'za') filtered.sort((a, b) => compare(b, a));
    if (sort === 'most') filtered.sort((a, b) => b.variants.length - a.variants.length || compare(a, b));
    return filtered;
  }, [route.search, defaultTask]);
  const total = groups.reduce((n, group) => n + group.variants.length, 0);
  const pageCount = Math.max(1, Math.ceil(groups.length / pageSize));
  const page = Math.max(1, Math.min(pageCount, Number.parseInt(params.get('page'), 10) || 1));
  const start = (page - 1) * pageSize;
  const shown = groups.slice(start, start + pageSize);

  function update(key, value) {
    const next = new URLSearchParams(params);
    if (key !== 'page' && key !== 'layout') next.delete('page');
    if (defaultTask && key !== 'task' && !next.has('task')) next.set('task', defaultTask);
    next.delete(key);
    for (const x of [].concat(value)) if (x) next.append(key, x);
    change(homePath + (next.size ? '?' + next : ''), {replace: true, scroll: false});
  }
  function toggle(key, value) {
    const current = filters[key];
    update(key, current.includes(value) ? current.filter((x) => x !== value) : [...current, value]);
  }
  function clear() {
    change(homePath, {replace: true, scroll: false});
  }
  function movePage(n) {
    update('page', n);
    top.current?.scrollIntoView({block: 'start'});
  }
  const filtersElement = <Filters {...{filters, toggle, clear, count: count + Boolean(query)}} />;
  return (
    <div className="mh-wrap mh-directory" ref={top}>
      <div className="mh-desktop-filter">{filtersElement}</div>
      <div className="mh-results">
        <div className="mh-results-head">
          <h1>Models</h1>
          <span aria-live="polite">
            {plural(groups.length, 'model')} <b>·</b> {plural(total, 'recipe')}
          </span>
        </div>
        <div className="mh-tools">
          <SearchBox
            id="recipe-search"
            placeholder="Search models, tasks or commands"
            value={query}
            onChange={(s) => update('q', s)}
            shortcut
          />
          <button className="mh-filter-button" onClick={() => dialog.current.showModal()}>
            <SlidersHorizontal size={16} /> Filters{count > 0 ? ' (' + count + ')' : ''}
          </button>
          <Picker label="Sort models" className="mh-sort" value={sort} onChange={(s) => update('sort', s)}>
            <option value="recommended">Recommended</option>
            <option value="az">Name A–Z</option>
            <option value="za">Name Z–A</option>
            <option value="most">Most recipes</option>
          </Picker>
          <div className="mh-view" role="group" aria-label="Model display">
            <button
              aria-label="Grid view"
              title="Grid view"
              aria-pressed={!list}
              onClick={() => update('layout', '')}
            >
              <LayoutGrid size={17} />
            </button>
            <button
              aria-label="List view"
              title="List view"
              aria-pressed={list}
              onClick={() => update('layout', 'list')}
            >
              <List size={18} />
            </button>
          </div>
        </div>
        {count > 0 && (
          <div className="mh-applied">
            {selected.map(([key, value]) => (
              <button key={key + value} onClick={() => toggle(key, value)}>
                {key === 'task'
                  ? taskLabel(value)
                  : facets.find((f) => f.id === key)?.title(value) || value}
                <X size={13} />
              </button>
            ))}
            <button className="mh-clear" onClick={clear}>
              Clear all
            </button>
          </div>
        )}
        {shown.length > 0 ? (
          <div className={'mh-grid' + (list ? ' mh-list' : '')}>
            {shown.map((group) => (
              <ModelCard key={group.model.key} model={group.model} variants={group.variants} list={list} />
            ))}
          </div>
        ) : (
          <Empty query={query} clear={clear} />
        )}
        {pageCount > 1 && (
          <nav className="mh-pager" aria-label="Model results pages">
            <button disabled={page === 1} aria-label="Previous page" onClick={() => movePage(page - 1)}>
              <ChevronLeft size={17} /> Previous
            </button>
            <span>
              Page {page} of {pageCount}
            </span>
            <button disabled={page >= pageCount} aria-label="Next page" onClick={() => movePage(page + 1)}>
              Next <ChevronRight size={17} />
            </button>
          </nav>
        )}
      </div>
      <dialog className="mh-drawer" ref={dialog}>
        <div className="mh-drawer-top">
          <strong>Filter models</strong>
          <button className="mh-icon" aria-label="Close filters" onClick={() => dialog.current.close()}>
            <X size={21} />
          </button>
        </div>
        {filtersElement}
        <div className="mh-drawer-bottom">
          <button className="mh-button" onClick={() => dialog.current.close()}>
            Show {plural(groups.length, 'model')}
          </button>
        </div>
      </dialog>
    </div>
  );
}
