/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import {ChevronRight, Grid2X2, Layers, Terminal} from 'lucide-react';
import {useHistory, useLocation} from '@docusaurus/router';
import useBaseUrl from '@docusaurus/useBaseUrl';
import useIsBrowser from '@docusaurus/useIsBrowser';
import {activeTasks, commandPath, domains, homePath, recipes, recipeTasks, taskLabel, tasks} from './data';
import {Jump, Router} from './ui';
import Catalog from './Catalog';
import Commands from './Commands';
import Model from './Model';
import './hub.css';

function CatalogTabs({active}) {
  return (
    <div className="mh-tabs-wrap">
      <nav className="mh-wrap mh-tabs" aria-label="Explore models">
        <Jump to={homePath} aria-current={active === 'catalog' ? 'page' : undefined}>
          <Grid2X2 size={17} /> Models
        </Jump>
        <Jump to={commandPath} aria-current={active === 'commands' ? 'page' : undefined}>
          <Terminal size={18} /> CLI commands
        </Jump>
        <Jump to={homePath + '?view=tasks'} aria-current={active === 'tasks' ? 'page' : undefined}>
          <Layers size={17} /> By task
        </Jump>
      </nav>
    </div>
  );
}

function TaskIndex() {
  return (
    <div className="mh-wrap mh-task-index">
      <div className="mh-results-head">
        <h1>Browse by task</h1>
        <span>{activeTasks.length} tasks</span>
      </div>
      {domains.map((category) => (
        <section key={category}>
          <h3>{category}</h3>
          <div className="mh-task-grid">
            {activeTasks
              .filter((t) => tasks[t].category === category)
              .map((t) => {
                const count = recipes.filter((r) => recipeTasks(r).includes(t)).length;
                return (
                  <Jump key={t} to={homePath + '?task=' + t} className="mh-related">
                    <span>
                      <strong>{taskLabel(t)}</strong>
                      <small>{t}</small>
                    </span>
                    <span className="mh-count">
                      {count}
                      <ChevronRight size={14} />
                    </span>
                  </Jump>
                );
              })}
          </div>
        </section>
      ))}
    </div>
  );
}

export default function ModelRecipes({family, task, defaultView}) {
  const history = useHistory();
  const location = useLocation();
  const base = useBaseUrl('/');
  const hydrated = useIsBrowser();
  const route = new URL(
    hydrated ? location.pathname + location.search + location.hash : location.pathname,
    'https://docs.local',
  );
  const view = route.searchParams.get('view') || defaultView;
  const active = view === 'commands' || view === 'tasks' ? view : 'catalog';
  function change(to, {replace = false} = {}) {
    const href = base.replace(/\/$/, '') + to;
    if (replace) history.replace(href);
    else history.push(href);
  }
  return (
    <Router.Provider value={{route, change}}>
      <div className="mh-surface">
        {family ? (
          <Model key={family} family={family} />
        ) : (
          <>
            <CatalogTabs active={active} />
            {active === 'commands' ? (
              <Commands />
            ) : active === 'tasks' ? (
              <TaskIndex />
            ) : (
              <Catalog defaultTask={task} />
            )}
          </>
        )}
      </div>
    </Router.Provider>
  );
}
