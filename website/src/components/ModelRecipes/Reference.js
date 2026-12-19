/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React, {useState} from 'react';
import {ArrowRight, ChevronDown} from 'lucide-react';
import {commands, families, matchText, recipePath, recipeTasks, taskLabel, tasks, unique} from './data';
import {Code, Empty, Jump, Repo, SearchBox, useRoute} from './ui';
import {ArgumentTable, matchesArgument} from './Options';

function pythonBuild(r) {
  const fields = [
    ['family', r.family],
    ['task', r.task],
    ...Object.entries(r.build).filter(
      ([key]) => !['task', 'fp32_layers'].includes(key) && !r.omit?.includes(key),
    ),
  ];
  const values = fields.map(
    ([k, v]) =>
      '    ' + k + '=' + (typeof v === 'boolean' ? (v ? 'True' : 'False') : JSON.stringify(v)) + ',',
  );
  if (r.build.fp32_layers?.length)
    values.push('    fp32_layers=(' + r.build.fp32_layers.join(', ') + ',),');
  return [
    'from pathlib import Path',
    'from tensorrt_model_connect import BuildRequest, build',
    '',
    'build(BuildRequest(',
    '    model_dir=Path("./checkpoint"),',
    '    output_path=Path("' + r.bundle + '"),',
    ...values,
    '))',
  ].join('\n');
}
export function SdkSnippet({r, name}) {
  const task = tasks[name].sdk;
  if (!task) return null;
  const example = [
    'auto model = trtmc::Model::load("' + r.bundle + '");',
    'if (model.supports<trtmc::' + task.name + '>()) {',
    '    auto task = model.task<trtmc::' + task.name + '>();',
    '    auto fields = task.config_fields();',
    '}',
  ].join('\n');
  return <Code syntax={example} language="cpp" name={task.name + ' example'} />;
}
function Interface({r, name, examples, optional}) {
  const task = tasks[name];
  const sdk = task?.sdk;
  const native = families[r.family].nativeInterface;
  const legacy = native?.task === name ? native : task?.legacy;
  const binder = families[r.family].bindings[name];
  const more = examples.filter((api) => api.task === name);
  const id = 'api-' + name;
  const label = taskLabel(name);
  return (
    <article id={id} className="mh-interface">
      <div className="mh-kicker">{sdk ? 'C++ Task SDK' : 'Native runtime'}</div>
      <h3>{label}</h3>
      <p className="mh-mono-line">{name}</p>
      {optional && (
        <p className="mh-hint">
          This family also implements this interface. Check <code>model.supports&lt;T&gt;()</code> on your
          bundle before selecting it.
        </p>
      )}
      {sdk && (
        <>
          <Code
            name={sdk.name + ' signature'}
            language="cpp"
            syntax={
              sdk.signature
                ? '// trtmc::' + sdk.name + '\n' + sdk.signature
                : 'model.task<trtmc::' + sdk.name + '>()'
            }
          />
          <div className="mh-data-list">
            <div>
              <span>C++ type</span>
              <Repo path={sdk.header}>trtmc::{sdk.name}</Repo>
            </div>
            <div>
              <span>{sdk.table ? 'C API table' : 'C task ID'}</span>
              <Repo path={sdk.cHeader}>{sdk.table || sdk.macro}</Repo>
            </div>
            {binder && (
              <div>
                <span>Family source</span>
                <Repo path={binder}>Task binding</Repo>
              </div>
            )}
          </div>
        </>
      )}
      {legacy && (
        <>
          <p>
            Native interface <Repo path={legacy.header}>trtmc::{legacy.name}</Repo>
          </p>
          {legacy.methods.length > 0 && (
            <Code
              syntax={legacy.methods.join(';\n') + ';'}
              language="cpp"
              name={legacy.name + ' signature'}
            />
          )}
          {legacy.exampleSource && (
            <p>
              {legacy.note} <Repo path={legacy.exampleSource}>Native example</Repo>
            </p>
          )}
        </>
      )}
      {more.map((api, i) => (
        <div key={api.label} className="mh-example">
          {more.length > 1 && <h4>{api.label}</h4>}
          {(!sdk || i > 0) && (
            <Code
              syntax={api.signature}
              language={api.signature.startsWith('trtmc ') ? 'bash' : 'cpp'}
              name={api.label}
            />
          )}
          <p>
            <strong>Inputs</strong> {api.inputs}
          </p>
          <p>
            <strong>Returns</strong> {api.outputs}
          </p>
          {api.example && (
            <Code
              language="cpp"
              syntax={api.example.replace(/"[^"]+\.bundle"/g, '"' + r.bundle + '"')}
              name={api.label}
            />
          )}
          <Repo path={api.source}>View source</Repo>
        </div>
      ))}
      {sdk && !more.some((a) => a.example) && (
        <details className="mh-details">
          <summary>
            Check support in C++ <ChevronDown size={16} />
          </summary>
          <SdkSnippet r={r} name={name} />
        </details>
      )}
    </article>
  );
}
export function Interfaces({r}) {
  const family = families[r.family];
  const main = recipeTasks(r);
  const names = unique([...main, ...r.interfaces]);
  const {route} = useRoute();
  const chosen = route.hash.slice(5);
  const selected = names.includes(chosen) ? chosen : main[0];
  const ordered = [selected, ...names.filter((name) => name !== selected)];
  return (
    <section>
      <div className="mh-panel-title">
        <h2>API reference</h2>
        <Jump to="/api/cpp-api">
          SDK guide <ArrowRight size={14} />
        </Jump>
      </div>
      {names.length > 1 && (
        <nav className="mh-switches" aria-label="API interfaces">
          {names.map((key) => (
            <Jump
              key={key}
              className={selected === key ? 'is-selected' : ''}
              to={recipePath(r, 'api-' + key)}
            >
              {tasks[key].sdk?.name || tasks[key].legacy?.name || taskLabel(key)}
            </Jump>
          ))}
        </nav>
      )}
      {ordered.map((key) => (
        <Interface key={key} r={r} name={key} optional={!main.includes(key)} examples={family.apis} />
      ))}
      <section className="mh-interface" id="api-build">
        <div className="mh-kicker">Python</div>
        <h3>Build a local checkpoint</h3>
        <p>
          Use the model directory for this revision. The Python builder writes a bundle for the selected
          task and device.
        </p>
        {r.showPythonBuild && (
          <Code language="python" name="Python build example" syntax={pythonBuild(r)} />
        )}
        <Jump to="/api/python-builder">
          Python build reference <ArrowRight size={14} />
        </Jump>
      </section>
    </section>
  );
}
export function Parameters({r, controls}) {
  const [query, setQuery] = useState('');
  const sections = unique(
    [...r.steps, ...r.runs, ...r.optional]
      .map((s) => s.id)
      .filter((id) => id && commands[id]?.args.length && id !== 'trtmc inspect'),
  );
  const fields = (tasks[r.task].sdk ? families[r.family].fields : []).filter((c) =>
    matchText([c.name, c.type, c.help].join(' '), query),
  );
  const results = controls
    .filter((c) => matchText([c.name, c.accepted, c.type, c.scope].join(' '), query))
    .sort((a, b) => Number(a.accepted.startsWith('Omit')) - Number(b.accepted.startsWith('Omit')));
  const cmds = sections.filter((id) => commands[id].args.some((arg) => matchesArgument(id, arg, query)));
  return (
    <section>
      <div className="mh-panel-title">
        <h2>Parameters</h2>
      </div>
      <SearchBox placeholder="Find a parameter or flag" value={query} onChange={setQuery} />
      {results.length > 0 && (
        <>
          <h3 className="mh-section-title">Model defaults and accepted values</h3>
          <div className="mh-table mh-limits">
            <table>
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th>Default</th>
                  <th>Allowed values</th>
                </tr>
              </thead>
              <tbody>
                {results.map((c) => (
                  <tr key={c.scope + c.name}>
                    <td>
                      <code>{c.name}</code>
                      <small>
                        {c.scope} · {c.type}
                      </small>
                    </td>
                    <td>{c.default}</td>
                    <td>
                      {c.accepted} <Repo path={c.source}>Source</Repo>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {fields.length > 0 && (
        <>
          <h3 className="mh-section-title">Runtime fields</h3>
          <p className="mh-hint">
            The family declares these fields in its runtime. Check <code>config_fields()</code> for the
            defaults and options on your loaded task.
          </p>
          <div className="mh-table mh-limits">
            <table>
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Declared default</th>
                  <th>Purpose</th>
                </tr>
              </thead>
              <tbody>
                {fields.map((field) => (
                  <tr key={field.name}>
                    <td>
                      <code>{field.name}</code>
                      <small>{field.type}</small>
                    </td>
                    <td>{field.default}</td>
                    <td>
                      {field.help} <Repo path={field.source}>Source</Repo>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {cmds.length > 0 && (
        <>
          <h3 className="mh-section-title">Command options</h3>
          {cmds.map((id, index) => {
            const step = [...r.steps, ...r.runs, ...r.optional].find((s) => s.id === id);
            return (
              <details
                key={id + query}
                className="mh-details"
                open={!!query || (!results.length && index === 0)}
              >
                <summary>
                  {id}
                  <ChevronDown size={17} />
                </summary>
                <ArgumentTable id={id} syntax={step.syntax} controls={controls} initialQuery={query} />
              </details>
            );
          })}
        </>
      )}
      {results.length === 0 && fields.length === 0 && cmds.length === 0 && (
        <Empty query={query} clear={() => setQuery('')} />
      )}
    </section>
  );
}
export function BuildFacts({r}) {
  return (
    <section>
      <div className="mh-panel-title">
        <h2>Recipe details</h2>
        <Repo path={r.source}>Manifest</Repo>
      </div>
      <h3 className="mh-section-title">Build settings</h3>
      {r.omit && <p className="mh-hint">{r.steps[0].note}</p>}
      <div className="mh-data-list">
        {[
          ['Recipe', r.name],
          ['Checkpoint', r.model],
          ['Revision', r.revision || 'Local checkpoint'],
          ['Bundle', r.bundle],
          ...Object.entries(r.build),
        ].map(([key, value]) => (
          <div key={key}>
            <span>{key.replaceAll('_', ' ')}</span>
            <code>{Array.isArray(value) ? value.join(', ') : String(value)}</code>
          </div>
        ))}
      </div>
      <h3 className="mh-section-title">Declared test cases ({r.cases.length})</h3>
      <ul className="mh-test-list">
        {r.cases.map((item, i) => (
          <li key={i}>
            <code>{item}</code>
          </li>
        ))}
      </ul>
    </section>
  );
}
