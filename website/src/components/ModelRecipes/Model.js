/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useEffect, useState} from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  Braces,
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  FileText,
  Package,
  SlidersHorizontal,
  Terminal,
} from 'lucide-react';
import {
  buildLabel,
  byFamily,
  commandPath,
  commands,
  families,
  groupKey,
  homePath,
  modelFor,
  models,
  profileByName,
  recipePath,
  previewFor,
  tasks,
  unique,
} from './data';
import {Artwork, Code, CopyButton, Jump, Picker, Repo, shellLines, useRoute} from './ui';
import {Options} from './Options';
import {customize, EditInputs} from './Inputs';
import {BuildFacts, Interfaces, Parameters, SdkSnippet} from './Reference';

function Step({step, index, controls, update}) {
  return (
    <article className="mh-step" id={'step-' + index}>
      <div className="mh-number" aria-hidden="true">
        {index}
      </div>
      <div className="mh-step-inner">
        <h3>{step.title}</h3>
        <p>{step.note}</p>
        <EditInputs step={step} update={update} />
        <Code syntax={step.syntax} name={step.title} language={step.language} />
        <Options step={step} controls={controls} />
      </div>
    </article>
  );
}

function Setup({r}) {
  const meta = families[r.family];
  return (
    <details className="mh-setup">
      <summary>
        <span>
          <Package size={17} /> Before you start
        </span>
        <ChevronDown size={17} />
      </summary>
      <p>Install TensorRT Model Connect on the target GPU machine, then check your environment.</p>
      <Code syntax="trtmc version" name="version check" />
      <p>
        <Jump to="/getting-started/installation">Installation guide</Jump> ·{' '}
        <Jump to="/getting-started/source-build">Build from source</Jump>
      </p>
      {meta.hasRequirements && (
        <>
          <p>From the source checkout, install this family’s dependencies in your environment.</p>
          <Code
            syntax={'python -m pip install -r families/' + r.family + '/requirements.txt'}
            name="family requirements"
          />
        </>
      )}
      {r.remote && (
        <p>
          For gated weights, sign in to Hugging Face and request access to the checkpoint before building.
        </p>
      )}
      {r.checkpointUrl && (
        <p>
          Download the <a href={r.checkpointUrl}>source checkpoint</a> to the path in the preparation step.
        </p>
      )}
      {r.needsEdge && (
        <p>Set --edge-builder-python to the absolute path of the interpreter for your matching Edge SDK.</p>
      )}
    </details>
  );
}

function QuickStart({r, controls}) {
  const meta = families[r.family];
  const [edits, setEdits] = useState({});
  const steps = [...r.steps, ...r.runs].map((step, index) => customize(step, edits[index]));
  function update(step, index, value) {
    setEdits((previous) => ({
      ...previous,
      [step]: index === null ? {} : {...previous[step], [index]: value},
    }));
  }
  const group = steps.filter((s) => s.language !== 'python');
  const script = group.map((s) => shellLines(s.syntax)).join(' &&\n');
  const sdk = tasks[r.task].sdk;
  const example = meta.apis.find((a) => a.task === r.task && a.example)?.example;
  const other = meta.owner.filter((id) => ![...steps, ...r.optional].some((s) => s.id === id));
  const short = unique([...steps, ...r.optional].map((s) => s.id).filter(Boolean));
  return (
    <section>
      <div className="mh-panel-title">
        <h2>Quick start</h2>
        {steps.length === group.length && (
          <CopyButton value={script} className="mh-copy-all" label="Copy all commands" />
        )}
      </div>
      <Setup r={r} />
      {r.needsEdge && (
        <p className="mh-hint">
          This recipe requires Edge-LLM. Replace the builder interpreter path with your own.
        </p>
      )}
      <div className="mh-steps">
        {steps.map((step, i) => (
          <Step
            step={step}
            controls={controls}
            index={i + 1}
            update={(field, value) => update(i, field, value)}
            key={step.title + i}
          />
        ))}
        {!r.runs.length && (
          <article className="mh-step">
            <div className="mh-number">{steps.length + 1}</div>
            <div className="mh-step-inner">
              <h3>{sdk ? 'Use the C++ Task SDK' : 'Use the native family interface'}</h3>
              <p>
                {sdk
                  ? 'This recipe uses ' +
                    sdk.name +
                    ' for inference. ' +
                    (example
                      ? 'Supply the inputs described in the API reference.'
                      : 'Check the interface and configuration on the loaded bundle.')
                  : meta.nativeInterface?.note ||
                    'Use the family runtime for this task. The API reference lists its method signatures.'}
              </p>
              {example ? (
                <Code
                  syntax={example.replace(/"[^"]+\.bundle"/g, '"' + r.bundle + '"')}
                  language="cpp"
                  name={sdk?.name || r.task}
                />
              ) : (
                sdk && <SdkSnippet r={r} name={r.task} />
              )}
              <Jump to={recipePath(r, 'apis')}>
                View inputs and outputs <ArrowRight size={14} />
              </Jump>
            </div>
          </article>
        )}
      </div>
      {r.optional.length > 0 && (
        <section className="mh-extra">
          <h2>Additional commands</h2>
          {r.optional.map((op, i) => (
            <article key={i} className="mh-command-item">
              <h3>{op.title}</h3>
              <p>{op.note}</p>
              <Code syntax={op.syntax} name={op.title} />
              <Options step={op} controls={controls} />
            </article>
          ))}
        </section>
      )}
      {other.length > 0 && (
        <section className="mh-extra">
          <h2>Other {r.family} commands</h2>
          {other.map((id) => {
            const target = profileByName.get(commands[id].example);
            return (
              <Jump
                key={id}
                to={target ? recipePath(target) : commandPath + '?q=' + encodeURIComponent(id)}
                className="mh-related"
              >
                <span>
                  <strong>{id}</strong>
                  <small>
                    {commands[id].title}
                    {target && ' · ' + target.name}
                  </small>
                </span>
                <ArrowRight size={16} />
              </Jump>
            );
          })}
        </section>
      )}
      <details className="mh-details mh-help">
        <summary>
          <span>
            <CircleHelp size={17} /> Command help
          </span>
          <ChevronDown size={17} />
        </summary>
        <p>Inspect your installed command set without loading a model.</p>
        <Code
          syntax={unique(
            short.map((id) =>
              commands[id].family || id === 'trtmc build' || id === 'trtmc prepare-structure'
                ? id + ' --help'
                : 'trtmc help',
            ),
          ).join('\n')}
          name="help commands"
        />
        <Jump to={commandPath}>
          Browse every CLI command <ArrowRight size={14} />
        </Jump>
      </details>
    </section>
  );
}

function Sidebar({r, model, choose}) {
  const meta = families[r.family];
  const relatives = models.filter((item) => item.family === r.family);
  const id = groupKey(r);
  const {route} = useRoute();
  const primary = [...r.steps, ...r.runs];
  const showIndex = !route.hash || route.hash === '#commands' || route.hash.startsWith('#recipe-');
  const variants = model.variants;
  const multipleTasks = variants.some((item) => item.preview !== r.preview);
  return (
    <aside className="mh-side" aria-label="Recipe settings">
      <div className="mh-side-box">
        <h2>Recipe</h2>
        {relatives.length > 1 && (
          <>
            <label>Checkpoint</label>
            <Picker
              label="Checkpoint"
              value={id}
              onChange={(key) => choose(relatives.find((item) => item.key === key).variants[0])}
            >
              {relatives.map((item) => (
                <option value={item.key} key={item.key}>
                  {item.title}
                </option>
              ))}
            </Picker>
          </>
        )}
        <label>Build profile</label>
        {variants.length <= 3 ? (
          <div className="mh-profile-options" aria-label="Build profile">
            {variants.map((v) => (
              <button
                key={v.name}
                data-recipe={v.name}
                aria-pressed={v.name === r.name}
                onClick={() => choose(v)}
                className={v.name === r.name ? 'is-active' : ''}
              >
                <span>
                  <strong>{multipleTasks ? previewFor(v).label : buildLabel(v)}</strong>
                  {multipleTasks && <small>{buildLabel(v)}</small>}
                  {variants.filter((item) => buildLabel(item) === buildLabel(v)).length > 1 && (
                    <small>{v.name}</small>
                  )}
                </span>
                {r.name === v.name && <Check size={15} />}
              </button>
            ))}
          </div>
        ) : (
          <Picker label="Build profile" value={r.name} onChange={(name) => choose(profileByName.get(name))}>
            {variants.map((v) => (
              <option value={v.name} key={v.name}>
                {multipleTasks ? previewFor(v).label + ' · ' : ''}
                {v.name} · {buildLabel(v)}
              </option>
            ))}
          </Picker>
        )}
        <dl className="mh-facts">
          <dt>Task</dt>
          <dd>{previewFor(r).label}</dd>
          {r.build.max_sequence_length && !r.omit?.includes('max_sequence_length') && (
            <>
              <dt>Sequence limit</dt>
              <dd>{r.build.max_sequence_length.toLocaleString('en-US')}</dd>
            </>
          )}
          {r.build.image_height && (
            <>
              <dt>Image size</dt>
              <dd>
                {r.build.image_width} × {r.build.image_height}
              </dd>
            </>
          )}
          {r.build.max_batch_size && (
            <>
              <dt>Batch size</dt>
              <dd>{r.build.max_batch_size}</dd>
            </>
          )}
          {r.build.video_num_frames && (
            <>
              <dt>Frames</dt>
              <dd>{r.build.video_num_frames}</dd>
            </>
          )}
          <dt>Execution</dt>
          <dd>{r.runs.length ? 'Native CLI' : tasks[r.task].sdk ? 'Task SDK' : 'Native API'}</dd>
        </dl>
        <Jump to={recipePath(r, 'recipes')} className="mh-settings-link">
          All build settings <ArrowRight size={14} />
        </Jump>
      </div>
      {showIndex && (
        <div className="mh-step-index">
          <h3>On this page</h3>
          {primary.map((step, index) => (
            <button
              key={index}
              onClick={() => {
                const target = document.getElementById('step-' + (index + 1));
                target?.scrollIntoView({block: 'start', behavior: 'instant'});
                target?.querySelector('pre')?.focus({preventScroll: true});
              }}
            >
              <span>{index + 1}</span>
              {step.title}
            </button>
          ))}
        </div>
      )}
      <div className="mh-side-links">
        <h3>Resources</h3>
        <Repo path={r.source}>Recipe manifest</Repo>
        {meta.hasReadme && <Repo path={'families/' + r.family + '/README.md'}>Family README</Repo>}
        {r.remote && (
          <a
            href={'https://huggingface.co/' + r.model + (r.revision ? '/tree/' + r.revision : '')}
            target="_blank"
            rel="noreferrer"
          >
            Hugging Face checkpoint <ArrowUpRight size={15} />
          </a>
        )}
        {r.checkpointUrl && (
          <a href={r.checkpointUrl}>
            Source checkpoint <ArrowUpRight size={15} />
          </a>
        )}
        {meta.studies.map((s) => (
          <Jump key={s.url} to={s.url}>
            Case study · {s.title}
            <ArrowRight size={15} />
          </Jump>
        ))}
      </div>
    </aside>
  );
}

const tabs = [
  ['commands', 'Commands', Terminal],
  ['apis', 'API reference', Braces],
  ['parameters', 'Parameters', SlidersHorizontal],
  ['recipes', 'Recipe details', FileText],
];
export default function Model({family}) {
  const {route, change} = useRoute();
  let hash = route.hash.slice(1);
  try {
    hash = decodeURIComponent(hash);
  } catch {
    hash = '';
  }
  const requested = hash.startsWith('recipe-') ? hash.slice(7) : route.searchParams.get('recipe');
  const r =
    byFamily.get(family).find((x) => x.name === requested) ||
    models.find((m) => m.family === family).variants[0];
  const model = modelFor(r);
  const meta = families[r.family];
  const panel = hash.startsWith('api-') ? 'apis' : tabs.some(([id]) => id === hash) ? hash : 'commands';
  const controls = meta.controls.filter((c) => !c.primary || c.primary === r.task);
  const choose = (next) => change(recipePath(next, panel), {replace: false, scroll: false});
  useEffect(() => {
    document.title = model.title + ' | TensorRT Model Connect';
  }, [model.title]);
  return (
    <div className="mh-wrap mh-model">
      <nav aria-label="Breadcrumb" className="mh-crumb">
        <Jump to={homePath}>Models</Jump>
        <ChevronRight size={14} />
        <Jump to={homePath + '?domain=' + encodeURIComponent(tasks[r.task].category)}>
          {tasks[r.task].category}
        </Jump>
        <ChevronRight size={14} />
        <span>{model.title}</span>
      </nav>
      <div className="mh-model-intro">
        <div>
          <div className="mh-kicker">{model.owner}</div>
          <h1>{model.title}</h1>
          <p>{previewFor(r).description}</p>
          <div className="mh-model-id">
            <span>{r.remote ? r.model : r.name}</span>
            <CopyButton value={r.remote ? r.model : r.name} label="Copy ID" />
          </div>
        </div>
        <Artwork recipe={r} detail />
      </div>
      <nav className="mh-tabs mh-model-tabs" aria-label="Model documentation">
        {tabs.map(([key, title, Icon]) => (
          <Jump key={key} aria-current={panel === key ? 'page' : undefined} to={recipePath(r, key)}>
            <Icon size={17} />
            <span className="mh-long-tab">{title}</span>
            <span className="mh-short-tab">{{apis: 'APIs', recipes: 'Details'}[key] || title}</span>
          </Jump>
        ))}
      </nav>
      <div className="mh-detail-grid">
        <div className="mh-main-panel" key={r.name + panel}>
          {panel === 'commands' && <QuickStart r={r} controls={controls} />}
          {panel === 'apis' && <Interfaces r={r} />}
          {panel === 'parameters' && <Parameters r={r} controls={controls} />}
          {panel === 'recipes' && <BuildFacts r={r} />}
        </div>
        <Sidebar r={r} model={model} choose={choose} />
      </div>
    </div>
  );
}
