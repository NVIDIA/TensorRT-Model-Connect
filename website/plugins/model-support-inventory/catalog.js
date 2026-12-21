/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
const fs = require('node:fs');
const path = require('node:path');
const {promisify} = require('node:util');
const execFile = promisify(require('node:child_process').execFile);
const {shared, commandTools, nativeVariations} = require('./command-examples');
const {exampleFor, captions} = require('./task-previews');
const signatures = require('../../data/task-signatures.json');
const diagramText = require('../../data/task-preview-alt.json');

async function getRevision(root) {
  try {
    const {stdout} = await execFile('git', ['rev-parse', 'HEAD'], {cwd: root});
    return stdout.trim();
  } catch {
    return 'main';
  }
}

async function readContracts(root, run = execFile) {
  const script = 'website/plugins/model-support-inventory/contracts.py';
  const retry = `Run "python3 -B ${script}" from the repository root for details.`;
  let stdout;
  try {
    ({stdout} = await run('python3', ['-B', script], {cwd: root, maxBuffer: 16 * 1024 * 1024}));
  } catch ({code, signal}) {
    if (code === 'ENOENT') {
      throw new Error('The model support inventory requires Python 3.10 or newer. Add python3 to PATH.');
    }
    const status = Number.isInteger(code) ? `exit code ${code}` : signal || code;
    throw new Error(`Model support inventory failed (${status}). ${retry}`);
  }
  try {
    return JSON.parse(stdout);
  } catch {
    throw new Error(`contracts.py returned invalid JSON for the model support inventory. ${retry}`);
  }
}

async function buildCatalog(root, {modelProfiles}, taskInfo, taskCommands, contracts) {
  const read = (name) => JSON.parse(fs.readFileSync(path.join(root, name), 'utf8'));
  const properties = [
    'task',
    'precision',
    'quantization',
    'max_sequence_length',
    'max_batch_size',
    'image_height',
    'image_width',
    'video_num_frames',
    'tensor_parallel_size',
    'context_parallel_size',
    'fp32_layers',
    'dynamic_kv_cache',
    'backend',
  ];
  const sharedCli = 'apps/cli/cli.cpp';
  const buildCli = 'core/builder/tensorrt_model_connect/build_cli.py';
  const quote = (value) =>
    /^[a-zA-Z0-9_./:@+-]+$/.test(String(value))
      ? String(value)
      : "'" + String(value).replaceAll("'", "'\\''") + "'";
  const commands = {};
  const families = {};
  const tasks = {};
  const definitions = {
    'trtmc build': [
      'Build a bundle',
      'Compile a checkpoint or a prepared model directory for the target device.',
      'trtmc build openai-community/gpt2 --precision fp16 --output gpt2.bundle',
    ],
    'trtmc inspect': [
      'Inspect a bundle',
      'Read the stored family, task, backend and build provenance.',
      'trtmc inspect gpt2.bundle',
    ],
    'trtmc prepare-structure': [
      'Prepare a structure request',
      'Create an input file for a compatible structure model.',
      'trtmc prepare-structure boltz-community/boltz-2 --input request.yaml --output request.b2rq',
    ],
    'trtmc version': ['Check your installation', 'Print the installed version.', 'trtmc version'],
    'trtmc help': ['List available commands', 'Show the installed command names and usage.', 'trtmc help'],
  };

  for (const [id, [title, note, syntax]] of Object.entries(definitions)) {
    const key = id.slice(6);
    const args =
      contracts.builder[key] || (key === 'inspect' ? [{name: 'bundle', type: 'path', required: true}] : []);
    commands[id] = {
      title,
      note,
      syntax,
      group: 'Getting started',
      args,
      source: contracts.builder[key] ? buildCli : sharedCli,
    };
  }
  for (const [key, flags] of Object.entries(contracts.native)) {
    const [group, title, tail, note] = shared[key];
    const id = 'trtmc ' + key;
    commands[id] = {
      group,
      title,
      note,
      syntax: id + ' model.bundle ' + tail,
      source: sharedCli,
      native: true,
      args: [
        {name: 'bundle', required: true, type: 'path'},
        ...[...flags, ...contracts.common].map((flag) => ({
          name: flag.slice(2).replaceAll('-', '_'),
          flags: [flag],
          shared: contracts.common.includes(flag),
          action:
            flag === '--cuda-graphs'
              ? 'store_true'
              : flag === '--set' || flag === '--frame' || (flag === '--input' && key === 'transcribe-batch')
                ? 'append'
                : undefined,
        })),
      ],
    };
  }
  for (const [id, args] of Object.entries(contracts.tools)) {
    const [title, tail, note] = commandTools[id];
    const source = id.startsWith('trtmc-bench')
      ? 'apps/benchmark/trtmc_benchmark/cli.py'
      : id === 'trtmc-server'
        ? 'apps/server/python/trtmc_server/cli.py'
        : 'apps/perf_serving/trtmc_perf_serving/cli.py';
    commands[id] = {
      title,
      note,
      syntax: (id + ' ' + tail).trim(),
      args,
      source,
      group: id.startsWith('trtmc-bench') ? 'Benchmarking' : 'Serving',
    };
  }
  for (const [family, meta] of Object.entries(contracts.families)) {
    const examples = 'website/data/recipes/' + family + '.json';
    const guide = fs.existsSync(path.join(root, examples)) ? read(examples) : {};
    // Until a recipe supplies an invocation, show the family's own help and arguments.
    for (const d of meta.declarations) {
      const id = 'trtmc ' + family + ' ' + d.name;
      commands[id] = {
        group: 'Family commands',
        family,
        title: d.help,
        source: 'families/' + family + '/cli.json',
        args: d.arguments,
        syntax: id + ' --help',
        note: 'View the command’s accepted options for this family.',
      };
    }
    const ownerControls = guide.controls || [];
    const documented = new Set(ownerControls.map((c) => c.name));
    const inherited = meta.checks.filter((c) => !documented.has(c.name));
    const buildCommand = meta.declarations.find((c) => c.name === 'build');
    const choices = [];
    for (const argument of buildCommand?.arguments || []) {
      if (!argument.choices || !argument.flags) continue;
      const flag = argument.flags.at(-1);
      if (documented.has(flag) || inherited.some((c) => c.name === flag)) continue;
      choices.push({
        name: flag,
        scope: 'Build CLI',
        type: 'choice',
        default: String(argument.default ?? '—'),
        accepted: argument.choices.join(', ') + '. ' + (argument.help || ''),
        source: 'families/' + family + '/cli.json',
      });
    }
    let nativeInterface;
    if (guide.nativeInterface) {
      const task = guide.nativeInterface.task;
      const declaration = meta.interfaces[task];
      if (!declaration?.methods.length)
        throw new Error('Missing native interface for ' + family + '/' + task);
      nativeInterface = {...guide.nativeInterface, ...declaration};
    }
    families[family] = {
      hasReadme: meta.hasReadme,
      hasRequirements: meta.hasRequirements,
      bindings: meta.bindings,
      controls: [...ownerControls, ...choices, ...inherited],
      fields: meta.fields.filter((field) => !documented.has(field.name)),
      apis: guide.apis || [],
      studies: guide.studies || [],
      cards: guide.cards,
      localTitle: guide.localTitle,
      nativeInterface,
      guide,
      owner: meta.declarations.map((cmd) => 'trtmc ' + family + ' ' + cmd.name),
    };
  }

  // Match the parser and its typed dispatch paths. Some historical taxonomy labels
  // cover several different actions. A family-specific command comes from cli.json.
  function executionNames(task, frames) {
    if (task === 'transcription_streaming') return ['transcribe-streaming'];
    if (task === 'speech_session') return ['speech-session'];
    if (task === 'structure_prediction') return ['predict-structure'];
    if (task === 'text_prompted_segmentation' || task === 'prompted_segmentation')
      return ['segment-prompted'];
    if (task === 'image_points_to_masks') return ['segment', 'segment-prompted'];
    if (task === 'text_to_head_scores') return ['encode', 'embed'];
    return taskInfo[task]
      ? taskCommands(task, frames).filter((name) => Object.hasOwn(contracts.native, name))
      : [];
  }
  for (const task of new Set([
    ...modelProfiles.flatMap((r) => r.tasks),
    ...Object.values(contracts.families).flatMap((f) => Object.keys(f.bindings)),
  ])) {
    const definition = taskInfo[task];
    const sdk = contracts.sdk[task];

    tasks[task] = {
      label: definition?.[0] || task.replaceAll('_', ' '),
      category: definition?.[1],
      names: executionNames(task),
      sdk: sdk && {...sdk, cHeader: sdk.cHeader.split('#')[0], signature: signatures[task]},
      legacy: contracts.legacy[task],
    };
  }

  function buildStep(m, family, overrides, model, revision) {
    if (overrides.python) {
      const values = ['family', 'task', 'precision', 'image_height', 'image_width', 'video_num_frames']
        .filter((k) => m[k] !== undefined)
        .map((k) => '    ' + k + '=' + JSON.stringify(m[k]) + ',');
      return {
        title: 'Build with Python',
        note: overrides.note,
        language: 'python',
        source: m.sourcePath,
        syntax: [
          'from pathlib import Path',
          'from tensorrt_model_connect import BuildRequest, build',
          '',
          'build(BuildRequest(',
          '    model_dir=Path("./checkpoint"),',
          '    output_path=Path("' + m.bundle + '"),',
          ...values,
          '))',
        ].join('\n'),
      };
    }
    const id = family.owner.find((x) => x.endsWith(' build')) || 'trtmc build';
    const args = commands[id].args;
    const pieces = [id, quote(model)];
    for (const guard of family.controls.filter((c) => c.field && !overrides.omit?.includes(c.field))) {
      const v = m.build[guard.field];
      if (v != null && v !== false && !(Array.isArray(v) && v.length === 0) && !guard.allowed.includes(v)) {
        throw new Error(m.name + ' conflicts with ' + guard.name + ' at ' + guard.source);
      }
    }
    const values = {family: m.family, revision, source_revision: revision, ...m.build, output: m.bundle};
    for (const key of ['revision', 'source_revision', 'family', ...Object.keys(m.build), 'output']) {
      const spec = args.find((a) => a.name === key || (key === 'fp32_layers' && a.name === 'fp32_layer'));
      const value = values[key];
      if (
        overrides.omit?.includes(key) ||
        !spec ||
        value == null ||
        value === false ||
        (['tensor_parallel_size', 'context_parallel_size'].includes(key) && value === 1)
      )
        continue;
      const flag = spec.flags.find((f) => f.startsWith('--'));
      for (const v of [].concat(value)) {
        if (spec.choices && !spec.choices.includes(v))
          throw new Error(m.name + ' incompatible ' + key + ' ' + v);
        pieces.push(flag);
        if (spec.action !== 'store_true') pieces.push(quote(v));
      }
    }
    if (m.require_edge_llm && args.some((a) => a.name === 'edge_builder_python')) {
      pieces.push('--edge-builder-python', '/path/to/edge-env/bin/python');
    }
    const note =
      overrides.note ||
      (m.hf_id
        ? 'Build the pinned checkpoint on the GPU that will run the bundle.'
        : 'Start from a prepared local checkpoint. Set the model directory to the location of your files.');
    return {id, title: 'Build the bundle', note, syntax: pieces.join(' ')};
  }

  function operationStep(m, op, model, revision) {
    const id = op.shared ? 'trtmc ' + op.command : 'trtmc ' + m.family + ' ' + op.command;
    if (!commands[id]) throw new Error('Missing CLI declaration for ' + id);
    const args = op.args.replaceAll('{model}', quote(model)).replaceAll('{revision}', quote(revision));
    const operands =
      op.command === 'prepare-structure' || op.command === 'build-speculative' ? '' : ' ' + quote(m.bundle);
    return {id, title: op.title, note: op.note, syntax: id + operands + ' ' + args, task: op.task};
  }

  function sharedStep(m, task, verb, guide, conditional = false) {
    const [, title, tail, note] = shared[verb];
    const profileRun = task === m.task && guide.profiles?.[m.name]?.run;
    const variation = profileRun || guide.run || nativeVariations[task];
    let [label, example, details] = variation || [title, tail, note];
    if (verb === 'segment-prompted' && task === 'image_points_to_masks') {
      [label, example, details] = nativeVariations.prompted_segmentation;
    }
    if (task === 'text_to_head_scores' && verb === 'embed') label = 'Read scores with embed';
    const id = 'trtmc ' + verb;
    const selector = task !== m.task ? ' --task ' + task : '';
    return {
      id,
      title: label,
      task,
      syntax: id + ' ' + quote(m.bundle) + selector + ' ' + example,
      note: conditional ? 'For a bundle that advertises ' + task + '. ' + details : details,
    };
  }

  function makeRecipe(profile) {
    const raw = read(profile.sourcePath);
    const name = raw.name;
    const family = families[raw.family];
    const guide = family.guide;
    const overrides = guide.profiles?.[name] || {};
    const cliFields = (guide.cliBuildFields || []).filter((key) => raw[key] != null);
    const build = Object.fromEntries(
      [...properties, ...cliFields].filter((key) => raw[key] !== undefined).map((key) => [key, raw[key]]),
    );
    const m = {...raw, build, sourcePath: profile.sourcePath};
    const model = overrides.model || raw.hf_id || guide.local || './checkpoint';
    const revision = raw.hf_revision || raw.source_revision;
    const toStep = (op) => operationStep(m, op, model, revision);
    const steps = [
      ...(guide.preparation || []),
      buildStep(m, family, overrides, model, revision),
      {
        id: 'trtmc inspect',
        title: 'Inspect the bundle',
        syntax: 'trtmc inspect ' + quote(m.bundle),
        note: 'Check the family, task and backend in the JSON output.',
      },
      ...(guide.beforeRun || []).map(toStep),
    ];
    const matching = (guide.operations || []).filter(
      (op) => !op.task || profile.tasks.includes(op.task) || op.shared,
    );
    const runs = matching.map(toStep);
    if (runs.length === 0) {
      for (const task of profile.tasks) {
        // A family can own a distinct native interface for the same task ID.
        if (guide.nativeInterface?.task === task) continue;
        for (const verb of executionNames(task, profile.videoNumFrames))
          runs.push(sharedStep(m, task, verb, guide));
      }
    }
    const optional = (guide.extra || []).map(toStep);
    for (const op of guide.optional || []) {
      if ((!op.primary || op.primary === m.task) && (!op.single || m.tensor_parallel_size === 1))
        optional.push(toStep(op));
    }
    if (tasks[m.task].sdk) {
      const active = contracts.families[m.family].cohorts.filter((group) => group.includes(m.task));
      const combined = new Set([...active.flat(), ...(guide.additional?.[m.task] || [])]);
      for (const task of combined) {
        if (
          profile.tasks.includes(task) ||
          runs.some((s) => s.task === task) ||
          optional.some((s) => s.task === task)
        )
          continue;
        if (task === 'streaming_text_continuation') continue;
        for (const verb of tasks[task].names) optional.push(sharedStep(m, task, verb, {}, true));
      }
    }
    const activeTasks = new Set(
      [...profile.tasks, ...runs.map((item) => item.task), ...optional.map((item) => item.task)].filter(
        Boolean,
      ),
    );
    for (const cohort of contracts.families[m.family].cohorts) {
      if (cohort.includes(m.task)) cohort.forEach((key) => activeTasks.add(key));
    }
    const recipe = {
      interfaces: Array.from(activeTasks),
      name,
      family: m.family,
      source: profile.sourcePath,
      model,
      revision,
      remote: !!(overrides.model || raw.hf_id),
      checkpointUrl: m.checkpoint?.url,
      bundle: m.bundle,
      task: m.task,
      tasks: profile.tasks,
      build,
      cases: profile.testcases,
      steps,
      runs,
      optional,
      needsEdge: !!m.require_edge_llm,
      showPythonBuild: !m.require_edge_llm && cliFields.length === 0,
      omit: overrides.omit,
    };
    recipe.preview = exampleFor(recipe, guide);
    for (const step of [...steps, ...runs, ...optional]) {
      if (!step.id) continue;
      const cmd = commands[step.id];
      if (!cmd) throw new Error('Unknown command: ' + step.id);
      if ((cmd.family || overrides.exampleFor === step.id) && !cmd.example) {
        cmd.syntax = step.syntax;
        cmd.example = name;
        cmd.note = step.note;
      }
    }
    return recipe;
  }
  const recipes = modelProfiles.map(makeRecipe);
  for (const meta of Object.values(families)) delete meta.guide;
  const previews = {};
  for (const key of new Set(recipes.map((r) => r.preview))) {
    if (!key) continue;
    const [label, description] = captions[key];
    const alt = diagramText[key];
    const asset = path.join(root, 'website/static/img/model-hub/examples', key + '.webp');
    if (!alt || !fs.existsSync(asset)) throw new Error('Missing diagram: ' + key);
    previews[key] = {label, description, alt};
  }
  return {previews, revision: await getRevision(root), recipes, families, commands, tasks};
}
module.exports = {readContracts, buildCatalog};
