/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
const assert = require('node:assert/strict');
const execFile = require('node:util').promisify(require('node:child_process').execFile);
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {before, after, test} = require('node:test');
const {readContracts} = require('./catalog');
const inventoryPlugin = require('./index');

const siteDir = path.resolve(__dirname, '../..');
const root = path.dirname(siteDir);
const generatedFilesDir = fs.mkdtempSync(path.join(os.tmpdir(), 'model-recipes-'));
let inventory;
let catalog;
let profiles;

before(async () => {
  const plugin = inventoryPlugin({siteDir, generatedFilesDir, baseUrl: '/docs/'});
  inventory = await plugin.loadContent();
  catalog = JSON.parse(fs.readFileSync(path.join(generatedFilesDir, 'model-recipes.json'), 'utf8'));
  profiles = new Map(catalog.recipes.map((recipe) => [recipe.name, recipe]));
});
after(() => fs.rmSync(generatedFilesDir, {recursive: true, force: true}));

test('the separate Task index matches the offline lookup, including Tasks without recipes', async () => {
  const file = path.join(generatedFilesDir, 'task-interfaces.json');
  const {revision, interfaces} = JSON.parse(fs.readFileSync(file, 'utf8'));
  const {stdout} = await execFile('python3', ['-B', path.join(__dirname, 'contracts.py'), '--tasks']);
  assert.equal(revision, catalog.revision);
  assert.equal(Object.hasOwn(catalog, 'interfaces'), false);
  assert.deepEqual(interfaces.map(({label, topic, ...row}) => row), JSON.parse(stdout));
  for (const {id, cHeader} of interfaces) {
    if (catalog.tasks[id]?.sdk) assert.equal(catalog.tasks[id].sdk.cHeader, cHeader.split('#')[0]);
  }
});

test('inventory errors explain how to diagnose Python failures without echoing process output', async () => {
  for (const [failure, message] of [
    [{code: 'ENOENT'}, /Python 3\.10.*python3.*PATH/],
    [{code: 2}, /exit code 2.*python3 -B .*contracts\.py/],
    [{signal: 'SIGTERM'}, /SIGTERM.*python3 -B .*contracts\.py/],
    [null, /invalid JSON.*python3 -B .*contracts\.py/],
  ]) {
    const run = async () => {
      if (failure) throw Object.assign(new Error('private output'), failure);
      return {stdout: 'private output'};
    };
    await assert.rejects(readContracts(root, run), (error) => {
      assert.match(error.message, message);
      assert.doesNotMatch(error.message, /private output/);
      return true;
    });
  }
});

test('the public site configuration and route registry omit the checkout path', () => {
  const {plugins} = require('../../docusaurus.config');
  const routes = [];
  inventoryPlugin({siteDir, baseUrl: '/docs/'}).contentLoaded({
    content: inventory,
    actions: {addRoute: (route) => routes.push(route)},
  });
  assert.equal(routes.length, inventory.familyRecipes.length + inventory.taskRecipes.length);
  const modules = new Set([...plugins, ...routes.map((route) => route.component)]);
  for (const entry of modules) {
    const id = Array.isArray(entry) ? entry[0] : entry;
    if (typeof id === 'string') assert.equal(path.isAbsolute(id), false, 'Use a site-relative module ID');
  }
});

test('each manifest has a unique recipe with its own build, bundle and task interfaces', () => {
  assert.equal(catalog.recipes.length, inventory.manifestCount);
  assert.equal(profiles.size, inventory.manifestCount);
  for (const profile of inventory.modelProfiles) {
    const recipe = profiles.get(profile.profile);
    assert.equal(recipe.source, profile.sourcePath);
    assert.equal(recipe.family, profile.family);
    assert.equal(recipe.bundle, profile.bundle);
    assert.deepEqual(recipe.tasks, profile.tasks);
    assert.ok(
      recipe.steps.some((s) => s.id !== 'trtmc inspect' && s.syntax.includes(recipe.bundle)),
      recipe.name,
    );
    assert.ok(
      recipe.steps.some((s) => s.id === 'trtmc inspect' && s.syntax.includes(recipe.bundle)),
      recipe.name,
    );
    for (const task of profile.tasks) assert.ok(recipe.interfaces.includes(task), recipe.name);
    for (const task of recipe.interfaces) {
      const entry = catalog.tasks[task];
      assert.ok(entry.sdk?.header || entry.legacy?.methods.length, task);
    }
  }
});

test('examples use published commands and flags, including shared runtime options', () => {
  const {commands} = catalog;
  function check({id, syntax}) {
    const spec = commands[id];
    assert.ok(spec, id);
    assert.ok(syntax === id || syntax.startsWith(id + ' '), syntax);
    const flags = new Set(spec.args.flatMap((arg) => arg.flags || []));
    for (const [, flag] of syntax.matchAll(/(?:^|\s)(--[\w-]+)\b/g)) {
      if (flag !== '--help') assert.ok(flags.has(flag), id + ' ' + flag);
    }
  }
  for (const [id, command] of Object.entries(commands)) {
    assert.ok(fs.existsSync(path.join(root, command.source)), id);
    check({id, syntax: command.syntax});
  }
  for (const recipe of catalog.recipes) {
    for (const step of [...recipe.steps, ...recipe.runs, ...recipe.optional]) {
      if (step.id) check(step);
    }
  }
  for (const family of inventory.familyNames) {
    const file = path.join(root, 'families', family, 'cli.json');
    if (!fs.existsSync(file)) continue;
    for (const spec of JSON.parse(fs.readFileSync(file, 'utf8')).commands) {
      const id = 'trtmc ' + family + ' ' + spec.name;
      assert.deepEqual(commands[id].args, spec.arguments, id);
    }
  }
});

test('recipe selection preserves family options, API-only inference and task diagrams', () => {
  const bert = profiles.get('bert-base-uncased-fp8');
  assert.match(bert.steps[0].syntax, /^trtmc bert build .*--quantization fp8\b/);
  assert.equal(bert.runs[0].id, 'trtmc bert encode');
  const hstu = profiles.get('dlrmv3-bf16');
  assert.equal(hstu.remote, false);
  assert.deepEqual(hstu.runs, []);
  assert.match(catalog.tasks[hstu.task].sdk.signature, /run\(const StructuredRankingRequest&/);
  assert.equal(profiles.get('pe-av-large').runs[0].id, 'trtmc embed-av');
  assert.ok(
    catalog.families.d1.controls.some((c) => c.name === '--max-sequence-length' && c.default === '8192'),
  );
  const text = profiles.get('qwen35-2b');
  const vision = profiles.get('qwen35-2b-edge-image-tp1');
  assert.equal(text.model, vision.model);
  assert.notEqual(text.preview, vision.preview);
  for (const [key, preview] of Object.entries(catalog.previews)) {
    assert.ok(preview.label && preview.description && preview.alt, key);
    assert.ok(fs.existsSync(path.join(siteDir, 'static/img/model-hub/examples', key + '.webp')), key);
  }
});

test('case studies stay in Tutorials and link back to a family reference', () => {
  const index = fs.readFileSync(path.join(siteDir, 'docs/tutorials/case-studies.md'), 'utf8');
  for (const [family, {studies}] of Object.entries(catalog.families)) {
    for (const study of studies) {
      const doc = fs.readFileSync(path.join(siteDir, 'docs', study.url + '.md'), 'utf8');
      assert.ok(index.includes(study.url + '.md'), study.url);
      assert.ok(doc.includes('/model-recipes/families/' + family.replaceAll('_', '-')), family);
    }
  }
});

test('a checkpoint keeps the inputs and diagram selected for each of its profiles', () => {
  const directory = path.join(siteDir, 'data/recipes');
  for (const file of fs.readdirSync(directory).filter((name) => name.endsWith('.json'))) {
    const family = path.basename(file, '.json');
    const guide = JSON.parse(fs.readFileSync(path.join(directory, file), 'utf8'));
    for (const [name, entry] of Object.entries(guide.profiles || {})) {
      const recipe = profiles.get(name);
      assert.equal(recipe?.family, family, name);
      if (!entry.run) continue;
      const step = recipe.runs.find((s) => s.task === recipe.task);
      const [title, args, note] = entry.run;
      assert.equal(step.title, title, name);
      assert.ok(step.syntax.endsWith(' ' + args), name);
      assert.equal(step.note, note, name);
      const art = guide.illustration;
      const selected = typeof art === 'string' ? art : art?.[recipe.model] || art?.[recipe.task];
      if (selected) assert.equal(recipe.preview, selected, name);
    }
  }
});

test('family documentation points to the right checkpoint and source revision', () => {
  const lengths = new Map();
  function checkSource(ref) {
    const [file, anchor] = ref.split('#');
    if (!lengths.has(file)) {
      const content = fs.readFileSync(path.join(root, file), 'utf8');
      lengths.set(file, content.trimEnd().split('\n').length);
    }
    if (!anchor) return;
    assert.match(anchor, /^L\d+(?:-L\d+)?$/, ref);
    const [first, last = first] = anchor.split('-').map((s) => Number(s.slice(1)));
    assert.ok(first > 0 && first <= last && last <= lengths.get(file), ref);
  }
  for (const [family, info] of Object.entries(catalog.families)) {
    for (const [id, card] of Object.entries(info.cards || {})) {
      const matches = catalog.recipes.filter((r) => r.model === id && r.family === family);
      assert.ok(matches.length, id);
      if (card.preferred)
        assert.ok(
          matches.some((r) => r.name === card.preferred),
          card.preferred,
        );
    }
    for (const entry of [...info.controls, ...info.fields, ...info.apis]) checkSource(entry.source);
    if (info.nativeInterface) {
      checkSource(info.nativeInterface.header);
      checkSource(info.nativeInterface.exampleSource);
      const own = catalog.recipes.filter(
        (r) => r.family === family && r.task === info.nativeInterface.task,
      );
      assert.ok(own.length, family);
      for (const recipe of own) {
        const shared = recipe.runs.some((s) => s.task === recipe.task && catalog.commands[s.id]?.native);
        assert.equal(shared, false, recipe.name);
      }
    }
  }
});
