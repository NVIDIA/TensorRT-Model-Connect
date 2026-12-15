/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import data from '@generated/model-recipes.json';

export const {families, tasks, recipes, commands, revision, previews} = data;
export const homePath = '/models-recipes/overview';
export const taskPath = '/models-recipes/model-recipes';
export const commandPath = '/models-recipes/commands';
export const casePath = '/tutorials/case-studies';
export const source = (path) =>
  'https://github.com/NVIDIA/TensorRT-Model-Connect/blob/' + revision + '/' + path;
export const familyPath = (family) => taskPath + '/families/' + family.replaceAll('_', '-');
export const recipePath = (recipe, section = '') =>
  familyPath(recipe.family) +
  (section
    ? '?recipe=' + encodeURIComponent(recipe.name) + '#' + section
    : '#recipe-' + encodeURIComponent(recipe.name));
export const unique = (items) => Array.from(new Set(items));
export const formatType = (value) => String(value).replaceAll('_', ' ').toUpperCase();
export const parallel = (recipe) =>
  recipe.build.tensor_parallel_size > 1
    ? 'TP' + recipe.build.tensor_parallel_size
    : recipe.build.context_parallel_size > 1
      ? 'CP' + recipe.build.context_parallel_size
      : 'Single GPU';
export const buildLabel = (item) =>
  [item.build.precision, item.build.quantization]
    .filter(Boolean)
    .map(formatType)
    .concat(parallel(item))
    .join(' · ');
export const groupKey = (recipe) => recipe.family + '|' + recipe.model;
export const profileByName = new Map(recipes.map((recipe) => [recipe.name, recipe]));
export const activeTasks = unique(recipes.flatMap((r) => r.tasks));
export const recipeTasks = (r) => unique([...r.tasks, ...r.runs.map((item) => item.task).filter(Boolean)]);
export const taskLabel = (key) =>
  ({
    image_video_text_to_text: 'Multimodal reasoning',
    text_continuation: 'Text generation',
    text_to_pooled_features: 'Pooled text features',
    image_to_boxes: 'Object detection',
    image_to_class_scores: 'Image classification',
    images_text_to_text: 'Image understanding',
    structured_ranking: 'Recommendation',
    images_state_text_to_action_chunk: 'Robot control',
    text_image_to_relevance: 'Image–text matching',
  })[key] ||
  tasks[key]?.label ||
  key.replaceAll('_', ' ');

export const previewFor = (recipe) =>
  previews[recipe.preview] || {label: taskLabel(recipe.task), description: tasks[recipe.task].category};

function makeModel(list) {
  const model = list[0].model;
  const family = list[0].family;
  const special = families[family].cards?.[model];
  const title =
    special?.title || (list[0].remote ? model.split('/').pop() : families[family].localTitle || family);
  const publisher = model.split('/')[0];
  const displayName = {
    nvidia: 'NVIDIA',
    'google-bert': 'Google',
    openai: 'OpenAI',
    google: 'Google',
    facebook: 'Meta',
    'openai-community': 'OpenAI Community',
    'black-forest-labs': 'Black Forest Labs',
  };
  const owner =
    special?.publisher || (list[0].remote ? displayName[publisher] || publisher : 'Local checkpoint');
  const ordered = [...list].sort((a, b) => {
    if (special?.preferred === a.name) return -1;
    if (special?.preferred === b.name) return 1;
    return a.name.length - b.name.length || a.name.localeCompare(b.name);
  });
  const first = ordered[0];
  return {
    key: groupKey(first),
    title,
    owner,
    family,
    model,
    rank: special?.rank ?? 999,
    variants: ordered,
  };
}
const byModel = new Map();
export const byFamily = new Map();
for (const recipe of recipes) {
  const key = groupKey(recipe);
  if (!byModel.has(key)) byModel.set(key, []);
  byModel.get(key).push(recipe);
  if (!byFamily.has(recipe.family)) byFamily.set(recipe.family, []);
  byFamily.get(recipe.family).push(recipe);
}
export const models = Array.from(byModel.values())
  .map(makeModel)
  .sort((a, b) => a.rank - b.rank || a.title.localeCompare(b.title));
export const modelMap = new Map(models.map((m) => [m.key, m]));
export const modelFor = (recipe) => modelMap.get(groupKey(recipe));
export const bySlug = new Map(Object.keys(families).map((f) => [f.replaceAll('_', '-'), f]));
export const taskBySlug = new Map(activeTasks.map((t) => [t.replaceAll('_', '-'), t]));
export const domains = unique(activeTasks.map((t) => tasks[t].category)).sort();
export const recipeCommandNames = (r) =>
  unique([...r.steps, ...r.runs, ...r.optional].map((s) => s.id).filter(Boolean));
export function matchText(input, query) {
  const normalized = input.toLowerCase().replaceAll('_', '-');
  return query
    .trim()
    .toLowerCase()
    .replaceAll('_', '-')
    .split(/\s+/)
    .every((word) => normalized.includes(word));
}
export const searchable = new Map();
for (const model of models) {
  for (const r of model.variants) {
    searchable.set(
      r.name,
      [
        model.title,
        model.owner,
        r.remote ? r.model : '',
        r.family,
        r.name,
        r.bundle,
        previewFor(r).label,
        ...recipeTasks(r),
        ...recipeTasks(r).map(taskLabel),
        ...recipeCommandNames(r),
        buildLabel(r),
        tasks[r.task].category,
      ].join(' '),
    );
  }
}
