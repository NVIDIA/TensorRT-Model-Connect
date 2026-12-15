/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import useBrokenLinks from '@docusaurus/useBrokenLinks';
import RecipePageLayout from './RecipePageLayout';
import {byFamily, bySlug} from './data';

export default function FamilyPage({familySlug}) {
  const family = bySlug.get(familySlug);
  const {collectAnchor} = useBrokenLinks();
  for (const recipe of byFamily.get(family)) {
    collectAnchor('recipe-' + recipe.name);
    for (const task of recipe.interfaces) collectAnchor('api-' + task);
  }
  for (const id of ['apis', 'recipes', 'parameters', 'commands']) collectAnchor(id);
  return <RecipePageLayout title={family + ' model recipes'} family={family} />;
}
