/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import useBrokenLinks from '@docusaurus/useBrokenLinks';
import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import RecipePageLayout from './RecipePageLayout';
import {byFamily, bySlug, homePath} from './data';

export default function FamilyPage({familySlug}) {
  const family = bySlug.get(familySlug) || familySlug;
  const {collectAnchor} = useBrokenLinks();
  const profiles = byFamily.get(family);
  if (!profiles?.length) {
    return (
      <Layout title={family + ' model recipes'}>
        <main className="container margin-vert--lg">
          <h1>{family}</h1>
          <p>This family has no published recipes yet.</p>
          <Link to={homePath}>Browse available models</Link>
        </main>
      </Layout>
    );
  }
  for (const recipe of profiles) {
    collectAnchor('recipe-' + recipe.name);
    for (const task of recipe.interfaces) collectAnchor('api-' + task);
  }
  for (const id of ['apis', 'recipes', 'parameters', 'commands']) collectAnchor(id);
  return <RecipePageLayout title={family + ' model recipes'} family={family} />;
}
