/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import Layout from '@theme/Layout';
import ModelRecipes from './index';

export default function RecipePageLayout({title, family, task}) {
  return (
    <Layout title={title}>
      <main>
        <ModelRecipes family={family} task={task} />
      </main>
    </Layout>
  );
}
