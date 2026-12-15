/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React from 'react';
import RecipePageLayout from './RecipePageLayout';
import {taskBySlug, taskLabel} from './data';

export default function TaskPage({taskSlug}) {
  const task = taskBySlug.get(taskSlug);
  return <RecipePageLayout title={taskLabel(task) + ' model recipes'} task={task} />;
}
