/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import React, {useId, useState} from 'react';
import Link from '@docusaurus/Link';
import {ArrowRight, Bot, Box, ListChecks, Minus, PackageCheck, Plus, Terminal} from 'lucide-react';
import styles from './styles.module.css';

const stages = [
  {
    title: 'Identify',
    icon: Box,
    question: 'Which model is this?',
    detail: 'The agent reads local metadata and checks the requested inputs and outputs against existing families.',
    example: 'Checkpoint → family and Task',
    action: 'How discovery works',
    anchor: 'identify-the-model',
  },
  {
    title: 'Implement',
    icon: Bot,
    question: 'Is new code needed?',
    detail: 'The agent compares the requested behavior with Task declarations and real callers to see which parts a family already implements.',
    example: 'Inference source → model family',
    action: 'See the family files',
    anchor: 'reuse-or-implement-a-family',
  },
  {
    title: 'Build',
    icon: PackageCheck,
    question: 'What gets built?',
    detail: 'The Python builder writes the TensorRT engine into a bundle. CMake compiles the CLI and the shared libraries that run it.',
    example: 'Bundle + CLI + shared libraries → deploy/',
    action: 'See the deployment steps',
    anchor: 'build-the-deployment',
  },
  {
    title: 'Compare',
    icon: ListChecks,
    question: 'Do the answers agree?',
    detail: 'The agent compares both implementations on the same inputs and checks a deliberately wrong input separately.',
    example: 'ResNet-18 · 5 images · 5,000 scores',
    action: 'Read the report',
    anchor: 'compare-with-pytorch',
  },
  {
    title: 'Deploy',
    icon: Terminal,
    question: 'What do I receive?',
    detail: 'Copy deploy/ to a compatible machine and run the same image through the native CLI.',
    example: 'Car image → class 817 · sports car',
    action: 'Try the native command',
    anchor: 'run-on-the-target',
  },
];

export default function PrivateModelFlow() {
  const [selected, setSelected] = useState(null);
  const id = useId();
  const stage = stages[selected];

  return (
    <figure className={styles.flow} aria-label="From PyTorch to a private deployment">
      <figcaption>Select a step to see what happens behind the request.</figcaption>
      <div className={styles.steps}>
        {stages.map(({title, icon: Icon}, index) => {
          const open = selected === index;
          const Toggle = open ? Minus : Plus;
          return (
            <React.Fragment key={title}>
              {index > 0 && <ArrowRight className={styles.arrow} size={20} aria-hidden="true" />}
              <button
                type="button"
                className={styles.step}
                aria-expanded={open}
                aria-controls={id}
                onClick={() => setSelected(open ? null : index)}
              >
                <Icon className={styles.icon} size={22} aria-hidden="true" />
                <span>{title}</span>
                <Toggle className={styles.toggle} size={16} aria-hidden="true" />
              </button>
            </React.Fragment>
          );
        })}
      </div>
      <div className={styles.panel} id={id} aria-live="polite" hidden={!stage}>
        {stage && (
          <>
            <strong>{stage.question}</strong>
            <p>{stage.detail}</p>
            <div className={styles.example}>{stage.example}</div>
            <Link to={'#' + stage.anchor}>
              {stage.action} <ArrowRight size={16} aria-hidden="true" />
            </Link>
          </>
        )}
      </div>
    </figure>
  );
}
