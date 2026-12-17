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
    title: 'Get the model',
    icon: Box,
    question: 'What do I need from my engineer?',
    detail: 'Ask for the inference code, the matching weights and one input with its expected output. Run it in PyTorch first. That answer is your check on the deployed model.',
    example: 'Text “abca” → PyTorch → [3.5, 0.5]',
    action: 'Prepare the model',
    anchor: '1-get-a-working-pytorch-example',
  },
  {
    title: 'Ask the agent',
    icon: Bot,
    question: 'What does the agent write?',
    detail: 'A family teaches Model Connect how to build and run your model. The agent maps the input and output to an existing operation, then writes a Python builder and the C++ code that handles each request.',
    example: 'Text in → embedding → two numbers out',
    action: 'See the agent prompts',
    anchor: '2-ask-an-agent-to-write-the-family',
  },
  {
    title: 'Build',
    icon: PackageCheck,
    question: 'What goes into the deployment?',
    detail: 'Build a bundle from the weights and compile the family into a shared library. Put both beside the Model Connect runtime in the deployment directory.',
    example: 'Weights → .bundle    ·    C++ code → .so',
    action: 'Build the deployment directory',
    anchor: '3-build-the-deployment-directory',
  },
  {
    title: 'Compare',
    icon: ListChecks,
    question: 'How do I know the result is correct?',
    detail: 'Give PyTorch and Model Connect the same inputs. Compare the outputs against your accuracy criteria and inspect the HTML report. Try a changed weight to see what a failure looks like.',
    example: 'PyTorch [3.5, 0.5]  =  Model Connect [3.5, 0.5]',
    action: 'Run the comparison',
    anchor: '4-compare-with-pytorch',
  },
  {
    title: 'Deploy',
    icon: Terminal,
    question: 'What happens when a request arrives?',
    detail: 'Model Connect reads the bundle and loads the private family and TensorRT backend. The family prepares the input, runs the engine on the GPU and returns the result. The original PyTorch project stays on the build machine.',
    example: '“abca” → counts [2, 1, 1] → GPU → [3.5, 0.5]',
    action: 'Run the deployed model',
    anchor: '5-deploy-on-your-gpu',
  },
];

export default function PrivateModelFlow() {
  const [selected, setSelected] = useState(null);
  const id = useId();
  const stage = stages[selected];

  return (
    <figure className={styles.flow} aria-label="From PyTorch to a private deployment">
      <figcaption>Select a step to see what happens and how to do it.</figcaption>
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
