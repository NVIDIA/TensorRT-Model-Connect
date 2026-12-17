/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
import React, {useState} from 'react';
import {ChevronDown} from 'lucide-react';
import {commands, matchText} from './data';
import {Repo, SearchBox} from './ui';

const notes = {
  bundle: 'Path to the bundle produced by the build step.',
  model: 'Hugging Face model ID or a local checkpoint directory.',
  family: 'Choose the owner when more than one family matches a checkpoint.',
  output: 'Destination file or directory for this operation.',
  task: 'Task ID to select. The family must support the selected task.',
  revision: 'Pin a checkpoint revision, such as the commit shown in the recipe.',
  precision: 'Compute precision. The checkpoint and family determine supported combinations.',
  backend: 'Choose standard TensorRT or TensorRT-RTX.',
  quantization: 'Quantization scheme supported by the selected checkpoint.',
  max_sequence_length: 'Sequence capacity in tokens. Must be positive and fit the checkpoint.',
  tensor_parallel_size: 'Number of devices sharing model weights. 1 selects a single device.',
  context_parallel_size: 'Number of devices dividing the sequence. Use 1 with tensor parallelism.',
  max_batch_size: 'Maximum number of inputs per batch. Use a positive integer.',
  fp32_layer: 'Zero-based layer index to keep in FP32. Repeat for multiple layers.',
  fp32_layers: 'Layer index to retain in FP32. Repeat once per layer.',
  image_height: 'Positive image height in pixels.',
  image_width: 'Positive image width in pixels.',
  video_num_frames: 'Positive frame count used to build the video engine.',
  dynamic_kv_cache: 'Request runtime-sized key/value cache support when the family allows it.',
  verbose: 'Print additional build details.',
  cache_dir: 'Local working directory for prepared assets.',
  prompt: 'Text to process, a question, or an instruction for generation.',
  system_prompt: 'System message for a compatible conversation template.',
  token_ids: 'Token IDs supplied as a JSON array in place of text.',
  prompts: 'Text file with one prompt per line.',
  prefix: 'Text before the missing span.',
  suffix: 'Text following the missing span.',
  context: 'Passage containing the answer to the question.',
  source_language: 'Input language code accepted by the model.',
  target_language: 'Requested output language code.',
  image: 'Path to a local image file.',
  images: 'Multiple input images for a compatible task.',
  max_new_tokens: 'Upper bound on generated tokens within the available context.',
  source_language_token_id: 'Nonnegative tokenizer ID for the source language.',
  forced_bos_token_id: 'Nonnegative token ID to force at the beginning of the output.',
  temperature: 'Sampling temperature. Zero selects greedy decoding on supported samplers.',
  top_k: 'Limit sampling to the highest-scoring tokens.',
  top_p: 'Nucleus sampling probability, between 0 and 1.',
  min_p: 'Relative probability threshold, between 0 and 1.',
  seed: 'Random seed for a reproducible sample where supported.',
  repetition_penalty: 'Positive penalty applied to repeated tokens. One is neutral.',
  generation_mode: 'Generation algorithm exposed by the loaded task.',
  block_length: 'Tokens processed per block by a compatible text diffusion model.',
  threshold: 'Confidence threshold for the selected model.',
  use_chat_template: 'Apply the checkpoint’s chat template to the prompt.',
  enable_thinking: 'Enable the reasoning mode of a compatible template.',
  lora_adapter: 'Local adapter path. Supply --lora-adapter-id in the same call.',
  lora_adapter_id: 'Adapter name. Supply --lora-adapter in the same call.',
  num_steps: 'Positive number of sampling or denoising steps.',
  guidance_scale: 'Prompt guidance strength.',
  cfg_scale: 'Classifier-free guidance scale.',
  sde_gamma: 'Noise scaling parameter for stochastic sampling.',
  initial_latents_raw: 'Binary float32 file with the initial latent tensor.',
  condition_latents_raw: 'Conditioning tensor stored as raw float32 values.',
  condition_mask_raw: 'Raw float32 mask for the conditioning tensor.',
  sampling_steps_raw: 'Raw float32 sampling schedule.',
  sde_noise_raw: 'Raw float32 noise values for replay.',
  text: 'Text to encode or embed.',
  text_pair: 'Second string for a paired input.',
  segment_ids: 'Segment IDs as an integer JSON array.',
  attention_mask: 'Token visibility as a JSON array of bits.',
  blocked_attention: 'Flattened attention mask as a JSON array of bits.',
  prediction_positions: 'JSON array of token positions for which to return scores.',
  input: 'Input file in the format shown in the example.',
  title: 'Document title.',
  body: 'Document body.',
  role: 'Embedding role. Choose default, query or document.',
  query: 'Search query.',
  document: 'One document to score.',
  documents: 'An inline JSON array of strings to rank.',
  audio: 'Local WAV recording.',
  frame: 'One image from the clip. Repeat for each frame in order.',
  regions: 'Optional JSON file with image regions in pixels.',
  input_encoding: 'Molecular document format for compatible SDK bundles.',
  output_json: 'Path for the prediction metadata.',
  left: 'Image from the left camera.',
  right: 'Image from the right camera.',
  point_x: 'Horizontal point position, normalized from 0 to 1.',
  point_y: 'Vertical point position, normalized from 0 to 1.',
  foreground: 'Mark a positive or negative point.',
  num_codebooks: 'Number of codebooks. Zero uses the family default.',
  description: 'Additional description for audio generation.',
  talker_max_new_tokens: 'Token budget for the speech decoder.',
  stream: 'Request streaming audio output.',
  chunk_frames: 'Positive frames per audio chunk. Requires --stream true.',
  language: 'Language recognized by this speech model.',
  max_output_tokens: 'Upper bound on transcript tokens.',
  translate: 'Request speech translation instead of transcription.',
  beam_size: 'Positive beam count for decoding.',
  length_penalty: 'Nonnegative weight used to normalize beam scores.',
  punctuation: 'Include punctuation when the decoder supports it.',
  timestamps: 'Include timing information.',
  max_input_seconds: 'Maximum positive duration in seconds.',
  segment_length_seconds: 'Positive duration of each segment in seconds.',
  segment_min_seconds: 'Shortest valid segment duration in seconds.',
  segment_overlap_seconds: 'Nonnegative overlap between neighboring segments in seconds.',
  lcs_merge: 'Merge overlapping transcript segments by matching subsequences.',
  chunk_samples: 'How many samples to submit per streaming chunk.',
  att_context_left: 'Number of left-context frames for streaming.',
  att_context_right: 'Number of right-context frames for streaming.',
  tail_frames: 'Nonnegative number of trailing frames to keep.',
  timeout_ms: 'Maximum wait in milliseconds.',
  mask: 'Mask file aligned to the primary input.',
  negative_prompt: 'Content to suppress in the generated image or video.',
  height: 'Positive output height in pixels.',
  width: 'Positive output width in pixels.',
  seeds: 'Comma-separated unsigned 32-bit integers, one per prompt.',
  branch: 'Raw float32 input to the branch network.',
  trunk: 'Raw float32 input to the trunk network.',
  frequency: 'Frequency identifier for the time series.',
  state: 'Raw float32 observation state vector.',
  action: 'Motion expression for the selected world model.',
  camera_trajectory: 'Camera trajectory for a camera-conditioned model.',
  intrinsics: 'Raw float32 camera calibration values.',
  num_frames: 'Number of frames requested by the video profile.',
  kv_cache_size: 'Positive byte count or a size with GB or GiB units, such as 1GiB.',
  runtime_root: 'Directory containing the native runtime and model libraries.',
  runtime_cache: 'TensorRT-RTX runtime cache path.',
  cuda_graphs: 'Request TensorRT-RTX CUDA graph capture.',
  byok_library: 'Kernel library path. Supply all three BYOK options together.',
  byok_function: 'Kernel entry point in the BYOK library.',
  byok_name: 'Name to register for the kernel.',
  set: 'Set a task configuration value as NAME=VALUE. Repeat for more fields.',
  worker: 'Native benchmark worker executable.',
  iterations: 'Number of timed iterations.',
  warmup: 'Number of warmup iterations.',
  model_dir: 'Path to a local model snapshot.',
  case: 'Select an individual test case.',
  manifest_root: 'Location of model manifests.',
  host: 'Address on which to listen.',
  port: 'Port number for the service.',
  model_name: 'Name reported by the API.',
  runtime_root_dir: 'Location of the installed native runtime.',
  max_state_tokens: 'Token budget for the structured state.',
};
const switches = new Set(
  'enable_thinking foreground use_chat_template stream translate timestamps punctuation lcs_merge'.split(
    ' ',
  ),
);
const ints = new Set(
  'att_context_left att_context_right beam_size block_length chunk_frames chunk_samples forced_bos_token_id frequency height max_new_tokens max_output_tokens num_codebooks num_frames num_steps seed source_language_token_id tail_frames talker_max_new_tokens timeout_ms top_k width'.split(
    ' ',
  ),
);
const nums = new Set(
  'temperature top_p min_p repetition_penalty threshold guidance_scale cfg_scale sde_gamma point_x point_y length_penalty max_input_seconds segment_length_seconds segment_min_seconds segment_overlap_seconds'.split(
    ' ',
  ),
);
const paths = new Set(
  'audio branch camera_trajectory condition_latents_raw condition_mask_raw frame image initial_latents_raw input intrinsics left lora_adapter mask output output_json prompts regions right runtime_cache runtime_root sampling_steps_raw sde_noise_raw state trunk byok_library'.split(
    ' ',
  ),
);
export function optionType(arg) {
  if (arg.action === 'store_true') return 'switch';
  if (arg.type) return arg.type;
  if (switches.has(arg.name)) return 'boolean';
  if (ints.has(arg.name)) return 'integer';
  if (nums.has(arg.name)) return 'number';
  if (paths.has(arg.name)) return 'path';
  return 'string';
}
export function argName(arg) {
  return arg.flags?.join(', ') || arg.name;
}
export function describe(arg) {
  return (
    arg.help || notes[arg.name] || arg.name.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase()) + '.'
  );
}
const formatValue = (value) => (Array.isArray(value) ? JSON.stringify(value) : String(value));
function Argument({arg, syntax, controls}) {
  const normalized = arg.name.replaceAll('_', '-');
  const control = controls.find((c) => c.name === '--' + normalized || c.name === arg.name);
  const used = arg.flags?.some((flag) => syntax.split(/\s+/).includes(flag));
  const required = arg.required ?? !arg.flags;
  return (
    <tr>
      <td>
        <code>{argName(arg)}</code>
        <div className="mh-arg-kind">
          {optionType(arg)}
          {arg.action === 'append' ? ' · repeatable' : ''}
        </div>
        {required && <span className="mh-required">Required</span>}
        {!required && used && <span className="mh-used">In example</span>}
      </td>
      <td>
        {control?.accepted || describe(arg)}
        {arg.choices && !control && (
          <div className="mh-values">
            {arg.choices.map((c) => (
              <code key={String(c)}>{formatValue(c)}</code>
            ))}
          </div>
        )}
        {arg.shared && (
          <small>{['task', 'set'].includes(arg.name) ? 'Task SDK only' : 'Shared runtime option'}</small>
        )}
      </td>
      <td>{control?.default ?? (Object.hasOwn(arg, 'default') ? formatValue(arg.default) : '—')}</td>
    </tr>
  );
}
export function matchesArgument(id, arg, query) {
  return matchText([id, argName(arg), arg.name, describe(arg)].join(' '), query);
}
export function ArgumentTable({id, syntax, controls = [], initialQuery = ''}) {
  const [query, setQuery] = useState(initialQuery);
  const command = commands[id];
  const all = command.args;
  const tokens = syntax.split(/\s+/);
  const used = (arg) => !arg.flags || arg.flags.some((flag) => tokens.includes(flag));
  const args = all
    .filter((a) => matchesArgument(id, a, query))
    .sort((a, b) => Number(used(b)) - Number(used(a)));
  const relevant = command.native ? controls.filter((c) => !c.scope.startsWith('Build')) : controls;
  return (
    <div className="mh-options-body">
      {all.length > 7 && <SearchBox value={query} onChange={setQuery} placeholder="Find an option" />}
      {command.native && (
        <p className="mh-hint">
          The example uses the first arguments below. Other flags depend on the task and checkpoint. Use{' '}
          <code>--set</code> with SDK tasks that declare the field.
        </p>
      )}
      {args.length ? (
        <div className="mh-table">
          <table>
            <thead>
              <tr>
                <th>Argument</th>
                <th>Usage and values</th>
                <th>Default</th>
              </tr>
            </thead>
            <tbody>
              {args.map((a) => (
                <Argument key={argName(a)} arg={a} syntax={syntax} controls={relevant} />
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="mh-muted">No matching options.</p>
      )}
      <Repo path={command.source}>View command definition</Repo>
    </div>
  );
}
export function Options({step, controls = []}) {
  const [open, setOpen] = useState(false);
  const command = commands[step.id];
  if (!command?.args.length) return null;
  const count = command.args.length;
  return (
    <div className="mh-options">
      <button className="mh-option-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronDown size={16} />
        {open ? 'Hide' : 'Show'} {count} {count === 1 ? 'argument' : 'arguments'}
      </button>
      {open && <ArgumentTable id={step.id} syntax={step.syntax} controls={controls} />}
    </div>
  );
}
