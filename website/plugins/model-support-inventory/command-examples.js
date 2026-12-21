/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Display examples for the native commands in apps/cli/cli.cpp. Command names
// and accepted flags are read from the parser at the same repository revision.
const shared = {
  'embed-av': [
    'Vision',
    'Compare text with video and audio',
    '--audio clip.wav --frame first.png --frame second.png',
    'Embed paired audio and video, or use --text alone to embed a description.',
  ],
  run: [
    'Language',
    'Generate text',
    '--prompt "What is a tensor?" --max-new-tokens 32',
    'Print the generated text and token IDs.',
  ],
  encode: [
    'Language',
    'Encode text',
    '--text "The capital of France is Paris."',
    'Read token features or pooled features from the selected encoder.',
  ],
  'encode-document': [
    'Language',
    'Encode a document',
    '--input page.json',
    'Provide token IDs and a bounding box for each token in a JSON file.',
  ],
  embed: [
    'Language',
    'Create an embedding',
    '--text "A quiet trail through the forest"',
    'Return a vector for semantic search or comparison.',
  ],
  'retrieve-embeddings': [
    'Language',
    'Embed a query',
    '--query "Annual revenue"',
    'Supply one query or one document image to obtain a set of vectors.',
  ],
  rerank: [
    'Language',
    'Score search results',
    '--query "Where is Kyoto?" --documents \'["Kyoto is in Japan.","Oslo is in Norway."]\'',
    'Score documents against one search query.',
  ],
  classify: ['Vision', 'Classify an image', '--image photo.png', 'Supply an image to get class scores.'],
  'classify-video': [
    'Vision',
    'Classify a video',
    '--frame frame-01.png --frame frame-02.png',
    'Repeat --frame in order for the full clip length expected by the checkpoint.',
  ],
  'detect-keypoints': [
    'Vision',
    'Locate keypoints',
    '--image person.png',
    'Return coordinates in the original image. Optionally supply regions.',
  ],
  detect: [
    'Vision',
    'Detect objects',
    '--image street.png',
    'Return boxes and scores for objects in a local image.',
  ],
  layout: [
    'Vision',
    'Find page regions',
    '--image page.png',
    'Identify document regions and their layout.',
  ],
  'extract-audio-features': [
    'Audio',
    'Extract audio features',
    '--input clip.wav',
    'Read a WAV file and return frame features with sample rate and stride.',
  ],
  'extract-features': [
    'Vision',
    'Extract image features',
    '--image photo.png',
    'Return learned features for a local image.',
  ],
  'predict-structure': [
    'Scientific',
    'Predict a structure',
    '--input request.json --output prediction.cif',
    'Use a JSON request accepted by the selected bundle. For models that require a prepared request, run the preparation step in the recipe and pass its .b2rq file.',
  ],
  disparity: [
    'Vision',
    'Compare stereo images',
    '--left left.png --right right.png',
    'Use a matching pair of left and right images to estimate disparity.',
  ],
  depth: ['Vision', 'Estimate depth', '--image street.png', 'Predict a depth map from one image.'],
  geometry: [
    'Vision',
    'Estimate scene geometry',
    '--image room.png --output geometry',
    'Write predicted geometry, depth, camera intrinsics and a mask to the output directory.',
  ],
  segment: ['Vision', 'Segment an image', '--image scene.png', 'Predict masks for regions in the image.'],
  'segment-prompted': [
    'Vision',
    'Segment a selected object',
    '--image scene.png --prompt "bicycle"',
    'Use text or a normalized point to specify an object.',
  ],
  'describe-video': [
    'Vision',
    'Describe a video',
    '--frame frame-01.png --frame frame-02.png --prompt "What moves?"',
    'Pass frames in time order, repeating --frame as needed.',
  ],
  'video-segment': [
    'Vision',
    'Track an object in video',
    '--frame frame-01.png --frame frame-02.png --prompt "bicycle"',
    'Pass all frames in order and name the object to follow.',
  ],
  'encode-audio': [
    'Audio',
    'Encode audio',
    '--input clip.wav --output codes.json',
    'Write codebook tokens and the audio metadata required for decoding.',
  ],
  'decode-audio': [
    'Audio',
    'Decode audio',
    '--input codes.json --output restored.wav',
    'Use compatible codebook tokens from the encoder to restore a WAV file.',
  ],
  'generate-audio': [
    'Audio',
    'Generate audio',
    '--prompt "A gentle piano melody" --output output.wav',
    'Write the generated sound to a WAV file.',
  ],
  'generate-audio-diffusion': [
    'Audio',
    'Generate audio with diffusion',
    '--prompt "A gentle piano melody" --seed 437 --output output.wav',
    'Write a WAV file from a text prompt. Use a fixed seed to replay the same initial latents.',
  ],
  transcribe: [
    'Audio',
    'Transcribe speech',
    '--input speech.wav',
    'Return a transcript of a local WAV recording.',
  ],
  'transcribe-batch': [
    'Audio',
    'Transcribe multiple files',
    '--input first.wav --input second.wav',
    'Repeat --input once per recording on a batch-capable bundle.',
  ],
  'transcribe-streaming': [
    'Audio',
    'Stream a transcription',
    '--input speech.wav',
    'Feed one WAV recording to the streaming decoder in chunks.',
  ],
  speak: [
    'Audio',
    'Generate a spoken reply',
    '--input question.wav --output reply.wav',
    'Read the spoken prompt and write a response as audio.',
  ],
  'speech-session': [
    'Audio',
    'Run a speech session',
    '--input speech.wav --output response.wav',
    'Open a speech session for a WAV recording and save the generated response.',
  ],
  'generate-image': [
    'Generation',
    'Generate an image',
    '--prompt "A mountain lake at sunrise" --output lake.png',
    'Save one image as a PNG.',
  ],
  'generate-image-batch': [
    'Generation',
    'Generate an image batch',
    '--prompts prompts.txt --seeds 7,42 --output images',
    'Put two prompts on separate lines in prompts.txt, one for each seed.',
  ],
  'generate-video': [
    'Generation',
    'Generate a video',
    '--prompt "Waves roll onto the beach" --output frames',
    'Write the generated frames to a directory.',
  ],
  solve: [
    'Scientific',
    'Evaluate a neural operator',
    '--branch branch.f32 --trunk trunk.f32',
    'Provide raw float32 arrays with the dimensions required by the bundle.',
  ],
  forecast: [
    'Scientific',
    'Forecast a time series',
    '--input history.f32',
    'Pass the time series as a contiguous float32 file.',
  ],
  'forecast-conditioned': [
    'Scientific',
    'Forecast with time features',
    '--input history.json',
    'Supply past values, past and future time features, and any static features as JSON.',
  ],
  control: [
    'Robotics',
    'Predict an action chunk',
    '--image observation.png --state state.f32 --output actions.f32',
    'Supply a camera observation and the corresponding raw float32 state vector.',
  ],
  'generate-world': [
    'Generation',
    'Generate a world sequence',
    '--image first.png --prompt "Move the camera forward" --output frames',
    'Provide an initial image and any motion or camera inputs required by the bundle.',
  ],
};

const commandTools = {
  'trtmc-bench list models': [
    'List benchmark profiles',
    '',
    'List the profile IDs available to the installed benchmark tool.',
  ],
  'trtmc-bench run': [
    'Run a benchmark',
    '--model distilgpt2 --runtime-root /opt/trtmc/lib --output results/distilgpt2',
    'Point --runtime-root to the installed libraries. The benchmark can build a missing bundle.',
  ],
  'trtmc-bench report': [
    'Create a benchmark report',
    'results/distilgpt2/result.json --output results/report',
    'Collect one or more result files into a report.',
  ],
  'trtmc-server': [
    'Serve a model locally',
    'model.bundle --model-name demo --host 127.0.0.1 --port 8000',
    'Install the serving dependencies and provide a bundle with a supported task.',
  ],
  'trtmc-perf-serve serve': [
    'Start a performance endpoint',
    '--backend trtmc --profile qwen3-0.6b-fp16 --bundle qwen3-0.6b-fp16.bundle --runtime-root /opt/trtmc/lib --records requests.jsonl --scratch ./scratch',
    'Expose one benchmark operation to a load generator.',
  ],
  'trtmc-perf-serve platform': [
    'Identify the platform',
    '',
    'Print the host and platform fingerprint as JSON.',
  ],
  'trtmc-perf-serve reference-env': [
    'Prepare a reference environment',
    '--root ./reference-envs',
    'Choose where to store the reference Python environments.',
  ],
  'trtmc-perf-serve payload': [
    'Write a load-test payload',
    '--profile qwen3-0.6b-fp16 --output payload.jsonl',
    'Create a request trace for the selected benchmark profile.',
  ],
};

const nativeVariations = {
  vision_language_generation: [
    'Describe an image',
    '--image scene.png --prompt "What is in this image?"',
    'Provide an image and a question about it.',
  ],
  images_text_to_text: [
    'Describe an image',
    '--image scene.png --prompt "What is in this image?"',
    'Provide the local image and a text prompt.',
  ],
  audio_to_class_scores: [
    'Classify audio',
    '--audio clip.wav',
    'Pass a WAV recording to obtain audio class scores.',
  ],
  image_to_embedding: ['Create an image embedding', '--image photo.png', 'Return the image vector.'],
  image_text_to_embedding: [
    'Embed an image and text',
    '--image photo.png --text "A beach"',
    'Combine an image and a caption.',
  ],
  text_image_to_relevance: [
    'Score an image against text',
    '--image photo.png --query "A sunset over water"',
    'Score a local image against your query.',
  ],
  text_pair_to_relevance: [
    'Score a text pair',
    '--query "Where is Kyoto?" --document "Kyoto is in Japan."',
    'Score one document against your query.',
  ],
  text_pair_to_pretraining_relation_scores: [
    'Score a sentence pair',
    '--text "It started raining." --text-pair "I opened an umbrella."',
    'Pass the two parts separately.',
  ],
  text_translation: [
    'Translate text',
    '--prompt "Good morning" --source-language eng --target-language fra',
    'Use the language codes recognized by the model.',
  ],
  context_question_answering: [
    'Answer a question',
    '--prompt "Where is Kyoto?" --context "Kyoto is a city in Japan."',
    'Supply both the question and the source passage.',
  ],
  masked_text_to_token_scores: [
    'Score masked tokens',
    '--text "We walked to the [MASK]."',
    'Use the mask token from the checkpoint tokenizer.',
  ],
  text_prediction_positions_to_token_scores: [
    'Score token positions',
    "--token-ids '[0,42,2]' --blocked-attention '[0,0,0,0,0,0,0,0,0]' --prediction-positions '[1]'",
    'Replace the illustrative arrays with token IDs, a flattened attention mask and prediction positions that fit the model.',
  ],
  image_text_to_boxes: [
    'Locate an object by name',
    '--image street.png --prompt "bicycle"',
    'Use a text prompt to select the object category.',
  ],
  image_text_to_points: [
    'Locate points from text',
    '--image person.png --prompt "person"',
    'Use the prompt format required by this model.',
  ],
  text_to_speech: [
    'Synthesize speech',
    '--prompt "Welcome to Model Connect." --output speech.wav',
    'Save the spoken text to a WAV file.',
  ],
  prompted_segmentation: [
    'Select a point',
    '--image scene.png --point-x 0.5 --point-y 0.5',
    'Supply normalized coordinates between zero and one.',
  ],
  images_text_to_image_edit: [
    'Edit an image',
    '--image photo.png --prompt "Change the sky to sunset" --output edited.png',
    'Provide the source image and an editing instruction.',
  ],
  image_edit: [
    'Edit an image',
    '--image photo.png --prompt "Change the sky to sunset" --output edited.png',
    'Provide the source image and an editing instruction.',
  ],
  initial_image_text_to_video: [
    'Animate an image',
    '--image first.png --prompt "Clouds drift over the mountains" --output frames',
    'Provide the initial frame and a description of the motion.',
  ],
};

module.exports = {shared, commandTools, nativeVariations};
