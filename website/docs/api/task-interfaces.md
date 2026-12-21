---
title: Task Interfaces
description: Look up shared Task IDs, family interfaces, public C and C++ SDK headers and examples from this revision.
---

import TaskInterfaces from '@site/src/components/TaskInterfaces';

A **Task** describes an operation, its inputs and the result a caller can
read. Search for an operation such as `audio classification`, an ID such as
`masked_text_to_token_scores` or an interface name.

Select the interface name to see what a family implements. **Example** opens
code that calls it. SDK links lead to the application headers. The list
includes declarations with no model recipe.

<TaskInterfaces />

## Look up a Task in your checkout

From the repository root, use the same index without starting the website,
installing Python packages or loading a model.

```bash
python3 -B website/plugins/model-support-inventory/contracts.py --tasks audio_to_class_scores
```

Omit the search term to list all shared Task IDs. The command matches
substrings in IDs and interface names. Each result points to local files.
For example, `#L209` means line 209. Use the locations from your revision.

- **Family declaration** — `header` gives the request, result and method.
  Semantic Tasks live under `core/runtime/include/trtmc/internal/`.
  Older interfaces live in `core/runtime/include/trtmc/task.h`.
- **Application usage** — `example` opens a caller. For SDK Tasks,
  `cppHeader` and `cHeader` point into `core/api/include/trtmc/`.
- **Model support** — Search `families/*/runtime/` for the interface name
  and its bindings. Read the family's `support.py`, `model.py`,
  `tests/manifests/` and comparison tests for checkpoint-specific behavior.

You can also search the source directly. These examples find declarations
and a family implementation of audio classification.

```bash
git grep -n '"audio_to_class_scores"' -- core/runtime/include/trtmc core/api/include/trtmc
git grep -n IAudioToClassScores -- families/ast/runtime
```

Some headers generate interfaces with macros. Search for the quoted Task
ID as well as the class name. An empty search for a phrase, a missing
recipe or a missing CLI command alone cannot establish a missing interface.

## Trace one request from the application to the family

For a loaded AST model, the application supplies mono 16 kHz float PCM.
This C++17 function returns the raw class logits in their original order.

```cpp
#include <trtmc/trtmc.hpp>
#include <stdexcept>
#include <vector>

std::vector<float> audio_logits(const trtmc::Model& model,
                                const std::vector<float>& pcm) {
    if (!model.supports<trtmc::AudioToClassScores>())
        throw std::runtime_error("Bundle does not expose audio_to_class_scores");
    trtmc::AudioView audio{{pcm.data(), pcm.size()}, 16000, 1};
    auto result = model.task<trtmc::AudioToClassScores>().run({audio});
    if (result.kind() != TRTMC_SCORE_LOGIT)
        throw std::runtime_error("Expected logits");
    auto scores = result.scores();
    return {scores.begin(), scores.end()};
}
```

The input samples live through the call. The scores borrow the result's
storage, so the function copies them before returning. See the
[C and C++ Task SDK](cpp-api.md) for loading and linking.

On the family side, `families/ast/runtime/pipeline.h` implements
`internal::IModel` and `internal::IAudioToClassScores`.
Its `task_bindings()` in `pipeline.cpp` advertises the interface using
`internal::bind<internal::IAudioToClassScores>(*this)`. Read the
[family guide](../extend/add-model-family.md) for the factory and binding
pattern. The [ResNet-18 lab](../tutorials/advanced/private-model.md) shows
the older `classification` interface with `IImageClassification`.

## Check the scope of a match

A declaration describes what an interface can carry. A family can build
one primary Task and expose additional Tasks on a particular bundle.
For an SDK model use `model.tasks()` and `model.supports<T>()` to check
the loaded bindings. CLI commands have their own input and output limits.

For example, `masked_text_to_token_scores` carries selected positions and
vocabulary logits. A caller that also needs every attention head requires
more than those fields. Likewise, image features alone do not specify how
to rank an ordered gallery. Compare the complete request and result with
the application's inference code before claiming support.
