# Model recipes

Run `npm --prefix website ci` and `npm --prefix website run build` from the repository root.
The Docusaurus plugin requires Node.js and Python 3.10 or newer. Check that
`python3 --version` finds a compatible interpreter on `PATH`. The script uses
only the standard library to read source files without importing builders or
loading model weights.

The plugin runs `python3 -B website/plugins/model-support-inventory/contracts.py`
once and writes `model-recipes.json` and `task-interfaces.json` separately under
`website/.docusaurus/`. If extraction fails, run that command from the repository
root to inspect the Python error or check for unexpected output before the JSON.
Edit the sources below and restart the development server to refresh both files.
Each published snapshot links to the revision it was built from.
Changes confined to shared CLI or SDK sources
need a manual Pages build to refresh the snapshot before the next website or family change.

- Each file under `families/*/tests/manifests/` identifies a recipe. The family and
  checkpoint together identify a model card. Keep the manifest name stable for deep links.
- Family command names and arguments come from `families/*/cli.json`. The plugin reads
  shared arguments from the native and Python CLI parsers. Add example invocations and
  explanations in `website/data/recipes/<family>.json` or, for shared CLI examples, in
  `command-examples.js`. A profile can set `run` for its own input format and
  `exampleFor` to provide a complete invocation for the command index.
  These examples only affect documentation.
- `fields.py` extracts direct build checks and unambiguous runtime field defaults.
  Document conditional constraints in the family’s recipe JSON with links to the
  implementation. A recipe value alone does not establish the supported range.
- Public headers identify C and C++ task interfaces. Update `website/data/task-signatures.json`
  when an SDK method changes. The inventory tests check these signatures against the
  headers with a C++20 compiler before the Pages build.
- `task-previews.js` maps tasks to original diagrams in `website/static/img/model-hub/examples/`.
  Add a description to `website/data/task-preview-alt.json`. Set `illustration` in the
  family's recipe JSON for a more specific diagram. Set `cards` for checkpoint titles
  and preferred profiles.
- Link tutorials from the family's `studies` list and the Case Studies page. Keep the
  existing article URLs so bookmarks continue to work.
- Set `cliBuildFields` for extra manifest keys passed to the family CLI. In this case
  the reference omits the generic Python build example. Use `nativeInterface` when
  a task has a family-specific C++ interface instead of the shared CLI dispatch.
  The plugin reads that declaration from the family's public header.

Run the inventory tests from the repository root. Set `CXX` to select the compiler.

```sh
npm --prefix website run test:model-support
```

The [Task interface reference](../../docs/api/task-interfaces.md) also lists
contracts without recipes. `python3 -B website/plugins/model-support-inventory/contracts.py --tasks`
reads the runtime declarations, SDK headers and typed calls directly.
When adding a Task, include a caller in the SDK or family tests. Keep
the lookup independent of checkpoint names and deployment policy.
