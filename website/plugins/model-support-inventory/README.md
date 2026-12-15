# Model recipes

Run `npm --prefix website ci` and `npm --prefix website run build` from the repository root.
The Docusaurus plugin uses Node.js and Python 3.10 or newer with the standard library.
It reads source files without importing builders or loading model weights.

The plugin writes the catalog to `website/.docusaurus/model-recipes.json`. Edit the sources
below and restart the development server to refresh the catalog.

- Each file under `families/*/tests/manifests/` identifies a recipe. The family and
  checkpoint together identify a model card. Keep the manifest name stable for deep links.
- Family command names and arguments come from `families/*/cli.json`. The plugin reads
  shared arguments from the native and Python CLI parsers. Add example invocations and
  explanations in `website/data/recipes/<family>.json` or, for shared CLI examples, in
  `command-examples.js`. These examples only affect documentation.
- `fields.py` extracts direct build checks and unambiguous runtime field defaults.
  Document conditional constraints in the family’s recipe JSON with links to the
  implementation. A recipe value alone does not establish the supported range.
- Public headers identify C and C++ task interfaces. Update `website/data/task-signatures.json`
  when an SDK method changes. Check the signatures with a C++20 compiler using the command below.
- `task-previews.js` maps tasks to original diagrams in `website/static/img/model-hub/examples/`.
  Add a description to `website/data/task-preview-alt.json`. Use `illustration-overrides.json`
  when a checkpoint needs a more specific diagram.
- Link tutorials from `website/data/recipe-case-studies.json` and the Case Studies page.
  Keep the existing article URLs so bookmarks continue to work.

Run the inventory tests and the optional compiler check from the repository root.

```sh
npm --prefix website run test:model-support
python3 -B website/plugins/model-support-inventory/check_signatures.py
```
