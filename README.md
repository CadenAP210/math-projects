# Math-driven projects

Twenty-six software projects from the plan in `Math-Heavy Software Projects for a Maker Portfolio.pdf` (kept out of the repo). Each one is built on a piece of mathematics and checked against it. Projects 01 to 18 explore the mathematics itself; 19 to 26 are practical tools. Every finished project has a page that runs its real Python code in the browser.

## Viewing the site

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

The pages are static files, so the folder can also be published as-is with GitHub Pages.

## Layout

```
index.html        list of all projects
shared/           used by every project page
  base.css        design tokens (colors, type, spacing) and base controls
  runtime.js      PyRuntime: loads a project's Python into a Pyodide worker and calls it
  pyodide-worker.js
  ui.js           number formatting, canvas sizing, theme helpers
NN-project-name/  one folder per project, each with its own README, tests and web/ page
```

## Adding a page for a new project

1. Put a `web/bridge.py` in the project with a `dispatch(name, json_args)` function that returns JSON, and test it with pytest like the rest of the project.
2. In the page's script, create `new PyRuntime({ files, entry: "web.bridge" })`. List the project's Python files with their repository paths, so imports work the same way they do locally.
3. Link `shared/base.css` and use its tokens. Blue (`--forward`) marks forward quantities such as values and predictions. Amber (`--backward`) marks backward or derived ones such as gradients and errors.
4. Link the project from `index.html`.
