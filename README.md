# Math-driven projects

Twenty-eight software projects. Most come from the plan in `Math-Heavy Software Projects for a Maker Portfolio.pdf` (kept out of the repo); 06 (originally a hardware robot) is now a bluffing card game against a Nash-equilibrium AI, 27 is a maze on the hyperbolic plane, and 28 is a pair of fluid solvers (stable fluids and lattice Boltzmann). Each one is built on a piece of mathematics and checked against it. Projects 01 to 18 explore the mathematics itself; 19 to 26 are practical tools. Every finished project has a page that runs its real Python code in the browser.

## How the pages were built

Claude, Anthropic's AI assistant, was used to aid front-end development: the browser pages, their styling, and the
JavaScript that draws them and connects them to each project's Python code.

## Viewing the site

```bash
python3 serve.py           # then open http://127.0.0.1:8765/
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
3. Give the page its own `app.css` and visual identity, drawn from its subject (01 is an engineering pad, 17 a Muybridge motion-study plate, 19 a nautical chart). Only the JavaScript helpers in `shared/` are common to every page.
4. Link the project from `index.html`.
