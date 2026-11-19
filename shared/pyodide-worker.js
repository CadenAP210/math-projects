/* Runs a project's Python code with Pyodide, off the main thread.
 *
 * Shared by every project page. The page sends one "init" message listing the
 * files to mount (mirroring the project's folder layout) and the entry module,
 * then "call" messages. The entry module must define dispatch(name, json_args)
 * returning a JSON string.
 *
 * Classic worker rather than a module worker, because Pyodide ships as a
 * script for importScripts.
 */

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
const HOME = "/home/pyodide/";

let dispatch = null;

self.onmessage = async ({ data: msg }) => {
  if (msg.type === "init") {
    try {
      await init(msg);
      self.postMessage({ type: "ready" });
    } catch (err) {
      self.postMessage({ type: "failed", message: lastLine(err) });
    }
  } else if (msg.type === "call") {
    try {
      self.postMessage({ type: "result", id: msg.id, value: dispatch(msg.fn, msg.args) });
    } catch (err) {
      self.postMessage({ type: "error", id: msg.id, message: lastLine(err) });
    }
  }
};

async function init({ files, packages, entry }) {
  status("Downloading Python");
  importScripts(PYODIDE_URL + "pyodide.js");
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  if (packages.length) {
    status(`Loading ${packages.join(", ")}`);
    await pyodide.loadPackage(packages);
  }

  status("Loading project code");
  const contents = await Promise.all(
    files.map(async ({ url }) => {
      const response = await fetch(url, { cache: "no-cache" }); // revalidate, so edited code is never stale
      if (!response.ok) throw new Error(`Couldn't fetch ${url} (HTTP ${response.status})`);
      return new Uint8Array(await response.arrayBuffer());
    }),
  );
  files.forEach(({ path }, i) => {
    const full = HOME + path;
    pyodide.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
    pyodide.FS.writeFile(full, contents[i]);
  });

  pyodide.runPython(`import ${entry} as _entry`);
  dispatch = pyodide.globals.get("_entry").dispatch;
}

function status(text) {
  self.postMessage({ type: "status", text });
}

// Python errors arrive with the full traceback; the last line is the useful part.
function lastLine(err) {
  const text = String((err && err.message) || err).trim();
  return text.split("\n").filter(Boolean).pop() || text;
}
