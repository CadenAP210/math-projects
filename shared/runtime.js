/* Page-side handle on the shared Pyodide worker. */

export class PyRuntime {
  /**
   * @param {object} options
   * @param {{url: string, path: string}[]} options.files  url relative to the page, path inside Python's home
   * @param {string} options.entry    dotted module name that defines dispatch()
   * @param {string[]} [options.packages]
   * @param {(text: string) => void} [options.onStatus]
   */
  constructor({ files, entry, packages = ["numpy"], onStatus = () => {} }) {
    this.pending = new Map();
    this.nextId = 1;
    this.ready = new Promise((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });

    if (location.protocol === "file:") {
      this.rejectReady(new Error("This page has to be served over http. See the README for the one-line command."));
      return;
    }

    this.worker = new Worker(new URL("./pyodide-worker.js", import.meta.url));
    this.worker.onmessage = ({ data }) => this.receive(data, onStatus);
    this.worker.onerror = () =>
      this.rejectReady(new Error("Python couldn't be downloaded. Check your connection and reload."));
    this.worker.postMessage({
      type: "init",
      files: files.map(({ url, path }) => ({ url: new URL(url, location.href).href, path })),
      packages,
      entry,
    });
  }

  receive(msg, onStatus) {
    if (msg.type === "status") return onStatus(msg.text);
    if (msg.type === "ready") return this.resolveReady();
    if (msg.type === "failed") return this.rejectReady(new Error(msg.message));
    const request = this.pending.get(msg.id);
    if (!request) return;
    this.pending.delete(msg.id);
    if (msg.type === "result") request.resolve(JSON.parse(msg.value));
    else request.reject(new Error(msg.message));
  }

  /** Call a Python endpoint with keyword arguments; resolves with its decoded JSON result. */
  async call(fn, args = {}) {
    await this.ready;
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "call", id, fn, args: JSON.stringify(args) });
    });
  }
}

/** Wire a status line (role="status") to a runtime's loading progress. */
export function trackRuntime(runtime, element, readyText) {
  element.dataset.state = "loading";
  runtime.ready.then(
    () => {
      element.dataset.state = "ready";
      element.textContent = readyText;
    },
    (err) => {
      element.dataset.state = "failed";
      element.textContent = `Python didn't start: ${err.message}`;
    },
  );
  return (text) => {
    if (element.dataset.state === "loading") element.textContent = `${text}…`;
  };
}
