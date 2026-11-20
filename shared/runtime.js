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

/**
 * Several Python workers running the same code, one per spare CPU core.
 *
 * A single Pyodide worker uses one core. Work that splits into independent pieces (Monte Carlo batches,
 * image tiles, parallel random walks) can run on all of them. The page's main runtime is passed in as
 * `primary`; the extra workers start downloading only once it is ready, so the page's first answer isn't
 * delayed by them. Each worker loads its own copy of Python, about 30 MB of memory apiece.
 *
 * With `sharePrimary: false` the pool never sends work to the primary, so long batches can't make the
 * page's interactive calls (drags, sliders) wait behind them; the pool then starts `size` workers of its own.
 */
export class PyPool {
  static defaultSize() {
    return Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 2) - 1));
  }

  constructor({ files, entry, packages = ["numpy"], primary, size = PyPool.defaultSize(), sharePrimary = true }) {
    this.size = size;
    this.workers = sharePrimary ? [primary] : [];
    this.ready = [];
    this.idle = [];
    this.queue = [];
    this.listeners = new Set();
    const join = (rt) =>
      rt.ready.then(
        () => {
          this.ready.push(rt);
          this.listeners.forEach((fn) => fn(rt));
          this.release(rt);
        },
        () => {},
      );
    if (sharePrimary) join(primary);
    primary.ready.then(
      () => {
        for (let i = sharePrimary ? 1 : 0; i < size; i++) {
          const rt = new PyRuntime({ files, entry, packages });
          this.workers.push(rt);
          join(rt);
        }
      },
      () => {},
    );
  }

  /** Call fn(worker) for every worker that is ready now and for each one that becomes ready later. */
  forEachWorker(fn) {
    this.ready.forEach(fn);
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** Run one call on whichever worker is free first. */
  call(fn, args = {}) {
    return new Promise((resolve, reject) => {
      this.queue.push({ fn, args, resolve, reject });
      const rt = this.idle.shift();
      if (rt) this.release(rt);
    });
  }

  /** Run many independent calls across the pool; resolves with the results in order. */
  map(fn, argsList) {
    return Promise.all(argsList.map((args) => this.call(fn, args)));
  }

  release(rt) {
    const job = this.queue.shift();
    if (!job) {
      if (!this.idle.includes(rt)) this.idle.push(rt);
      return;
    }
    rt.call(job.fn, job.args)
      .then(job.resolve, job.reject)
      .finally(() => this.release(rt));
  }
}
