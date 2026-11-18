import { debounce, formatNumber, prefersReducedMotion } from "../../shared/ui.js";

const NODE_W = 112;
const NODE_H = 64;
const COL_GAP = 48;
const ROW_GAP = 16;
const OUT_SPACE = 44; // room for the "f" arrow after the output node
const STEP_MS = 280;
const SVG_NS = "http://www.w3.org/2000/svg";

export function initGraph(runtime) {
  const exprInput = document.getElementById("expr");
  const errorEl = document.getElementById("expr-error");
  const wrap = document.getElementById("graph-wrap");
  const svg = document.getElementById("graph-svg");
  const placeholder = document.getElementById("graph-placeholder");
  const replayButton = document.getElementById("replay");
  const gradRows = document.getElementById("grad-rows");
  const hessianTable = document.getElementById("hessian");
  const vars = ["x", "y", "z"].map((name) => ({
    name,
    group: document.querySelector(`.var[data-var="${name}"]`),
    input: document.getElementById(`var-${name}`),
    output: document.getElementById(`var-${name}-out`),
  }));

  let inFlight = false;
  let dirty = false;
  let current = null; // { result, nodeEls, edgeEls }
  let timer = null;

  const values = () => Object.fromEntries(vars.map((v) => [v.name, Number(v.input.value)]));

  async function refresh() {
    // Sliders fire faster than Python answers: keep one request in flight and rerun once with the latest values.
    if (inFlight) {
      dirty = true;
      return;
    }
    inFlight = true;
    try {
      render(await runtime.call("analyze", { expr: exprInput.value, values: values() }));
    } catch (err) {
      showError(err.message);
    } finally {
      inFlight = false;
      if (dirty) {
        dirty = false;
        refresh();
      }
    }
  }

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
    exprInput.setAttribute("aria-invalid", "true");
    wrap.classList.add("is-stale");
    replayButton.disabled = true;
  }

  function render(result) {
    if (result.error) return showError(result.error);
    errorEl.hidden = true;
    exprInput.removeAttribute("aria-invalid");
    wrap.classList.remove("is-stale");
    placeholder.hidden = true;
    replayButton.disabled = false;

    stopReplay();
    current = { result, ...drawGraph(svg, result) };
    renderGradients(result);
    renderHessian(result.hessian);
    const used = new Set(result.variables.map((v) => v.name));
    for (const v of vars) v.group.classList.toggle("is-unused", !used.has(v.name));
  }

  function renderGradients(result) {
    gradRows.replaceChildren(
      ...result.variables.map((v) => {
        const gap = v.grad !== null && v.fd !== null ? Math.abs(v.grad - v.fd) : null;
        const row = document.createElement("tr");
        row.innerHTML = `
          <th scope="row" class="math">∂f/∂${v.name}</th>
          <td class="math">${formatNumber(v.grad, 9)}</td>
          <td class="math">${formatNumber(v.fd, 9)}</td>
          <td class="math">${gap === null ? "—" : formatNumber(gap, 2)}</td>`;
        return row;
      }),
    );
  }

  function renderHessian({ names, rows }) {
    const head = `<thead><tr><th scope="col"><span class="visually-hidden">Row</span></th>${names
      .map((n) => `<th scope="col" class="math">∂${n}</th>`)
      .join("")}</tr></thead>`;
    const body = rows
      .map(
        (row, i) =>
          `<tr><th scope="row" class="math">∂${names[i]}</th>${row
            .map((v) => `<td class="math">${formatNumber(v, 5)}</td>`)
            .join("")}</tr>`,
      )
      .join("");
    hessianTable.innerHTML = head + `<tbody>${body}</tbody>`;
  }

  // The one deliberate animation on the page: adjoints appear in reverse topological order,
  // and each edge turns amber as the gradient travels along it to a parent.
  function replay() {
    if (!current) return;
    stopReplay();
    const { result, nodeEls, edgeEls } = current;
    nodeEls.forEach((el) => el.classList.add("is-pending"));
    edgeEls.forEach((el) => el.classList.remove("is-carried"));
    const order = result.nodes.map((_, i) => i).reverse().filter((i) => result.nodes[i].grad !== null);

    const reveal = (i) => {
      nodeEls.forEach((el) => el.classList.remove("is-active"));
      nodeEls[i].classList.remove("is-pending");
      nodeEls[i].classList.add("is-active");
      for (const p of result.nodes[i].parents) edgeEls.get(`${p}-${i}`)?.classList.add("is-carried");
    };

    if (prefersReducedMotion()) {
      order.forEach(reveal);
      nodeEls.forEach((el) => el.classList.remove("is-active", "is-pending"));
      return;
    }
    let k = 0;
    timer = setInterval(() => {
      if (k < order.length) reveal(order[k++]);
      else {
        nodeEls.forEach((el) => el.classList.remove("is-active", "is-pending"));
        stopReplay();
      }
    }, STEP_MS);
  }

  function stopReplay() {
    clearInterval(timer);
    timer = null;
  }

  const refreshSoon = debounce(refresh, 250);
  exprInput.addEventListener("input", refreshSoon);
  exprInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") refresh();
  });
  document.querySelectorAll(".example").forEach((button) =>
    button.addEventListener("click", () => {
      exprInput.value = button.dataset.expr;
      refresh();
    }),
  );
  for (const v of vars) {
    v.input.addEventListener("input", () => {
      v.output.textContent = formatNumber(Number(v.input.value));
      refresh();
    });
  }
  replayButton.addEventListener("click", replay);

  runtime.ready.then(refresh, () => {
    placeholder.textContent = "The graph needs Python, which didn't load. See the message at the top of the page.";
  });
}

/** Lay out the DAG in columns by depth and draw it. Returns node and edge elements for the replay. */
function drawGraph(svg, result) {
  const { nodes, output } = result;
  const pos = layout(nodes);
  const width = Math.max(...pos.map((p) => p.x)) + NODE_W + OUT_SPACE;
  const height = Math.max(...pos.map((p) => p.y)) + NODE_H;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
  svg.setAttribute(
    "aria-label",
    `Computation graph with ${nodes.filter((n) => n.kind === "op").length} operations. ` +
      `f equals ${formatNumber(nodes[output].value)}.`,
  );
  svg.replaceChildren();

  const edgeLayer = el("g");
  const nodeLayer = el("g");
  svg.append(edgeLayer, nodeLayer);

  const edgeEls = new Map();
  nodes.forEach((node, i) => {
    for (const p of node.parents) {
      const a = pos[p];
      const b = pos[i];
      const x1 = a.x + NODE_W;
      const y1 = a.y + NODE_H / 2;
      const x2 = b.x;
      const y2 = b.y + NODE_H / 2;
      const mid = (x1 + x2) / 2;
      const path = el("path", { class: "edge", d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}` });
      edgeLayer.append(path);
      edgeEls.set(`${p}-${i}`, path);
    }
  });

  const nodeEls = nodes.map((node, i) => {
    const { x, y } = pos[i];
    const g = el("g", {
      class: `node node--${node.kind}${i === output ? " node--output" : ""}`,
      transform: `translate(${x},${y})`,
    });
    // Inputs are drawn as pills, so their text starts further in to clear the rounded ends.
    const inset = node.kind === "input" ? 20 : 10;
    g.append(
      el("rect", { width: NODE_W, height: NODE_H, rx: node.kind === "input" ? NODE_H / 2 : 4 }),
      text("n-label", node.label, inset, 20),
    );
    if (node.kind === "const") {
      g.append(text("n-value", "constant", inset, 40));
    } else {
      g.append(
        text("n-value", `= ${formatNumber(node.value)}`, inset, 38),
        text("n-adj", `∂ ${formatNumber(node.grad)}`, inset, 54),
      );
    }
    nodeLayer.append(g);
    return g;
  });

  const out = pos[output];
  const y = out.y + NODE_H / 2;
  edgeLayer.append(el("path", { class: "edge", d: `M${out.x + NODE_W},${y} H${out.x + NODE_W + 22}` }));
  const label = el("text", { class: "out-label", x: out.x + NODE_W + 28, y: y + 5 });
  label.textContent = "f";
  nodeLayer.append(label);

  return { nodeEls, edgeEls };
}

function layout(nodes) {
  const children = nodes.map(() => []);
  nodes.forEach((node, i) => node.parents.forEach((p) => children[p].push(i)));

  // Python sends nodes in topological order, so parents always have their depth already.
  const depth = nodes.map(() => 0);
  nodes.forEach((node, i) => {
    if (node.parents.length) depth[i] = 1 + Math.max(...node.parents.map((p) => depth[p]));
  });
  // A constant sits one column before its consumer rather than piling up beside the inputs.
  nodes.forEach((node, i) => {
    if (node.kind === "const" && children[i].length) {
      depth[i] = Math.max(0, Math.min(...children[i].map((c) => depth[c])) - 1);
    }
  });

  const columns = [];
  nodes.forEach((_, i) => (columns[depth[i]] ??= []).push(i));

  const step = NODE_H + ROW_GAP;
  const y = nodes.map(() => 0);
  for (const column of columns) {
    if (!column) continue;
    // Each node wants to sit level with the average of its parents; inputs go in x, y, z order.
    const wanted = column.map((i) => {
      const node = nodes[i];
      if (node.parents.length) return node.parents.reduce((s, p) => s + y[p], 0) / node.parents.length;
      if (node.kind === "input") return "xyz".indexOf(node.label) * step;
      return Infinity;
    });
    const order = column.map((i, k) => ({ i, want: wanted[k] })).sort((a, b) => a.want - b.want);
    let cursor = -Infinity;
    for (const { i, want } of order) {
      y[i] = Math.max(Number.isFinite(want) ? want : cursor + step, cursor + step);
      cursor = y[i];
    }
  }
  const top = Math.min(...y);
  return nodes.map((_, i) => ({ x: depth[i] * (NODE_W + COL_GAP), y: y[i] - top }));
}

function el(name, attrs = {}) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function text(cls, content, x, y) {
  const t = el("text", { class: cls, x, y });
  t.textContent = content;
  return t;
}
