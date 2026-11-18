import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { initDigits } from "./digits.js";
import { initGraph } from "./graph.js";
import { initPlayground } from "./playground.js";

const ENGINE_FILES = ["__init__.py", "tensor.py", "nn.py", "optim.py", "gradcheck.py", "hessian.py"];

// Files keep their repository paths inside Python, so web/bridge.py finds
// ../results/mnist_mlp.npz the same way it does when the tests run locally.
const files = [
  ...ENGINE_FILES.map((name) => ({ url: `../autodiff/${name}`, path: `autodiff/${name}` })),
  { url: "./bridge.py", path: "web/bridge.py" },
  { url: "../results/mnist_mlp.npz", path: "results/mnist_mlp.npz" },
];

const status = document.getElementById("runtime");
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (text) => onStatus(text) });
onStatus = trackRuntime(runtime, status, "Python is running in this tab, with the engine loaded.");

initGraph(runtime);
initPlayground(runtime);
initDigits(runtime);
