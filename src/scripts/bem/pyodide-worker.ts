/// <reference lib="webworker" />
/**
 * Web Worker: loads Pyodide, installs nplab-bem, runs BEM solves.
 *
 * Communication via postMessage with typed message protocol.
 * Python computation runs here, never blocking the main thread.
 */
import { SOLVER_PYTHON } from './solver-python';
import { WHEEL } from './wheel';
import type { SolveParams } from './model';

// @ts-ignore — Pyodide loaded from CDN
importScripts('https://cdn.jsdelivr.net/pyodide/v0.27.6/full/pyodide.js');

let pyodide: any = null;

function post(msg: any) {
  self.postMessage(msg);
}

async function init() {
  post({ type: 'init-progress', stage: 'Loading Pyodide...', pct: 0.1 });

  // @ts-ignore
  pyodide = await loadPyodide();

  post({ type: 'init-progress', stage: 'Installing packages...', pct: 0.3 });

  await pyodide.loadPackage(['numpy', 'scipy', 'micropip']);

  post({ type: 'init-progress', stage: 'Installing trimesh...', pct: 0.6 });

  // Pinned: this is the version the wheel was validated with.
  await pyodide.runPythonAsync(`
import micropip
await micropip.install('trimesh==5.2.6', deps=False)
  `);

  post({ type: 'init-progress', stage: 'Installing nplab-bem...', pct: 0.8 });

  // Install nplab-bem from the wheel in public/wasm/
  await pyodide.runPythonAsync(`
import micropip
await micropip.install('${new URL(`/wasm/${WHEEL}`, self.location.origin).href}', deps=False)
  `);
  await pyodide.runPythonAsync(SOLVER_PYTHON);

  post({ type: 'init-progress', stage: 'Ready', pct: 1.0 });
  post({ type: 'init-done' });
}

/** Call a function of SOLVER_PYTHON. Its arrays arrive as proxies that live only during the callback. */
function call(name: string, params: SolveParams, reply: (...args: any[]) => void) {
  const fn = pyodide.globals.get(name);
  try {
    fn(JSON.stringify(params), reply);
  } finally {
    fn.destroy();
  }
}

function generateMesh(params: SolveParams) {
  call('web_mesh', params, (vertices, faces, nFaces, nVertices) => {
    post({ type: 'mesh-result', mesh: { vertices: vertices.toJs(), faces: faces.toJs(), nFaces, nVertices } });
  });
}

function solveSpectrum(params: SolveParams) {
  call('web_sweep', params, (json, fieldX, fieldY) => {
    post({ type: 'solve-point', point: { ...JSON.parse(json), field: [fieldX.toJs(), fieldY.toJs()] } });
  });
  post({ type: 'solve-done' });
}

self.onmessage = async (e: MessageEvent) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') await init();
    else if (msg.type === 'generate-mesh') generateMesh(msg.params);
    else if (msg.type === 'solve-spectrum') solveSpectrum(msg.params);
  } catch (err: any) {
    post({ type: msg.type === 'init' ? 'init-error' : 'solve-error', error: err?.message || String(err) });
  }
};
