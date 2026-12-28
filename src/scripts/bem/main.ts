/** Entry point: wires state, worker, viewport, and controls together. */

import { StateManager, DEFAULT_STATE } from './state';
import type { AppState } from './state';
import { PyodideBridge, type SolveParams } from './pyodide-bridge';
import { BEMViewport } from './viewport';
import { drawColorbar } from './colormap';
import { chartTheme } from '../../lib/chart-theme';
import { meshCost, progressMessage, type MeshCost } from './progress';

export async function initBEMSolver() {
  const state = new StateManager(DEFAULT_STATE);
  const bridge = new PyodideBridge();
  let viewport: BEMViewport | null = null;

  // --- DOM references ---
  const el = (id: string) => document.getElementById(id)!;
  const progressBar = el('progress-fill') as HTMLElement;
  const progressText = el('progress-text') as HTMLElement;
  const meshInfo = el('mesh-info') as HTMLElement;
  const statusText = el('status-text') as HTMLElement;
  const solveBtn = el('solve-btn') as HTMLButtonElement;
  const cancelBtn = el('cancel-btn') as HTMLButtonElement;
  const viewportContainer = el('viewport-container');
  const colorbarCanvas = el('colorbar') as HTMLCanvasElement;

  // --- Initialize 3D viewport ---
  viewport = new BEMViewport(viewportContainer);

  // --- Mesh size: always the faces of the mesh that was built, never a nominal count ---
  let cost: MeshCost | null = null;
  let heavyMeshAccepted = false;

  function showMeshCost(next: MeshCost) {
    cost = next;
    meshInfo.textContent = next.message;
    meshInfo.dataset.verdict = next.verdict;
    updateSolveBtn();
  }

  function updateSolveBtn() {
    const { status } = state.get('solver');
    solveBtn.disabled = status === 'loading' || status === 'solving' || cost?.verdict === 'too-large';
    solveBtn.textContent = cost?.verdict === 'slow' && !heavyMeshAccepted ? 'Solve anyway' : 'Solve';
  }

  // --- State → UI bindings ---
  state.subscribe('solver', (s) => {
    progressBar.style.width = `${s.progress * 100}%`;
    progressBar.parentElement!.setAttribute('aria-valuenow', String(Math.round(s.progress * 100)));
    progressBar.parentElement!.setAttribute('aria-valuetext', s.message || (s.status === 'done' ? 'Done' : 'Ready'));
    progressText.textContent = s.message;
    updateSolveBtn();
    cancelBtn.style.display = s.status === 'solving' ? '' : 'none';

    if (s.status === 'idle') statusText.textContent = 'Ready';
    else if (s.status === 'loading') statusText.textContent = s.message;
    else if (s.status === 'solving') statusText.textContent = s.message;
    else if (s.status === 'done') statusText.textContent = 'Done';
    else if (s.status === 'error') statusText.textContent = `Error: ${s.message}`;
  });

  state.subscribe('results', (r) => {
    if (r.mesh && viewport) {
      viewport.setMesh(r.mesh.vertices, r.mesh.faces, r.mesh.nFaces, r.mesh.nVertices);
    }
    if (r.mesh) showMeshCost(meshCost(r.mesh.nFaces));
    if (r.enhancement && viewport) {
      const enh = r.enhancement;
      const min = Math.min(...Array.from(enh));
      const max = Math.max(...Array.from(enh));
      viewport.setFaceColors(enh);
      drawColorbar(colorbarCanvas, min, max, '|E|/|E₀|');
    }
    if (r.spectra) {
      renderSpectrum(r.spectra, r.selectedWavelength);
      updateSummary(r.spectra, r.enhancement);
    }
    if (r.timing !== null) {
      const faces = r.mesh ? `${r.mesh.nFaces} faces` : '';
      const nLam = r.spectra?.wavelengths.length ?? 0;
      statusText.textContent = `${faces} | ${nLam}λ in ${r.timing.toFixed(1)}s`;
    }
  });

  // --- Read params from DOM ---
  function readParams(): SolveParams {
    const g = state.get('geometry');
    const m = state.get('material');
    const med = state.get('medium');
    const w = state.get('wavelength');

    const wavelengths: number[] = [];
    const step = (w.max - w.min) / Math.max(w.npoints - 1, 1);
    for (let i = 0; i < w.npoints; i++) {
      wavelengths.push(w.min + i * step);
    }

    return {
      shape: g.shape,
      radius: g.radius,
      aspectRatio: g.aspectRatio,
      subdivisions: g.subdivisions,
      material: m.key,
      epsRe: m.epsRe,
      epsIm: m.epsIm,
      epsMedium: med.epsMedium,
      wavelengths,
    };
  }

  // --- Bind DOM inputs → state ---
  function bindInput(id: string, stateKey: keyof AppState, field: string, transform = parseFloat) {
    const input = document.getElementById(id) as HTMLInputElement | null;
    if (!input) return;
    input.addEventListener('input', () => {
      const val = transform(input.value);
      if (!isNaN(val as number)) {
        state.set(stateKey, { [field]: val } as any);
      }
    });
    // Sync initial value
    state.subscribe(stateKey, (s: any) => {
      if (document.activeElement !== input) {
        input.value = String(s[field]);
      }
    });
  }

  function bindSelect(id: string, stateKey: keyof AppState, field: string, transform: (v: string) => any = (v) => v) {
    const sel = document.getElementById(id) as HTMLSelectElement | null;
    if (!sel) return;
    sel.addEventListener('change', () => {
      state.set(stateKey, { [field]: transform(sel.value) } as any);
    });
  }

  // Geometry
  bindSelect('shape-select', 'geometry', 'shape');
  bindInput('radius-input', 'geometry', 'radius');
  bindSelect('subdivisions-input', 'geometry', 'subdivisions', parseInt);

  // Length input for nanorod (shown/hidden by shape, synced to aspectRatio)
  const lengthParam = document.getElementById('length-param');
  const lengthInput = document.getElementById('length-input') as HTMLInputElement | null;

  function syncLengthVisibility(shape: string) {
    if (lengthParam) lengthParam.style.display = shape === 'rod' ? '' : 'none';
  }
  syncLengthVisibility(state.get('geometry').shape);

  state.subscribe('geometry', (g) => {
    syncLengthVisibility(g.shape);
    // Keep length input in sync when radius changes externally
    if (lengthInput && document.activeElement !== lengthInput) {
      lengthInput.value = String(Math.round(g.aspectRatio * 2 * g.radius));
    }
  });

  if (lengthInput) {
    lengthInput.addEventListener('input', () => {
      const length = parseFloat(lengthInput.value);
      const radius = state.get('geometry').radius;
      if (!isNaN(length) && radius > 0) {
        state.set('geometry', { aspectRatio: length / (2 * radius) });
      }
    });
  }

  // Material
  bindSelect('material-select', 'material', 'key');

  // Medium
  bindInput('eps-medium-input', 'medium', 'epsMedium');

  // Wavelength
  bindInput('wl-min-input', 'wavelength', 'min');
  bindInput('wl-max-input', 'wavelength', 'max');
  bindInput('wl-npoints-input', 'wavelength', 'npoints', parseInt);

  // --- Update mesh color when material changes ---
  state.subscribe('material', (m) => {
    viewport?.setMaterial(m.key);
  });

  // --- Regenerate mesh when geometry changes ---
  let meshDebounce: ReturnType<typeof setTimeout> | null = null;
  state.subscribe('geometry', () => {
    heavyMeshAccepted = false;
    if (meshDebounce) clearTimeout(meshDebounce);
    meshDebounce = setTimeout(async () => {
      const { status } = state.get('solver');
      if (status === 'loading' || status === 'solving') return;
      try {
        const mesh = await bridge.generateMesh(readParams());
        state.set('results', { mesh, enhancement: null });
      } catch { /* ignore if worker not ready */ }
    }, 300);
  });

  // --- Solve / Cancel buttons ---
  // What the button read when clicked is what the user agreed to.
  solveBtn.addEventListener('click', () => solve(cost?.verdict === 'slow'));
  cancelBtn.addEventListener('click', async () => {
    bridge.terminate();
    state.set('solver', { status: 'loading', progress: 0, message: 'Restarting solver...' });
    try {
      await bridge.init((stage, pct) => {
        state.set('solver', { status: 'loading', progress: pct, message: stage });
      });
      state.set('solver', { status: 'idle', progress: 1, message: 'Cancelled' });
    } catch (err: any) {
      state.set('solver', { status: 'error', progress: 0, message: err.message });
    }
  });

  // --- Medium presets ---
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const eps = parseFloat((btn as HTMLElement).dataset.eps || '1');
      state.set('medium', { epsMedium: eps });
      const input = document.getElementById('eps-medium-input') as HTMLInputElement;
      if (input) input.value = String(eps);
    });
  });

  // --- Wireframe toggle ---
  el('wireframe-btn')?.addEventListener('click', () => viewport?.toggleWireframe());
  el('reset-view-btn')?.addEventListener('click', () => viewport?.resetView());

  // --- Spectrum chart click → surface fields ---
  function onSpectrumClick(wavelength: number) {
    state.set('results', { selectedWavelength: wavelength });
    state.set('solver', { status: 'solving', progress: 0, message: `Computing fields at ${wavelength.toFixed(0)}nm...` });

    bridge.surfaceFields(wavelength).then((enh) => {
      state.set('results', { enhancement: enh });
      state.set('solver', { status: 'done', progress: 1, message: '' });
    }).catch((err) => {
      state.set('solver', { status: 'error', progress: 0, message: err.message });
    });
  }

  // --- Solve ---
  async function solve(confirmed: boolean) {
    const params = readParams();

    // Build this very mesh first: the preview may still show the previous geometry.
    if (meshDebounce) clearTimeout(meshDebounce);
    state.set('solver', { status: 'loading', progress: 0, message: 'Building the mesh...' });
    try {
      state.set('results', { mesh: await bridge.generateMesh(params), enhancement: null });
    } catch (err: any) {
      state.set('solver', { status: 'error', progress: 0, message: err.message });
      return;
    }
    // A heavy mesh needs a second click, on a button that now reads "Solve anyway".
    const needsConsent = cost?.verdict === 'slow' && !heavyMeshAccepted && !confirmed;
    if (cost?.verdict === 'too-large' || needsConsent) {
      state.set('solver', { status: 'idle', progress: 0, message: 'Not started: see the mesh size.' });
      return;
    }
    heavyMeshAccepted = true;

    const t0 = performance.now();
    const nLam = params.wavelengths.length;
    state.set('solver', { status: 'solving', progress: 0, message: `Wavelength 0/${nLam}, estimating the time left...` });
    state.set('results', { spectra: null, enhancement: null, selectedWavelength: null, timing: null });

    // Incremental spectrum — grows point by point
    const partialSpectra = {
      wavelengths: [] as number[],
      extinction: [] as number[],
      scattering: [] as number[],
      absorption: [] as number[],
    };

    try {
      const result = await bridge.solveSpectrum(params, (i, n, lam, ext, sca, abs) => {
        state.set('solver', {
          progress: i / n,
          message: progressMessage(i, n, lam, (performance.now() - t0) / 1000),
        });
        // Update spectrum incrementally
        partialSpectra.wavelengths.push(lam);
        partialSpectra.extinction.push(ext);
        partialSpectra.scattering.push(sca);
        partialSpectra.absorption.push(abs);
        state.set('results', { spectra: { ...partialSpectra } });
      });

      const dt = (performance.now() - t0) / 1000;
      state.set('results', {
        spectra: result.spectra,
        mesh: result.mesh,
        timing: dt,
      });
      state.set('solver', { status: 'done', progress: 1, message: '' });

      // Auto-show surface fields at peak wavelength
      const ext = result.spectra.extinction;
      const peakIdx = ext.indexOf(Math.max(...ext));
      const peakLam = result.spectra.wavelengths[peakIdx];
      onSpectrumClick(peakLam);
    } catch (err: any) {
      state.set('solver', { status: 'error', progress: 0, message: err.message });
    }
  }

  // --- Summary table ---
  function updateSummary(spectra: NonNullable<AppState['results']['spectra']>, enhancement: Float64Array | null) {
    const table = el('summary-table');
    const ext = spectra.extinction;
    const sca = spectra.scattering;
    const abs = spectra.absorption;
    const lams = spectra.wavelengths;

    const peakIdx = ext.indexOf(Math.max(...ext));
    const peakLam = lams[peakIdx];

    let html = `
      <table class="data-table">
        <tr><td>Peak λ</td><td><strong>${peakLam.toFixed(0)} nm</strong></td></tr>
        <tr><td>C<sub>ext</sub></td><td>${ext[peakIdx].toFixed(0)} nm²</td></tr>
        <tr><td>C<sub>sca</sub></td><td>${sca[peakIdx].toFixed(0)} nm²</td></tr>
        <tr><td>C<sub>abs</sub></td><td>${abs[peakIdx].toFixed(0)} nm²</td></tr>
    `;
    if (enhancement) {
      const maxEnh = Math.max(...Array.from(enhancement));
      const avgEnh = enhancement.reduce((a, b) => a + b, 0) / enhancement.length;
      html += `
        <tr><td>Max |E|/|E₀|</td><td><strong>${maxEnh.toFixed(1)}</strong></td></tr>
        <tr><td>Avg |E|/|E₀|</td><td>${avgEnh.toFixed(2)}</td></tr>
      `;
    }
    html += `</table>`;
    table.innerHTML = html;
  }

  // --- Simple spectrum rendering (canvas) ---
  function renderSpectrum(spectra: AppState['results']['spectra'], selectedLam: number | null) {
    if (!spectra) return;
    const canvas = el('spectrum-canvas') as HTMLCanvasElement;
    const ctx = canvas.getContext('2d')!;
    const w = canvas.width, h = canvas.height;
    const pad = { top: 20, right: 20, bottom: 40, left: 60 };

    ctx.clearRect(0, 0, w, h);

    const lams = spectra.wavelengths;
    const datasets = [
      { data: spectra.extinction, color: '#6366f1', label: 'C_ext' },
      { data: spectra.scattering, color: '#06b6d4', label: 'C_sca' },
      { data: spectra.absorption, color: '#f59e0b', label: 'C_abs' },
    ];

    const allVals = [...spectra.extinction, ...spectra.scattering, ...spectra.absorption];
    const yMin = 0;
    const yMax = Math.max(...allVals) * 1.1;
    const xMin = Math.min(...lams);
    const xMax = Math.max(...lams);

    const toX = (v: number) => pad.left + (v - xMin) / (xMax - xMin) * (w - pad.left - pad.right);
    const toY = (v: number) => h - pad.bottom - (v - yMin) / (yMax - yMin) * (h - pad.top - pad.bottom);

    const ct = chartTheme();

    // Background
    ctx.fillStyle = ct.bg;
    ctx.fillRect(0, 0, w, h);

    // Axes
    ctx.strokeStyle = ct.textMuted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, h - pad.bottom);
    ctx.lineTo(w - pad.right, h - pad.bottom);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = ct.text;
    ctx.font = '12px Inter, system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('Wavelength (nm)', w / 2, h - 5);
    ctx.save();
    ctx.translate(15, h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Cross-section (nm²)', 0, 0);
    ctx.restore();

    // Tick labels
    ctx.fillStyle = ct.textSoft;
    ctx.font = '10px Inter, system-ui';
    ctx.textAlign = 'center';
    for (let l = Math.ceil(xMin / 100) * 100; l <= xMax; l += 100) {
      ctx.fillText(String(l), toX(l), h - pad.bottom + 15);
    }
    ctx.textAlign = 'right';
    const yStep = Math.pow(10, Math.floor(Math.log10(yMax)));
    for (let v = 0; v <= yMax; v += yStep) {
      ctx.fillText(v.toFixed(0), pad.left - 5, toY(v) + 4);
    }

    // Selected wavelength marker
    if (selectedLam !== null) {
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(toX(selectedLam), pad.top);
      ctx.lineTo(toX(selectedLam), h - pad.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Plot lines
    for (const ds of datasets) {
      ctx.strokeStyle = ds.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < lams.length; i++) {
        const x = toX(lams[i]), y = toY(ds.data[i]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Dots
      ctx.fillStyle = ds.color;
      for (let i = 0; i < lams.length; i++) {
        ctx.beginPath();
        ctx.arc(toX(lams[i]), toY(ds.data[i]), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Legend
    ctx.font = '11px Inter, system-ui';
    let lx = pad.left + 10;
    for (const ds of datasets) {
      ctx.fillStyle = ds.color;
      ctx.fillRect(lx, pad.top + 2, 12, 3);
      ctx.fillStyle = ct.text;
      ctx.textAlign = 'left';
      ctx.fillText(ds.label, lx + 16, pad.top + 8);
      lx += 70;
    }

    // Click handler for wavelength selection
    canvas.onclick = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const cx = (ev.clientX - rect.left) * (w / rect.width);
      const lam = xMin + (cx - pad.left) / (w - pad.left - pad.right) * (xMax - xMin);
      if (lam >= xMin && lam <= xMax) {
        onSpectrumClick(Math.round(lam));
      }
    };
  }

  // --- Initialize Pyodide ---
  state.set('solver', { status: 'loading', progress: 0, message: 'Loading Pyodide...' });

  try {
    await bridge.init((stage, pct) => {
      state.set('solver', { status: 'loading', progress: pct, message: stage });
    });
    state.set('solver', { status: 'idle', progress: 1, message: '' });

    // Show initial mesh preview
    const params = readParams();
    const mesh = await bridge.generateMesh(params);
    state.set('results', { mesh });
  } catch (err: any) {
    state.set('solver', { status: 'error', progress: 0, message: `Failed to load: ${err.message}` });
  }
}
