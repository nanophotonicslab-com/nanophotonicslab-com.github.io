/** Entry point: wires the form, the worker, the viewport and the chart together. */

import { CancelledError, PyodideBridge } from './pyodide-bridge';
import { BEMViewport } from './viewport';
import { drawColorbar } from './colormap';
import { drawSpectrum, wavelengthAt } from './spectrum-chart';
import { chartTheme, onThemeChange } from '../../lib/chart-theme';
import { downloadBlob } from '../../lib/download';
import { friendlyError, meshCost, progressMessage, type MeshCost } from './progress';
import { WHEEL_VERSION } from './wheel';
import {
  describeParticle, fieldFor, fieldSymbol, fileStem, format, geometryError, inputError, maxOf, minOf,
  nearestIndex, peakIndex, polarizationLabel, sameSolve, spectrumCsv, spectrumFor, summarizeWarnings,
  toSolveParams, type Inputs, type Material, type MeshData, type Polarization, type Shape, type SpectrumPoint,
} from './model';

/** Cross-sections span many decades: keep three digits for the small ones. */
const area = (v: number) => (Math.abs(v) < 100 ? format(Number(v.toPrecision(3))) : Math.round(v).toLocaleString('en-US'));

/** One solve: its inputs, its mesh and the wavelengths it has given so far. */
interface Run {
  inputs: Inputs;
  mesh: MeshData;
  points: SpectrumPoint[];
}

type Status = 'loading' | 'ready' | 'solving' | 'failed';

export async function initBEMSolver() {
  const bridge = new PyodideBridge();

  // --- DOM references ---
  const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const controls = el('bem-controls');
  const progressFill = el('progress-fill');
  const progressText = el('progress-text');
  const inputErrorText = el('input-error');
  const meshInfo = el('mesh-info');
  const statusText = el('status-text');
  const solveBtn = el<HTMLButtonElement>('solve-btn');
  const cancelBtn = el<HTMLButtonElement>('cancel-btn');
  const polarizationSelect = el<HTMLSelectElement>('polarization-select');
  const colorbar = el<HTMLCanvasElement>('colorbar');
  const chart = el<HTMLCanvasElement>('spectrum-canvas');
  const wavelengthSlider = el<HTMLInputElement>('wavelength-slider');
  const caption = el('viewport-caption');
  const viewport = new BEMViewport(el('viewport-container'));

  // --- State. The form itself holds the inputs. ---
  let status: Status = 'loading';
  let cost: MeshCost | null = null;
  let preview: { mesh: MeshData; inputs: Inputs } | null = null;
  let run: Run | null = null;
  /** Wavelength the user chose; null follows the extinction peak of the polarization shown. */
  let chosen: number | null = null;
  /** The viewport shows the particle of the form instead of the map of the last solve. */
  let showPreview = true;

  const number = (id: string) => {
    const { value } = el<HTMLInputElement>(id);
    return value.trim() === '' ? NaN : Number(value);
  };

  function readInputs(): Inputs {
    return {
      shape: el<HTMLSelectElement>('shape-select').value as Shape,
      radius: number('radius-input'),
      length: number('length-input'),
      subdivisions: Number(el<HTMLSelectElement>('subdivisions-input').value),
      material: el<HTMLSelectElement>('material-select').value as Material,
      epsMedium: number('eps-medium-input'),
      wlMin: number('wl-min-input'),
      wlMax: number('wl-max-input'),
      points: number('wl-npoints-input'),
    };
  }

  const polarization = () => polarizationSelect.value as Polarization;

  // --- Status, progress and buttons ---
  function setStatus(next: Status, progress: number, message: string) {
    status = next;
    const pct = Math.round(progress * 100);
    progressFill.style.width = `${pct}%`;
    const bar = progressFill.parentElement!;
    bar.setAttribute('aria-valuenow', String(pct));
    bar.setAttribute('aria-valuetext', message || 'Ready');
    progressText.textContent = message;
    statusText.textContent = message || 'Ready';
    statusText.dataset.failed = String(next === 'failed');
    updateControls();
  }

  function updateControls() {
    const solving = status === 'solving';
    // What is being solved must not change under the reader's eyes.
    controls.querySelectorAll<HTMLInputElement | HTMLSelectElement | HTMLButtonElement>('input, select, button')
      .forEach(c => { if (c !== cancelBtn && c !== polarizationSelect && !c.hasAttribute('data-copy-link')) c.disabled = solving; });
    const error = inputError(readInputs());
    inputErrorText.textContent = error ?? '';
    inputErrorText.hidden = !error;
    solveBtn.disabled = status === 'loading' || solving || error !== null || cost?.verdict === 'too-large';
    solveBtn.textContent = cost?.verdict === 'slow' ? 'Solve anyway' : 'Solve';
    cancelBtn.hidden = !solving;
  }

  // --- Mesh size: always the faces of the mesh that was built, never a nominal count ---
  function showMeshCost() {
    cost = preview ? meshCost(preview.mesh.nFaces, number('wl-npoints-input')) : null;
    meshInfo.textContent = cost?.message ?? '';
    meshInfo.dataset.verdict = cost?.verdict ?? '';
    updateControls();
  }

  // --- Everything that depends on the solve, the wavelength or the polarization ---
  function render() {
    const pol = polarization();
    const inputs = readInputs();
    const longitudinal = inputs.shape === 'rod';
    polarizationSelect.options[0].text = longitudinal ? 'x: longitudinal' : 'x';
    polarizationSelect.options[1].text = longitudinal ? 'y: transverse' : 'y';
    el('length-param').hidden = !longitudinal;
    viewport.setPolarization(pol);

    const solved = run !== null && run.points.length > 0;
    el('stale-note').hidden = !(solved && status !== 'solving' && !sameSolve(run!.inputs, inputs));
    for (const id of ['save-png-btn', 'save-csv-btn']) el<HTMLButtonElement>(id).disabled = !solved || status === 'solving';
    el<HTMLButtonElement>('save-map-btn').disabled = !solved || showPreview;

    if (!run || !solved) {
      drawSpectrum(chart, null);
      el('wavelength-row').hidden = true;
      el('summary-table').innerHTML = '<p class="text-muted">Run a solve to see results.</p>';
      el('warnings').replaceChildren();
      showParticle();
      return;
    }

    const spectrum = spectrumFor(run.points, pol);
    const peak = peakIndex(spectrum.extinction);
    const selected = chosen === null ? peak : nearestIndex(spectrum.wavelengths, chosen);
    const finished = status !== 'solving';
    const title = `${describeParticle(run.inputs)}, ε = ${run.inputs.epsMedium}. ${polarizationLabel(pol, run.inputs.shape)}`;
    drawSpectrum(chart, {
      spectrum,
      range: [run.inputs.wlMin, run.inputs.wlMax],
      title,
      peak,
      selected,
    });

    el('wavelength-row').hidden = false;
    wavelengthSlider.max = String(run.points.length - 1);
    wavelengthSlider.value = String(selected);
    const lam = `${format(spectrum.wavelengths[selected])} nm`;
    wavelengthSlider.setAttribute('aria-valuetext', lam);
    el('wavelength-output').textContent = lam;
    el<HTMLButtonElement>('peak-btn').disabled = selected === peak;

    // Map
    const field = fieldFor(run.points[selected], pol);
    if (showPreview) {
      showParticle();
    } else {
      viewport.setMesh(run.mesh, run.inputs.material);
      viewport.setFaceColors(field);
      colorbar.hidden = false;
      drawColorbar(colorbar, minOf(field), maxOf(field), fieldSymbol(pol));
      caption.textContent = `${fieldSymbol(pol)} on the surface at ${lam}. ${polarizationLabel(pol, run.inputs.shape)}`;
    }

    // Summary
    const row = (name: string, value: string) => `<tr><th scope="row">${name}</th><td>${value}</td></tr>`;
    el('summary-table').innerHTML = `
      <p class="summary-run">${describeParticle(run.inputs)}<br>${polarizationLabel(pol, run.inputs.shape)}</p>
      <table class="data-table">
        ${row('Max sampled C<sub>ext</sub> at', `${format(spectrum.wavelengths[peak])} nm`)}
        ${row('Selected &lambda;', `<strong>${lam}</strong>`)}
        ${row('C<sub>ext</sub>', `${area(spectrum.extinction[selected])} nm²`)}
        ${row('C<sub>sca</sub>', `${area(spectrum.scattering[selected])} nm²`)}
        ${row('C<sub>abs</sub>', `${area(spectrum.absorption[selected])} nm²`)}
        ${row(`Max ${fieldSymbol(pol)}`, `<strong>${format(maxOf(field))}</strong>`)}
        ${row('Mesh', `${run.mesh.nFaces} faces`)}
      </table>
      <p class="summary-note">${pol === 'mean'
        ? 'Cross-sections are the mean of x and y; the map is the RMS of the two fields.'
        : 'Cross-sections and field at the selected wavelength.'}</p>`;

    // Warnings
    const warnings = summarizeWarnings(run.points);
    const last = run.points.length - 1;
    if (finished && last > 0 && (peak === 0 || peak === last)) {
      warnings.unshift('The largest extinction is at the edge of the range, so the real peak may be outside it.');
    }
    if (finished && run.points.length < run.inputs.points) {
      warnings.unshift(`Stopped after ${run.points.length} of ${run.inputs.points} wavelengths: the spectrum is incomplete.`);
    }
    el('warnings').replaceChildren(...warnings.map((text) => {
      const p = document.createElement('p');
      p.textContent = text;
      return p;
    }));
  }

  function showParticle() {
    colorbar.hidden = true;
    if (!preview) {   // being built, or the form has no valid particle
      viewport.clearField();
      caption.textContent = '';
      return;
    }
    viewport.setMesh(preview.mesh, readInputs().material);
    caption.textContent = `${describeParticle({ ...preview.inputs, material: readInputs().material })}, ${preview.mesh.nFaces} faces`;
  }

  // --- Mesh preview ---
  let previewTimer: ReturnType<typeof setTimeout> | undefined;
  let latestPreview = 0;

  /** Build the mesh of the form. Returns false if a newer request replaced this one. */
  async function buildPreview(inputs: Inputs): Promise<boolean> {
    clearTimeout(previewTimer);
    const ticket = ++latestPreview;
    const mesh = await bridge.generateMesh(toSolveParams({ ...inputs, wlMin: 0, wlMax: 1, points: 2 }));
    if (ticket !== latestPreview) return false;
    preview = { mesh, inputs };
    showMeshCost();
    return true;
  }

  function schedulePreview() {
    clearTimeout(previewTimer);
    latestPreview++;   // a mesh still on its way belongs to the previous geometry
    preview = null;
    showMeshCost();
    if (geometryError(readInputs())) return;
    meshInfo.textContent = 'Updating the mesh...';
    previewTimer = setTimeout(async () => {
      if (status !== 'ready' && status !== 'failed') return;   // done once the solver is ready
      try {
        if (await buildPreview(readInputs())) render();
      } catch (err: any) {
        if (!(err instanceof CancelledError)) meshInfo.textContent = friendlyError(err.message);
      }
    }, 300);
  }

  // --- Form ---
  const GEOMETRY = ['shape-select', 'radius-input', 'length-input', 'subdivisions-input'];
  const onEdit = (e: Event) => {
    const { id } = e.target as HTMLElement;
    if (id === 'polarization-select') {
      render();
      return;
    }
    // Back to the values of the last solve: its map is valid again.
    showPreview = !(run && run.points.length && sameSolve(run.inputs, readInputs()));
    if (GEOMETRY.includes(id)) schedulePreview();
    else showMeshCost();
    render();
  };
  for (const input of controls.querySelectorAll('input')) input.addEventListener('input', onEdit);
  for (const select of controls.querySelectorAll('select')) select.addEventListener('change', onEdit);

  document.querySelectorAll<HTMLElement>('.preset-btn[data-eps]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const input = el<HTMLInputElement>('eps-medium-input');
      input.value = btn.dataset.eps!;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
  });

  // --- Wavelength shown: only sampled points, already computed for both polarizations ---
  function selectWavelength(wavelength: number | null) {
    if (!run?.points.length) return;
    chosen = wavelength;
    showPreview = false;
    render();
  }
  chart.addEventListener('click', (ev) => {
    if (!run) return;
    const lam = wavelengthAt(chart, ev.clientX, [run.inputs.wlMin, run.inputs.wlMax]);
    if (lam !== null) selectWavelength(lam);
  });
  wavelengthSlider.addEventListener('input', () => {
    if (run) selectWavelength(run.points[Number(wavelengthSlider.value)].wavelength);
  });
  el('peak-btn').addEventListener('click', () => selectWavelength(null));

  // --- Viewport ---
  el('wireframe-btn').addEventListener('click', (e) => {
    (e.currentTarget as HTMLElement).setAttribute('aria-pressed', String(viewport.toggleWireframe()));
  });
  el('reset-view-btn').addEventListener('click', () => viewport.resetView());
  onThemeChange(render);
  let chartWidth = 0;
  new ResizeObserver(() => {
    if (chart.clientWidth !== chartWidth) {
      chartWidth = chart.clientWidth;
      requestAnimationFrame(() => render());
    }
  }).observe(chart);

  // --- Exports: what is on screen, with its particle, polarization and wavelength ---
  const savePng = (canvas: HTMLCanvasElement, name: string) =>
    canvas.toBlob(blob => { if (blob) downloadBlob(blob, name); }, 'image/png');

  el('save-png-btn').addEventListener('click', () => {
    if (run) savePng(chart, `${fileStem(run.inputs, polarization())}-spectrum.png`);
  });
  el('save-csv-btn').addEventListener('click', () => {
    if (!run) return;
    const csv = spectrumCsv(run.points, run.inputs, run.mesh.nFaces, WHEEL_VERSION);
    downloadBlob(new Blob([csv], { type: 'text/csv;charset=utf-8' }), `${fileStem(run.inputs)}-spectrum.csv`);
  });
  el('save-map-btn').addEventListener('click', () => {
    if (!run) return;
    const view = viewport.snapshot();
    const scale = view.width / view.clientWidth;
    const out = document.createElement('canvas');
    const strip = 52 * scale;
    out.width = view.width;
    out.height = view.height + strip;
    const ctx = out.getContext('2d')!;
    const theme = chartTheme();
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(view, 0, strip);
    ctx.drawImage(colorbar, 16 * scale, out.height - (colorbar.clientHeight + 16) * scale,
      colorbar.clientWidth * scale, colorbar.clientHeight * scale);
    ctx.fillStyle = theme.text;
    ctx.font = `600 ${13 * scale}px Inter, system-ui, sans-serif`;
    ctx.fillText(`${describeParticle(run.inputs)}, ε = ${run.inputs.epsMedium}`, 12 * scale, 20 * scale, out.width - 24 * scale);
    ctx.font = `${12 * scale}px Inter, system-ui, sans-serif`;
    ctx.fillText(caption.textContent ?? '', 12 * scale, 40 * scale, out.width - 24 * scale);
    savePng(out, `${fileStem(run.inputs, polarization())}-field-${wavelengthSlider.getAttribute('aria-valuetext')!.replace(' ', '')}.png`);
  });

  // --- Solve ---
  // What the button read when clicked is what the user agreed to.
  solveBtn.addEventListener('click', () => solve(cost?.verdict === 'slow'));

  async function solve(confirmed: boolean) {
    const inputs = readInputs();
    if (inputError(inputs)) return;
    setStatus('solving', 0, 'Building the mesh...');
    try {
      // Build this very mesh first: the preview may still show the previous geometry.
      await buildPreview(inputs);
      // A heavy mesh needs a second click, on a button that now reads "Solve anyway".
      if (cost?.verdict === 'too-large' || (cost?.verdict === 'slow' && !confirmed)) {
        setStatus('ready', 0, 'Not started: see the mesh size.');
        render();
        return;
      }
      const current: Run = { inputs, mesh: preview!.mesh, points: [] };
      run = current;
      chosen = null;
      showPreview = false;
      setStatus('solving', 0, `Wavelength 0/${inputs.points}, estimating the time left...`);
      render();
      const t0 = performance.now();
      const elapsed = () => (performance.now() - t0) / 1000;
      await bridge.solveSpectrum(toSolveParams(inputs), (point) => {
        current.points.push(point);
        const done = current.points.length;
        setStatus('solving', done / inputs.points, progressMessage(done, inputs.points, point.wavelength, elapsed()));
        render();
      });
      setStatus('ready', 1, `${current.points.length} wavelengths, ${current.mesh.nFaces} faces, solved in ${elapsed().toFixed(1)} s`);
    } catch (err: any) {
      if (err instanceof CancelledError) return;   // the Stop button reports it
      setStatus('failed', 0, `Error: ${friendlyError(err.message)}`);
    }
    render();
  }

  // --- Load the solver, at first and after a stop ---
  async function start(readyMessage: string) {
    try {
      await bridge.init((stage, pct) => setStatus('loading', pct, stage));
      if (!preview && !geometryError(readInputs())) await buildPreview(readInputs());
      setStatus('ready', readyMessage ? 0 : 1, readyMessage);
      if (!preview) schedulePreview();   // the geometry changed while loading
    } catch (err: any) {
      setStatus('failed', 0, `The solver could not be loaded: ${friendlyError(err.message)}`);
      solveBtn.disabled = true;
    }
    render();
  }

  // The worker cannot be interrupted, only replaced. The wavelengths already solved are kept.
  cancelBtn.addEventListener('click', () => {
    bridge.terminate();
    setStatus('loading', 0, 'Restarting the solver...');
    render();
    start('Stopped.');
  });

  render();
  await start('');
}
