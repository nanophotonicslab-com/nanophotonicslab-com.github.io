import { afterEach, describe, expect, it, vi } from 'vitest';
import { formatDuration, friendlyError, meshCost, progressMessage, secondsPerWavelength } from './progress';
import { CancelledError, PyodideBridge } from './pyodide-bridge';
import type { SolveParams, SpectrumPoint } from './model';

describe('progress of a BEM solve', () => {
  it('counts the points and extrapolates the mean time per wavelength', () => {
    expect(progressMessage(5, 20, 484.2, 20)).toBe('Wavelength 5/20 (484 nm), about 1 min left');
    expect(progressMessage(1, 20, 400, 0.5)).toBe('Wavelength 1/20 (400 nm), about 10 s left');
  });
  it('gives no estimate once the last point is in', () => {
    expect(progressMessage(20, 20, 800, 80)).toBe('Wavelength 20/20 (800 nm)');
  });
  it.each([[0.2, '1 s'], [42.4, '42 s'], [59.9, '60 s'], [90, '2 min'], [3600, '1 h 0 min'], [5400, '1 h 30 min']])(
    '%f s reads %s', (s, text) => expect(formatDuration(s)).toBe(text));
});

describe('mesh size', () => {
  it('states the faces the mesh has and the rough time of the sweep', () => {
    expect(meshCost(80, 20)).toEqual({
      verdict: 'ok', message: 'Mesh: 80 faces, 240 unknowns. Roughly 6 s for 20 wavelengths on an Apple M4 Pro.',
    });
    expect(meshCost(80, NaN).message).toBe('Mesh: 80 faces, 240 unknowns.');
  });
  it.each([[80, 0.34], [176, 1.2], [320, 3.5], [408, 5.0], [736, 16.5]])(
    'the time for %i faces is within 20%% of the measured %f s', (faces, measured) => {
      expect(Math.abs(secondsPerWavelength(faces) / measured - 1)).toBeLessThan(0.2);
    });
  it('asks before a mesh above the practical limit', () => {
    expect(meshCost(1000, 20).verdict).toBe('ok');
    expect(meshCost(1280, 20).verdict).toBe('slow');
  });
  it('refuses matrices that Pyodide cannot hold', () => {
    expect(meshCost(2990, 20).verdict).toBe('slow');
    const cost = meshCost(2992, 20);
    expect(cost.verdict).toBe('too-large');
    expect(cost.message).toContain('2992 faces, 8976 unknowns');
    expect(cost.message).toContain('3.0 GiB');
  });
});

describe('solver errors', () => {
  it('keeps the last line of a Python traceback', () => {
    expect(friendlyError('Traceback (most recent call last):\n  File "x", line 1\nValueError: bad mesh\n')).toBe('ValueError: bad mesh');
  });
  it('says what to do when memory runs out', () => {
    expect(friendlyError('Traceback\nnumpy._core._exceptions._ArrayMemoryError: Unable to allocate 2 GiB')).toContain('lower mesh density');
  });
});

describe('bridge to the worker', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('gives each reply to the request it answers', async () => {
    const sent: { type: string }[] = [];
    let worker!: { onmessage: (e: { data: unknown }) => void };
    vi.stubGlobal('Worker', class {
      onmessage = () => {};
      constructor() { worker = this as typeof worker; }
      postMessage(m: { type: string }) { sent.push(m); }
      terminate() {}
    });
    const bridge = new PyodideBridge();
    const ready = bridge.init(() => {});
    worker.onmessage({ data: { type: 'init-done' } });
    await ready;

    // the geometry changes twice before the worker, which is serial, answers the first time
    const first = bridge.generateMesh({} as SolveParams);
    const second = bridge.generateMesh({} as SolveParams);
    const points: SpectrumPoint[] = [];
    const sweep = bridge.solveSpectrum({} as SolveParams, p => points.push(p));
    const failed = bridge.generateMesh({} as SolveParams);
    worker.onmessage({ data: { type: 'mesh-result', mesh: { nFaces: 80 } } });
    worker.onmessage({ data: { type: 'mesh-result', mesh: { nFaces: 4096 } } });
    worker.onmessage({ data: { type: 'solve-point', point: { wavelength: 500 } } });
    worker.onmessage({ data: { type: 'solve-done' } });
    worker.onmessage({ data: { type: 'solve-error', error: 'boom' } });
    expect((await first).nFaces).toBe(80);
    expect((await second).nFaces).toBe(4096);
    await sweep;
    expect(points.map(p => p.wavelength)).toEqual([500]);
    await expect(failed).rejects.toThrow('boom');
    expect(sent.map(m => m.type)).toEqual(['init', 'generate-mesh', 'generate-mesh', 'solve-spectrum', 'generate-mesh']);

    const stopped = bridge.solveSpectrum({} as SolveParams, () => {});
    bridge.terminate();
    await expect(stopped).rejects.toBeInstanceOf(CancelledError);
  });
});
