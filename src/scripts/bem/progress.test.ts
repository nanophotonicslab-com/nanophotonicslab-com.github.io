import { afterEach, describe, expect, it, vi } from 'vitest';
import { formatDuration, meshCost, progressMessage } from './progress';
import { PyodideBridge, type SolveParams } from './pyodide-bridge';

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
  it('states the faces the mesh has', () => {
    expect(meshCost(80)).toEqual({ verdict: 'ok', message: 'Mesh: 80 faces, 240 unknowns.' });
    expect(meshCost(320).verdict).toBe('ok');
  });
  it('asks before a mesh above the practical limit', () => {
    expect(meshCost(1000).verdict).toBe('ok');
    expect(meshCost(1280).verdict).toBe('slow');
  });
  // 4096 faces is what rod_mesh() of the 0.1.0 wheel returns at every density of the page
  it('refuses a matrix that Pyodide cannot allocate', () => {
    const cost = meshCost(4096);
    expect(cost.verdict).toBe('too-large');
    expect(cost.message).toContain('4096 faces, 12288 unknowns');
    expect(cost.message).toContain('2.3 GiB');
    expect(meshCost(3860).verdict).toBe('slow');
    expect(meshCost(3862).verdict).toBe('too-large');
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
    const failed = bridge.surfaceFields(500);
    worker.onmessage({ data: { type: 'mesh-result', mesh: { nFaces: 80 } } });
    worker.onmessage({ data: { type: 'mesh-result', mesh: { nFaces: 4096 } } });
    worker.onmessage({ data: { type: 'solve-error', error: 'boom' } });
    expect((await first).nFaces).toBe(80);
    expect((await second).nFaces).toBe(4096);
    await expect(failed).rejects.toThrow('boom');
    expect(sent.map(m => m.type)).toEqual(['init', 'generate-mesh', 'generate-mesh', 'surface-fields']);
  });
});
