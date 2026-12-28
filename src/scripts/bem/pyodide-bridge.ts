/** Promise-based bridge to the Pyodide Web Worker. */

import type { SpectrumData, MeshData } from './state';

export interface SolveParams {
  shape: string;
  radius: number;
  aspectRatio: number;
  subdivisions: number;
  material: string;
  epsRe: number;
  epsIm: number;
  epsMedium: number;
  wavelengths: number[];
}

export interface SolveResult {
  spectra: SpectrumData;
  mesh: MeshData;
}

type InitProgressFn = (stage: string, pct: number) => void;
type SolveProgressFn = (index: number, total: number, wavelength: number, ext: number, sca: number, abs: number) => void;

export class PyodideBridge {
  private worker: Worker | null = null;
  private onInitProgress: InitProgressFn = () => {};
  private onSolveProgress: SolveProgressFn = () => {};
  /** The worker is serial and answers every request exactly once, so replies match in order. */
  private pending: { resolve: (value: any) => void; reject: (reason: Error) => void }[] = [];

  private request<T>(message: object): Promise<T> {
    if (!this.worker) throw new Error('Worker not initialized');
    return new Promise<T>((resolve, reject) => {
      this.pending.push({ resolve, reject });
      this.worker!.postMessage(message);
    });
  }

  async init(onProgress: InitProgressFn): Promise<void> {
    this.onInitProgress = onProgress;

    // Create worker from the bundled script
    this.worker = new Worker(
      new URL('./pyodide-worker.ts', import.meta.url),
      { type: 'classic' }
    );

    this.worker.onmessage = (e: MessageEvent) => this.handleMessage(e.data);

    return this.request<void>({ type: 'init' });
  }

  async solveSpectrum(params: SolveParams, onProgress: SolveProgressFn): Promise<SolveResult> {
    this.onSolveProgress = onProgress;
    return this.request<SolveResult>({ type: 'solve-spectrum', params });
  }

  async generateMesh(params: SolveParams): Promise<MeshData> {
    return this.request<MeshData>({ type: 'generate-mesh', params });
  }

  async surfaceFields(wavelength: number): Promise<Float64Array> {
    return this.request<Float64Array>({ type: 'surface-fields', wavelength });
  }

  terminate(): void {
    this.worker?.terminate();
    this.worker = null;
    this.pending = [];
  }

  private handleMessage(msg: any): void {
    switch (msg.type) {
      case 'init-progress':
        this.onInitProgress(msg.stage, msg.pct);
        break;
      case 'init-done':
        this.pending.shift()?.resolve(undefined);
        break;
      case 'init-error':
        this.pending.shift()?.reject(new Error(msg.error));
        break;
      case 'solve-progress':
        this.onSolveProgress(msg.index, msg.total, msg.wavelength, msg.ext, msg.sca, msg.abs);
        break;
      case 'mesh-result':
        this.pending.shift()?.resolve(msg.mesh);
        break;
      case 'solve-result':
        this.pending.shift()?.resolve(msg);
        break;
      case 'surface-fields-result':
        this.pending.shift()?.resolve(msg.enhancement);
        break;
      case 'solve-error':
        this.pending.shift()?.reject(new Error(msg.error));
        break;
    }
  }
}
