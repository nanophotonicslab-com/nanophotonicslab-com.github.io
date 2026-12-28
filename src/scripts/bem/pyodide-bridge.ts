/** Promise-based bridge to the Pyodide Web Worker. */

import type { MeshData, SolveParams, SpectrumPoint } from './model';

type InitProgressFn = (stage: string, pct: number) => void;
type PointFn = (point: SpectrumPoint) => void;

/** Why a request that was waiting for the worker was dropped. */
export class CancelledError extends Error {
  constructor() { super('Cancelled'); }
}

export class PyodideBridge {
  private worker: Worker | null = null;
  private onInitProgress: InitProgressFn = () => {};
  private onPoint: PointFn = () => {};
  /** The worker is serial and answers every request exactly once, so replies match in order. */
  private pending: { resolve: (value: any) => void; reject: (reason: Error) => void }[] = [];

  private request<T>(message: object): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (!this.worker) throw new Error('The solver is not running. Reload the page.');
      this.pending.push({ resolve, reject });
      this.worker.postMessage(message);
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
    // The worker died, for instance for lack of memory: nothing pending will be answered.
    this.worker.onerror = (e: ErrorEvent) => this.stop(new Error(e.message || 'The solver stopped unexpectedly. Reload the page.'));

    return this.request<void>({ type: 'init' });
  }

  /** Resolves when every wavelength has been reported through `onPoint`. */
  async solveSpectrum(params: SolveParams, onPoint: PointFn): Promise<void> {
    this.onPoint = onPoint;
    return this.request<void>({ type: 'solve-spectrum', params });
  }

  async generateMesh(params: SolveParams): Promise<MeshData> {
    return this.request<MeshData>({ type: 'generate-mesh', params });
  }

  /** Stop the worker at once; whatever was waiting for it is rejected with CancelledError. */
  terminate(): void {
    this.stop(new CancelledError());
  }

  private stop(reason: Error): void {
    this.worker?.terminate();
    this.worker = null;
    const dropped = this.pending;
    this.pending = [];
    dropped.forEach(p => p.reject(reason));
  }

  private handleMessage(msg: any): void {
    switch (msg.type) {
      case 'init-progress':
        this.onInitProgress(msg.stage, msg.pct);
        break;
      case 'solve-point':
        this.onPoint(msg.point);
        break;
      case 'init-done':
      case 'solve-done':
        this.pending.shift()?.resolve(undefined);
        break;
      case 'mesh-result':
        this.pending.shift()?.resolve(msg.mesh);
        break;
      case 'init-error':
      case 'solve-error':
        this.pending.shift()?.reject(new Error(msg.error));
        break;
    }
  }
}
