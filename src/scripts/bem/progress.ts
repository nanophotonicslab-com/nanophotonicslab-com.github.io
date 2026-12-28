/** What the BEM page tells the user before and during a solve. No DOM here, so it can be tested. */

/** "Wavelength 3/20 (442 nm), about 1 min left" */
export function progressMessage(done: number, total: number, wavelength: number, elapsedS: number): string {
  // Every wavelength solves a system of the same size, so the mean so far is the estimate.
  const left = done < total ? `, about ${formatDuration(elapsedS / done * (total - done))} left` : '';
  return `Wavelength ${done}/${total} (${wavelength.toFixed(0)} nm)${left}`;
}

export function formatDuration(seconds: number): string {
  if (seconds < 1) return '1 s';
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const min = Math.round(seconds / 60);
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`;
}

/** Above this the solve still fits, but takes long: the practical limit stated on the page. */
const SLOW_FACES = 1000;
/** Pyodide is 32-bit: no single array can reach 2 GiB. */
const MAX_ARRAY_BYTES = 2 ** 31;

export interface MeshCost {
  /** 'too-large' cannot run in the browser at all; 'slow' can, after the user confirms. */
  verdict: 'ok' | 'slow' | 'too-large';
  message: string;
}

/** Cost of a closed triangular mesh, from its real face count. */
export function meshCost(faces: number): MeshCost {
  const unknowns = 3 * faces;               // two currents on each of the 3F/2 edges
  const bytes = 16 * unknowns * unknowns;   // one dense complex128 matrix
  const size = `Mesh: ${faces} faces, ${unknowns} unknowns`;
  if (bytes >= MAX_ARRAY_BYTES) {
    return {
      verdict: 'too-large',
      message: `${size}. Its system matrix needs ${(bytes / 2 ** 30).toFixed(1)} GiB and the browser allows `
        + 'less than 2 GiB, so this mesh cannot be solved here.',
    };
  }
  if (faces > SLOW_FACES) {
    return { verdict: 'slow', message: `${size}. This is a heavy mesh for the browser and may take many minutes per wavelength.` };
  }
  return { verdict: 'ok', message: `${size}.` };
}
