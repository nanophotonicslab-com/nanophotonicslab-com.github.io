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

/**
 * Rough time per wavelength: a power law through 0.34, 1.2, 3.5, 5.0 and 16.5 s for 80, 176, 320, 408
 * and 736 faces, measured in WebKit on an Apple M4 Pro with earlier wheels; 0.1.3 took 0.36 and 1.4 s for the first two. Only for the figure shown before a solve.
 */
export function secondsPerWavelength(faces: number): number {
  return 1.3 * (faces / 176) ** 1.8;
}

/** Above this the solve still fits, but takes long: the practical limit stated on the page. */
const SLOW_FACES = 1000;
/** Pyodide is 32-bit: 4 GiB of address space in all, part of it taken by Python and its packages. */
const MAX_MATRICES_BYTES = 3 * 2 ** 30;

export interface MeshCost {
  /** 'too-large' cannot run in the browser at all; 'slow' can, after the user confirms. */
  verdict: 'ok' | 'slow' | 'too-large';
  message: string;
}

/** Cost of a sweep over `points` wavelengths on a closed triangular mesh, from its real face count. */
export function meshCost(faces: number, points: number): MeshCost {
  const unknowns = 3 * faces;                   // two currents on each of the 3F/2 edges
  // Held at once while assembling, in dense complex128: the system matrix, plus six blocks a
  // quarter of its size (four operators and two sums).
  const bytes = 2.5 * 16 * unknowns * unknowns;
  const size = `Mesh: ${faces} faces, ${unknowns} unknowns`;
  if (bytes >= MAX_MATRICES_BYTES) {
    return {
      verdict: 'too-large',
      message: `${size}. Its matrices need ${(bytes / 2 ** 30).toFixed(1)} GiB, more than the browser can give `
        + 'the solver. Choose a lower mesh density or a shorter rod.',
    };
  }
  const time = Number.isFinite(points) && points > 0
    ? ` Roughly ${formatDuration(secondsPerWavelength(faces) * points)} for ${points} wavelengths on an Apple M4 Pro.`
    : '';
  return faces > SLOW_FACES
    ? { verdict: 'slow', message: `${size}. This is a heavy mesh for the browser.${time}` }
    : { verdict: 'ok', message: `${size}.${time}` };
}

/** Python sends the whole traceback; the reader needs its last line, or what to do about it. */
export function friendlyError(message: string): string {
  if (/MemoryError|array is too big|out of memory|Cannot enlarge memory|allocation failed/i.test(message)) {
    return 'The browser ran out of memory. Reload the page and choose a lower mesh density.';
  }
  return message.trim().split('\n').pop()!.trim();
}
