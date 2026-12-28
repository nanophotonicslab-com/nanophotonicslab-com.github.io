/** Inputs, results and exports of the BEM page. No DOM here, so it can be tested. */

export type Shape = 'sphere' | 'rod';
export type Material = 'au' | 'ag';
/** Incident polarization. The wave travels along z and the axis of the rod is x. */
export type Polarization = 'x' | 'y' | 'mean';

export interface Inputs {
  shape: Shape;
  radius: number;       // nm
  length: number;       // nm, tip to tip; ignored for a sphere
  subdivisions: number;
  material: Material;
  epsMedium: number;
  wlMin: number;        // nm
  wlMax: number;        // nm
  points: number;
}

export interface SolveParams {
  shape: Shape;
  radius: number;
  aspectRatio: number;
  subdivisions: number;
  material: Material;
  epsMedium: number;
  wavelengths: number[];
}

export interface MeshData {
  vertices: Float64Array;
  faces: Int32Array;
  nFaces: number;
  nVertices: number;
}

export interface SolverWarning { kind: string; text: string }

/** Everything one solve gives at one wavelength. Pairs are [x, y] polarization. */
export interface SpectrumPoint {
  wavelength: number;
  extinction: [number, number];   // nm²
  scattering: [number, number];   // nm²
  field: [Float64Array, Float64Array];   // |E|/|E₀| at the centre of every face
  warnings: SolverWarning[];
}

export interface Spectrum {
  wavelengths: number[];
  extinction: number[];
  scattering: number[];
  absorption: number[];
}

export const LIMITS = {
  radius: [5, 100],
  length: [10, 500],
  epsMedium: [1, 10],
  wavelength: [300, 1200],   // nm, inside the Johnson & Christy tables (188–1937 nm)
  points: [2, 101],
} as const;

const outside = (v: number, [lo, hi]: readonly [number, number]) => !(v >= lo && v <= hi);

/** What is wrong with the particle alone, or null: this is what the mesh preview needs. */
export function geometryError(p: Inputs): string | null {
  if (outside(p.radius, LIMITS.radius)) return `Radius must be between ${LIMITS.radius.join(' and ')} nm.`;
  if (p.shape === 'rod') {
    if (outside(p.length, LIMITS.length)) return `Length must be between ${LIMITS.length.join(' and ')} nm.`;
    if (p.length < 2 * p.radius) {
      return `Length is measured tip to tip, so it must be at least the diameter (${format(2 * p.radius)} nm).`;
    }
  }
  return null;
}

/** The first thing that prevents a solve, or null. An empty field reads as NaN and is caught too. */
export function inputError(p: Inputs): string | null {
  const geometry = geometryError(p);
  if (geometry) return geometry;
  if (outside(p.epsMedium, LIMITS.epsMedium)) return `Medium permittivity must be between ${LIMITS.epsMedium.join(' and ')}.`;
  if (outside(p.wlMin, LIMITS.wavelength) || outside(p.wlMax, LIMITS.wavelength)) {
    return `Wavelengths must be between ${LIMITS.wavelength.join(' and ')} nm.`;
  }
  if (p.wlMin >= p.wlMax) return 'The first wavelength must be shorter than the last one.';
  if (outside(p.points, LIMITS.points) || !Number.isInteger(p.points)) {
    return `Points must be a whole number between ${LIMITS.points.join(' and ')}.`;
  }
  return null;
}

export function toSolveParams(p: Inputs): SolveParams {
  const step = (p.wlMax - p.wlMin) / (p.points - 1);
  return {
    shape: p.shape,
    radius: p.radius,
    aspectRatio: p.shape === 'rod' ? p.length / (2 * p.radius) : 1,
    subdivisions: p.subdivisions,
    material: p.material,
    epsMedium: p.epsMedium,
    wavelengths: Array.from({ length: p.points }, (_, i) => p.wlMin + i * step),
  };
}

/** Same particle, medium and wavelengths: the length of a sphere does not count. */
export function sameSolve(a: Inputs, b: Inputs): boolean {
  return JSON.stringify(toSolveParams(a)) === JSON.stringify(toSolveParams(b));
}

/** "Au nanorod, 80 × 40 nm" */
export function describeParticle(p: Inputs): string {
  const metal = p.material === 'au' ? 'Au' : 'Ag';
  return p.shape === 'sphere'
    ? `${metal} sphere, radius ${format(p.radius)} nm`
    : `${metal} nanorod, ${format(p.length)} × ${format(2 * p.radius)} nm`;
}

export function polarizationLabel(pol: Polarization, shape: Shape): string {
  if (pol === 'mean') return 'Unpolarized (x/y average)';
  if (shape === 'sphere') return `${pol} polarization`;
  return pol === 'x' ? 'x polarization (longitudinal)' : 'y polarization (transverse)';
}

/** Cross-sections add incoherently, so unpolarized light gives their mean. */
const pick = ([x, y]: [number, number], pol: Polarization) =>
  pol === 'x' ? x : pol === 'y' ? y : (x + y) / 2;

export function spectrumFor(points: SpectrumPoint[], pol: Polarization): Spectrum {
  const extinction = points.map(p => pick(p.extinction, pol));
  const scattering = points.map(p => pick(p.scattering, pol));
  return {
    wavelengths: points.map(p => p.wavelength),
    extinction,
    scattering,
    absorption: extinction.map((e, i) => e - scattering[i]),
  };
}

/** Intensities add incoherently, so the unpolarized map is the RMS of the two amplitudes. */
export function fieldFor({ field: [x, y] }: SpectrumPoint, pol: Polarization): Float64Array {
  if (pol === 'x') return x;
  if (pol === 'y') return y;
  return x.map((v, i) => Math.sqrt((v * v + y[i] * y[i]) / 2));
}

export function fieldSymbol(pol: Polarization): string {
  return pol === 'mean' ? 'RMS |E|/|E₀|' : '|E|/|E₀|';
}

/** Index of the largest value; -1 for an empty list. */
export function peakIndex(values: number[]): number {
  return values.reduce((best, v, i) => (best < 0 || v > values[best] ? i : best), -1);
}

/** Index of the sampled wavelength closest to `wavelength`. */
export function nearestIndex(wavelengths: number[], wavelength: number): number {
  return peakIndex(wavelengths.map(w => -Math.abs(w - wavelength)));
}

/** One line per kind of warning, with the wavelengths it affects. */
export function summarizeWarnings(points: SpectrumPoint[]): string[] {
  const byKind = new Map<string, { text: string; at: number[] }>();
  for (const p of points) {
    for (const w of p.warnings) {
      const entry = byKind.get(w.kind) ?? { text: w.text, at: [] };
      entry.at.push(p.wavelength);
      byKind.set(w.kind, entry);
    }
  }
  return [...byKind].map(([kind, { text, at }]) => {
    const where = at.length === 1
      ? `at ${format(at[0])} nm`
      : `at ${at.length} wavelengths between ${format(at[0])} and ${format(at[at.length - 1])} nm`;
    return kind === 'WeakContrastWarning'
      ? `The metal is nearly index-matched to the medium ${where}: cross-sections and fields there are unreliable.`
      : `Solver warning ${where}: ${text}`;
  });
}

/** Up to one decimal, or three significant digits below 10. */
export function format(v: number): string {
  return String(Math.abs(v) < 10 ? Number(v.toPrecision(3)) : Number(v.toFixed(1)));
}

/** Both polarizations and their mean, whatever the page shows, with what is needed to repeat the run. */
export function spectrumCsv(points: SpectrumPoint[], p: Inputs, faces: number, version: string): string {
  const pols: Polarization[] = ['x', 'y', 'mean'];
  const spectra = pols.map(pol => spectrumFor(points, pol));
  const header = [
    `# NanophotonicsLab BEM Solver, nplab_bem ${version}`,
    `# ${describeParticle(p)}; medium permittivity ${p.epsMedium}; ${faces} faces`,
    '# Plane wave along z; x is the axis of the nanorod; mean = unpolarized light',
    '# Cross-sections in nm^2; max_field = largest |E|/|E0| over the face centres (mean: RMS of x and y)',
  ];
  if (points.length < p.points) header.push(`# Stopped after ${points.length} of ${p.points} wavelengths`);
  header.push(...summarizeWarnings(points).map(w => `# ${w}`));
  const columns = pols.flatMap(pol => ['C_ext', 'C_sca', 'C_abs', 'max_field'].map(c => `${c}_${pol}`));
  const rows = points.map((point, i) => [
    Number(point.wavelength.toFixed(4)),
    ...spectra.flatMap((s, k) => [
      s.extinction[i], s.scattering[i], s.absorption[i], maxOf(fieldFor(point, pols[k])),
    ].map(v => Number(v.toPrecision(8)))),
  ].join(','));
  return [...header, ['wavelength_nm', ...columns].join(','), ...rows].join('\n') + '\n';
}

export const maxOf = (values: Float64Array) => values.reduce((a, b) => Math.max(a, b), -Infinity);
export const minOf = (values: Float64Array) => values.reduce((a, b) => Math.min(a, b), Infinity);

/** "bem-au-rod-80x40nm-x": the start of every exported file name. */
export function fileStem(p: Inputs, pol?: Polarization): string {
  const size = p.shape === 'sphere' ? `r${format(p.radius)}nm` : `${format(p.length)}x${format(2 * p.radius)}nm`;
  return ['bem', p.material, p.shape, size, ...(pol ? [pol] : [])].join('-');
}
