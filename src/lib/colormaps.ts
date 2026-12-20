/**
 * Colormaps shared by the lab heatmaps.
 *
 * Each takes t in [0, 1] (clamped) and returns [r, g, b] in 0..255, not
 * rounded: an ImageData assignment rounds for itself, and a CSS string needs
 * `| 0`. Moved here unchanged from the PyRAMIDS module of the Heterostructures
 * lab so that its other modules draw with the same two maps.
 */

const clamp01 = (t: number): number => Math.min(1, Math.max(0, t));

// magma-ish colormap
const MAGMA: [number, number, number][] = [
  [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191],
];

/** Sequential, dark to light: for magnitudes and other one-signed quantities. */
export function magma(t: number): number[] {
  t = clamp01(t) * (MAGMA.length - 1);
  const i = Math.min(MAGMA.length - 2, Math.floor(t)), f = t - i;
  const a = MAGMA[i], b = MAGMA[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Diverging colormap for signed quantities (blue → white → red); t = 0.5 is zero. */
export function divmap(t: number): number[] {
  t = clamp01(t);
  if (t < 0.5) { const u = t / 0.5; return [37 + 210 * u, 99 + 148 * u, 235 + 12 * u]; }
  const u = (t - 0.5) / 0.5; return [247 - 27 * u, 247 - 209 * u, 247 - 209 * u];
}
