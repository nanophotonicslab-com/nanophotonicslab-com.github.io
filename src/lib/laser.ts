/** Relations behind the Laser Pulse Calculator. fs, nm and mm unless a name says otherwise. */

const C_NM_FS = 299.792458;
const LN2 = Math.log(2);

/** Time–bandwidth products. Intensity FWHM in both domains, except the Lorentzian: see the page's note. */
export const TBP: Record<string, number> = { gaussian: 0.4413, sech2: 0.3148, lorentzian: 0.2206 };
/** P_peak · Δt / E for each pulse shape. */
export const SHAPE_K: Record<string, number> = { gaussian: 0.9394, sech2: 0.8813, rect: 1.0 };

// Sellmeier coefficients: n²(λ) = 1 + Σ Bᵢλ²/(λ²-Cᵢ)  where λ in µm
const SELLMEIER: Record<string, { B: number[]; C: number[] }> = {
  sio2:     { B: [0.6961663, 0.4079426, 0.8974794], C: [0.0684043*0.0684043, 0.1162414*0.1162414, 9.896161*9.896161] },
  bk7:      { B: [1.03961212, 0.231792344, 1.01046945], C: [0.00600069867, 0.0200179144, 103.560653] },
  caf2:     { B: [0.5675888, 0.4710914, 3.8484723], C: [0.050263605*0.050263605, 0.1003909*0.1003909, 34.649040*34.649040] },
  sapphire: { B: [1.4313493, 0.65054713, 5.3414021], C: [0.0726631*0.0726631, 0.1193242*0.1193242, 18.028251*18.028251] },
  sf10:     { B: [1.62153902, 0.256287842, 1.64447552], C: [0.0122241457, 0.0595736775, 147.468793] },
};

/** GVD (fs²/mm) from Sellmeier coefficients at wavelength λ (nm); NaN for an unknown material. */
export function sellmeierGVD(mat: string, lam_nm: number): number {
  const s = SELLMEIER[mat];
  if (!s) return NaN;
  const n = (l: number) => Math.sqrt(s.B.reduce((n2, B, i) => n2 + B * l * l / (l * l - s.C[i]), 1));
  const lam = lam_nm / 1000;  // µm
  const dl = 0.0001;          // µm step
  const d2n = (n(lam + dl) - 2 * n(lam) + n(lam - dl)) / (dl * dl);
  const c_um_fs = C_NM_FS / 1000;
  return lam ** 3 / (2 * Math.PI * c_um_fs * c_um_fs) * d2n * 1000;
}

/** Δν (THz) of a bandwidth Δλ centred at λ₀, both in nm. */
export const bandwidthTHz = (lam0: number, dlam: number) => C_NM_FS * dlam / (lam0 * lam0) * 1e3;

/** Peak power (W) of a pulse of energy E (J) and FWHM dt (s). */
export const peakPower = (E: number, dt: number, shape = 'gaussian') => SHAPE_K[shape] * E / dt;

/** FWHM of a transform-limited Gaussian pulse after a group-delay dispersion (fs²). */
export const broadened = (dt: number, gdd: number) => dt * Math.sqrt(1 + (4 * LN2 * gdd / (dt * dt)) ** 2);

/** |GDD| (fs²) that stretches a transform-limited Gaussian pulse from dtTL to dt: inverse of `broadened`. */
export const gddFromStretch = (dtTL: number, dt: number) =>
  dtTL * dtTL * Math.sqrt((dt / dtTL) ** 2 - 1) / (4 * LN2);

/** Rayleigh range of a waist w0; same length unit for every argument and for the result. */
export const rayleighRange = (lam: number, w0: number, M2: number) => Math.PI * w0 * w0 / (M2 * lam);

/** Far-field half-angle (rad) of a waist w0. Also the waist/f ratio of a beam of radius w0 brought to a focus. */
export const divergence = (lam: number, w0: number, M2: number) => M2 * lam / (Math.PI * w0);

/** On-axis peak of a Gaussian profile that carries a total `x` (power → intensity, energy → fluence). */
export const onAxisPeak = (x: number, w0: number) => 2 * x / (Math.PI * w0 * w0);

/** Generalized Laguerre polynomial L_p^|l|(x). */
export function laguerreL(p: number, absL: number, x: number): number {
  let prev = 0, curr = 1;
  for (let k = 1; k <= p; k++) [prev, curr] = [curr, ((2 * k - 1 + absL - x) * curr - (k - 1 + absL) * prev) / k];
  return curr;
}

/** Physicists' Hermite polynomial H_n(x). */
export function hermiteH(n: number, x: number): number {
  let prev = 0, curr = 1;
  for (let k = 1; k <= n; k++) [prev, curr] = [curr, 2 * x * curr - 2 * (k - 1) * prev];
  return curr;
}
