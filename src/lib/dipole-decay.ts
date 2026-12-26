/**
 * Decay rates of a point electric dipole OUTSIDE a metallic nanosphere.
 * =====================================================================
 *
 * Extends the NPLab Mie library (mie.ts / materials.ts) with the dipole
 * decay-rate formalism of Kim, Leung & George, Surf. Sci. 195, 1 (1988) and
 * Sections 2.6-2.7 of G. Carella's MSc thesis — "Table 2.3: Definitions of
 * decay rates for a point dipole near metallic nanospheres". Ported from the
 * Spheres_dipoles validation package (validated against MNPBEM to ~1e-9).
 *
 * Conventions (matching the thesis / Kim et al.):
 *   - Time convention e^{-iωt}; lossy media have Im(ε) > 0, Im(m) > 0.
 *   - h_ℓ ≡ h_ℓ^{(1)} = j_ℓ + i·y_ℓ  (outgoing spherical Hankel).
 *   - a_ℓ = electric (TM) Mie reflection coeff, b_ℓ = magnetic (TE); Eq. (2.26).
 *   - "parallel / ∥"  = radial dipole p ∥ ẑ  (points at the sphere centre).
 *   - "perpendicular / ⊥" = tangential dipole p ∥ x̂,ŷ.
 *   - d  ≡ r'  = radial distance of the dipole from the sphere CENTRE.
 *              d/R = 1 sits on the surface; d/R = 1.02 ≈ 1 nm out for R = 50 nm.
 *   - All γ are dimensionless (power ÷ P₀); a bare dipole gives γ = 1.
 *
 * Numerical note: unlike the cross-section path in mie.ts (which uses upward
 * recurrence for ψ_ℓ, fine for ℓ ≲ x), the near-surface decay rates need many
 * multipoles at small argument (thesis truncates at ℓ_max = 20). We therefore
 * evaluate j_ℓ by DOWNWARD (Miller) recurrence and y_ℓ upward, which is stable
 * for ℓ ≫ x.
 *
 * Convergence: the non-radiative sums are dominated by ℓ ~ R/(2·gap), NOT by
 * ℓ ~ x — a 500 nm sphere at a 1 nm gap needs ℓ in the thousands. Up there
 * h_ℓ overflows and a_ℓ underflows although their product is O(1), so above a
 * hand-over order the terms are built from bounded ratios instead (see
 * decayRatesAt). Nothing is truncated silently: every result carries ellUsed
 * and tailFraction, and decayRatesConverged() picks ℓ_max itself.
 */

import { epsilonToNK, drudeEpsilon, type DrudeParams } from './materials';

// ---------------------------------------------------------------------------
// Complex helpers — canonical implementations in complex.ts
// ---------------------------------------------------------------------------
import { type Complex, complex as cx, cadd, csub, cmul, cdiv, cscale, cabs2, csqrtUpper } from './complex';

/** Aliases kept for existing imports — the canonical type lives in complex.ts. */
export type Cx = Complex;
export const csqrt = csqrtUpper;

// ---------------------------------------------------------------------------
// Real spherical Bessel functions j_ℓ(x), y_ℓ(x) for ℓ = 0..lmax, real x > 0.
//   y_ℓ : upward recurrence  (stable — y is the growing solution)
//   j_ℓ : downward Miller recurrence, normalised to j_0 = sin x / x
// ---------------------------------------------------------------------------
export function sphBesselReal(x: number, lmax: number): { j: Float64Array; y: Float64Array } {
  const j = new Float64Array(lmax + 1);
  const y = new Float64Array(lmax + 1);

  // y_ℓ upward
  y[0] = -Math.cos(x) / x;
  if (lmax >= 1) y[1] = -Math.cos(x) / (x * x) - Math.sin(x) / x;
  for (let l = 1; l < lmax; l++) y[l + 1] = ((2 * l + 1) / x) * y[l] - y[l - 1];

  // j_ℓ downward (Miller). Start well above lmax and above x.
  const start = lmax + 16 + Math.ceil(Math.sqrt(40 * x));
  let jp1 = 0.0;          // j_{start+1}
  let jl = 1e-300;        // j_{start}  (arbitrary small seed)
  const tmp = new Float64Array(lmax + 1);
  for (let l = start; l >= 1; l--) {
    const jm1 = ((2 * l + 1) / x) * jl - jp1;   // j_{l-1}
    jp1 = jl; jl = jm1;
    if (l - 1 <= lmax) tmp[l - 1] = jl;
    // guard against overflow during the (unnormalised) downward sweep
    if (Math.abs(jl) > 1e250) {
      const s = 1e-250;
      jl *= s; jp1 *= s;
      for (let k = 0; k <= lmax; k++) tmp[k] *= s;
    }
  }
  // Scale so j_0 matches its analytic value — or j_1 where j_0 is the smaller
  // of the two: near x = nπ, j_0 → 0 and normalising on it returns noise.
  const j0 = Math.sin(x) / x;
  const j1 = lmax >= 1 ? Math.sin(x) / (x * x) - Math.cos(x) / x : 0;
  const norm = Math.abs(j0) >= Math.abs(j1) ? j0 / tmp[0] : j1 / tmp[1];
  for (let l = 0; l <= lmax; l++) j[l] = tmp[l] * norm;
  return { j, y };
}

// ---------------------------------------------------------------------------
// Complex logarithmic derivative D_ℓ(z) = ψ_ℓ'(z)/ψ_ℓ(z), ℓ = 0..lmax.
// Downward recurrence (same idea as mie.ts, generalised to return all orders):
//   D_{ℓ-1} = ℓ/z − 1/(D_ℓ + ℓ/z)
// ---------------------------------------------------------------------------
function logDerivComplex(z: Cx, lmax: number): Cx[] {
  const nstart = lmax + 16 + Math.ceil(Math.sqrt(40 * Math.hypot(z.re, z.im)));
  const D: Cx[] = new Array(lmax + 1);
  let d = cx(0, 0); // D_{nstart} ≈ 0
  for (let l = nstart; l >= 1; l--) {
    const loz = cdiv(cx(l, 0), z);              // ℓ/z
    d = csub(loz, cdiv(cx(1, 0), cadd(d, loz))); // D_{ℓ-1}
    if (l - 1 <= lmax) D[l - 1] = d;
  }
  return D;
}

// ---------------------------------------------------------------------------
// Complex Mie reflection coefficients a_ℓ, b_ℓ (thesis Eq. 2.26 == BH 4.88),
// robust to high ℓ. Non-magnetic media (μ₁ = μ₂). Index ℓ = 1..lmax → [ℓ-1].
//   x  = k₂ R      (size parameter, real, host lossless)
//   m  = n₁ / n₂   (relative refractive index, complex)
// ---------------------------------------------------------------------------
export function mieAB(nSphere: Cx, nHost: number, x: number, lmax: number): { a: Cx[]; b: Cx[] } {
  const m = cdiv(nSphere, cx(nHost, 0));
  const mx = cscale(m, x);
  const D = logDerivComplex(mx, lmax);

  // Real Riccati-Bessel at the host size parameter x = k₂R
  const { j, y } = sphBesselReal(x, lmax);
  const psi = (l: number) => x * j[l];
  const xi = (l: number): Cx => ({ re: x * j[l], im: x * y[l] }); // ξ_ℓ = x h_ℓ

  const a: Cx[] = [], b: Cx[] = [];
  for (let l = 1; l <= lmax; l++) {
    const nx = cx(l / x, 0);
    // A = D_ℓ/m + ℓ/x   ;   B = m·D_ℓ + ℓ/x
    const A = cadd(cdiv(D[l], m), nx);
    const B = cadd(cmul(m, D[l]), nx);

    const psiL = cx(psi(l), 0), psiL1 = cx(psi(l - 1), 0);
    const xiL = xi(l), xiL1 = xi(l - 1);

    // a_ℓ = (A ψ_ℓ − ψ_{ℓ-1}) / (A ξ_ℓ − ξ_{ℓ-1})
    a.push(cdiv(csub(cmul(A, psiL), psiL1), csub(cmul(A, xiL), xiL1)));
    // b_ℓ = (B ψ_ℓ − ψ_{ℓ-1}) / (B ξ_ℓ − ξ_{ℓ-1})
    b.push(cdiv(csub(cmul(B, psiL), psiL1), csub(cmul(B, xiL), xiL1)));
  }
  return { a, b };
}

// ---------------------------------------------------------------------------
// Decay rates (Table 2.3). One dipole position r' (= d), one frequency.
// ---------------------------------------------------------------------------
export interface DecayRates {
  gammaParRad: number;  // γ_∥^rad   (2.71)
  gammaPerpRad: number; // γ_⊥^rad   (2.72)
  gammaPar: number;     // γ_∥       (2.75)
  gammaPerp: number;    // γ_⊥       (2.76)
  gammaParNr: number;   // γ_∥^nr = γ_∥ − γ_∥^rad
  gammaPerpNr: number;  // γ_⊥^nr = γ_⊥ − γ_⊥^rad
  /** Highest multipole order summed. Equals the requested ℓ_max, or less only
   *  when every later term is below 1e-280 of an O(1) sum (exactly 0 in float64). */
  ellUsed: number;
  /** Estimated fraction still missing above ellUsed, for the worst of the four
   *  rates: the γ_∥, γ_⊥ remainders (non-radiative, ℓ ~ R/gap) and the part of
   *  the bare-dipole radiation carried by ℓ > ellUsed (ℓ ~ k·r').
   *  0 = fully summed, → 1 = barely started. See decayConverged(). */
  tailFraction: number;
}

export interface DecayOptions {
  /** Test hook: force the direct → ratio hand-over at or below this order. */
  ellSwitch?: number;
}

/** Missing fraction below which a multipole sum counts as converged. */
export const DECAY_TOL_DEFAULT = 1e-3;

/** Did the multipole sums behind `r` converge (missing fraction ≤ tol)? */
export const decayConverged = (r: DecayRates, tol = DECAY_TOL_DEFAULT): boolean => r.tailFraction <= tol;

/** Above this |y_ℓ(x)| the direct float64 formulas hand over to the ratio form. */
const Y_DIRECT_MAX = 1e120;

/** Wiscombe-type order above which j_ℓ(z) is negligible. */
const besselOrder = (z: number): number => Math.ceil(z + 4.05 * Math.cbrt(z) + 2);

/** Largest ℓ ≤ lmax with |y_ℓ(x)| < Y_DIRECT_MAX: there a_ℓ ~ 1/y_ℓ² and
 *  h_ℓ(u)² ≤ y_ℓ(x)² are both far inside the float64 range. */
function directLimit(x: number, lmax: number): number {
  let y0 = -Math.cos(x) / x;
  let y1 = -Math.cos(x) / (x * x) - Math.sin(x) / x;
  let lD = 1;
  for (let l = 1; l < lmax; l++) {
    const yn = ((2 * l + 1) / x) * y1 - y0;
    if (!(Math.abs(yn) < Y_DIRECT_MAX)) break;
    y0 = y1; y1 = yn; lD = l + 1;
  }
  return lD;
}

/**
 * @param lambdaNm    emission wavelength in nm (ω = 2πc/λ)
 * @param epsSphere   complex permittivity of the sphere ε₁(ω)
 * @param nHost       host refractive index (real, lossless) — vacuum → 1
 * @param radiusNm    sphere radius R (nm)
 * @param rPrimeNm    dipole radial distance from centre r' = d (nm), r' ≥ R
 * @param lmax        multipole truncation (thesis: 20). This is an explicit
 *                    cutoff: the sum runs to exactly ℓ_max and the result says
 *                    (ellUsed / tailFraction) whether that was enough. Use
 *                    decayRatesConverged() to have ℓ_max chosen for you.
 *
 * Two evaluation regimes, split at ℓ_D = directLimit(x):
 *   ℓ ≤ ℓ_D  the direct formulas below (validated against MNPBEM / Kim 1988).
 *   ℓ > ℓ_D  h_ℓ overflows and a_ℓ underflows, yet a_ℓ h_ℓ(u)² is O(1). With
 *            t_ℓ(z) = h_{ℓ-1}(z)/h_ℓ(z) (upward), j_{ℓ-1}(x)/j_ℓ(x) (downward)
 *            and ρ_ℓ = h_ℓ(u)/h_ℓ(x) (running product), the Wronskian
 *            j_ℓ h_{ℓ-1} − j_{ℓ-1} h_ℓ = i/x² gives, exactly,
 *              a_ℓ h_ℓ(u)² = [(A − j_{ℓ-1}/j_ℓ)/(A − t_ℓ(x))] · j_ℓ(x)h_ℓ(x) · ρ_ℓ²
 *              j_ℓ(x)h_ℓ(x) = i / ( x² [t_ℓ(x) − j_{ℓ-1}(x)/j_ℓ(x)] )
 *            (same with B for b_ℓ), and ξ'_ℓ(u) = h_ℓ(u)·[u t_ℓ(u) − ℓ]. Every
 *            factor is bounded, so no cutoff is needed at any ℓ. The radiative
 *            sums use the same pieces times 1/h_ℓ(x), which only underflows.
 */
export function decayRatesAt(
  lambdaNm: number,
  epsSphere: Cx,
  nHost: number,
  radiusNm: number,
  rPrimeNm: number,
  lmax: number,
  opts: DecayOptions = {},
): DecayRates {
  const nSphere = (() => { const [n, k] = epsilonToNK(epsSphere.re, epsSphere.im); return cx(n, k); })();

  const k2 = 2 * Math.PI * nHost / lambdaNm;     // host wavenumber (nm⁻¹)
  const x = k2 * radiusNm;                        // size parameter at R
  const u = k2 * rPrimeNm;                        // argument at the dipole r'

  // ℓ ≤ lD: direct formulas. lD < lmax: ratio form above it.
  const lD = Math.min(directLimit(x, lmax), Math.max(1, opts.ellSwitch ?? Infinity), lmax);
  // j_ℓ(u) is needed up to lB: all of the direct range, plus (for a distant
  // dipole, u ≫ x) the bare-dipole radiative terms that outlast it.
  const lB = lD >= lmax ? lmax : Math.min(lmax, Math.max(lD, besselOrder(u) + 40));

  const { a, b } = mieAB(nSphere, nHost, x, lD);

  // Host spherical functions at the dipole position u = k₂ r'
  const { j, y } = sphBesselReal(u, lB);
  const h = (l: number): Cx => ({ re: j[l], im: y[l] });          // h_ℓ(u)
  // Riccati derivatives at u:  ψ_ℓ'(u) = u j_{ℓ-1} − ℓ j_ℓ ;  ξ_ℓ'(u) = u h_{ℓ-1} − ℓ h_ℓ
  const psiP = (l: number) => u * j[l - 1] - l * j[l];
  const xiP = (l: number): Cx => ({ re: u * j[l - 1] - l * j[l], im: u * y[l - 1] - l * y[l] });

  let gParRad = 0, gPerpRad = 0;
  let gParTotSum = 0;   // Re Σ ℓ(ℓ+1)(2ℓ+1) a_ℓ [h_ℓ/u]²
  let gPerpTotSum = 0;  // Re Σ (2ℓ+1) ( a_ℓ [ξ'_ℓ/u]² + b_ℓ h_ℓ² )

  // magnitudes of the last two total-sum terms, for the tail estimate
  let lastPar = 0, prevPar = 0, lastPerp = 0, prevPerp = 0;
  let ellUsed = Math.max(0, lD);
  let exhausted = false;   // true when the remaining terms are exactly 0 in float64
  // Bare-dipole (no sphere) radiative sums, which total exactly 2/3 and 4/3:
  // what they still lack is the radiation carried by ℓ > ellUsed.
  let barePar = 0, barePerp = 0;

  for (let l = 1; l <= lD; l++) {
    const al = a[l - 1], bl = b[l - 1];
    const wPar = l * (l + 1) * (2 * l + 1);
    const wPerp = 2 * l + 1;

    // --- radiative rates (moduli squared) ---
    // γ_∥^rad (2.71): (3/2) Σ ℓ(ℓ+1)(2ℓ+1) |[ j_ℓ − a_ℓ h_ℓ ]/u|²
    const parNum = csub(cx(j[l], 0), cmul(al, h(l)));      // j_ℓ − a_ℓ h_ℓ
    const dParRad = wPar * cabs2(parNum) / (u * u);

    // γ_⊥^rad (2.72): (3/4) Σ (2ℓ+1) { |j_ℓ − b_ℓ h_ℓ|² + |[ψ'_ℓ − a_ℓ ξ'_ℓ]/u|² }
    const perpB = csub(cx(j[l], 0), cmul(bl, h(l)));       // j_ℓ − b_ℓ h_ℓ
    const perpA = csub(cx(psiP(l), 0), cmul(al, xiP(l)));  // ψ'_ℓ − a_ℓ ξ'_ℓ
    const dPerpRad = wPerp * (cabs2(perpB) + cabs2(perpA) / (u * u));

    // --- total rates (complex squares inside Re{…}) ---
    const hOverU = cscale(h(l), 1 / u);                    // h_ℓ/u
    const hSq = cmul(hOverU, hOverU);                      // (h_ℓ/u)²
    // γ_∥ (2.75)
    const dParTot = wPar * cmul(al, hSq).re;
    // γ_⊥ (2.76): a_ℓ (ξ'_ℓ/u)² + b_ℓ h_ℓ²   (magnetic term has NO 1/u — matches
    // MNPBEM/Kim et al. 1988; the printed thesis Eq. 2.76 carries a stray 1/k₂r'
    // on the magnetic term.)
    const xiPU = cscale(xiP(l), 1 / u);
    const xiPSq = cmul(xiPU, xiPU);
    const hSqNoU = cmul(h(l), h(l));                       // h_ℓ²  (no /u)
    const dPerpTot = wPerp * (cmul(al, xiPSq).re + cmul(bl, hSqNoU).re);

    gParRad += dParRad;
    gPerpRad += dPerpRad;
    gParTotSum += dParTot;
    gPerpTotSum += dPerpTot;
    prevPar = lastPar; lastPar = Math.abs(dParTot);
    prevPerp = lastPerp; lastPerp = Math.abs(dPerpTot);
    barePar += wPar * j[l] * j[l] / (u * u);
    barePerp += wPerp * (j[l] * j[l] + psiP(l) * psiP(l) / (u * u));
  }

  // ---- ℓ > lD: ratio form (see the function comment). Plain-number complex
  // arithmetic: this is the hot loop when the dipole is close to the surface.
  if (lmax > lD) {
    const mr = nSphere.re / nHost, mi = nSphere.im / nHost;
    const m2 = mr * mr + mi * mi;
    const zr = mr * x, zi = mi * x, zz = zr * zr + zi * zi;   // z = m·x
    const n = lmax - lD;
    const Dre = new Float64Array(n), Dim = new Float64Array(n);   // D_ℓ(mx)
    const jRat = new Float64Array(n);                              // j_{ℓ-1}(x)/j_ℓ(x)

    // Downward sweeps (both stable): D_{ℓ-1} = ℓ/z − 1/(D_ℓ + ℓ/z) and
    // j_{ℓ-1}/j_ℓ = (2ℓ+1)/x − j_{ℓ+1}/j_ℓ, seeded with 0 well above lmax.
    const nstart = lmax + 16 + Math.ceil(Math.sqrt(40 * Math.max(x, Math.sqrt(zz))));
    let dr = 0, di = 0, rj = 0;   // D_ℓ and j_{ℓ+1}/j_ℓ at the current ℓ
    for (let l = nstart; l > lD; l--) {
      const inv = (2 * l + 1) / x - rj;                // j_{ℓ-1}/j_ℓ
      if (l <= lmax) { const i = l - lD - 1; Dre[i] = dr; Dim[i] = di; jRat[i] = inv; }
      rj = 1 / inv;
      const lr = l * zr / zz, li = -l * zi / zz;       // ℓ/z
      const sr = dr + lr, si = di + li, s2 = sr * sr + si * si;
      dr = lr - sr / s2; di = li + si / s2;
    }

    // Upward ratios, seeded from the direct values at lD.
    const bx = sphBesselReal(x, lD);
    const hx1r = bx.j[lD], hx1i = bx.y[lD];
    const hx0r = lD > 0 ? bx.j[lD - 1] : 0, hx0i = lD > 0 ? bx.y[lD - 1] : 0;
    const hu1r = j[lD], hu1i = y[lD];
    const hu0r = lD > 0 ? j[lD - 1] : 0, hu0i = lD > 0 ? y[lD - 1] : 0;
    const hx2 = hx1r * hx1r + hx1i * hx1i, hu2 = hu1r * hu1r + hu1i * hu1i;
    let txr = (hx0r * hx1r + hx0i * hx1i) / hx2, txi = (hx0i * hx1r - hx0r * hx1i) / hx2;   // t(x)
    let tur = (hu0r * hu1r + hu0i * hu1i) / hu2, tui = (hu0i * hu1r - hu0r * hu1i) / hu2;   // t(u)
    let rr = (hu1r * hx1r + hu1i * hx1i) / hx2, ri = (hu1i * hx1r - hu1r * hx1i) / hx2;     // ρ
    let wr = hx1r / hx2, wi = -hx1i / hx2;   // 1/h_ℓ(x): underflows to 0, harmlessly

    const u2 = u * u, x2 = x * x;
    for (let l = lD + 1; l <= lmax; l++) {
      // h_ℓ/h_{ℓ-1} = (2ℓ−1)/z − t_{ℓ-1}  at z = x and z = u; t_ℓ is its inverse
      const c = 2 * l - 1;
      const ar = c / x - txr, ai = -txi, a2 = ar * ar + ai * ai;
      const br = c / u - tur, bi = -tui, b2 = br * br + bi * bi;
      txr = ar / a2; txi = -ai / a2;
      tur = br / b2; tui = -bi / b2;
      // ρ_ℓ = ρ_{ℓ-1} · [h_ℓ(u)/h_{ℓ-1}(u)] / [h_ℓ(x)/h_{ℓ-1}(x)]
      const qr = (br * ar + bi * ai) / a2, qi = (bi * ar - br * ai) / a2;
      const rr0 = rr;
      rr = rr0 * qr - ri * qi; ri = rr0 * qi + ri * qr;
      const wr0 = wr;
      wr = wr0 * txr - wi * txi; wi = wr0 * txi + wi * txr;

      const i = l - lD - 1;
      const Dr = Dre[i], Di = Dim[i], invR = jRat[i];
      // A = D_ℓ/m + ℓ/x ; B = m·D_ℓ + ℓ/x
      const Ar = (Dr * mr + Di * mi) / m2 + l / x, Ai = (Di * mr - Dr * mi) / m2;
      const Br = mr * Dr - mi * Di + l / x, Bi = mr * Di + mi * Dr;
      // P = j_ℓ(x) h_ℓ(x) = i / ( x² [t_ℓ(x) − j_{ℓ-1}/j_ℓ] )
      const cr = x2 * (txr - invR), ci = x2 * txi, c2 = cr * cr + ci * ci;
      const Pr = ci / c2, Pi = cr / c2;
      // F = P ρ²
      const r2r = rr * rr - ri * ri, r2i = 2 * rr * ri;
      const Fr = Pr * r2r - Pi * r2i, Fi = Pr * r2i + Pi * r2r;
      // a_ℓ h_ℓ(u)² = F (A − invR)/(A − t) ; b_ℓ h_ℓ(u)² likewise with B
      const anr = Ar - invR, adr = Ar - txr, adi = Ai - txi, ad2 = adr * adr + adi * adi;
      const Rar = (anr * adr + Ai * adi) / ad2, Rai = (Ai * adr - anr * adi) / ad2;
      const bnr = Br - invR, bdr = Br - txr, bdi = Bi - txi, bd2 = bdr * bdr + bdi * bdi;
      const Rbr = (bnr * bdr + Bi * bdi) / bd2, Rbi = (Bi * bdr - bnr * bdi) / bd2;
      const ahr = Rar * Fr - Rai * Fi, ahi = Rar * Fi + Rai * Fr;
      const bhr = Rbr * Fr - Rbi * Fi;

      const wPar = l * (l + 1) * (2 * l + 1);
      const wPerp = 2 * l + 1;
      // γ_∥ (2.75) and γ_⊥ (2.76) with ξ'_ℓ(u)/h_ℓ(u) = u t_ℓ(u) − ℓ
      const dParTot = wPar * ahr / u2;
      const gr = u * tur - l, gi = u * tui;
      const dPerpTot = wPerp * ((ahr * (gr * gr - gi * gi) - ahi * 2 * gr * gi) / u2 + bhr);
      gParTotSum += dParTot;
      gPerpTotSum += dPerpTot;
      prevPar = lastPar; lastPar = Math.abs(dParTot);
      prevPerp = lastPerp; lastPerp = Math.abs(dPerpTot);

      // radiative (2.71)/(2.72): a_ℓ h_ℓ(u) = [(A − invR)/(A − t)] · P ρ / h_ℓ(x),
      // which fades to 0 as h_ℓ(x) grows and leaves the bare dipole j_ℓ(u).
      // Above lB even j_ℓ(u) is far below 1e-17 of the sum.
      if (l <= lB) {
        const Gr = (Pr * rr - Pi * ri), Gi = (Pr * ri + Pi * rr);          // P ρ
        const Hr = Gr * wr - Gi * wi, Hi = Gr * wi + Gi * wr;              // P ρ / h_ℓ(x)
        const er = Rar * Hr - Rai * Hi, ei = Rar * Hi + Rai * Hr;          // a_ℓ h_ℓ(u)
        const fr = Rbr * Hr - Rbi * Hi, fi = Rbr * Hi + Rbi * Hr;          // b_ℓ h_ℓ(u)
        const jl = j[l], pp = u * j[l - 1] - l * jl;                       // j_ℓ(u), ψ'_ℓ(u)
        const pr = jl - er;                                                // j_ℓ − a_ℓ h_ℓ
        const sr = jl - fr;                                                // j_ℓ − b_ℓ h_ℓ
        const ar2 = pp - (er * gr - ei * gi), ai2 = -(er * gi + ei * gr);  // ψ'_ℓ − a_ℓ ξ'_ℓ
        gParRad += wPar * (pr * pr + ei * ei) / u2;
        gPerpRad += wPerp * (sr * sr + fi * fi + (ar2 * ar2 + ai2 * ai2) / u2);
        barePar += wPar * jl * jl / u2;
        barePerp += wPerp * (jl * jl + pp * pp / u2);
      }
      ellUsed = l;
      // Not a truncation: past the bare-dipole range, once |ρ_ℓ|² < 1e-280 every
      // remaining term is 0 to float64 against an O(1) sum (ρ only shrinks).
      if (l >= lB && rr * rr + ri * ri < 1e-280) { exhausted = true; break; }
    }
  }

  const gammaParRad = 1.5 * gParRad;
  const gammaPerpRad = 0.75 * gPerpRad;
  const gammaPar = 1 - 1.5 * gParTotSum;
  const gammaPerp = 1 - 0.75 * gPerpTotSum;

  // ---- What is still missing above ellUsed. For ℓ ≫ x the total-sum terms go
  // as (ℓ+1)² q^ℓ with q = (R/r')², so the remainder follows from the last
  // term in closed form:  Σ_{m≥1} [(L+1+m)/(L+1)]² q^m.
  // The radiative sums converge at ℓ ~ u instead; there the shortfall is the
  // bare-dipole radiation not yet counted, 1 − (3/2)·barePar and 1 − (3/4)·barePerp.
  const q = (radiusNm / rPrimeNm) ** 2;
  let tailFraction = 1;
  if (q < 1 && ellUsed >= 1 && Number.isFinite(gammaPar + gammaPerp + gammaParRad + gammaPerpRad)) {
    let tPar = 0, tPerp = 0;
    if (!exhausted) {
      const L1 = ellUsed + 1, p = 1 - q;
      const G = q / p + 2 * q / (L1 * p * p) + q * (1 + q) / (L1 * L1 * p * p * p);
      tPar = 1.5 * Math.max(lastPar, prevPar * q) * G;
      tPerp = 0.75 * Math.max(lastPerp, prevPerp * q) * G;
    }
    const mPar = Math.max(0, 1 - 1.5 * barePar), mPerp = Math.max(0, 1 - 0.75 * barePerp);
    const frac = (missing: number, have: number) => (missing > 0 ? missing / (Math.abs(have) + missing) : 0);
    tailFraction = Math.max(frac(tPar, gammaPar), frac(tPerp, gammaPerp), frac(mPar, gammaParRad), frac(mPerp, gammaPerpRad));
  }

  return {
    gammaParRad,
    gammaPerpRad,
    gammaPar,
    gammaPerp,
    gammaParNr: gammaPar - gammaParRad,
    gammaPerpNr: gammaPerp - gammaPerpRad,
    ellUsed,
    tailFraction,
  };
}

/** Hard ceiling on the automatic ℓ_max (reached only for gap/R ≲ 4e-4). */
export const DECAY_ELL_CAP = 20000;

/**
 * Decay rates summed to convergence: ℓ_max is chosen from the geometry
 * (ℓ ~ R/gap for the non-radiative sums, ℓ ≳ k·r' for the radiative ones),
 * checked afterwards against the actual last terms, and doubled if that check
 * fails. If the ceiling `ellCap` is hit first the result comes back with
 * ellUsed = ellCap and the missing fraction in tailFraction — never silently.
 */
export function decayRatesConverged(
  lambdaNm: number,
  epsSphere: Cx,
  nHost: number,
  radiusNm: number,
  rPrimeNm: number,
  opts: { tol?: number; ellCap?: number } = {},
): DecayRates {
  const tol = opts.tol ?? 1e-4;
  const cap = Math.max(1, Math.floor(opts.ellCap ?? DECAY_ELL_CAP));
  const u = 2 * Math.PI * nHost / lambdaNm * rPrimeNm;
  const p = 1 - (radiusNm / rPrimeNm) ** 2;
  // s with e^{-s}(1 + s + s²/2) = tol/4: the fraction of Σ (ℓ+1)² q^ℓ beyond ℓ = s/(1−q)
  let s = 1;
  for (let i = 0; i < 8; i++) s = Math.log(4 / tol) + Math.log(1 + s + 0.5 * s * s);
  let L = p > 0 ? Math.max(20, besselOrder(u) + 4, Math.ceil(s / p)) : cap;
  L = Math.min(cap, Number.isFinite(L) ? L : cap);
  for (;;) {
    const r = decayRatesAt(lambdaNm, epsSphere, nHost, radiusNm, rPrimeNm, L);
    if (r.tailFraction <= tol || L >= cap) return r;
    L = Math.min(cap, 2 * L);
  }
}

// ---------------------------------------------------------------------------
// A-priori cutoff estimate (quasi-static scaling law).
//
// For ℓ ≫ k·r' the ℓ-th term of the total-rate sums goes as ℓ² (a/r')^{2ℓ},
// r' = a + d with d the SURFACE GAP. Replacing the tail of Σ ℓ² x^ℓ,
// x = e^{−2 ln(1+d/a)}, by its integral, the fraction of the sum above ℓ is
//
//     e^{−z} (z²/2 + z + 1) = δ ,      z = 2 ℓ ln(1 + d/a) ,
//
// so a relative tail tolerance δ needs  ℓ_max = z_δ / (2 ln(1 + d/a)).
// (For d ≪ a this is (z_δ/2)(a/d); the exact form is used because the limit
// over-predicts once the gap is comparable to the radius.)
//
// This is an ESTIMATE, for display and for telling a user what to set. It knows
// nothing of the material or of retardation. The thing that computes is still
// decayRatesConverged(), which measures the actual tail (tailFraction).
// ---------------------------------------------------------------------------

/** z_δ: the root of e^{−z}(z²/2 + z + 1) = δ on z ≥ 0 (1% → 8.41, 3% → 6.98,
 *  5% → 6.30). The left side falls monotonically from 1 to 0, so bisection on
 *  a bracket is safe. δ ≥ 1 → 0; δ ≤ 0 or NaN → Infinity (no finite cutoff). */
export function decayTailZ(delta: number): number {
  if (!(delta > 0)) return Infinity;
  if (delta >= 1) return 0;
  const f = (z: number) => Math.exp(-z) * (0.5 * z * z + z + 1) - delta;
  let lo = 0, hi = 1;
  while (f(hi) > 0) hi *= 2;   // ends: e^{−z} underflows to 0 by z ≈ 750
  for (let i = 0; i < 200 && hi - lo > 1e-13 * hi; i++) {
    const mid = 0.5 * (lo + hi);
    if (f(mid) > 0) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** The law itself, neither rounded nor clamped: z_δ / (2 ln(1 + gap/radius)).
 *  Infinity where it has no finite answer (gap ≤ 0, radius ≤ 0, δ ≤ 0, NaN). */
export function requiredLmaxEstimate(radiusNm: number, gapNm: number, delta = 0.01): number {
  if (!(radiusNm > 0) || !(gapNm > 0)) return Infinity;
  const v = decayTailZ(delta) / (2 * Math.log1p(gapNm / radiusNm));
  return Number.isNaN(v) ? Infinity : v;
}

/**
 * Multipole cutoff recommended for a dipole OUTSIDE a sphere, from the law
 * above: ceil(z_δ / (2 ln(1 + gap/radius))), clamped to [1, DECAY_ELL_CAP].
 *
 * @param radiusNm sphere radius a (nm)
 * @param gapNm    emitter-to-SURFACE gap d (nm) — not the distance from the centre
 * @param delta    relative tail tolerance: fraction of the summed rate still
 *                 missing above the cutoff (default 1%)
 *
 * Never throws and never returns NaN/Infinity. Where the series has no finite
 * cutoff (gap ≤ 0, radius ≤ 0, δ ≤ 0, non-finite input) it returns
 * DECAY_ELL_CAP — a return value equal to the cap means "at or beyond the cap".
 */
export function requiredLmax(radiusNm: number, gapNm: number, delta = 0.01): number {
  const raw = requiredLmaxEstimate(radiusNm, gapNm, delta);
  if (!Number.isFinite(raw)) return DECAY_ELL_CAP;
  return Math.min(DECAY_ELL_CAP, Math.max(1, Math.ceil(raw)));
}

/** Ceiling on requiredGapRatio(): an emitter a million radii away. */
export const GAP_RATIO_CAP = 1e6;

/**
 * The same law read the other way: the smallest gap/radius ratio d/a at which
 * a cutoff `lmax` still leaves no more than δ of the summed rate missing,
 *
 *     d/a = exp( z_δ / (2 ℓ_max) ) − 1 ,
 *
 * with the same z_δ (decayTailZ) as requiredLmax, of which this is the inverse:
 * requiredLmax(a, a·requiredGapRatio(L, δ), δ) = L.
 *
 * @param lmax  multipole cutoff (need not be an integer)
 * @param delta relative tail tolerance (default 1%)
 * @returns gap/radius, d being the emitter-to-SURFACE gap, in [0, GAP_RATIO_CAP]
 *
 * Never throws and never returns NaN/Infinity. Where no finite gap does it
 * (lmax ≤ 0 or NaN, δ ≤ 0 or NaN) it returns GAP_RATIO_CAP — a return value
 * equal to the cap means "at or beyond the cap". lmax = ∞ or δ ≥ 1 → 0.
 */
export function requiredGapRatio(lmax: number, delta = 0.01): number {
  if (!(lmax > 0)) return GAP_RATIO_CAP;
  const z = decayTailZ(delta);
  if (!Number.isFinite(z)) return GAP_RATIO_CAP;
  const v = Math.expm1(z / (2 * lmax));
  return Number.isNaN(v) ? GAP_RATIO_CAP : Math.min(GAP_RATIO_CAP, Math.max(0, v));
}

// ---------------------------------------------------------------------------
// Convenience: silver Drude sphere as used for thesis Figs. 2.7 / 2.8.
// ε₁(ω) = ε_b − ω_p²/[ω(ω + iγ_D)] with the Table 1.1 silver parameters.
// ---------------------------------------------------------------------------
export const SILVER_DRUDE: DrudeParams = { epsB: 4.0, wpEv: 9.17, gammaEv: 0.021 };
export const HC_EV_NM = 1239.841984;
export const evToNm = (eV: number): number => HC_EV_NM / eV;

/** ε₁(ω) for the silver Drude sphere at a given wavelength (nm). */
export function silverEpsilon(lambdaNm: number): Cx {
  const e = drudeEpsilon(lambdaNm, SILVER_DRUDE);
  return { re: e.re, im: e.im };
}
