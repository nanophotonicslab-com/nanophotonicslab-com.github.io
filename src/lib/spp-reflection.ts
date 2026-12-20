/**
 * p-polarised (TM) reflection coefficient of a planar multilayer, and the
 * single-interface Fresnel amplitudes it is built from.
 *
 * A port of `scripts/spp/fresnel.py` and `scripts/spp/reflection.py` from the
 * SP_propagation sources (Gonçalves & Peres, "An Introduction to Graphene
 * Plasmonics", Appendix N, Eqs. N.42, N.43, N.54, N.55; Ch. 4, Eqs. 4.37,
 * 4.122, 4.123).
 *
 * The total r_p here is a RECURRENCE over interfaces (the Airy / slab formula
 * 4.123 applied interface by interface, bottom up). It needs no root finding.
 * It is deliberately a second formalism, independent of the transfer matrix
 * that the mode solver uses: the two are cross-checked against each other, and
 * that redundancy is the best bug detector this port has. Do not rewrite one in
 * terms of the other.
 *
 * Units and conventions, as everywhere in the port:
 *   - photon energy hbar*omega in eV; lengths in nm; wavevectors in 1/nm;
 *   - permittivities relative and dimensionless;
 *   - time convention exp(-i omega t), so a lossy medium has Im eps > 0;
 *   - a 2D conducting sheet enters through the dimensionless
 *     s = Z0 sigma = sigma / (eps0 c). Then mu0 omega sigma = k s and
 *     sigma / (eps0 omega) = s / k: the sheet term is s/k for TM and k*s for TE.
 *
 * SQUARE-ROOT BRANCHES. complex.ts carries two roots and they are not
 * interchangeable; each call site below was chosen against the Python:
 *   - every NORMAL WAVEVECTOR k_z uses csqrtUpper (Im k_z >= 0). The Python
 *     takes np.sqrt and then flips the sign where Im < 0, which is the same
 *     thing. The principal root is wrong here: for complex q it can return
 *     Im k_z < 0, a wave that grows away from the interface.
 *   - the FIELD-NORMALISATION factor sqrt(eps1 mu2 / (mu1 eps2)) of t_p uses
 *     csqrt, the principal root, because the Python calls np.sqrt on it and
 *     does not flip it. It is not a wavevector and has no decay direction.
 *
 * A REMOVABLE SINGULARITY, NOT GUARDED (the Python does not guard it either):
 * where k_z vanishes inside a medium (grazing, q^2 = eps k^2) an interface
 * between two IDENTICAL media has p_a = p_b = 0 and its amplitudes are 0/0.
 * Exactly there the result is NaN, and within rounding of it the result is only
 * good to sqrt(rounding). r_p itself is continuous through the point.
 *
 * NOT PORTED, ON PURPOSE: `interface.r_p` of interface.py. Outside the
 * evanescent region it returns the RECIPROCAL of the Fresnel coefficient, and
 * nothing in the Python package tests it. The Fresnel r_p is `rP` below; if the
 * other quantity is ever wanted, write it as 1 / rP(...) and say so.
 */

import {
  type Complex, cadd, cdiv, cmul, cneg, cscale, csqrt, csqrtUpper, csub,
} from './complex';
import { HBARC_EV_NM } from './surface-plasmon';

/** A complex number, or a real one given as a plain number. */
export type ComplexLike = Complex | number;

/** A sheet parameter s = Z0 sigma; null or undefined means "no sheet" (s = 0). */
export type SheetLike = ComplexLike | null | undefined;

const ZERO: Complex = { re: 0, im: 0 };
const ONE: Complex = { re: 1, im: 0 };

function toComplex(value: ComplexLike): Complex {
  return typeof value === 'number' ? { re: value, im: 0 } : value;
}

/** Sheet entry to a complex number. A missing sheet is s = 0, never NaN. */
function sheetValue(value: SheetLike): Complex {
  return value === null || value === undefined ? ZERO : toComplex(value);
}

/** exp(i z) for complex z. */
function cexpI(z: Complex): Complex {
  const magnitude = Math.exp(-z.im);
  return { re: magnitude * Math.cos(z.re), im: magnitude * Math.sin(z.re) };
}

/**
 * Free-space wavenumber k = omega/c = E / (hbar c) in 1/nm. No guard: like the
 * Python `units.k0` this is a plain ratio, and a caller who passes E <= 0 gets
 * the non-finite results that follow from it rather than a silent zero.
 */
export function k0PerNm(energyEv: number): number {
  return energyEv / HBARC_EV_NM;
}

/* ============================================================ fresnel.py */

/**
 * Normal wavevector k_z = sqrt(eps mu k^2 - q^2) in 1/nm, on the branch
 * Im k_z >= 0 (so k_z > 0 for a lossless propagating wave, and k_z = i kappa
 * with kappa > 0 for an evanescent one). Book Eq. N.20.
 */
export function kz(energyEv: number, eps: ComplexLike, q: ComplexLike, mu = 1): Complex {
  const k = k0PerNm(energyEv);
  const qc = toComplex(q);
  return csqrtUpper(csub(cscale(toComplex(eps), mu * k * k), cmul(qc, qc)));
}

/** Optional arguments of the single-interface amplitudes. */
export interface FresnelOptions {
  /** Sheet parameter s = Z0 sigma at the interface. Missing or null: no sheet. */
  s?: SheetLike;
  /** Relative permeability of the incidence medium. Default 1. */
  mu1?: number;
  /** Relative permeability of the transmission medium. Default 1. */
  mu2?: number;
}

/** TE denominator and the two k_z, shared by rS and tS. */
function teParts(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: FresnelOptions) {
  const mu1 = options.mu1 ?? 1;
  const mu2 = options.mu2 ?? 1;
  const a = cscale(kz(energyEv, eps1, q, mu1), mu2);
  const b = cscale(kz(energyEv, eps2, q, mu2), mu1);
  // The TE sheet term is k * s (not s / k).
  const sheet = cscale(sheetValue(options.s), mu1 * mu2 * k0PerNm(energyEv));
  return { a, b, sheet, denominator: cadd(cadd(a, b), sheet) };
}

/**
 * TE (s) reflection amplitude, book Eq. N.42:
 *   r_s = (mu2 kz1 - mu1 kz2 - mu1 mu2 k s) / (mu2 kz1 + mu1 kz2 + mu1 mu2 k s)
 */
export function rS(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: FresnelOptions = {}): Complex {
  const { a, b, sheet, denominator } = teParts(energyEv, q, eps1, eps2, options);
  return cdiv(csub(csub(a, b), sheet), denominator);
}

/** TE (s) transmission amplitude, book Eq. N.43: t_s = 2 mu2 kz1 / (same denominator) = 1 + r_s. */
export function tS(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: FresnelOptions = {}): Complex {
  const { a, denominator } = teParts(energyEv, q, eps1, eps2, options);
  return cdiv(cscale(a, 2), denominator);
}

/** TM numerator pieces and denominator, shared by rP and tP. */
function tmParts(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: FresnelOptions) {
  const e1 = toComplex(eps1);
  const e2 = toComplex(eps2);
  const a = kz(energyEv, e1, q, options.mu1 ?? 1);
  const b = kz(energyEv, e2, q, options.mu2 ?? 1);
  const aE2 = cmul(a, e2);
  const bE1 = cmul(b, e1);
  // The TM sheet term is kz1 kz2 s / k (not k * s).
  const sheet = cscale(cmul(cmul(a, b), sheetValue(options.s)), 1 / k0PerNm(energyEv));
  return { e1, e2, aE2, bE1, sheet, denominator: cadd(cadd(aE2, bE1), sheet) };
}

/**
 * TM (p) reflection amplitude of the in-plane field, book Eq. N.54, for
 * non-magnetic media (the Python r_p takes no permeabilities, and neither does
 * this: `options.mu1` / `options.mu2` are ignored here):
 *   r_p = (kz1 eps2 - kz2 eps1 + kz1 kz2 s/k) / (kz1 eps2 + kz2 eps1 + kz1 kz2 s/k)
 * Its pole is the TM mode of the interface.
 */
export function rP(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: Pick<FresnelOptions, 's'> = {}): Complex {
  const { aE2, bE1, sheet, denominator } = tmParts(energyEv, q, eps1, eps2, { s: options.s });
  return cdiv(cadd(csub(aE2, bE1), sheet), denominator);
}

/**
 * TM (p) transmission amplitude, book Eq. N.55:
 *   t_p = 2 kz1 eps2 / (same denominator) * sqrt(eps1 mu2 / (mu1 eps2))
 * The square root is the PRINCIPAL one, as in the Python (see the file header).
 */
export function tP(energyEv: number, q: ComplexLike, eps1: ComplexLike, eps2: ComplexLike, options: FresnelOptions = {}): Complex {
  const { e1, e2, aE2, denominator } = tmParts(energyEv, q, eps1, eps2, options);
  const mu1 = options.mu1 ?? 1;
  const mu2 = options.mu2 ?? 1;
  const normalisation = csqrt(cdiv(cscale(e1, mu2), cscale(e2, mu1)));
  return cmul(cdiv(cscale(aE2, 2), denominator), normalisation);
}

/**
 * Reflection amplitude of a slab b of thickness d in a medium a, book
 * Eq. 4.123, with r_ba = -r_ab (so: no sheets on the slab faces):
 *   r_aba = (r_ab + r_ba P) / (1 + r_ab r_ba P),  P = exp(2 i kz_b d)
 */
export function rSlab(rAb: ComplexLike, kzB: ComplexLike, dNm: number): Complex {
  const r = toComplex(rAb);
  const phase = cexpI(cscale(toComplex(kzB), 2 * dNm));
  const rBa = cneg(r);
  return cdiv(cadd(r, cmul(rBa, phase)), cadd(ONE, cmul(cmul(r, rBa), phase)));
}

/**
 * TM reflection amplitude air -> uniaxial crystal with its optic axis along z,
 * book Eqs. 4.115 and 4.122:
 *   kappa_e = sqrt(eps_perp k^2 - (eps_perp / eps_z) q^2)
 *   kappa_a = sqrt(k^2 - q^2)
 *   r = -(kappa_e / eps_perp - kappa_a) / (kappa_e / eps_perp + kappa_a)
 * Both roots on the Im >= 0 branch. Returns r and kappa_e; kappa_e plays the
 * part of k_z inside the crystal (pass it to rSlab).
 */
export function rPUniaxial(
  energyEv: number,
  q: ComplexLike,
  epsPerp: ComplexLike,
  epsZ: ComplexLike,
): { r: Complex; kappaE: Complex } {
  const k = k0PerNm(energyEv);
  const qc = toComplex(q);
  const q2 = cmul(qc, qc);
  const ePerp = toComplex(epsPerp);
  const kappaE = csqrtUpper(csub(cscale(ePerp, k * k), cmul(cdiv(ePerp, toComplex(epsZ)), q2)));
  const kappaA = csqrtUpper(csub({ re: k * k, im: 0 }, q2));
  const pE = cdiv(kappaE, ePerp);
  return { r: cneg(cdiv(csub(pE, kappaA), cadd(pE, kappaA))), kappaE };
}

/* ========================================================= reflection.py */

/** The four H_y-amplitude coefficients of one interface a|b. */
export interface InterfaceHy {
  /** Reflection, incident from a. */
  rAb: Complex;
  /** Reflection, incident from b. */
  rBa: Complex;
  /** Transmission a -> b. */
  tAb: Complex;
  /** Transmission b -> a. */
  tBa: Complex;
}

/**
 * H_y-amplitude Fresnel coefficients of one interface, from p = k_z / eps_perp
 * of the two media (1/nm) and the sheet parameter s/k (nm):
 *   g    = (s/k) p_a p_b
 *   D    = p_a + p_b + g
 *   r_ab = (p_a - p_b + g) / D      (= N.54 after multiplying by eps_a eps_b)
 *   r_ba = (p_b - p_a + g) / D
 *   t_ab = 2 p_a / D,  t_ba = 2 p_b / D     (N.55 without its square root)
 *
 * Without a sheet r_ba = -r_ab and t_ab t_ba = 1 - r_ab^2. With one, the sheet
 * current makes H_y jump, and the identities become
 *   t_ab = 1 - r_ba,  t_ba = 1 - r_ab,
 *   r_ab + r_ba = (s/k) p_b t_ab = (s/k) p_a t_ba,
 *   t_ab t_ba - r_ab r_ba = 1 - (r_ab + r_ba).
 */
export function interfaceHy(pa: ComplexLike, pb: ComplexLike, sOverK: SheetLike = 0): InterfaceHy {
  const a = toComplex(pa);
  const b = toComplex(pb);
  const g = cmul(sheetValue(sOverK), cmul(a, b));
  const denominator = cadd(cadd(a, b), g);
  return {
    rAb: cdiv(cadd(csub(a, b), g), denominator),
    rBa: cdiv(cadd(csub(b, a), g), denominator),
    tAb: cdiv(cscale(a, 2), denominator),
    tBa: cdiv(cscale(b, 2), denominator),
  };
}

/** Optional arguments of rpArrays. */
export interface RpOptions {
  /**
   * Out-of-plane permittivities of the N media, for uniaxial layers with the
   * optic axis along z. Omitted: every medium is isotropic.
   */
  epsZ?: readonly ComplexLike[];
  /**
   * Sheet parameters s = Z0 sigma at the N-1 interfaces, top to bottom. The
   * array may be shorter than N-1 and may hold null or undefined: every missing
   * entry is "no sheet", s = 0. (The Python builds this with
   * np.asarray(sheets, complex), which raises or yields NaN on None; that is
   * not reproduced.)
   */
  sheets?: readonly SheetLike[];
}

/**
 * Total r_p of a multilayer.
 *
 * Media 0 .. N-1 from top to bottom; 0 and N-1 are semi-infinite and the
 * N-2 layers between them have thickness d_j. Interface i separates media i and
 * i+1. The wave is incident from the top medium 0.
 *
 * Recurrence, from the bottom up, with R_{N-2} = r_{N-2,N-1}:
 *   R_i = r_{i,i+1} + t_{i,i+1} t_{i+1,i} R_{i+1} P_{i+1} / (1 - r_{i+1,i} R_{i+1} P_{i+1})
 *   P_j = exp(2 i k_zj d_j)        (round trip through layer j)
 * and r_p = R_0. With Im k_z >= 0, |P_j| <= 1, so thick and lossy layers are
 * numerically stable. The poles of r_p(q, omega) are the TM modes of the stack;
 * Im r_p is the loss function (book Eq. 4.38).
 *
 * @param energyEv hbar*omega in eV
 * @param q        in-plane wavevector in 1/nm, real or complex
 * @param eps      in-plane permittivities of the N media (N >= 2)
 * @param dNm      thicknesses of the N-2 inner layers, in nm
 * @throws RangeError when the array lengths do not describe one stack
 */
export function rpArrays(
  energyEv: number,
  q: ComplexLike,
  eps: readonly ComplexLike[],
  dNm: readonly number[],
  options: RpOptions = {},
): Complex {
  const n = eps.length;
  if (n < 2) throw new RangeError('a stack needs at least two media');
  if (dNm.length !== n - 2) throw new RangeError('need N-2 thicknesses for N media');
  if (options.epsZ && options.epsZ.length !== n) throw new RangeError('epsZ needs one entry per medium');
  const sheets = options.sheets;
  if (sheets && sheets.length > n - 1) throw new RangeError('at most N-1 sheets for N media');

  const k = k0PerNm(energyEv);
  const qc = toComplex(q);
  const q2 = cmul(qc, qc);
  const kzs: Complex[] = new Array(n);
  const p: Complex[] = new Array(n);
  for (let j = 0; j < n; j++) {
    const e = toComplex(eps[j]);
    const ez = options.epsZ ? toComplex(options.epsZ[j]) : e;
    // k_z = sqrt(e k^2 - (e/ez) q^2), Im >= 0; the ratio is exactly 1 when isotropic.
    const ratio = options.epsZ ? cdiv(e, ez) : ONE;
    kzs[j] = csqrtUpper(csub(cscale(e, k * k), cmul(ratio, q2)));
    p[j] = cdiv(kzs[j], e);
  }
  const sOverK = (i: number): Complex => cscale(sheetValue(sheets ? sheets[i] : null), 1 / k);

  let total = interfaceHy(p[n - 2], p[n - 1], sOverK(n - 2)).rAb;
  for (let i = n - 3; i >= 0; i--) {
    const { rAb, rBa, tAb, tBa } = interfaceHy(p[i], p[i + 1], sOverK(i));
    const roundTrip = cmul(total, cexpI(cscale(kzs[i + 1], 2 * dNm[i])));
    total = cadd(rAb, cdiv(cmul(cmul(tAb, tBa), roundTrip), csub(ONE, cmul(rBa, roundTrip))));
  }
  return total;
}

/**
 * rpArrays along a row of wavevectors q = qRe[i] + i qIm that share one energy
 * and one stack, written to outRe / outIm. Same recurrence, same branch, same
 * handling of missing sheets as rpArrays, and tested to agree with it; the
 * difference is only that it is written in scalar arithmetic and allocates
 * nothing per point, which is what makes a (q, omega) map of r_p affordable in
 * the browser. Use rpArrays for anything that is not a map.
 *
 * @param qIm a common imaginary part for the whole row (0 for the real axis)
 * @throws RangeError as rpArrays, and when the outputs are shorter than qRe
 */
export function rpRow(
  energyEv: number,
  qRe: ArrayLike<number>,
  qIm: number,
  eps: readonly ComplexLike[],
  dNm: readonly number[],
  options: RpOptions,
  outRe: Float64Array,
  outIm: Float64Array,
): void {
  const n = eps.length;
  if (n < 2) throw new RangeError('a stack needs at least two media');
  if (dNm.length !== n - 2) throw new RangeError('need N-2 thicknesses for N media');
  if (options.epsZ && options.epsZ.length !== n) throw new RangeError('epsZ needs one entry per medium');
  const sheets = options.sheets;
  if (sheets && sheets.length > n - 1) throw new RangeError('at most N-1 sheets for N media');
  if (outRe.length < qRe.length || outIm.length < qRe.length) throw new RangeError('outputs shorter than the row');

  const k = k0PerNm(energyEv);
  const k2 = k * k;
  // Per medium, independent of q: eps, and the ratio eps/eps_z (1 if isotropic).
  const eRe = new Float64Array(n);
  const eIm = new Float64Array(n);
  const ratioRe = new Float64Array(n);
  const ratioIm = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    const e = toComplex(eps[j]);
    const ratio = options.epsZ ? cdiv(e, toComplex(options.epsZ[j])) : ONE;
    eRe[j] = e.re;
    eIm[j] = e.im;
    ratioRe[j] = ratio.re;
    ratioIm[j] = ratio.im;
  }
  // Per interface: s/k.
  const skRe = new Float64Array(n - 1);
  const skIm = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const s = sheetValue(sheets ? sheets[i] : null);
    skRe[i] = s.re / k;
    skIm[i] = s.im / k;
  }
  const kzRe = new Float64Array(n);
  const kzIm = new Float64Array(n);
  const pRe = new Float64Array(n);
  const pIm = new Float64Array(n);

  for (let point = 0; point < qRe.length; point++) {
    const qr = qRe[point];
    const q2Re = qr * qr - qIm * qIm;
    const q2Im = 2 * qr * qIm;
    for (let j = 0; j < n; j++) {
      // z = e k^2 - (e/ez) q^2, then the Im >= 0 root as csqrtUpper takes it.
      // (Plain sqrt of the sum of squares rather than Math.hypot: z is of
      // order k^2, nowhere near over- or underflow, and hypot is several times
      // slower in a loop this hot.)
      const zRe = eRe[j] * k2 - (ratioRe[j] * q2Re - ratioIm[j] * q2Im);
      const zIm = eIm[j] * k2 - (ratioRe[j] * q2Im + ratioIm[j] * q2Re);
      const modulus = Math.sqrt(zRe * zRe + zIm * zIm);
      // One sqrt, the other component by division -- csqrt's cancellation-free
      // form, inlined. The pair of sqrts this replaced annihilated the smaller
      // component once |zIm| fell below ~1.5e-8|zRe|, and since the branch was
      // then chosen from that zero the root flipped sheet. On a map that drew
      // as a discontinuity in arg(r_p) along a line in the (q, E) plane.
      let re: number;
      let im: number;
      if (zRe === 0 && zIm === 0) { re = 0; im = 0; }
      else if (zRe >= 0) { const t = Math.sqrt((modulus + zRe) / 2); re = t; im = zIm / (2 * t); }
      else {
        const t = Math.sqrt((modulus - zRe) / 2);
        re = Math.abs(zIm) / (2 * t);
        im = (zIm < 0 || Object.is(zIm, -0)) ? -t : t;
      }
      if (im < 0) { re = -re; im = -im; }
      kzRe[j] = re;
      kzIm[j] = im;
      const d = eRe[j] * eRe[j] + eIm[j] * eIm[j];
      pRe[j] = (re * eRe[j] + im * eIm[j]) / d;
      pIm[j] = (im * eRe[j] - re * eIm[j]) / d;
    }

    let totalRe = 0;
    let totalIm = 0;
    for (let i = n - 2; i >= 0; i--) {
      const aRe = pRe[i], aIm = pIm[i], bRe = pRe[i + 1], bIm = pIm[i + 1];
      // g = (s/k) p_a p_b, D = p_a + p_b + g
      const abRe = aRe * bRe - aIm * bIm;
      const abIm = aRe * bIm + aIm * bRe;
      const gRe = skRe[i] * abRe - skIm[i] * abIm;
      const gIm = skRe[i] * abIm + skIm[i] * abRe;
      const dRe = aRe + bRe + gRe;
      const dIm = aIm + bIm + gIm;
      const dd = dRe * dRe + dIm * dIm;
      // r_ab = (p_a - p_b + g) / D
      let nRe = aRe - bRe + gRe;
      let nIm = aIm - bIm + gIm;
      const rAbRe = (nRe * dRe + nIm * dIm) / dd;
      const rAbIm = (nIm * dRe - nRe * dIm) / dd;
      if (i === n - 2) {
        totalRe = rAbRe;
        totalIm = rAbIm;
        continue;
      }
      // r_ba = (p_b - p_a + g) / D
      nRe = bRe - aRe + gRe;
      nIm = bIm - aIm + gIm;
      const rBaRe = (nRe * dRe + nIm * dIm) / dd;
      const rBaIm = (nIm * dRe - nRe * dIm) / dd;
      // t_ab = 2 p_a / D, t_ba = 2 p_b / D
      const tAbRe = 2 * (aRe * dRe + aIm * dIm) / dd;
      const tAbIm = 2 * (aIm * dRe - aRe * dIm) / dd;
      const tBaRe = 2 * (bRe * dRe + bIm * dIm) / dd;
      const tBaIm = 2 * (bIm * dRe - bRe * dIm) / dd;
      const ttRe = tAbRe * tBaRe - tAbIm * tBaIm;
      const ttIm = tAbRe * tBaIm + tAbIm * tBaRe;
      // X = R_{i+1} P_{i+1}, P = exp(2 i kz d)
      const thickness = 2 * dNm[i];
      const magnitude = Math.exp(-kzIm[i + 1] * thickness);
      const phRe = magnitude * Math.cos(kzRe[i + 1] * thickness);
      const phIm = magnitude * Math.sin(kzRe[i + 1] * thickness);
      const xRe = totalRe * phRe - totalIm * phIm;
      const xIm = totalRe * phIm + totalIm * phRe;
      // R_i = r_ab + t_ab t_ba X / (1 - r_ba X)
      const numRe = ttRe * xRe - ttIm * xIm;
      const numIm = ttRe * xIm + ttIm * xRe;
      const denRe = 1 - (rBaRe * xRe - rBaIm * xIm);
      const denIm = -(rBaRe * xIm + rBaIm * xRe);
      const den = denRe * denRe + denIm * denIm;
      totalRe = rAbRe + (numRe * denRe + numIm * denIm) / den;
      totalIm = rAbIm + (numIm * denRe - numRe * denIm) / den;
    }
    outRe[point] = totalRe;
    outIm[point] = totalIm;
  }
}

/**
 * What rpStack needs to know about a stack: its permittivities at an energy,
 * its inner thicknesses, and optionally the out-of-plane permittivities and the
 * sheets. Structural, so the mode solver's stack can be passed as it is.
 */
export interface ReflectionStack {
  /** Thicknesses of the N-2 inner layers, in nm. */
  readonly thicknesses: readonly number[];
  /** In-plane permittivities of the N media at this energy. */
  eps(energyEv: number): readonly ComplexLike[];
  /** Out-of-plane permittivities of the N media at this energy. */
  epsZ?(energyEv: number): readonly ComplexLike[];
  /** Sheet parameter s = Z0 sigma at interface i; null or undefined for none. */
  sheetAt?(interfaceIndex: number, energyEv: number): SheetLike;
}

/** Total r_p of a stack at one energy and one wavevector. See rpArrays. */
export function rpStack(stack: ReflectionStack, energyEv: number, q: ComplexLike): Complex {
  const eps = stack.eps(energyEv);
  const sheets: SheetLike[] = [];
  if (stack.sheetAt) {
    for (let i = 0; i < eps.length - 1; i++) sheets.push(stack.sheetAt(i, energyEv));
  }
  return rpArrays(energyEv, q, eps, stack.thicknesses, {
    epsZ: stack.epsZ ? stack.epsZ(energyEv) : undefined,
    sheets,
  });
}

/**
 * r_p on a grid: one row per energy, one column per wavevector. The stack's
 * permittivities and sheets are evaluated once per energy.
 */
export function rpMap(stack: ReflectionStack, energiesEv: readonly number[], qs: readonly ComplexLike[]): Complex[][] {
  return energiesEv.map(energyEv => {
    const eps = stack.eps(energyEv);
    const epsZ = stack.epsZ ? stack.epsZ(energyEv) : undefined;
    const sheets: SheetLike[] = [];
    if (stack.sheetAt) {
      for (let i = 0; i < eps.length - 1; i++) sheets.push(stack.sheetAt(i, energyEv));
    }
    return qs.map(q => rpArrays(energyEv, q, eps, stack.thicknesses, { epsZ, sheets }));
  });
}

/** Loss function L = Im r_p (book Eq. 4.38). */
export function lossFunction(r: Complex): number {
  return r.im;
}
