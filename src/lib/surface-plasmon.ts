/**
 * Surface-plasmon dispersion for planar layered media.
 *
 * The pure kernel behind the Heterostructures "Surface plasmons" module: the
 * lossless Drude permittivity, the transverse decay constant, the reflection
 * ratio that Economou writes as (1-R)/(1+R), and the bracketing root-finder
 * that turns a residual into a dispersion branch.
 *
 * Everything here is expressed in the normalized variables of
 *   E. N. Economou, "Surface Plasmons in Thin Films", Phys. Rev. 182, 539 (1969):
 *     u = omega / omega_p        q = k c / omega_p        d~ = d omega_p / c
 * so a branch is a curve u(q) and no dimensional constant enters.
 *
 * TWO UNIT SYSTEMS LIVE IN THIS FILE. The paragraph above describes the first
 * section only (normalized, dimensionless). The second section, at the bottom,
 * gives single-interface propagation and confinement lengths in PHYSICAL units
 * (eV, nm) for a lossy metal. See the banner there; the two must not be mixed.
 *
 * Extracted from the page script so it can be unit-tested; the page imports it.
 */

import { type Complex, cdiv, cmul, cscale, csqrt, csub } from './complex';

export interface PlasmonLayer {
  /** High-frequency permittivity. A pure dielectric has wpEv = 0. */
  epsInf: number;
  /** Plasma energy in eV. Zero for a dielectric. */
  wpEv: number;
}

/** Lossless Drude permittivity, eps(E) = epsInf - (wp/E)^2. */
export function epsilonLossless(layer: PlasmonLayer, energyEv: number): number {
  if (layer.wpEv <= 0) return layer.epsInf;
  if (energyEv <= 0) return Number.NaN;
  return layer.epsInf - (layer.wpEv * layer.wpEv) / (energyEv * energyEv);
}

/**
 * Transverse decay constant kappa = sqrt(q^2 - eps u^2), normalized to
 * omega_p/c. Returns null where the field is oscillatory rather than
 * evanescent (kappa^2 <= 0), which is where no bound mode exists.
 */
export function layerKappa(q: number, u: number, layer: PlasmonLayer, wp: number): number | null {
  const epsilon = epsilonLossless(layer, u * wp);
  const value = q * q - epsilon * u * u;
  if (!Number.isFinite(value) || value <= 0) return null;
  return Math.sqrt(value);
}

/**
 * The ratio x = (1 - R)/(1 + R) with R = -(kappa/eps)_metal / (kappa/eps)_dielectric,
 * i.e. the left-hand side of Economou's equations (3.17) and (3.23a).
 *
 * Returning this ratio rather than R itself is what keeps the film residuals
 * free of the pole at eps_metal -> 0, which would otherwise put a spurious root
 * at the bulk-plasmon frequency and swallow the lower branch.
 */
export function xRatioForPair(
  q: number,
  u: number,
  metal: PlasmonLayer,
  dielectric: PlasmonLayer,
  wp: number,
): number | null {
  const energyEv = u * wp;
  const epsMetal = epsilonLossless(metal, energyEv);
  const epsDielectric = epsilonLossless(dielectric, energyEv);
  const kappaMetal = layerKappa(q, u, metal, wp);
  const kappaDielectric = layerKappa(q, u, dielectric, wp);
  if (
    kappaMetal === null
    || kappaDielectric === null
    || !Number.isFinite(epsMetal)
    || !Number.isFinite(epsDielectric)
    || Math.abs(epsMetal) < 1e-10
    || Math.abs(epsDielectric) < 1e-10
  ) {
    return null;
  }
  const reflection = -((kappaMetal / epsMetal) / (kappaDielectric / epsDielectric));
  const denominator = 1 + reflection;
  if (!Number.isFinite(reflection) || Math.abs(denominator) < 1e-10) return null;
  return (1 - reflection) / denominator;
}

/** Hyperbolic cotangent, guarded at the origin. */
export function coth(value: number): number {
  const tanh = Math.tanh(value);
  if (Math.abs(tanh) < 1e-12) return value < 0 ? -1e12 : 1e12;
  return 1 / tanh;
}

/**
 * Residual of Economou's equation (3.23a) for a metal film of normalized
 * thickness `kpThickness` between two identical dielectric half-spaces (DMD).
 * The two signs select the two field symmetries; each has one root per q.
 */
export function dmdFilmResidual(
  q: number,
  u: number,
  metal: PlasmonLayer,
  dielectric: PlasmonLayer,
  wp: number,
  kpThickness: number,
  sign: 1 | -1,
): number | null {
  const x = xRatioForPair(q, u, metal, dielectric, wp);
  const km = layerKappa(q, u, metal, wp);
  if (x === null || km === null) return null;
  return x - sign * Math.exp(-km * kpThickness);
}

/**
 * Exact single-interface surface-plasmon frequency for a lossless Drude metal
 * (epsInf = 1) against a dielectric of permittivity `epsD`, in normalized
 * units. This is the d -> infinity limit of both film branches.
 *
 * From kappa_m/eps_m + kappa_d/eps_d = 0 with eps_m = 1 - 1/u^2:
 *     eps_d u^4 - u^2 [eps_d + q^2 (1 + eps_d)] + q^2 = 0,
 * whose lower root is the bound mode.
 */
export function singleInterfaceU(q: number, epsD: number): number {
  const b = epsD + q * q * (1 + epsD);
  const disc = b * b - 4 * epsD * q * q;
  if (disc < 0) return Number.NaN;
  return Math.sqrt((b - Math.sqrt(disc)) / (2 * epsD));
}

/**
 * Find every root of `residual` on [uMin, uMax] by scanning for sign changes
 * and bisecting each bracket. `residual` may return null where it is undefined
 * (no bound mode); those samples break the bracket rather than poisoning it.
 *
 * Roots closer together than 1e-4 are merged, so a curve that grazes zero does
 * not report a doublet.
 */
export function solveScalarRoots(
  residual: (u: number) => number | null,
  uMin: number,
  uMax: number,
  samples = 260,
): number[] {
  if (!Number.isFinite(uMin) || !Number.isFinite(uMax) || uMax <= uMin) return [];
  const roots: number[] = [];
  let previousU = uMin;
  let previousValue = residual(previousU);

  for (let i = 1; i <= samples; i++) {
    const u = uMin + (uMax - uMin) * i / samples;
    const value = residual(u);
    if (value === null || !Number.isFinite(value)) {
      previousU = u;
      previousValue = null;
      continue;
    }
    if (Math.abs(value) < 1e-7) {
      roots.push(u);
    } else if (previousValue !== null && Number.isFinite(previousValue) && previousValue * value < 0) {
      let lo = previousU;
      let hi = u;
      let flo = previousValue;
      for (let j = 0; j < 44; j++) {
        const mid = 0.5 * (lo + hi);
        const fmid = residual(mid);
        if (fmid === null || !Number.isFinite(fmid)) break;
        if (Math.abs(fmid) < 1e-9) {
          lo = mid;
          hi = mid;
          break;
        }
        if (flo * fmid <= 0) {
          hi = mid;
        } else {
          lo = mid;
          flo = fmid;
        }
      }
      roots.push(0.5 * (lo + hi));
    }
    previousU = u;
    previousValue = value;
  }

  return roots
    .sort((a, b) => a - b)
    .filter((root, index, sorted) => index === 0 || Math.abs(root - sorted[index - 1]) > 1e-4);
}

/* ==========================================================================
 * SECTION 2 — PHYSICAL UNITS (eV, nm), COMPLEX PERMITTIVITY
 * ==========================================================================
 *
 * This file holds two unit systems. They must not be mixed.
 *
 *   Section 1 (everything above this banner): Economou's NORMALIZED variables
 *     u = omega/omega_p, q = k c/omega_p, d~ = d omega_p/c. Dimensionless,
 *     lossless, real arithmetic, no dimensional constant.
 *       epsilonLossless, layerKappa, xRatioForPair, coth, dmdFilmResidual,
 *       singleInterfaceU, solveScalarRoots
 *
 *   Section 2 (everything below this banner): PHYSICAL units. Photon energy
 *     E = hbar*omega in eV, lengths in nm, wave vectors in 1/nm, and hbar*c
 *     enters explicitly. Lossy, complex arithmetic.
 *       HBARC_EV_NM, vacuumWavenumberPerNm, epsilonDrude, sppBoundModeExists,
 *       interfaceWavevectorPerNm, interfaceKappaPerNm, interfaceLengthsNm,
 *       interfaceLengthsSmallLossNm
 *
 * A `q` or `kappa` from section 1 is in units of omega_p/c; a `q` or `kappa`
 * from section 2 is in 1/nm. Passing one to the other is a silent error: the
 * conversion is q[1/nm] = q[normalized] * (hbar omega_p [eV]) / HBARC_EV_NM.
 *
 * Geometry and conventions for section 2: a single planar interface, with a
 * dielectric eps1 (real, > 0) filling z > 0 and a metal eps2 (complex) filling
 * z < 0. Time dependence exp(-i omega t), so a lossy medium has Im eps > 0 and
 * a forward-decaying wave has Im q > 0. Every square root is the principal
 * one, which gives Im q >= 0 and Re kappa >= 0 for a passive metal.
 *
 * EXISTENCE OF THE MODE. A bound surface plasmon polariton exists at a single
 * interface only when Re eps2 < -eps1. The closed form
 *     q = k0 sqrt(eps1 eps2 / (eps1 + eps2))                        (1.32)
 * is obtained by SQUARING the pole condition kappa1/eps1 + kappa2/eps2 = 0, so
 * it also admits the spurious root kappa1/kappa2 = +eps1/eps2. That root is the
 * ZERO of r_p (the radiative, Brewster branch), not its pole. Unguarded, the
 * formulas below return perfectly finite numbers there for a mode that does not
 * exist. Every function in this section therefore returns NaN outside the
 * window Re eps2 < -eps1, never a number.
 */

/** hbar*c in eV nm. */
export const HBARC_EV_NM = 197.3269804;

/** A Drude layer with damping. Plasma energy and damping rate both in eV. */
export interface DrudeLayer extends PlasmonLayer {
  /** Damping hbar*gamma in eV. Zero for a lossless metal. */
  gammaEv: number;
}

/** The four lengths of a single-interface SPP, all in nm. See interfaceLengthsNm. */
export interface InterfaceLengthsNm {
  /** SPP wavelength, 2 pi / Re q. */
  lambdaSppNm: number;
  /** Propagation length: 1/e decay of the INTENSITY along the interface. */
  lPropNm: number;
  /** Penetration into the dielectric: 1/e decay of the FIELD AMPLITUDE. */
  zetaDNm: number;
  /** Penetration into the metal: 1/e decay of the FIELD AMPLITUDE. */
  zetaMNm: number;
}

const NAN_COMPLEX: Complex = { re: Number.NaN, im: Number.NaN };
const NAN_LENGTHS: InterfaceLengthsNm = {
  lambdaSppNm: Number.NaN,
  lPropNm: Number.NaN,
  zetaDNm: Number.NaN,
  zetaMNm: Number.NaN,
};

/** A length 1/x in nm, or NaN where x is not a positive finite number. */
function inverseLength(x: number): number {
  return Number.isFinite(x) && x > 0 ? 1 / x : Number.NaN;
}

/** Vacuum wavenumber k0 = E / (hbar c) in 1/nm, for a photon energy in eV. */
export function vacuumWavenumberPerNm(energyEv: number): number {
  if (!Number.isFinite(energyEv) || energyEv <= 0) return Number.NaN;
  return energyEv / HBARC_EV_NM;
}

/**
 * Drude permittivity with damping, eps(E) = epsInf - wp^2 / (E (E + i gamma)),
 * with E, wp and gamma in eV. Im eps >= 0 for gamma >= 0, as exp(-i omega t)
 * requires. A layer with wpEv <= 0 is a pure dielectric and returns epsInf.
 *
 * The undamped epsilonLossless of section 1 is the gammaEv = 0 limit of this.
 */
export function epsilonDrude(layer: DrudeLayer, energyEv: number): Complex {
  if (layer.wpEv <= 0) return { re: layer.epsInf, im: 0 };
  if (!Number.isFinite(energyEv) || energyEv <= 0) return { ...NAN_COMPLEX };
  // wp^2 / (E^2 + i E gamma) = wp^2 (E - i gamma) / (E (E^2 + gamma^2))
  const wp2 = layer.wpEv * layer.wpEv;
  const denominator = energyEv * (energyEv * energyEv + layer.gammaEv * layer.gammaEv);
  return {
    re: layer.epsInf - (wp2 * energyEv) / denominator,
    im: (wp2 * layer.gammaEv) / denominator,
  };
}

/**
 * Whether a bound SPP exists at the eps1 | eps2 interface: Re eps2 < -eps1,
 * with eps1 real and positive. This is the guard that keeps the Brewster root
 * of the squared dispersion relation out of every result below.
 */
export function sppBoundModeExists(eps1: number, eps2: Complex): boolean {
  return Number.isFinite(eps1)
    && eps1 > 0
    && Number.isFinite(eps2.re)
    && Number.isFinite(eps2.im)
    && eps2.re < -eps1;
}

/**
 * Complex in-plane wave vector q = k0 sqrt(eps1 eps2 / (eps1 + eps2)) in 1/nm.
 * NaN (both parts) where no bound mode exists.
 */
export function interfaceWavevectorPerNm(energyEv: number, eps1: number, eps2: Complex): Complex {
  const k0 = vacuumWavenumberPerNm(energyEv);
  if (!Number.isFinite(k0) || !sppBoundModeExists(eps1, eps2)) return { ...NAN_COMPLEX };
  const ratio = cdiv(cscale(eps2, eps1), { re: eps1 + eps2.re, im: eps2.im });
  return cscale(csqrt(ratio), k0);
}

/**
 * Out-of-plane decay constants kappa_j = sqrt(q^2 - eps_j k0^2) in 1/nm, for
 * the dielectric (j = 1) and the metal (j = 2). The fields go as
 * exp(-kappa_1 z) for z > 0 and exp(+kappa_2 z) for z < 0. NaN where no bound
 * mode exists.
 */
export function interfaceKappaPerNm(
  energyEv: number,
  eps1: number,
  eps2: Complex,
): { dielectric: Complex; metal: Complex } {
  const q = interfaceWavevectorPerNm(energyEv, eps1, eps2);
  if (!Number.isFinite(q.re)) return { dielectric: { ...NAN_COMPLEX }, metal: { ...NAN_COMPLEX } };
  const k0 = vacuumWavenumberPerNm(energyEv);
  const q2 = cmul(q, q);
  const k02 = k0 * k0;
  return {
    dielectric: csqrt({ re: q2.re - eps1 * k02, im: q2.im }),
    metal: csqrt(csub(q2, cscale(eps2, k02))),
  };
}

/**
 * Exact SPP lengths at a single interface, in nm, from the complex q and kappa:
 *
 *   lambdaSppNm = 2 pi / Re q
 *   lPropNm     = 1 / (2 Im q)        INTENSITY 1/e length
 *   zetaDNm     = 1 / Re kappa_1      FIELD-AMPLITUDE 1/e depth, dielectric
 *   zetaMNm     = 1 / Re kappa_2      FIELD-AMPLITUDE 1/e depth, metal
 *
 * MIND THE FACTOR OF TWO. By long-standing convention in this field the
 * propagation length is quoted for the intensity, which decays as
 * exp(-2 Im q x), while the penetration depths are quoted for the field
 * amplitude, which decays as exp(-Re kappa |z|). The two are NOT the same kind
 * of length. To compare "how far it travels" with "how deep it reaches" on an
 * equal footing, either double lPropNm (amplitude) or halve the zetas
 * (intensity).
 *
 * Every entry is NaN where no bound mode exists (Re eps2 >= -eps1). lPropNm is
 * also NaN, not Infinity, where Im q is exactly zero: a lossless metal really
 * does have an infinite propagation length, but Infinity must not reach a
 * plotting routine. The other three stay finite there, because confinement is
 * set by Re eps2 and survives zero damping, whereas propagation length is set
 * by loss alone.
 */
export function interfaceLengthsNm(energyEv: number, eps1: number, eps2: Complex): InterfaceLengthsNm {
  const q = interfaceWavevectorPerNm(energyEv, eps1, eps2);
  if (!Number.isFinite(q.re) || !Number.isFinite(q.im)) return { ...NAN_LENGTHS };
  const kappa = interfaceKappaPerNm(energyEv, eps1, eps2);
  return {
    lambdaSppNm: 2 * Math.PI * inverseLength(q.re),
    lPropNm: 0.5 * inverseLength(q.im),
    zetaDNm: inverseLength(kappa.dielectric.re),
    zetaMNm: inverseLength(kappa.metal.re),
  };
}

/**
 * Small-loss closed forms for the same four lengths, for comparison with
 * interfaceLengthsNm. With eps2 = e' + i e'' and f = eps1 e' / (eps1 + e'):
 *
 *   Q'  = k0 sqrt(f)                      lambdaSppNm = 2 pi / Q'
 *   Q'' = (k0 / 2) f^1.5 e'' / e'^2       lPropNm     = 1 / (2 Q'')
 *   zetaDNm = sqrt((|e'| - eps1) / eps1^2) / k0
 *   zetaMNm = sqrt((|e'| - eps1) / e'^2)  / k0
 *
 * These assume |e'| >> e''. They are accurate well below the surface-plasmon
 * resonance and fail near it, where e' -> -eps1 and e'' is no longer small
 * compared with |e' + eps1|; there the approximate lPropNm and zetas go to zero
 * while the exact ones do not.
 *
 * Same conventions as the exact forms (lPropNm is an intensity length, the
 * zetas are field-amplitude depths) and the same guards: NaN where no bound
 * mode exists, and NaN rather than Infinity for lPropNm where e'' is not
 * positive. The zetas depend on e' alone, so zetaDNm / zetaMNm = |e'| / eps1.
 */
export function interfaceLengthsSmallLossNm(
  energyEv: number,
  eps1: number,
  eps2: Complex,
): InterfaceLengthsNm {
  const k0 = vacuumWavenumberPerNm(energyEv);
  if (!Number.isFinite(k0) || !sppBoundModeExists(eps1, eps2)) return { ...NAN_LENGTHS };
  const e1 = eps2.re;
  const e2 = eps2.im;
  const f = (eps1 * e1) / (eps1 + e1); // positive inside the bound window
  const qRe = k0 * Math.sqrt(f);
  const qIm = 0.5 * k0 * Math.pow(f, 1.5) * e2 / (e1 * e1);
  const excess = Math.abs(e1) - eps1; // positive inside the bound window
  return {
    lambdaSppNm: 2 * Math.PI * inverseLength(qRe),
    lPropNm: 0.5 * inverseLength(qIm),
    zetaDNm: Math.sqrt(excess) / (eps1 * k0),
    zetaMNm: Math.sqrt(excess) / (Math.abs(e1) * k0),
  };
}
