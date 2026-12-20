/**
 * Guided TM and TE modes of a planar multilayer, by the transfer-matrix method.
 *
 * A port of `scripts/spp/multilayer.py` from the SP_propagation sources
 * (theory: P. A. D. Gonçalves and N. M. R. Peres, "An Introduction to Graphene
 * Plasmonics", Ch. 3, and P. Yeh, "Optical Waves in Layered Media", Wiley
 * 1988). It generalises the single interface (N = 2, closed form in
 * `surface-plasmon.ts`) and the thin film (N = 3) to any number of media:
 *
 *     medium 0        semi-infinite  (top)     z < 0
 *     media 1..N-2    finite layers, d_1..d_{N-2}
 *     medium N-1      semi-infinite  (bottom)  z > z_{N-2}
 *
 * UNITS, everywhere in this file and in `spp-roots.ts`: photon energy
 * E = hbar*omega in eV, lengths in nm, wave vectors q and kappa in 1/nm,
 * permittivities relative and dimensionless. Time convention exp(-i omega t),
 * so a lossy medium has Im eps > 0 and a forward-decaying mode has Im q > 0.
 *
 * FORMALISM (TM: H = H_y(z) exp(i(q x - omega t)) y-hat). In medium j,
 * H_y'' = kappa_j^2 H_y with kappa_j^2 = (eps_perp/eps_z) q^2 - eps_perp k0^2.
 * H_y and E_x ~ (1/eps_perp) dH_y/dz are the tangential fields, so
 * psi = (H_y, H_y'/eps_perp) is continuous at every interface and a layer of
 * thickness d carries it with
 *
 *     U_j(d) = [[cosh(kappa_j d),            (eps_j/kappa_j) sinh(kappa_j d)],
 *               [(kappa_j/eps_j) sinh(kappa_j d),      cosh(kappa_j d)      ]].
 *
 * The top medium holds H_y = exp(+kappa_0 z), i.e. psi(0) = (1, kappa_0/eps_0);
 * the bottom medium holds H_y ~ exp(-kappa_{N-1}(z - z_{N-2})), i.e.
 * eps_{N-1} psi_2 + kappa_{N-1} psi_1 = 0 there. The mode condition is that
 * boundary function, `dispersion`. TE (E = E_y y-hat, non-magnetic) is the same
 * with psi = (E_y, E_y'), U_j = [[cosh, sinh/kappa], [kappa sinh, cosh]] and
 * F = psi_2 + kappa_{N-1} psi_1.
 *
 * ---------------------------------------------------------------------------
 * SIX THINGS THAT GO SILENTLY WRONG IN A PORT OF THIS. Each has a test.
 * ---------------------------------------------------------------------------
 *
 * 1. TWO DIFFERENT SQUARE-ROOT BRANCHES, and `complex.ts` carries both on
 *    purpose. Inner layers take the PRINCIPAL root `csqrt`, which is legitimate
 *    because F is even in the kappa of a finite layer (cosh is even and
 *    sinh/kappa is even), so no branch choice is needed there. The TWO OUTER
 *    MEDIA ONLY are overridden to kappa = -i k_z with Im k_z >= 0, i.e.
 *        kappa_outer = -i * csqrtUpper(eps k0^2 - (eps/eps_z) q^2),
 *    which is `csqrtUpper` (Im >= 0) of MINUS the inner argument, times -i.
 *    For a bound mode this coincides with the principal root, but off that
 *    sheet it does not, and getting the sign backwards turns bound modes into
 *    exponentially GROWING ones with no error raised anywhere — the mode
 *    function is odd under flipping both outer kappas, so the root finder still
 *    converges onto the same q and only `isBound` and the field profile reveal
 *    the damage. Pinned by `kappa` returning {re: 0, im: -sqrt(2)} (not
 *    +sqrt(2) i) for eps1 = 1, eps2 = -0.5, k0 = 1, q = i.
 *
 * 2. THE PER-LAYER EXPONENTIAL SCALING AND THE eps PREFACTOR. `layerMatrix`
 *    returns eps_j * exp(-Re(kappa_j d)) * U_j(d), not U_j(d): cosh and sinh
 *    each carry exp(-a) with a = Re(kappa_j d) >= 0, and the TM entries carry
 *    eps and eps^2. Both factors are non-zero, so the zeros of F are unchanged,
 *    but without the exponential a film of a few hundred nm overflows to
 *    Infinity, and without the eps prefactor F has a pole wherever a Drude
 *    metal crosses eps = 0 and the real-axis scan plants a spurious root at the
 *    screened plasma frequency. There is also a small-argument limit:
 *    sinh(x) exp(-a)/kappa degenerates to d exp(-a) for |x| <= 1e-8.
 *
 * 3. CONFINEMENT IS ONLY DEFINED IN THE OUTER MEDIA. 1/Re(kappa) of the first
 *    and last media are the amplitude 1/e penetration depths in nm, and that is
 *    what `penetrationDepthsNm` returns — two numbers, named, never an array.
 *    The INNER-layer kappa values are NOT penetration depths: inside a finite
 *    layer the field is a cosh/sinh combination of both signs, not a decaying
 *    exponential, and 1/Re(kappa_inner) is a number with no physical meaning.
 *    `kappa` returns all N of them because the transfer matrix needs them.
 *
 * 4. INTENSITY VERSUS AMPLITUDE. `propagationLengthNm` = 1/(2 Im q) is an
 *    INTENSITY 1/e length; the penetration depths 1/Re(kappa) are AMPLITUDE
 *    1/e depths. Different conventions, deliberately kept apart here and in
 *    `interfaceLengthsNm` of `surface-plasmon.ts`. A port that unifies them is
 *    off by exactly 2 on one of the two curves and no identity test notices.
 *
 * 5. SOLVING THE DISPERSION RELATION IS NOT FINDING A MODE. The single-
 *    interface closed form comes from SQUARING the pole condition
 *    eps2 kappa1 + eps1 kappa2 = 0, so it also satisfies
 *    eps2 kappa1 = +eps1 kappa2 — the ZERO of r_p (the radiative Brewster
 *    branch), not its pole. Concretely eps1 = 1, eps2 = -2, k0 = 1 gives
 *    q = sqrt(2), kappa1 = 1 and kappa2 = +-2; both signs satisfy the squared
 *    relation, only kappa2 = +2 is a mode, and kappa2 = -2 is a field growing
 *    without bound away from the interface. Always check the residual
 *    (`dispersion`) AND the branch (`isBound`) before calling a q a mode.
 *
 * 6. ARGUMENT ORDER. `realModesAtQ` takes q FIRST; every other method on this
 *    class takes the photon energy first. That asymmetry is in the Python and
 *    is kept, because the two scans sweep different variables.
 *
 * ---------------------------------------------------------------------------
 * DELIBERATE DEVIATIONS FROM THE PYTHON
 * ---------------------------------------------------------------------------
 * - `fieldProfile` is NOT a faithful port. The Python builds the layer-start
 *   vectors and the in-layer field with BARE `cosh`/`sinh`, with none of the
 *   exp(-a) scaling its own mode function uses, so it returns Infinity/NaN
 *   fields for stacks whose modes solve perfectly well (a few hundred nm of
 *   silver is enough). Here every amplitude is carried with its real exponent
 *   in a separate `logScale` and the two are only ever recombined as a
 *   DIFFERENCE against the normalisation point, so a point far below the
 *   maximum underflows to zero — which is the right answer — instead of
 *   overflowing. It also recomputed kappa for TE WITHOUT the outer-medium
 *   branch correction of item 1, disagreeing with the mode function it is
 *   supposed to be plotting; here both go through the one `kappa`.
 * - When `epsZ` is absent the anisotropy ratio eps_perp/eps_z is EXACTLY 1,
 *   not eps/eps computed by division: complex division by Smith's algorithm
 *   (what numpy does) leaves ~1e-17 of spurious anisotropy in the imaginary
 *   part, and at eps = 0 — a lossless Drude metal exactly at its screened
 *   plasma frequency — it is 0/0 = NaN for a layer that is perfectly isotropic.
 * - An inner thickness must be finite and positive. The Python's
 *   `d_nm is None or d_nm <= 0` lets NaN and Infinity through, since neither
 *   compares <= 0.
 * - Lengths return NaN, never Infinity or a negative number, where the
 *   underlying rate is not positive and finite — the same discipline as
 *   `interfaceLengthsNm`.
 *
 * FAILURE CHANNELS, inherited from `spp-roots.ts` and kept distinct: a stack
 * with no mode in the scanned window gives an EMPTY array from `realModes` /
 * `realModesAtQ`; a solver that gives up THROWS `NoConvergenceError` from
 * `findMode`, or leaves NaN from `trackMode` onward. "No mode" and "the solver
 * failed" are never the same value, and neither is ever zero.
 */

import {
  type Complex,
  cabs,
  cadd,
  cdiv,
  cdivRobust,
  cmul,
  cneg,
  cscale,
  csqrt,
  csqrtUpper,
  csub,
} from './complex';
import {
  type ComplexRootOptions,
  type TrackOptions,
  complexRoot,
  realRoots,
  trackRoot,
} from './spp-roots';
import { vacuumWavenumberPerNm } from './surface-plasmon';

/* ------------------------------------------------------------------ types */

/** A permittivity: a constant (real or complex) or a function of E in eV. */
export type EpsLike = number | Complex | ((energyEv: number) => number | Complex);

/**
 * A conducting sheet at an interface, as the dimensionless s = Z0 * sigma.
 * `null` (or a zero value) means no sheet.
 */
export type SheetLike = number | Complex | ((energyEv: number) => number | Complex) | null;

/** TM (p, H_y) or TE (s, E_y). */
export type Polarization = 'TM' | 'TE';

/** One medium of the stack. */
export interface Layer {
  /** In-plane (eps_perp) relative permittivity, constant or dispersive. */
  eps: EpsLike;
  /** Thickness in nm. Omitted or null for the two semi-infinite outer media. */
  dNm?: number | null;
  /** Label for plots and printouts. */
  name?: string;
  /**
   * Out-of-plane permittivity of a uniaxial layer (optic axis along z, e.g.
   * hBN). Omitted or null means isotropic, and then the ratio eps_perp/eps_z
   * is taken as exactly 1 rather than divided out — see the header.
   */
  epsZ?: EpsLike | null;
}

/**
 * The 2x2 transfer matrix of one finite layer, in the scaled form of
 * `layerMatrix` (eps prefactor and exp(-Re(kappa d)) folded in). Acting on
 * psi = (H_y, H_y'/eps_perp) for TM, (E_y, E_y') for TE.
 */
export interface LayerMatrix {
  m11: Complex;
  m12: Complex;
  m21: Complex;
  m22: Complex;
}

/** Field components of a TM mode on a z grid, normalised to max |E_x| = 1. */
export interface FieldProfileTM {
  pol: 'TM';
  /** The z grid handed in, in nm; the top interface is at z = 0. */
  zNm: number[];
  hy: Complex[];
  ex: Complex[];
  ez: Complex[];
}

/** Field components of a TE mode on a z grid, normalised to max |E_y| = 1. */
export interface FieldProfileTE {
  pol: 'TE';
  zNm: number[];
  ey: Complex[];
  hx: Complex[];
  hz: Complex[];
}

export type FieldProfile = FieldProfileTM | FieldProfileTE;

/** Amplitude 1/e penetration depths into the two semi-infinite media, in nm. */
export interface PenetrationDepthsNm {
  /** 1/Re(kappa_0), into the top medium (z < 0). */
  topNm: number;
  /** 1/Re(kappa_{N-1}), into the bottom medium. */
  bottomNm: number;
}

export interface RealModeScanOptions {
  /** Grid samples over the scanned interval. */
  n?: number;
  /** Pole-rejection factor handed to `realRoots`. */
  relTol?: number;
}

/* -------------------------------------------------------------- constants */

/** Grid samples of `realModes` (Python `real_modes(..., n=4000)`). */
export const REAL_MODES_N = 4000;

/** Grid samples of `realModesAtQ` (Python `real_modes_at_q(..., n=3000)`). */
export const REAL_MODES_AT_Q_N = 3000;

/**
 * |kappa d| below which sinh(kappa d)/kappa is replaced by its limit d.
 * Python's `if abs(x) > 1e-8`.
 */
export const SMALL_ARGUMENT = 1e-8;

const ONE: Complex = { re: 1, im: 0 };

/* ---------------------------------------------------------------- helpers */

/** exp(z). Not in complex.ts, and needed only by the scaled hyperbolics. */
function cexp(z: Complex): Complex {
  const r = Math.exp(z.re);
  return { re: r * Math.cos(z.im), im: r * Math.sin(z.im) };
}

/** -i * z, the rotation that turns k_z into kappa in the outer media. */
function mulMinusI(z: Complex): Complex {
  return { re: z.im, im: -z.re };
}

/** +i * z, for the sheet jumps. */
function mulI(z: Complex): Complex {
  return { re: -z.im, im: z.re };
}

/** A length 1/x in nm, or NaN where x is not a positive finite number. */
function inverseLength(x: number): number {
  return Number.isFinite(x) && x > 0 ? 1 / x : Number.NaN;
}

function resolveEps(value: EpsLike, energyEv: number): Complex {
  const v = typeof value === 'function' ? value(energyEv) : value;
  return typeof v === 'number' ? { re: v, im: 0 } : { re: v.re, im: v.im };
}

/** In-plane permittivity eps_perp of a layer at E [eV]. */
export function epsAt(layer: Layer, energyEv: number): Complex {
  return resolveEps(layer.eps, energyEv);
}

/** Out-of-plane permittivity eps_z; equals `epsAt` for an isotropic layer. */
export function epsZAt(layer: Layer, energyEv: number): Complex {
  if (layer.epsZ === undefined || layer.epsZ === null) return resolveEps(layer.eps, energyEv);
  return resolveEps(layer.epsZ, energyEv);
}

/**
 * The anisotropy ratio eps_perp / eps_z that multiplies q^2 in kappa^2.
 *
 * EXACTLY 1 for an isotropic layer — see the header: dividing eps by itself
 * injects ~1e-17 of imaginary anisotropy, and is 0/0 = NaN at eps = 0, which a
 * lossless Drude metal hits exactly at its screened plasma frequency.
 */
export function epsRatioAt(layer: Layer, energyEv: number): Complex {
  if (layer.epsZ === undefined || layer.epsZ === null) return { re: 1, im: 0 };
  return cdiv(epsAt(layer, energyEv), epsZAt(layer, energyEv));
}

/** `%g`-ish, for `describe` only. */
function formatThickness(d: number): string {
  if (!Number.isFinite(d)) return String(d);
  return String(Number(d.toPrecision(6)));
}

/* --------------------------------------------------- the scaled hyperbolics
 *
 * cosh(kappa d) and sinh(kappa d), each multiplied by exp(-a) with
 * a = Re(kappa d). Item 2 of the header: without this a thick layer overflows.
 * Written exactly as the Python writes it — exp(x - a) has unit modulus and
 * exp(-x - a) has modulus exp(-2a), so nothing larger than 1 ever appears.
 */
interface ScaledHyperbolic {
  /** cosh(kappa d) exp(-a). */
  ch: Complex;
  /** sinh(kappa d) exp(-a). */
  sh: Complex;
  /** sinh(kappa d) exp(-a) / kappa, with the small-argument limit d exp(-a). */
  shOverKappa: Complex;
  /** a = Re(kappa d), the exponent that was stripped. >= 0 for Re kappa >= 0. */
  logScale: number;
}

function scaledHyperbolic(kappa: Complex, dNm: number): ScaledHyperbolic {
  const x = cscale(kappa, dNm);
  const a = x.re;
  const ePlus = cexp({ re: x.re - a, im: x.im }); // exp(x - a), |.| = 1
  const eMinus = cexp({ re: -x.re - a, im: -x.im }); // exp(-x - a), |.| = exp(-2a)
  const ch = cscale(cadd(ePlus, eMinus), 0.5);
  const sh = cscale(csub(ePlus, eMinus), 0.5);
  const shOverKappa = cabs(x) > SMALL_ARGUMENT
    ? cdivRobust(sh, kappa)
    : { re: dNm * Math.exp(-a), im: 0 };
  return { ch, sh, shOverKappa, logScale: a };
}

/**
 * Transfer matrix of one finite layer, scaled: eps^(0 or 1) and exp(-a) folded
 * in. For TM this returns eps * exp(-a) * U(d) and for TE exp(-a) * U(d), with
 * U the textbook matrix in the header. Two identities follow and both are
 * tested, because neither needs any reference data:
 *
 *   det M = M11 M22 - M12 M21 = eps^2 exp(-2a)  (TM),  exp(-2a)  (TE)
 *   M(d1) M(d2) = eps * M(d1 + d2)              (TM),  M(d1 + d2) (TE)
 *
 * The extra eps in the TM composition law is the prefactor, not an error: U
 * composes exactly, and the prefactor multiplies once per matrix.
 */
export function layerMatrix(
  epsPerp: Complex,
  kappa: Complex,
  dNm: number,
  pol: Polarization = 'TM',
): LayerMatrix {
  const { ch, sh, shOverKappa } = scaledHyperbolic(kappa, dNm);
  if (pol !== 'TM') {
    return { m11: ch, m12: shOverKappa, m21: cmul(kappa, sh), m22: ch };
  }
  const epsCh = cmul(epsPerp, ch);
  return {
    m11: epsCh,
    m12: cmul(cmul(epsPerp, epsPerp), shOverKappa),
    m21: cmul(kappa, sh),
    m22: epsCh,
  };
}

/**
 * INTENSITY 1/e propagation length L = 1/(2 Im q), in nm. See item 4 of the
 * header: this is not the same kind of length as a penetration depth.
 *
 * NaN — never Infinity — where Im q is not positive and finite: a lossless
 * stack really does propagate forever, but Infinity must not reach a plot.
 */
export function propagationLengthNm(q: Complex): number {
  return inverseLength(2 * q.im);
}

/* ------------------------------------------------------------------ Stack */

/**
 * A planar multilayer: semi-infinite top, finite layers, semi-infinite bottom,
 * listed from the top (z < 0) downwards.
 *
 * Four validation rules, from the Python's `__post_init__`, all throwing
 * `RangeError` where it raises `ValueError`:
 *   1. at least two media;
 *   2. the first and last must be semi-infinite (no `dNm`);
 *   3. every inner layer needs a finite `dNm` > 0;
 *   4. `sheets`, when given, needs exactly one entry per interface (N - 1).
 */
export class Stack {
  readonly layers: readonly Layer[];

  /**
   * Optional conducting sheets at the N-1 interfaces; entry i sits between
   * media i and i+1, as the dimensionless s = Z0 sigma.
   */
  readonly sheets: readonly SheetLike[] | null;

  constructor(layers: readonly Layer[], sheets: readonly SheetLike[] | null = null) {
    if (layers.length < 2) throw new RangeError('a stack needs at least two media');
    const last = layers[layers.length - 1];
    if (layers[0].dNm !== undefined && layers[0].dNm !== null) {
      throw new RangeError('top and bottom media must be semi-infinite (no dNm)');
    }
    if (last.dNm !== undefined && last.dNm !== null) {
      throw new RangeError('top and bottom media must be semi-infinite (no dNm)');
    }
    for (let j = 1; j < layers.length - 1; j++) {
      const d = layers[j].dNm;
      // Tightened from the Python, which lets NaN and Infinity through.
      if (d === undefined || d === null || !Number.isFinite(d) || d <= 0) {
        throw new RangeError(`inner layer ${JSON.stringify(layers[j].name ?? '')} needs a finite dNm > 0`);
      }
    }
    if (sheets !== null && sheets.length !== layers.length - 1) {
      throw new RangeError(`sheets needs one entry per interface (${layers.length - 1}), got ${sheets.length}`);
    }
    this.layers = layers;
    this.sheets = sheets;
  }

  /* -------------------------------------------------------------- geometry */

  /** Number of media, the two semi-infinite ones included. */
  get nMedia(): number {
    return this.layers.length;
  }

  /** Thicknesses of the finite layers, in nm. Empty for N = 2. */
  get thicknessesNm(): number[] {
    return this.layers.slice(1, -1).map(l => l.dNm as number);
  }

  /** Interface positions in nm: 0, d1, d1+d2, ... — N-1 of them. */
  get zInterfacesNm(): number[] {
    const out = [0];
    let z = 0;
    for (const d of this.thicknessesNm) {
      z += d;
      out.push(z);
    }
    return out;
  }

  /** One-line description, e.g. `air / Ag(20 nm) / SiO2(15 nm) / air`. */
  describe(): string {
    return this.layers
      .map(l => {
        const name = l.name || '?';
        return l.dNm === undefined || l.dNm === null ? name : `${name}(${formatThickness(l.dNm)} nm)`;
      })
      .join(' / ');
  }

  /** The medium index 0..N-1 that contains z; `np.searchsorted(zi, z, 'right')`. */
  layerIndexAt(zNm: number): number {
    const zi = this.zInterfacesNm;
    let lo = 0;
    let hi = zi.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (zNm < zi[mid]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }

  /* --------------------------------------------------------------- physics */

  /** In-plane permittivities of all media at E [eV]. */
  eps(energyEv: number): Complex[] {
    return this.layers.map(l => epsAt(l, energyEv));
  }

  /** Out-of-plane permittivities of all media at E [eV]. */
  epsZ(energyEv: number): Complex[] {
    return this.layers.map(l => epsZAt(l, energyEv));
  }

  /** The dimensionless sheet parameter s = Z0 sigma at interface i. */
  sheetAt(i: number, energyEv: number): Complex {
    const s = this.sheets?.[i];
    if (s === undefined || s === null) return { re: 0, im: 0 };
    return resolveEps(s as EpsLike, energyEv);
  }

  /**
   * Decay constants of EVERY medium, in 1/nm:
   *
   *     kappa_j^2 = (eps_perp/eps_z) q^2 - eps_perp k0^2
   *
   * with the PRINCIPAL root for the inner layers (the mode function is even in
   * them, so no branch choice is needed) and, for the two OUTER media only,
   * kappa = -i k_z with Im k_z >= 0 — the bound/outgoing branch, which equals
   * the principal root for a bound mode and differs from it elsewhere. Item 1
   * of the header; this is the single highest-risk line in the port.
   *
   * TE uses eps_perp alone, as if eps_z = eps_perp.
   *
   * THE INNER VALUES ARE NOT PENETRATION DEPTHS. 1/Re(kappa) means something
   * only in the two semi-infinite media; use `penetrationDepthsNm` for that.
   * They are returned because the transfer matrix needs them.
   */
  kappa(energyEv: number, q: Complex, pol: Polarization = 'TM'): Complex[] {
    const k0 = vacuumWavenumberPerNm(energyEv);
    const k2 = k0 * k0;
    const q2 = cmul(q, q);
    const n = this.layers.length;
    const out: Complex[] = new Array(n);
    for (let j = 0; j < n; j++) {
      const e = epsAt(this.layers[j], energyEv);
      const ratio = pol === 'TM' ? epsRatioAt(this.layers[j], energyEv) : ONE;
      const arg = csub(cmul(ratio, q2), cscale(e, k2)); // (eps/eps_z) q^2 - eps k0^2
      out[j] = j === 0 || j === n - 1 ? mulMinusI(csqrtUpper(cneg(arg))) : csqrt(arg);
    }
    return out;
  }

  /**
   * The mode function F(E, q): zero at a bound mode of the stack.
   *
   * Scaled as the header describes (eps and exp(-a) per layer), so only its
   * ZEROS are meaningful — its magnitude carries a product of permittivities
   * and exponentials and has no absolute scale. For real permittivities and
   * real q it is real, which is what lets `realModes` bracket sign changes.
   *
   * A zero is necessary, not sufficient: check `isBound` as well (item 5).
   */
  dispersion(energyEv: number, q: Complex, pol: Polarization = 'TM'): Complex {
    return this.boundaryFunction(energyEv, q, pol, false);
  }

  /**
   * The bottom-boundary function for a top-medium field exp(+kappa_0 z)
   * (`incident = false`: the reflected / bound part, whose zeros are the modes)
   * or exp(-kappa_0 z) (`incident = true`), propagated through the layers and
   * any sheets. The Python's `_G`.
   */
  private boundaryFunction(
    energyEv: number,
    q: Complex,
    pol: Polarization,
    incident: boolean,
  ): Complex {
    const tm = pol === 'TM';
    const k0 = vacuumWavenumberPerNm(energyEv);
    const eps = this.eps(energyEv);
    const kap = this.kappa(energyEv, q, pol);
    const n = this.layers.length;
    const sgn = incident ? -1 : 1;

    let psi: [Complex, Complex] = [
      tm ? eps[0] : { re: 1, im: 0 },
      cscale(kap[0], sgn),
    ];
    psi = this.applySheet(psi, 0, energyEv, k0, tm);

    const d = this.thicknessesNm;
    for (let j = 1; j <= d.length; j++) {
      const m = layerMatrix(eps[j], kap[j], d[j - 1], pol);
      psi = [
        cadd(cmul(m.m11, psi[0]), cmul(m.m12, psi[1])),
        cadd(cmul(m.m21, psi[0]), cmul(m.m22, psi[1])),
      ];
      psi = this.applySheet(psi, j, energyEv, k0, tm);
    }

    return tm
      ? cadd(cmul(eps[n - 1], psi[1]), cmul(kap[n - 1], psi[0]))
      : cadd(psi[1], cmul(kap[n - 1], psi[0]));
  }

  /**
   * The jump at interface i caused by a sheet s = Z0 sigma.
   *
   * TM: H_y is discontinuous by the sheet current, which in the scaled vector
   * psi = c (H_y, H_y'/eps) reads psi_1 += i (s/k0) psi_2.
   * TE: E_y' jumps by -i k0 s E_y, i.e. psi_2 += -i k0 s psi_1.
   */
  private applySheet(
    psi: [Complex, Complex],
    i: number,
    energyEv: number,
    k0: number,
    tm: boolean,
  ): [Complex, Complex] {
    const s = this.sheetAt(i, energyEv);
    if (s.re === 0 && s.im === 0) return psi;
    if (tm) {
      const f = mulI({ re: s.re / k0, im: s.im / k0 });
      return [cadd(psi[0], cmul(f, psi[1])), psi[1]];
    }
    const f = mulI(cscale(s, k0));
    return [psi[0], csub(psi[1], cmul(f, psi[0]))];
  }

  /**
   * Reflection amplitude of the whole stack for a wave incident from the top
   * medium, by the transfer matrix: r = -G(incident) / G(reflected). Its poles
   * are the zeros of `dispersion`. For two media it reduces to the book's
   * r_p = (k_z1 eps2 - k_z2 eps1)/(k_z1 eps2 + k_z2 eps1).
   *
   * The Python calls this `reflection_tm` although it takes a polarisation and
   * handles both; renamed here.
   */
  reflectionAmplitude(energyEv: number, q: Complex, pol: Polarization = 'TM'): Complex {
    const numerator = cneg(this.boundaryFunction(energyEv, q, pol, true));
    return cdivRobust(numerator, this.boundaryFunction(energyEv, q, pol, false));
  }

  /* --------------------------------------------------------------- solvers */

  /**
   * The complex root q of the mode function nearest `qGuess`, in 1/nm.
   *
   * @throws NoConvergenceError (from `spp-roots.ts`) if the secant iteration
   *         fails. It never returns NaN, and a returned q is not yet a mode —
   *         check `isBound`.
   */
  findMode(
    energyEv: number,
    qGuess: number | Complex,
    pol: Polarization = 'TM',
    options: ComplexRootOptions = {},
  ): Complex {
    return complexRoot(q => this.dispersion(energyEv, q, pol), qGuess, options);
  }

  /**
   * Every real root q in (qMin, qMax) that the grid resolves, for a LOSSLESS
   * stack (real permittivities, e.g. gamma = 0 for the metals). `qMin` should
   * exceed k0 sqrt(max eps of the outer media) for the roots to be bound.
   *
   * An empty array means nothing was found, which is the ordinary answer for a
   * structure with no bound mode in the window — not an error. See `realRoots`
   * for what a grid scan structurally cannot see.
   */
  realModes(
    energyEv: number,
    qMinPerNm: number,
    qMaxPerNm: number,
    pol: Polarization = 'TM',
    options: RealModeScanOptions = {},
  ): number[] {
    return realRoots(
      q => this.dispersion(energyEv, { re: q, im: 0 }, pol).re,
      qMinPerNm,
      qMaxPerNm,
      { n: options.n ?? REAL_MODES_N, relTol: options.relTol },
    );
  }

  /**
   * Every real root hbar*omega in (energyMinEv, energyMaxEv) at FIXED real q,
   * for a lossless stack. Gives the omega(q) branches without the back-bending
   * that trips a q scan.
   *
   * NOTE THE ARGUMENT ORDER: q comes FIRST here and nowhere else (item 6 of the
   * header). It is the Python's order and is kept so the two files read alike.
   */
  realModesAtQ(
    qPerNm: number,
    energyMinEv: number,
    energyMaxEv: number,
    pol: Polarization = 'TM',
    options: RealModeScanOptions = {},
  ): number[] {
    return realRoots(
      E => this.dispersion(E, { re: qPerNm, im: 0 }, pol).re,
      energyMinEv,
      energyMaxEv,
      { n: options.n ?? REAL_MODES_AT_Q_N, relTol: options.relTol },
    );
  }

  /**
   * True when Re kappa > 0 in BOTH outer media, i.e. the field decays away from
   * the stack on both sides. This is the guard that separates a mode from the
   * spurious branch of item 5; a q that solves `dispersion` but fails here is
   * not a mode, and nothing else in this file will tell you so.
   */
  isBound(energyEv: number, q: Complex, pol: Polarization = 'TM'): boolean {
    const kap = this.kappa(energyEv, q, pol);
    return kap[0].re > 0 && kap[kap.length - 1].re > 0;
  }

  /**
   * Amplitude 1/e penetration depths into the two semi-infinite media, in nm:
   * 1/Re(kappa_0) and 1/Re(kappa_{N-1}).
   *
   * Two named numbers and deliberately NOT an array over the layers — item 3 of
   * the header. NaN, not a negative number or Infinity, where Re kappa is not
   * positive (an unbound q); see item 4 for why these are not the same kind of
   * length as `propagationLengthNm`.
   */
  penetrationDepthsNm(energyEv: number, q: Complex, pol: Polarization = 'TM'): PenetrationDepthsNm {
    const kap = this.kappa(energyEv, q, pol);
    return {
      topNm: inverseLength(kap[0].re),
      bottomNm: inverseLength(kap[kap.length - 1].re),
    };
  }

  /**
   * Follow one mode while the structure changes: `makeStack(p)` builds the
   * stack for each parameter value in `params`, in order, and each root seeds
   * the next. The parameter steps must be small enough that the root moves
   * little between them.
   *
   * @returns q(p) in 1/nm, NaN from the first failure onward (see `trackRoot`).
   */
  trackMode(
    energyEv: number,
    qStart: number | Complex,
    makeStack: (p: number) => Stack,
    params: readonly number[],
    pol: Polarization = 'TM',
    options: TrackOptions = {},
  ): Complex[] {
    return trackRoot(
      (p, q) => makeStack(p).dispersion(energyEv, q, pol),
      params,
      qStart,
      options,
    );
  }

  /* ---------------------------------------------------------------- fields */

  /**
   * Field components of the mode (energyEv, q) on a z grid, in nm, with the top
   * interface at z = 0. Each component is normalised so that max |E_x| = 1 (TM)
   * or max |E_y| = 1 (TE) on the grid and the common phase is removed.
   *
   *   TM: hy, ex, ez   with E_x = -i/(omega eps0 eps_perp) dH_y/dz,
   *                         E_z = -q/(omega eps0 eps_z) H_y
   *   TE: ey, hx, hz
   *
   * NOT a faithful port — the two latent bugs listed in the header are fixed
   * here: every amplitude carries its real exponent separately and the two are
   * recombined only as a difference against the normalisation point, so a thick
   * stack underflows to zero instead of overflowing to Infinity/NaN; and TE
   * takes the same `kappa` (outer branch included) as the mode function rather
   * than a second, inconsistent one.
   *
   * Still inherited from the Python, and not a bug: psi = (u, u'/eps) divides
   * by eps_perp inside a finite layer, so the profile is singular for a layer
   * with eps_perp exactly 0. The mode function has no such pole.
   */
  fieldProfile(
    energyEv: number,
    q: Complex,
    zNm: readonly number[],
    pol: Polarization = 'TM',
  ): FieldProfile {
    const tm = pol === 'TM';
    const k0 = vacuumWavenumberPerNm(energyEv);
    const eps = this.eps(energyEv);
    const epsZ = this.epsZ(energyEv);
    const kap = this.kappa(energyEv, q, pol); // FIXED: TE used to bypass the outer branch
    const weight = (j: number): Complex => (tm ? eps[j] : ONE);
    const zi = this.zInterfacesNm;
    const d = this.thicknessesNm;
    const nLast = this.layers.length - 1;

    // psi = (u, u'/w) at z = 0 and at the bottom of every finite layer, with
    // the layer's exponential growth stripped into `startScale`.
    const start: Array<[Complex, Complex]> = [];
    const startScale: number[] = [];
    start.push(
      this.applySheet([{ re: 1, im: 0 }, cdivRobust(kap[0], weight(0))], 0, energyEv, k0, tm),
    );
    startScale.push(0);
    for (let j = 1; j <= d.length; j++) {
      const h = scaledHyperbolic(kap[j], d[j - 1]);
      const [u0, v0] = start[j - 1];
      const wv = cmul(weight(j), v0);
      const next: [Complex, Complex] = [
        cadd(cmul(u0, h.ch), cmul(wv, h.shOverKappa)),
        cadd(cdivRobust(cmul(cmul(u0, kap[j]), h.sh), weight(j)), cmul(v0, h.ch)),
      ];
      start.push(this.applySheet(next, j, energyEv, k0, tm));
      startScale.push(startScale[j - 1] + h.logScale);
    }

    const m = zNm.length;
    const ampU: Complex[] = new Array(m);
    const ampDu: Complex[] = new Array(m);
    const scale: number[] = new Array(m);
    const index: number[] = new Array(m);

    for (let i = 0; i < m; i++) {
      const z = zNm[i];
      const j = this.layerIndexAt(z);
      index[i] = j;
      if (j === 0) {
        // u = exp(kappa_0 z); |u| = exp(Re(kappa_0) z), the whole scale.
        ampU[i] = cexp({ re: 0, im: kap[0].im * z });
        ampDu[i] = cmul(kap[0], ampU[i]);
        scale[i] = kap[0].re * z;
      } else if (j === nLast) {
        const s = z - zi[zi.length - 1];
        const u0 = start[start.length - 1][0];
        ampU[i] = cmul(u0, cexp({ re: 0, im: -kap[j].im * s }));
        ampDu[i] = cneg(cmul(kap[j], ampU[i]));
        scale[i] = startScale[startScale.length - 1] - kap[j].re * s;
      } else {
        const s = z - zi[j - 1];
        const h = scaledHyperbolic(kap[j], s);
        const [u0, v0] = start[j - 1];
        const wv = cmul(weight(j), v0);
        ampU[i] = cadd(cmul(u0, h.ch), cmul(wv, h.shOverKappa));
        ampDu[i] = cadd(cdivRobust(cmul(cmul(u0, kap[j]), h.sh), weight(j)), cmul(v0, h.ch));
        scale[i] = startScale[j - 1] + h.logScale;
      }
    }

    const primary: Complex[] = new Array(m);
    const second: Complex[] = new Array(m);
    const third: Complex[] = new Array(m);
    for (let i = 0; i < m; i++) {
      if (tm) {
        // E_x = -i du / eps_perp, E_z = -q u / eps_z, both at scale[i].
        primary[i] = mulMinusI(cdivRobust(ampDu[i], eps[index[i]]));
        second[i] = ampU[i];
        third[i] = cneg(cdivRobust(cmul(q, ampU[i]), epsZ[index[i]]));
      } else {
        primary[i] = ampU[i];
        second[i] = mulMinusI(ampDu[i]);
        third[i] = cmul(q, ampU[i]);
      }
    }

    // argmax of |primary| over the grid, compared in log space so the stripped
    // exponents never have to be exponentiated on their own. `np.argmax` keeps
    // the FIRST maximum; so does this.
    let best = -Infinity;
    let at = 0;
    for (let i = 0; i < m; i++) {
      const v = Math.log(cabs(primary[i])) + scale[i];
      if (v > best) {
        best = v;
        at = i;
      }
    }
    const norm = primary[at];
    const nanAll = !Number.isFinite(best) || m === 0;

    const out1: Complex[] = new Array(m);
    const out2: Complex[] = new Array(m);
    const out3: Complex[] = new Array(m);
    for (let i = 0; i < m; i++) {
      if (nanAll) {
        out1[i] = { re: Number.NaN, im: Number.NaN };
        out2[i] = { re: Number.NaN, im: Number.NaN };
        out3[i] = { re: Number.NaN, im: Number.NaN };
        continue;
      }
      // exp of the DIFFERENCE only: a point far below the maximum underflows
      // to 0, which is the honest answer, instead of overflowing.
      const f = Math.exp(scale[i] - scale[at]);
      out1[i] = cdivRobust(cscale(primary[i], f), norm);
      out2[i] = cdivRobust(cscale(second[i], f), norm);
      out3[i] = cdivRobust(cscale(third[i], f), norm);
    }

    const zOut = Array.from(zNm);
    return tm
      ? { pol: 'TM', zNm: zOut, ex: out1, hy: out2, ez: out3 }
      : { pol: 'TE', zNm: zOut, ey: out1, hx: out2, hz: out3 };
  }
}
