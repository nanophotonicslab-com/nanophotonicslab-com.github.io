/**
 * Root finders for the mode conditions of planar layered structures.
 *
 * A port of `scripts/spp/roots.py` from the SP_propagation sources (the theory
 * is P. A. D. Gonçalves and N. M. R. Peres, "An Introduction to Graphene
 * Plasmonics", Ch. 3, and P. Yeh, "Optical Waves in Layered Media", Wiley
 * 1988). That module carries three solvers and no physics:
 *
 *   complexRoot  secant ("complex Newton") iteration in the complex plane, for
 *                a lossy stack whose mode condition has a complex root
 *                q = q' + i q''.
 *   trackRoot    continuation: follow one root as a parameter changes, seeding
 *                each step by linear extrapolation from the last two.
 *   realRoots    grid scan for sign changes on the real axis, each bracket
 *                polished with Brent's method, for a lossless stack whose mode
 *                function is real on the real axis.
 *
 * Everything here is unit-agnostic: it operates on whatever variable the caller
 * passes — in this library q in 1/nm, or hbar*omega in eV. No square root and
 * no permittivity appears in this file, so the csqrt / csqrtUpper branch choice
 * that governs the rest of this port does not arise here; it enters where
 * kappa = sqrt(q^2 - eps k0^2) is formed, not where a root is sought.
 *
 * WHAT A FAILURE MEANS. A consumer must be able to tell "there is no mode here"
 * from "the solver gave up", so the three failure channels are deliberately
 * distinct and none of them is a zero:
 *   - complexRoot THROWS (NoConvergenceError). It never returns NaN.
 *   - trackRoot pre-fills its output with NaN and stops at the first failure,
 *     leaving every later entry NaN. Those points are not retried.
 *   - realRoots returns an EMPTY array when it finds nothing.
 * Nothing here coerces a NaN to 0 or to null, and callers must not either.
 */

import { type Complex, cabs, cadd, cdivRobust, cmul, cscale, csub } from './complex';

/* ------------------------------------------------------------------ errors */

/**
 * The iteration gave up. Mirrors the `RuntimeError` that both Python solvers
 * raise; `trackRoot` catches exactly this and nothing else, so an error thrown
 * by the caller's own mode function still propagates.
 */
export class NoConvergenceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NoConvergenceError';
  }
}

/**
 * The interval handed to `brentq` does not straddle a sign change. Mirrors the
 * `ValueError` scipy raises for the same condition.
 */
export class BracketError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'BracketError';
  }
}

/* ----------------------------------------------- complex secant (Sec. 1 of
 * roots.py: complex_root) */

/** Relative step tolerance of the secant iteration (Python `tol=1e-12`). */
export const COMPLEX_ROOT_TOL = 1e-12;

/** Iteration cap of the secant iteration (Python `maxiter=100`). */
export const COMPLEX_ROOT_MAX_ITER = 100;

/**
 * Relative residual accepted after the loop ends without the step test being
 * met. See the long comment on `complexRoot`: the Python compares |F| against
 * an ABSOLUTE 1e-10, which is wrong; this is the factor the Python test suite
 * itself uses in the relative form,
 *     abs(F(q)) < 1e-9 * abs(F(q * 1.01)).
 */
export const COMPLEX_ROOT_ACCEPT_REL_TOL = 1e-9;

/** Fractional offset of the point the relative acceptance test measures F at. */
const ACCEPTANCE_PROBE_STEP = 0.01;

export interface ComplexRootOptions {
  /** Second start point. Default: derived from x0, see `secondStartPoint`. */
  x1?: Complex;
  /** Relative step tolerance. Default COMPLEX_ROOT_TOL. */
  tol?: number;
  /** Iteration cap. Default COMPLEX_ROOT_MAX_ITER. */
  maxIter?: number;
  /** Relative residual accepted post-loop. Default COMPLEX_ROOT_ACCEPT_REL_TOL. */
  acceptRelTol?: number;
}

/** Python's `complex(x0)`: a bare number is the point on the real axis. */
function toComplex(x: number | Complex): Complex {
  return typeof x === 'number' ? { re: x, im: 0 } : { re: x.re, im: x.im };
}

/**
 * The default second start point, `x0 * (1 + 1e-4) + 1e-12` exactly as the
 * Python writes it. Two parts, and both matter:
 *   - the RELATIVE kick 1 + 1e-4 scales both components, so the step is small
 *     compared with |q| whatever the units;
 *   - the ABSOLUTE offset 1e-12 is added to the real part alone (Python adds a
 *     real number to a complex one), which is what keeps the two start points
 *     distinct when x0 is exactly zero. Without it f(x0) == f(x1) on the first
 *     evaluation and the iteration dies before it begins.
 */
export function secondStartPoint(x0: Complex): Complex {
  return { re: x0.re * (1 + 1e-4) + 1e-12, im: x0.im * (1 + 1e-4) };
}

/**
 * The point the post-loop acceptance test measures the scale of F at: one
 * percent away in the independent variable, as the Python test suite does with
 * `q * 1.01`. A candidate root exactly at the origin has no multiplicative
 * neighbour, so there the same offset is taken in absolute terms.
 */
function acceptanceProbe(x: Complex): Complex {
  if (x.re === 0 && x.im === 0) return { re: ACCEPTANCE_PROBE_STEP, im: 0 };
  return cscale(x, 1 + ACCEPTANCE_PROBE_STEP);
}

/**
 * Root of a complex analytic function by the secant method.
 *
 * `f` is the mode function F(q); its zeros are the bound modes. The iteration
 * is the ordinary secant step x2 = x1 - f1 (x1 - x0)/(f1 - f0), stopped when
 * the step is small relative to the iterate, and it THROWS rather than
 * returning a sentinel when that never happens.
 *
 * WHY THE ACCEPTANCE TEST IS RELATIVE (the one deliberate change from the
 * Python). When the loop ends without the step test being met, the Python asks
 *     abs(f1) < 1e-10
 * and returns x1 if so. That is an ABSOLUTE threshold on a quantity with no
 * absolute scale. F as built by the transfer matrix carries a product of
 * permittivities and an exponential factor exp(-kappa d) over the layers, so
 * for a stack of several silver layers |F| at a true root can sit many orders
 * of magnitude either side of 1. Where the stack makes |F| uniformly tiny the
 * test is satisfied everywhere and NON-ROOTS ARE ACCEPTED; where it makes |F|
 * uniformly huge, genuine roots are rejected. The Python's own test suite does
 * not use that test — it checks roots with
 *     abs(F(q)) < 1e-9 * abs(F(q * 1.01)),
 * comparing the residual with the scale of F one percent away. That relative
 * form is what is ported here. It is scale-free, and it also rejects a pole,
 * where |F| is large and |F(1.01 q)| small.
 *
 * Its one blind spot: because the probe is multiplicative, the test assumes the
 * root is not at the origin of the independent variable. At a simple zero x*
 * the ratio is about |x - x*| / (0.01 |x*|), which is tiny near the root and
 * degenerates to 1/1.01 as x* -> 0. That is harmless here — a bound mode has
 * q > k0 sqrt(eps), never 0 — and a root at the origin is still returned by
 * the step test inside the loop, which is the normal path.
 *
 * The step test inside the loop returns without consulting the residual at all,
 * exactly as the Python does; the acceptance test is reached only after the
 * loop breaks or runs out of iterations.
 *
 * @throws NoConvergenceError if neither test is met.
 */
export function complexRoot(
  f: (z: Complex) => Complex,
  x0: number | Complex,
  options: ComplexRootOptions = {},
): Complex {
  const tol = options.tol ?? COMPLEX_ROOT_TOL;
  const maxIter = options.maxIter ?? COMPLEX_ROOT_MAX_ITER;
  const acceptRelTol = options.acceptRelTol ?? COMPLEX_ROOT_ACCEPT_REL_TOL;

  let xa = toComplex(x0);
  let xb = options.x1 === undefined ? secondStartPoint(xa) : toComplex(options.x1);
  let fa = f(xa);
  let fb = f(xb);

  for (let i = 0; i < maxIter; i++) {
    // Python's `if f1 == f0: break` — exact equality, not a tolerance. A flat
    // secant has no step to take; the acceptance test below decides the rest.
    if (fb.re === fa.re && fb.im === fa.im) break;
    // Grouped as the Python groups it, f1 (x1 - x0) / (f1 - f0), and not as
    // f1 ((x1 - x0)/(f1 - f0)): F's overall scale then cancels inside the one
    // division instead of appearing as 1/scale in an intermediate.
    // cdivRobust, not cdiv: CPython and numpy both divide complex numbers by
    // Smith's algorithm, and |f1 - f0|^2 of a mode function whose scale is
    // 1e-30 would underflow the direct formula's denominator to zero.
    const x2 = csub(xb, cdivRobust(cmul(fb, csub(xb, xa)), csub(fb, fa)));
    if (cabs(csub(x2, xb)) <= tol * Math.max(cabs(x2), 1e-300)) return x2;
    xa = xb;
    fa = fb;
    xb = x2;
    fb = f(x2);
  }

  const residual = cabs(fb);
  const scale = cabs(f(acceptanceProbe(xb)));
  if (residual === 0 || (Number.isFinite(scale) && scale > 0 && residual < acceptRelTol * scale)) {
    return xb;
  }
  throw new NoConvergenceError(
    `complexRoot: no convergence near ${xb.re} + ${xb.im}i `
    + `(|F| = ${residual}, |F| one percent away = ${scale})`,
  );
}

/* ---------------------------------------------------- continuation (track) */

export type TrackOptions = Omit<ComplexRootOptions, 'x1'>;

/**
 * Follow a root x(p) of f(p, x) = 0 along a list of parameter values.
 *
 * The root at the previous parameter values seeds the next solve: linear
 * extrapolation from the last two once there are two, the previous root alone
 * before that. The parameter steps must be small enough that the root moves
 * little between them, or the secant jumps to another branch — continuation
 * cannot tell one branch from another, it only follows the nearest zero.
 *
 * FAILURE SEMANTICS, as the Python has them. The output is pre-filled with NaN
 * and the loop BREAKS at the first non-convergence, so every later parameter
 * value keeps its NaN and IS NOT RETRIED. A gap in the middle of a sweep
 * therefore truncates everything after it; that is intentional, because once
 * the predictor has lost the branch its later guesses are worthless. Read a NaN
 * as "the solver stopped here", never as a mode at zero.
 *
 * (numpy fills a complex array with `np.nan` as `nan+0j`; both parts are NaN
 * here, which is the honest form and matches NAN_COMPLEX in surface-plasmon.ts.)
 *
 * @returns x(p), one entry per parameter, NaN from the first failure onward.
 */
export function trackRoot(
  f: (p: number, x: Complex) => Complex,
  params: readonly number[],
  xStart: number | Complex,
  options: TrackOptions = {},
): Complex[] {
  const out: Complex[] = params.map(() => ({ re: Number.NaN, im: Number.NaN }));
  const previous: Array<{ p: number; x: Complex }> = [];
  let guess = toComplex(xStart);

  for (let i = 0; i < params.length; i++) {
    const p = params[i];
    if (previous.length >= 2) {
      const a = previous[previous.length - 2];
      const b = previous[previous.length - 1];
      // x1 + (x1 - x0) (p - p1)/(p1 - p0); the previous root alone if the last
      // two parameter values coincide and the slope is undefined.
      guess = b.p === a.p ? b.x : cadd(b.x, cscale(csub(b.x, a.x), (p - b.p) / (b.p - a.p)));
    } else if (previous.length === 1) {
      guess = previous[0].x;
    }

    let x: Complex;
    try {
      x = complexRoot(z => f(p, z), guess, options);
    } catch (error) {
      if (error instanceof NoConvergenceError) break;
      throw error;
    }
    out[i] = x;
    previous.push({ p, x });
  }

  return out;
}

/* --------------------------------------------------------- Brent's method */

/** scipy's default absolute tolerance for brentq. */
export const BRENT_XTOL = 2e-12;

/** scipy's default relative tolerance for brentq, and its hard lower bound. */
export const BRENT_RTOL = 4 * Number.EPSILON;

/** scipy's default iteration cap for brentq. */
export const BRENT_MAX_ITER = 100;

export interface BrentOptions {
  /** Absolute tolerance, must be positive. Default BRENT_XTOL. */
  xtol?: number;
  /** Relative tolerance, must be at least BRENT_RTOL. Default BRENT_RTOL. */
  rtol?: number;
  /** Iteration cap. Default BRENT_MAX_ITER. */
  maxIter?: number;
}

/** Sign comparison that treats the already-excluded zeros as irrelevant. */
function sameSign(a: number, b: number): boolean {
  return (a < 0) === (b < 0);
}

/**
 * Brent's method: bisection, secant and inverse quadratic interpolation with
 * the bookkeeping that keeps the root bracketed, reproducing the control flow
 * and the tolerance semantics of `scipy.optimize.brentq` — the one scipy call
 * in roots.py.
 *
 * The convergence test is scipy's: the half-width of the remaining bracket is
 * compared with
 *     delta = (xtol + rtol |x|) / 2,
 * so the returned root is within about xtol + rtol |x| of the true one. An
 * interpolation step is taken only when it is less than half the previous step
 * and lands inside the bracket; otherwise the method bisects, which is what
 * bounds the iteration count.
 *
 * `realRoots` passes xtol = 1e-14 max(1, |x|), making the tolerance effectively
 * relative while staying finite at the origin — see BRENT_XTOL_SCALE.
 *
 * @throws BracketError if f(a) and f(b) do not straddle zero.
 * @throws NoConvergenceError after maxIter iterations.
 */
export function brentq(
  f: (x: number) => number,
  a: number,
  b: number,
  options: BrentOptions = {},
): number {
  const xtol = options.xtol ?? BRENT_XTOL;
  const rtol = options.rtol ?? BRENT_RTOL;
  const maxIter = options.maxIter ?? BRENT_MAX_ITER;
  // scipy raises ValueError for both; RangeError is the native equivalent.
  if (!(xtol > 0)) throw new RangeError(`brentq: xtol must be positive, got ${xtol}`);
  if (!(rtol >= BRENT_RTOL)) throw new RangeError(`brentq: rtol must be at least ${BRENT_RTOL}, got ${rtol}`);

  let xpre = a;
  let xcur = b;
  let xblk = 0;
  let fblk = 0;
  let spre = 0;
  let scur = 0;
  let fpre = f(xpre);
  let fcur = f(xcur);

  if (fpre === 0) return xpre;
  if (fcur === 0) return xcur;
  // scipy compares signbit, which for a NaN end point silently reports
  // "same sign"; say what is actually wrong instead.
  if (!Number.isFinite(fpre) || !Number.isFinite(fcur)) {
    throw new BracketError(`brentq: f is not finite at the bracket ends (f(${a}) = ${fpre}, f(${b}) = ${fcur})`);
  }
  if (sameSign(fpre, fcur)) {
    throw new BracketError(`brentq: f(a) and f(b) must have different signs (f(${a}) = ${fpre}, f(${b}) = ${fcur})`);
  }

  for (let i = 0; i < maxIter; i++) {
    if (fpre !== 0 && fcur !== 0 && !sameSign(fpre, fcur)) {
      xblk = xpre;
      fblk = fpre;
      spre = xcur - xpre;
      scur = spre;
    }
    if (Math.abs(fblk) < Math.abs(fcur)) {
      xpre = xcur;
      xcur = xblk;
      xblk = xpre;
      fpre = fcur;
      fcur = fblk;
      fblk = fpre;
    }

    const delta = (xtol + rtol * Math.abs(xcur)) / 2;
    const sbis = (xblk - xcur) / 2;
    if (fcur === 0 || Math.abs(sbis) < delta) return xcur;

    if (Math.abs(spre) > delta && Math.abs(fcur) < Math.abs(fpre)) {
      let stry: number;
      if (xpre === xblk) {
        stry = (-fcur * (xcur - xpre)) / (fcur - fpre); // secant
      } else {
        const dpre = (fpre - fcur) / (xpre - xcur); // inverse quadratic
        const dblk = (fblk - fcur) / (xblk - xcur);
        stry = (-fcur * (fblk * dblk - fpre * dpre)) / (dblk * dpre * (fblk - fpre));
      }
      if (2 * Math.abs(stry) < Math.min(Math.abs(spre), 3 * Math.abs(sbis) - delta)) {
        spre = scur; // good short step
        scur = stry;
      } else {
        spre = sbis; // bisect
        scur = sbis;
      }
    } else {
      spre = sbis; // bisect
      scur = sbis;
    }

    xpre = xcur;
    fpre = fcur;
    if (Math.abs(scur) > delta) xcur += scur;
    else xcur += sbis > 0 ? delta : -delta;
    fcur = f(xcur);
  }

  throw new NoConvergenceError(`brentq: no convergence in ${maxIter} iterations, last iterate ${xcur}`);
}

/* ------------------------------------------------------- real-axis scanner */

/** Number of grid samples (Python `n=2000`; multilayer passes 3000-4000). */
export const REAL_ROOTS_N = 2000;

/** Pole-rejection factor (Python `rel_tol=1e-6`). */
export const REAL_ROOTS_REL_TOL = 1e-6;

/** The scan's Brent tolerance is BRENT_XTOL_SCALE * max(1, |x|). */
export const BRENT_XTOL_SCALE = 1e-14;

export interface RealRootsOptions {
  /** Grid samples over [a, b]. Default REAL_ROOTS_N. */
  n?: number;
  /** Pole-rejection factor. Default REAL_ROOTS_REL_TOL. */
  relTol?: number;
}

/**
 * numpy's `linspace(a, b, n)`: n samples with the LAST ONE EXACTLY b, so the
 * spacing is (b - a)/(n - 1) and not (b - a)/n. Reproduced here because the
 * grid positions decide which brackets exist.
 */
export function linspace(a: number, b: number, n: number): number[] {
  if (n <= 0) return [];
  if (n === 1) return [a];
  const step = (b - a) / (n - 1);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = a + i * step;
  out[n - 1] = b; // set exactly, as numpy does, rather than accumulating
  return out;
}

/**
 * Every root of a real function on [a, b] that a grid of n samples can see.
 *
 * The interval is sampled, every sign change is refined with Brent's method,
 * and the result is sorted ascending. An empty array means NOTHING WAS FOUND —
 * it is not an error channel, and for a lossless stack it is the ordinary
 * answer when the structure carries no bound mode in that window.
 *
 * POLES ARE REJECTED. A sign change is not necessarily a zero: a mode function
 * built from a transfer matrix also changes sign through a pole, and Brent,
 * which only ever bisects a bracket it is told straddles zero, converges onto
 * the pole just as happily. The refined point is therefore kept only if
 *     |f(root)| < relTol * max(|f(left)|, |f(right)|),
 * i.e. only if the residual collapsed relative to the values that formed the
 * bracket. At a zero it collapses; at a pole it blows up and the point is
 * dropped. A bracket whose interior makes f non-finite is dropped by the same
 * test, since NaN fails every comparison.
 *
 * WHAT THIS CANNOT DO. The scan only sees a root that a sign change on the grid
 * reveals, so it STRUCTURALLY MISSES: roots closer together than the spacing
 * (b - a)/(n - 1), because their sign changes cancel; roots of even
 * multiplicity, which do not change sign at all; and a root sitting exactly on
 * the final grid point, which is never tested as a left end. Its output must
 * never be labelled "all modes" — only "the modes this grid resolves". Raise n
 * and see whether the count changes.
 *
 * A root landing exactly on a grid sample is returned as that sample, without
 * Brent and without the pole test, which is what the Python does.
 */
export function realRoots(
  f: (x: number) => number,
  a: number,
  b: number,
  options: RealRootsOptions = {},
): number[] {
  const n = options.n ?? REAL_ROOTS_N;
  const relTol = options.relTol ?? REAL_ROOTS_REL_TOL;
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(n) || n < 2) return [];

  const x = linspace(a, b, n);
  const y = x.map(f);
  const roots: number[] = [];

  for (let i = 0; i < n - 1; i++) {
    const ya = y[i];
    const yb = y[i + 1];
    if (!Number.isFinite(ya) || !Number.isFinite(yb)) continue;
    if (ya === 0) {
      roots.push(x[i]);
    } else if (ya * yb < 0) {
      // The product, not a sign comparison, exactly as the Python has it: two
      // samples small enough that their product underflows to zero do not form
      // a bracket. Brent failures are not swallowed here either — the Python
      // lets them out of the scan, and a bracket that defeats Brent is a fact
      // about the mode function the caller should see.
      const root = brentq(f, x[i], x[i + 1], { xtol: BRENT_XTOL_SCALE * Math.max(1, Math.abs(x[i])) });
      if (Math.abs(f(root)) < relTol * Math.max(Math.abs(ya), Math.abs(yb))) roots.push(root);
    }
  }

  return roots.sort((p, q) => p - q);
}
