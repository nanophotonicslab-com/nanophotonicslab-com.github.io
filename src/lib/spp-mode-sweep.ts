/**
 * Propagation and confinement lengths of the guided TM modes of a planar Drude
 * multilayer, as curves over photon energy.
 *
 * This sits between the mode solver (`spp-multilayer.ts`, which answers "is
 * this q a mode at this energy?") and a plot that needs "which modes does this
 * stack carry between E1 and E2, and how far does each travel and reach?". The
 * single-interface closed form of `surface-plasmon.ts` is the N = 2 case of
 * what this file computes, and is its regression anchor.
 *
 * UNITS as in `spp-multilayer.ts`: energies in eV, lengths in nm, wave vectors
 * in 1/nm. Time convention exp(-i omega t).
 *
 * THE TWO LENGTHS ARE DIFFERENT KINDS OF LENGTH, and stay so here:
 *   lPropNm                 = 1/(2 Im q)     INTENSITY 1/e length along the stack
 *   zetaTopNm, zetaBottomNm = 1/Re(kappa)    FIELD-AMPLITUDE 1/e depth into the
 *                                            first / last (semi-infinite) medium
 * Nothing in this file converts one into the other; a port that "unifies" them
 * is wrong by exactly 2 on one curve. And there are exactly TWO depths per
 * mode, whatever the number of layers: inside a finite layer the field is a
 * cosh/sinh mixture, not a decaying exponential, and 1/Re(kappa) of an inner
 * layer is not a penetration depth of anything.
 *
 * HOW THE MODES ARE FOUND: continuation, never a scan per energy.
 *
 * A real-axis grid scan (`realRoots`) is the only tool here that can
 * ENUMERATE modes, and it is used for that alone, at a handful of seed energies
 * and on the lossless stack (gamma = 0), where the mode function is real. It is
 * not re-run per energy sample, for two reasons. It costs a thousand mode-
 * function evaluations where a secant solve costs ten. And it goes blind
 * exactly where a metal film is most interesting: once the film is a few skin
 * depths thick its long- and short-range branches are closer together than the
 * grid spacing, their two sign changes fall into one cell and cancel, and the
 * scan returns NOTHING. On the 4000-point linear grid of `Stack.realModes` a
 * symmetric silver film at 2 eV loses both roots from about 99.3 nm up, and no
 * grid of any size recovers them by 250 nm.
 *
 * So every seed is found where a scan can see it, and then CARRIED:
 *   1. scan the lossless stack with every finite thickness multiplied by a
 *      scale t <= 1 (thin layers pull degenerate branches apart). The scale 1
 *      is always scanned; thinner ones are added while `barrierEfolds` says
 *      the previous one may still hide a pair;
 *   2. continue each root in the damping, 0 -> gamma, at that thickness;
 *   3. continue it in the thickness scale, t -> 1, at full damping;
 *   4. continue it in ENERGY, up and down from the seed, across the window.
 * Steps 2-4 are secant solves (`complexRoot`) seeded by linear extrapolation
 * from the previous converged roots, as `trackRoot` / `Stack.trackMode` do.
 *
 * WHY NOT `Stack.trackMode` ITSELF: DEFLATION. `trackMode` follows one root
 * at a time, and a secant seeded near two roots converges onto either. Used
 * here it let the two branches of a film COLLAPSE ONTO ONE: at 100 nm of
 * silver both curves came back as the long-range branch and the short-range
 * one was simply absent, with no error anywhere. So the roots of one scan,
 * which are distinct modes by construction, are carried TOGETHER, and each is
 * solved on the mode function divided by (q^2 - r^2) for every sibling root r
 * already found at that step. The quotient has the same zeros minus those, so
 * a branch cannot land on its sibling however close the two are. Where two
 * siblings end up nearly degenerate the first of them was solved on a nearly
 * double root and is good only to about the square root of rounding; it is
 * re-solved once on the function deflated by the other.
 *
 * WHAT ENERGY CONTINUATION CAN GET WRONG. Continuation follows the nearest
 * zero; it cannot tell one branch from another. Near the surface-plasmon
 * resonance a branch bends sharply (q runs out to large values and, with loss,
 * folds back), and near a light line two branches lie within a part in 1e5 of
 * each other, so a root seeded from the previous energy can land on a
 * neighbour if the step is too long. The step is therefore BOUNDED. The
 * predictor is linear in the effective index n = q/k0, and a step is accepted
 * only if the converged n misses the prediction by less than `maxIndexJump`
 * times the distance of n from the outer light line (the scale on which a
 * bound mode's index varies). A rejected step is bisected in energy, down to
 * `maxBisections` halvings of the sample spacing. This makes a silent hop
 * unlikely, not impossible; the one hop it cannot see is between two branches
 * that agree to more digits than the bound (the two branches of a thick film),
 * which is harmless because they then carry the same numbers. Results within a
 * few samples of a resonance are the least certain ones this file produces.
 *
 * WHAT COUNTS AS A MODE. A root is kept only while it is GUIDED: outside the
 * light line of both outer media and propagating, both read off Re(q^2). See
 * `isGuided`, and why it is the multilayer form of the single-interface
 * window Re eps2 < -eps1.
 *
 * WHY A CURVE ENDS. Kept apart, because a plot must not show them alike:
 *   'window'      the edge of the requested energy window;
 *   'unbound'     the root crossed the light line of an outer medium and
 *                 radiates into it. Physics; no points is the answer;
 *   'overdamped'  Re(q^2) <= 0: it decays within a fraction of its own
 *                 wavelength. Physics;
 *   'merged'      the curve ran into samples held by a curve that had ended
 *                 before reaching this one's seed: the same branch, reached
 *                 again from a later seed;
 *   'gave-up'     the secant iteration failed even at the smallest step and
 *                 the branch was not visibly on its way out. This is the
 *                 SOLVER, not the stack.
 *
 * WHAT THIS DOES NOT PROMISE. Enumeration is by grid scan at a few energies and
 * thickness scales, so the result is "the modes those scans resolve,
 * continued", never "all modes". A mode that exists only in an energy interval
 * holding no seed is missed (see `seedEnergiesEv` for where the seeds go and
 * why), as is a pair that stays degenerate at every thickness scale tried. `seedsLost` counts roots a scan did see and
 * continuation then failed to carry to the real stack.
 */

import { type Complex, cabs, cdivRobust, cmul, csub } from './complex';
import { type Layer, Stack } from './spp-multilayer';
import { NoConvergenceError, complexRoot, linspace, realRoots } from './spp-roots';
import { type DrudeLayer, epsilonDrude, vacuumWavenumberPerNm } from './surface-plasmon';

/** One medium: a damped Drude layer plus, for the finite ones, a thickness. */
export interface DrudeStackLayer extends DrudeLayer {
  /** Thickness in nm; omitted or null for the two semi-infinite outer media. */
  dNm?: number | null;
  name?: string;
}

/** Why a mode curve stops at one of its two ends. See the header. */
export type ModeEnd = 'window' | 'unbound' | 'overdamped' | 'merged' | 'gave-up';

/** One energy sample of one mode. Lengths in nm; NaN where not defined. */
export interface ModeSample {
  energyEv: number;
  /** Complex in-plane wave vector in 1/nm, with Im q >= 0 (decaying forward). */
  q: Complex;
  /** INTENSITY 1/e propagation length 1/(2 Im q). NaN for a lossless mode. */
  lPropNm: number;
  /** Mode wavelength 2 pi / |Re q|. */
  lambdaSppNm: number;
  /** FIELD-AMPLITUDE 1/e depth into the top (first) medium, 1/Re kappa_0. */
  zetaTopNm: number;
  /** FIELD-AMPLITUDE 1/e depth into the bottom (last) medium. */
  zetaBottomNm: number;
}

/** One mode followed over a contiguous run of energies, ascending. */
export interface ModeCurve {
  samples: ModeSample[];
  lowEnd: ModeEnd;
  highEnd: ModeEnd;
  /** Energy of the seed this curve was continued from, in eV. */
  seedEnergyEv: number;
}

export interface ModeSweepOptions {
  /** Uniform energy samples across the window (before refinement). */
  samples?: number;
  /** Uniform seed energies, as fractions of the window. */
  seedFractions?: readonly number[];
  /** Relative offset of the seeds placed either side of each resonance; 0 for none. */
  resonanceOffset?: number;
  /** Grid points of each seed scan. */
  scanPoints?: number;
  /** Largest thickness-scale count tried per seed energy. */
  maxThicknessScales?: number;
  /** Largest accepted miss of the effective-index predictor; see the header. */
  maxIndexJump?: number;
  /** Halvings of the sample spacing before a step is abandoned. */
  maxBisections?: number;
  /** Refine between samples whose lengths differ by more than this, in decades. 0 disables. */
  logGapTarget?: number;
  /** Halvings of the sample spacing the refinement may add. */
  maxRefineDepth?: number;
}

export interface ModeSweepResult {
  /** The uniform energy samples, ascending, in eV. */
  energiesEv: number[];
  curves: ModeCurve[];
  /** Seed roots a scan found that continuation then failed to carry. */
  seedsLost: number;
  /** Thickness scales the seed scans used, largest first. */
  thicknessScales: number[];
  /** Mode-function evaluations spent in scans and energy continuation. */
  evaluations: number;
}

export const MODE_SWEEP_SAMPLES = 160;
/** Uniform seed energies, as fractions of the window. See `seedEnergiesEv`. */
export const MODE_SWEEP_SEED_FRACTIONS: readonly number[] = [0.08, 0.3, 0.55, 0.8];
/** Seeds are also placed this far, relatively, either side of each resonance. */
export const MODE_SWEEP_RESONANCE_OFFSET = 0.03;
export const MODE_SWEEP_SCAN_POINTS = 1200;
export const MODE_SWEEP_MAX_THICKNESS_SCALES = 5;
export const MODE_SWEEP_MAX_INDEX_JUMP = 0.05;
export const MODE_SWEEP_MAX_BISECTIONS = 10;
export const MODE_SWEEP_LOG_GAP_TARGET = 0.04;
export const MODE_SWEEP_MAX_REFINE_DEPTH = 5;

/** Each further seed scan thins the stack by this factor. */
export const THICKNESS_SCALE_STEP = 1 / 3;
/**
 * A further, thinner scan is added while the thickest barrier of the previous
 * one is more than this many field e-folds. Measured, not guessed: on the
 * logarithmic scan grid the two branches of a silver film at 2 eV are still
 * resolved at 5 e-folds (120 nm) and lost by 6.5 (150 nm), so 2.5 leaves a
 * factor of two.
 */
export const BARRIER_EFOLDS_RESOLVED = 2.5;

/** Two roots at one energy are the same mode when they agree to this, relatively. */
const SAME_MODE_REL_TOL = 1e-7;
/** Siblings closer than this, relatively, get the deflated re-solve. */
const NEAR_DEGENERATE_REL = 1e-3;
/** Damping continuation: gamma scale 0 -> 1 in this many steps. */
const DAMPING_STEPS = 8;
/** Thickness continuation: each step multiplies the scale by at most this. */
const THICKNESS_STEP_RATIO = 1.12;
/** Seed scan: q = qMin + k0 exp(x), x from ln(this) ... */
const SCAN_LOW = 1e-12;
/** ... to ln(max(SCAN_HIGH_INDEX, SCAN_HIGH_QD / (k0 d_min))). */
const SCAN_HIGH_INDEX = 1e3;
const SCAN_HIGH_QD = 30;

/**
 * The stack for a list of Drude layers, with the damping of every layer
 * multiplied by `dampingScale` and every finite thickness by `thicknessScale`.
 */
export function drudeStack(
  layers: readonly DrudeStackLayer[],
  dampingScale = 1,
  thicknessScale = 1,
): Stack {
  const last = layers.length - 1;
  return new Stack(layers.map((layer, index): Layer => {
    const drude: DrudeLayer = { epsInf: layer.epsInf, wpEv: layer.wpEv, gammaEv: layer.gammaEv * dampingScale };
    return {
      name: layer.name,
      dNm: index === 0 || index === last ? null : (layer.dNm as number) * thicknessScale,
      eps: (energyEv: number) => epsilonDrude(drude, energyEv),
    };
  }));
}

/**
 * Whether a root is a guided mode worth a point on a length plot.
 *
 * `Stack.isBound` (Re kappa > 0 in both outer media) is necessary and almost
 * empty: the solver puts the outer kappa on the decaying sheet by
 * construction, so with any loss at all EVERY root passes it, including a
 * mode that has crossed the light line of a glass substrate and now radiates
 * into it with Re kappa a thousandth of Im kappa. The test that carries the
 * physics is on q^2:
 *
 *     Re(q^2) > k0^2 * max(0, Re eps_top, Re eps_bottom)
 *
 * Against a dielectric outer medium this is Re(kappa^2) > 0, i.e. the field
 * there decays faster than it oscillates (evanescent, not radiating): the mode
 * is outside that medium's light line. Against 0 it is |Re q| > |Im q|: the
 * mode propagates further than a fraction of its own wavelength. Failing the
 * first is reported as 'unbound', failing the second as 'overdamped'.
 *
 * For a single interface q^2 = k0^2 eps1 eps2/(eps1 + eps2), which for a
 * lossless metal runs to +infinity as eps2 -> -eps1 and is negative beyond, so
 * both thresholds cut at the classic window Re eps2 < -eps1 that
 * `sppBoundModeExists` uses for the closed form, and agree with it to second
 * order in the loss.
 */
export function isGuided(stack: Stack, energyEv: number, q: Complex): 'guided' | 'unbound' | 'overdamped' {
  if (!stack.isBound(energyEv, q)) return 'unbound';
  const reQ2 = q.re * q.re - q.im * q.im;
  if (!(reQ2 > 0)) return 'overdamped';
  const k0 = vacuumWavenumberPerNm(energyEv);
  const eps = stack.eps(energyEv);
  return reQ2 > k0 * k0 * Math.max(0, eps[0].re, eps[eps.length - 1].re) ? 'guided' : 'unbound';
}

/** The lengths of a converged root; q is returned with Im q >= 0. */
export function modeSample(stack: Stack, energyEv: number, qRoot: Complex): ModeSample {
  // The mode function is even in q, so -q is a root whenever q is, with the
  // same kappa. The one that decays along its direction of energy flow has
  // Im q >= 0; a branch of negative group velocity arrives here mirrored.
  const q = qRoot.im < 0 ? { re: -qRoot.re, im: -qRoot.im } : qRoot;
  const depths = stack.penetrationDepthsNm(energyEv, q);
  const absRe = Math.abs(q.re);
  return {
    energyEv,
    q,
    lPropNm: Number.isFinite(q.im) && q.im > 0 ? 1 / (2 * q.im) : Number.NaN,
    lambdaSppNm: Number.isFinite(absRe) && absRe > 0 ? (2 * Math.PI) / absRe : Number.NaN,
    zetaTopNm: depths.topNm,
    zetaBottomNm: depths.bottomNm,
  };
}

function sameRoot(a: Complex, b: Complex): boolean {
  const scale = SAME_MODE_REL_TOL * Math.max(cabs(a), cabs(b));
  // +q and -q are the same mode.
  return cabs(csub(a, b)) <= scale || Math.hypot(a.re + b.re, a.im + b.im) <= scale;
}

function geometricSteps(from: number, to: number, ratio: number): number[] {
  if (!(from < to)) return [to];
  const n = Math.max(1, Math.ceil(Math.log(to / from) / Math.log(ratio)));
  const out: number[] = [];
  for (let i = 0; i <= n; i++) out.push(from * Math.pow(to / from, i / n));
  out[n] = to;
  return out;
}

/**
 * The energies at which the lossless stack is scanned for modes, in eV.
 *
 * A mode is found only if a seed falls inside the interval where it exists,
 * and some intervals are narrow: the air-side plasmon of a 25 nm film on glass
 * is bound only between its cut-off and its resonance (5.7 to 6.35 eV for the
 * lab's default metal), and uniform seeds stepped over it for most windows. So
 * besides the uniform fractions, seeds go where branches begin and end:
 *   - either side of every interface resonance, eps_i + eps_j = 0, i.e.
 *     E^2 = (wp_i^2 + wp_j^2)/(epsInf_i + epsInf_j). At large q the interfaces
 *     decouple, so every plasmon branch of the stack flattens onto one of
 *     these energies, from below or from above;
 *   - just below every bulk plasma energy wp_j/sqrt(epsInf_j), eps_j = 0,
 *     where the branches that live above the resonances end.
 * Only those inside the window are kept.
 */
export function seedEnergiesEv(
  layers: readonly DrudeStackLayer[],
  energyMinEv: number,
  energyMaxEv: number,
  fractions: readonly number[] = MODE_SWEEP_SEED_FRACTIONS,
  resonanceOffset: number = MODE_SWEEP_RESONANCE_OFFSET,
): number[] {
  const seeds = fractions.map(f => energyMinEv + f * (energyMaxEv - energyMinEv));
  if (resonanceOffset > 0) {
    for (let j = 0; j < layers.length; j++) {
      const a = layers[j];
      if (a.wpEv > 0 && a.epsInf > 0) seeds.push((a.wpEv / Math.sqrt(a.epsInf)) * (1 - resonanceOffset));
      if (j + 1 >= layers.length) continue;
      const b = layers[j + 1];
      const wp2 = Math.max(0, a.wpEv) ** 2 + Math.max(0, b.wpEv) ** 2;
      const epsInf = a.epsInf + b.epsInf;
      if (!(wp2 > 0) || !(epsInf > 0)) continue;
      const resonance = Math.sqrt(wp2 / epsInf);
      seeds.push(resonance * (1 - resonanceOffset), resonance * (1 + resonanceOffset));
    }
  }
  return Array.from(new Set(seeds.filter(e => e > energyMinEv && e < energyMaxEv))).sort((x, y) => x - y);
}

type ModeFunction = (q: Complex) => Complex;

/**
 * f(q) divided by (q^2 - r^2) for every r: the same zeros, minus +-r. Both
 * signs go because the mode function is even in q.
 */
function deflated(f: ModeFunction, roots: readonly Complex[]): ModeFunction {
  if (!roots.length) return f;
  const squares = roots.map(r => cmul(r, r));
  return q => {
    const q2 = cmul(q, q);
    let value = f(q);
    for (const r2 of squares) value = cdivRobust(value, csub(q2, r2));
    return value;
  };
}

/**
 * Give each root back to the branch it belongs to.
 *
 * Deflation guarantees that siblings solved at one step are DIFFERENT roots;
 * it does not say which is whose. The first branch solved is free to take its
 * sibling's root, and the sibling, deflated, then takes the one left over: the
 * two have swapped, and every later step continues the swap. Seen on a 150 nm
 * silver film, whose curves exchanged parity between 1.0 and 1.2 eV.
 *
 * Positions cannot settle it, because for a close pair the predictor's error
 * is larger than their separation. Their DIFFERENCE can: the predictor's error
 * is common to both, so the predicted difference is accurate even when neither
 * prediction is. A pair whose found difference points against its predicted
 * one has been exchanged, and is exchanged back. (Two branches that are equal
 * to rounding have a difference made of noise; they may swap freely and it
 * changes nothing.)
 */
function untangle(found: Complex[], predicted: readonly Complex[]): void {
  for (let pass = 0; pass < found.length; pass++) {
    let swapped = false;
    for (let i = 0; i < found.length; i++) {
      for (let j = i + 1; j < found.length; j++) {
        const dRe = found[i].re - found[j].re;
        const dIm = found[i].im - found[j].im;
        const pRe = predicted[i].re - predicted[j].re;
        const pIm = predicted[i].im - predicted[j].im;
        if (dRe * pRe + dIm * pIm < 0) {
          const held = found[i];
          found[i] = found[j];
          found[j] = held;
          swapped = true;
        }
      }
    }
    if (!swapped) return;
  }
}

/**
 * Carry several distinct roots through a list of parameter values together.
 * `functionAt(p)` is the mode function at parameter p; each root is seeded by
 * linear extrapolation from its own last two values and solved on the function
 * deflated by the siblings already found at this p, then `untangle`d. A root
 * whose solve fails is null from there on and is not retried.
 */
function carryTogether(
  roots: readonly Complex[],
  functionAt: (p: number) => ModeFunction,
  params: readonly number[],
): Array<Complex | null> {
  const current: Array<Complex | null> = roots.map(r => ({ re: r.re, im: r.im }));
  const previous: Array<Complex | null> = roots.map(() => null);
  let pCurrent = Number.NaN;
  let pPrevious = Number.NaN;
  for (const p of params) {
    const f = functionAt(p);
    const found: Complex[] = [];
    const guesses: Complex[] = [];
    const owners: number[] = [];
    const next: Array<Complex | null> = [];
    current.forEach((x, k) => {
      if (x === null) {
        next.push(null);
        return;
      }
      const before = previous[k];
      let guess = x;
      if (before !== null && Number.isFinite(pPrevious) && pCurrent !== pPrevious) {
        const w = (p - pCurrent) / (pCurrent - pPrevious);
        guess = { re: x.re + (x.re - before.re) * w, im: x.im + (x.im - before.im) * w };
      }
      try {
        const root = complexRoot(deflated(f, found), guess);
        found.push(root);
        guesses.push(guess);
        owners.push(k);
        next.push(root);
      } catch (error) {
        if (!(error instanceof NoConvergenceError)) throw error;
        next.push(null);
      }
    });
    untangle(found, guesses);
    owners.forEach((k, slot) => {
      next[k] = found[slot];
    });
    current.forEach((x, k) => {
      previous[k] = x;
      current[k] = next[k];
    });
    pPrevious = pCurrent;
    pCurrent = p;
  }
  return current;
}

/**
 * Field e-folds across the thickest barrier of the lossless stack at this
 * energy: max over the finite layers of d_j * kappa_j, with kappa_j the decay
 * rate inside layer j of a surface plasmon bound to one of its two faces,
 *     kappa_j = k0 |eps_j| / sqrt(-(eps_i + eps_j)),
 * where that plasmon exists (eps_i eps_j < 0, eps_i + eps_j < 0), and never
 * less than the decay at the outer light line. Two interface modes separated
 * by a barrier of a e-folds split by about exp(-a); this is the number that
 * says whether a scan of the unscaled stack can still tell them apart.
 */
export function barrierEfolds(layers: readonly DrudeStackLayer[], energyEv: number): number {
  const k0 = vacuumWavenumberPerNm(energyEv);
  const eps = layers.map(l => epsilonDrude({ ...l, gammaEv: 0 }, energyEv).re);
  const outer = Math.max(0, eps[0], eps[eps.length - 1]);
  let worst = 0;
  for (let j = 1; j < layers.length - 1; j++) {
    let kappa = k0 * Math.sqrt(Math.max(0, outer - eps[j]));
    for (const i of [j - 1, j + 1]) {
      if (eps[i] * eps[j] < 0 && eps[i] + eps[j] < 0) {
        kappa = Math.max(kappa, (k0 * Math.abs(eps[j])) / Math.sqrt(-(eps[i] + eps[j])));
      }
    }
    if (Number.isFinite(kappa)) worst = Math.max(worst, kappa * (layers[j].dNm as number));
  }
  return worst;
}

/**
 * Follow every guided TM mode of a Drude stack across [energyMinEv,
 * energyMaxEv]. See the header for the method and for what it does not promise.
 */
export function sweepStackModes(
  layers: readonly DrudeStackLayer[],
  energyMinEv: number,
  energyMaxEv: number,
  options: ModeSweepOptions = {},
): ModeSweepResult {
  const nSamples = Math.max(2, Math.round(options.samples ?? MODE_SWEEP_SAMPLES));
  const seedFractions = options.seedFractions ?? MODE_SWEEP_SEED_FRACTIONS;
  const scanPoints = options.scanPoints ?? MODE_SWEEP_SCAN_POINTS;
  const maxScales = options.maxThicknessScales ?? MODE_SWEEP_MAX_THICKNESS_SCALES;
  const maxJump = options.maxIndexJump ?? MODE_SWEEP_MAX_INDEX_JUMP;
  const maxBisections = options.maxBisections ?? MODE_SWEEP_MAX_BISECTIONS;
  const logGapTarget = options.logGapTarget ?? MODE_SWEEP_LOG_GAP_TARGET;
  const maxRefineDepth = options.maxRefineDepth ?? MODE_SWEEP_MAX_REFINE_DEPTH;
  const finite = layers.length > 2;

  const result: ModeSweepResult = {
    energiesEv: [],
    curves: [],
    seedsLost: 0,
    thicknessScales: [],
    evaluations: 0,
  };
  if (!(energyMinEv > 0) || !(energyMaxEv > energyMinEv) || layers.length < 2) return result;
  const energies = linspace(energyMinEv, energyMaxEv, nSamples);
  result.energiesEv = energies;

  const full = drudeStack(layers, 1, 1);
  const F = (energyEv: number, q: Complex): Complex => {
    result.evaluations += 1;
    return full.dispersion(energyEv, q);
  };
  const thinnestNm = finite ? Math.min(...layers.slice(1, -1).map(l => l.dNm as number)) : Number.NaN;
  const toIndex = (energyEv: number, q: Complex): Complex => {
    const k = vacuumWavenumberPerNm(energyEv);
    return { re: q.re / k, im: q.im / k };
  };
  const fromIndex = (energyEv: number, n: Complex): Complex => {
    const k = vacuumWavenumberPerNm(energyEv);
    return { re: n.re * k, im: n.im * k };
  };
  /** Index of the outer light line: a bound mode sits outside it. */
  const lightLineIndex = (energyEv: number): number => {
    const eps = full.eps(energyEv);
    return Math.sqrt(Math.max(0, eps[0].re, eps[eps.length - 1].re));
  };
  /** The predictor missed by more than the step bound allows. */
  const jumped = (energyEv: number, n: Complex, predicted: Complex): boolean => {
    const fromLightLine = Math.hypot(Math.abs(n.re) - lightLineIndex(energyEv), n.im);
    return !(cabs(csub(n, predicted)) <= maxJump * fromLightLine);
  };

  /* -------------------------------------------------- seeds at one energy
   * One array per scan. Roots of ONE scan are distinct modes by construction,
   * however close continuation then brings them (the two branches of a thick
   * film agree to ten digits), so they are never compared with each other.
   */
  const scaleSet = new Set<number>();
  const seedBatchesAt = (energyEv: number): Complex[][] => {
    const k0 = vacuumWavenumberPerNm(energyEv);
    const scales = [1];
    if (finite) {
      const efolds = barrierEfolds(layers, energyEv);
      while (scales.length < maxScales && efolds * scales[scales.length - 1] > BARRIER_EFOLDS_RESOLVED) {
        scales.push(scales[scales.length - 1] * THICKNESS_SCALE_STEP);
      }
    }
    const batches: Complex[][] = [];
    for (const scale of scales) {
      scaleSet.add(scale);
      const lossless = drudeStack(layers, 0, scale);
      const eps = lossless.eps(energyEv);
      const qMin = k0 * Math.sqrt(Math.max(0, eps[0].re, eps[eps.length - 1].re));
      const high = Math.max(SCAN_HIGH_INDEX, finite ? SCAN_HIGH_QD / (k0 * thinnestNm * scale) : 0);
      let roots: number[];
      try {
        roots = realRoots(
          x => {
            result.evaluations += 1;
            return lossless.dispersion(energyEv, { re: qMin + k0 * Math.exp(x), im: 0 }).re;
          },
          Math.log(SCAN_LOW),
          Math.log(high),
          { n: scanPoints },
        ).map(x => qMin + k0 * Math.exp(x));
      } catch (error) {
        if (error instanceof NoConvergenceError) continue;
        throw error;
      }
      // 0 -> gamma at this thickness, then this thickness -> the real one,
      // all the roots of this scan together so that none lands on a sibling.
      let carried = carryTogether(
        roots.map(re => ({ re, im: 0 })),
        s => {
          const stack = drudeStack(layers, s, scale);
          return q => stack.dispersion(energyEv, q);
        },
        linspace(0, 1, DAMPING_STEPS + 1),
      );
      if (scale < 1) {
        const alive = carried.filter((q): q is Complex => q !== null);
        result.seedsLost += carried.length - alive.length;
        carried = carryTogether(
          alive,
          t => {
            const stack = drudeStack(layers, 1, t);
            return q => stack.dispersion(energyEv, q);
          },
          geometricSteps(scale, 1, THICKNESS_STEP_RATIO),
        );
      }
      const batch: Complex[] = [];
      for (const q of carried) {
        if (q === null || !Number.isFinite(q.re) || !Number.isFinite(q.im)) {
          result.seedsLost += 1;
          continue;
        }
        // Cut off or overdamped by the time it got here: not a mode of THIS stack.
        if (isGuided(full, energyEv, q) === 'guided') batch.push(q);
      }
      if (batch.length) batches.push(batch);
    }
    return batches;
  };

  /* ------------------------------------------------ energy continuation */
  interface Row {
    batch: number;
    seedIndex: number;
    cells: Array<ModeSample | null>;
  }
  const rows: Row[] = [];
  const taken = (index: number, q: Complex, exceptBatch: number): boolean => rows.some(row =>
    row.batch !== exceptBatch && row.cells[index] !== null && sameRoot((row.cells[index] as ModeSample).q, q));
  /**
   * A row that is certainly a DIFFERENT branch from `row`: a sibling from the
   * same scan, or a curve that was present at this row's seed energy (a seed
   * is only started if it is on none of those).
   */
  const distinct = (row: Row, other: Row): boolean =>
    other !== row && (other.batch === row.batch || other.cells[row.seedIndex] !== null);

  /**
   * Walk the rows of ONE scan away from their seed energy together. They share
   * every energy step, bisections included, so that at each energy a row can
   * be solved on the mode function deflated by the siblings already found
   * there. A step is taken by all of them or by none: if any row's solve fails
   * or jumps, the step is bisected for all.
   */
  interface Walker {
    row: Row;
    nA: Complex;
    nPrev: Complex | null;
    end: ModeEnd | null;
  }
  const trackBatch = (batchRows: readonly Row[], startIndex: number, direction: 1 | -1): ModeEnd[] => {
    let eA = energies[startIndex];
    let ePrev = Number.NaN;
    const walkers: Walker[] = batchRows.map(row => ({
      row,
      nA: toIndex(eA, (row.cells[startIndex] as ModeSample).q),
      nPrev: null,
      end: null,
    }));
    const alive = (): Walker[] => walkers.filter(w => w.end === null);

    const predict = (w: Walker, eB: number): Complex => {
      if (w.nPrev === null || !Number.isFinite(ePrev) || eA === ePrev) return w.nA;
      const t = (eB - eA) / (eA - ePrev);
      return { re: w.nA.re + (w.nA.re - w.nPrev.re) * t, im: w.nA.im + (w.nA.im - w.nPrev.im) * t };
    };

    /**
     * What a branch was doing when the solver stopped short of eB. Re kappa
     * of the outer media and the index are extrapolated through the last two
     * converged points; kappa rather than n because a mode meets a light line
     * tangentially in n (n - n_c ~ kappa^2) and linearly in kappa.
     */
    const fateBeyond = (w: Walker, eB: number): ModeEnd => {
      if (w.nPrev === null || !Number.isFinite(ePrev) || eA === ePrev) return 'gave-up';
      const t = (eB - eA) / (eA - ePrev);
      const kapA = full.kappa(eA, fromIndex(eA, w.nA));
      const kapP = full.kappa(ePrev, fromIndex(ePrev, w.nPrev));
      const kA = vacuumWavenumberPerNm(eA);
      const kP = vacuumWavenumberPerNm(ePrev);
      for (const j of [0, kapA.length - 1]) {
        const a = kapA[j].re / kA;
        if (!(a + (a - kapP[j].re / kP) * t > 0)) return 'unbound';
      }
      const n = predict(w, eB);
      return Math.abs(n.re) > Math.abs(n.im) ? 'gave-up' : 'overdamped';
    };

    /** One solve per live row at eB; the row that failed or jumped, if any. */
    const attempt = (eB: number, gridIndex: number): { n: Complex[] } | { failed: Walker } => {
      const found: Complex[] = [];
      const n: Complex[] = [];
      const predictions: Complex[] = [];
      for (const w of alive()) {
        // Branches known to be different from this one and already solved at
        // eB: its siblings (this step) and, on a grid energy, earlier curves.
        const others = gridIndex < 0 ? found : found.concat(rows
          .filter(other => other.batch !== w.row.batch && distinct(w.row, other) && other.cells[gridIndex] !== null)
          .map(other => (other.cells[gridIndex] as ModeSample).q));
        const predicted = predict(w, eB);
        let q: Complex;
        try {
          q = complexRoot(deflated(z => F(eB, z), others), fromIndex(eB, predicted));
        } catch (error) {
          if (error instanceof NoConvergenceError) return { failed: w };
          throw error;
        }
        const index = toIndex(eB, q);
        if (!Number.isFinite(index.re) || !Number.isFinite(index.im) || jumped(eB, index, predicted)) {
          return { failed: w };
        }
        found.push(q);
        n.push(index);
        predictions.push(predicted);
      }
      untangle(n, predictions);
      return { n };
    };

    /**
     * Advance every live row from the current energy to eB, bisecting in
     * energy on rejection. False only when no row is left.
     */
    const advance = (eB: number, depth: number, gridIndex: number): boolean => {
      for (;;) {
        const live = alive();
        if (!live.length) return false;
        const step = attempt(eB, gridIndex);
        if ('n' in step) {
          live.forEach((w, k) => {
            w.nPrev = w.nA;
            w.nA = step.n[k];
          });
          ePrev = eA;
          eA = eB;
          return true;
        }
        if (depth < maxBisections) {
          return advance(0.5 * (eA + eB), depth + 1, -1) && advance(eB, depth + 1, gridIndex);
        }
        // The smallest step still fails for this row. If the branch was
        // visibly on its way out, that is where the mode ends, not a failure.
        step.failed.end = fateBeyond(step.failed, eB);
      }
    };

    for (let i = startIndex + direction; i >= 0 && i < energies.length; i += direction) {
      const e = energies[i];
      if (!advance(e, 0, i)) break;
      for (const w of alive()) {
        const q = fromIndex(e, w.nA);
        const fate = isGuided(full, e, q);
        if (fate !== 'guided') {
          w.end = fate;
        } else if (rows.some(other => other.batch !== w.row.batch && !distinct(w.row, other)
          && other.cells[i] !== null && sameRoot((other.cells[i] as ModeSample).q, q))) {
          w.end = 'merged';
        } else {
          w.row.cells[i] = modeSample(full, e, q);
        }
      }
    }
    return walkers.map(w => w.end ?? 'window');
  };

  const ends: Array<{ low: ModeEnd; high: ModeEnd; seed: number }> = [];
  // Seeds are snapped onto the sample grid, so that "is this seed already on
  // a curve?" is a comparison at one energy.
  const step = (energyMaxEv - energyMinEv) / (nSamples - 1);
  const seedIndices = Array.from(new Set(
    seedEnergiesEv(layers, energyMinEv, energyMaxEv, seedFractions, options.resonanceOffset)
      .map(e => Math.min(nSamples - 1, Math.max(0, Math.round((e - energyMinEv) / step)))),
  ));
  let batchId = 0;
  for (const index of seedIndices) {
    const energyEv = energies[index];
    for (const batch of seedBatchesAt(energyEv)) {
      batchId += 1;
      const fresh = batch.filter(q => !taken(index, q, batchId));
      if (!fresh.length) continue;
      const batchRows = fresh.map((q): Row => {
        const row: Row = { batch: batchId, seedIndex: index, cells: new Array(nSamples).fill(null) };
        row.cells[index] = modeSample(full, energyEv, q);
        return row;
      });
      rows.push(...batchRows);
      const high = trackBatch(batchRows, index, 1);
      const low = trackBatch(batchRows, index, -1);
      batchRows.forEach((_, k) => ends.push({ low: low[k], high: high[k], seed: energyEv }));
    }
  }
  result.thicknessScales = Array.from(scaleSet).sort((a, b) => b - a);

  /* ---------------------------------------- near-degenerate siblings
   * Of two siblings that came out nearly degenerate, the one tracked first was
   * solved on a nearly double root. Re-solve it on the function deflated by
   * the other, which has a simple root there. Kept only if it converges and
   * stays put; otherwise the first value stands.
   */
  rows.forEach((row, r) => {
    row.cells.forEach((cell, i) => {
      if (cell === null) return;
      const near = rows
        .filter((other, o) => o > r && other.batch === row.batch && other.cells[i] !== null)
        .map(other => (other.cells[i] as ModeSample).q)
        .filter(q => cabs(csub(q, cell.q)) <= NEAR_DEGENERATE_REL * cabs(cell.q));
      if (!near.length) return;
      const e = energies[i];
      try {
        const q = complexRoot(deflated(z => F(e, z), near), cell.q);
        if (cabs(csub(q, cell.q)) <= NEAR_DEGENERATE_REL * cabs(cell.q) && isGuided(full, e, q) === 'guided') {
          row.cells[i] = modeSample(full, e, q);
        }
      } catch (error) {
        if (!(error instanceof NoConvergenceError)) throw error;
      }
    });
  });

  /* ----------------------------------------------------------- refinement
   * The lengths run over decades near a resonance and a log axis shows every
   * corner, so samples are added between neighbours that are further apart
   * than logGapTarget decades. Each added root is seeded from the midpoint of
   * its two converged neighbours and must land within the disc they span; one
   * that does not is dropped and the two neighbours stay joined by a straight segment.
   */
  const logGap = (a: ModeSample, b: ModeSample): number => {
    let gap = 0;
    for (const key of ['lPropNm', 'zetaTopNm', 'zetaBottomNm'] as const) {
      if (a[key] > 0 && b[key] > 0 && Number.isFinite(a[key]) && Number.isFinite(b[key])) {
        gap = Math.max(gap, Math.abs(Math.log10(b[key] / a[key])));
      }
    }
    return gap;
  };
  const refine = (a: ModeSample, b: ModeSample, depth: number, out: ModeSample[]): void => {
    if (depth >= maxRefineDepth || !(logGapTarget > 0) || logGap(a, b) <= logGapTarget) return;
    const e = 0.5 * (a.energyEv + b.energyEv);
    const nA = toIndex(a.energyEv, a.q);
    const nB = toIndex(b.energyEv, b.q);
    const guess = { re: 0.5 * (nA.re + nB.re), im: 0.5 * (nA.im + nB.im) };
    let q: Complex;
    try {
      q = complexRoot(z => F(e, z), fromIndex(e, guess));
    } catch (error) {
      if (error instanceof NoConvergenceError) return;
      throw error;
    }
    const n = toIndex(e, q);
    if (!(cabs(csub(n, guess)) <= 0.5 * cabs(csub(nB, nA))) || isGuided(full, e, q) !== 'guided') return;
    const mid = modeSample(full, e, q);
    refine(a, mid, depth + 1, out);
    out.push(mid);
    refine(mid, b, depth + 1, out);
  };

  rows.forEach((row, c) => {
    const coarse = row.cells.filter((s): s is ModeSample => s !== null);
    const samples: ModeSample[] = [];
    coarse.forEach((sample, i) => {
      if (i > 0) refine(coarse[i - 1], sample, 0, samples);
      samples.push(sample);
    });
    result.curves.push({ samples, lowEnd: ends[c].low, highEnd: ends[c].high, seedEnergyEv: ends[c].seed });
  });
  return result;
}

/* ==========================================================================
 * AN INDEPENDENT ROUTE TO Im q: THE LINE WIDTH OF THE LOSS FUNCTION
 * ==========================================================================
 *
 * Near a pole the reflection coefficient is r_p ~ A/(q - q_p), q_p = q' + i q''.
 * Cut along REAL q at fixed energy, Im r_p is then a Lorentzian centred on q'
 * with half width at half maximum q'':
 *
 *     FWHM in q = 2 q'',        L = 1/(2 q'') = 1/FWHM.
 *
 * No root is found on this route, so it checks the mode solver with nothing
 * in common but the transfer matrix. Three things decide whether it works:
 *
 * 1. REAL q, eta = 0. The lab's reflection MAP samples r_p at q = k - i eta
 *    with eta about half a grid cell, on purpose, so that an undamped pole
 *    does not render as disconnected beads. That eta adds DIRECTLY to the
 *    width: read off the map, the half width is q'' + eta and L comes out too
 *    short, worst where the loss is smallest. The width is measured here on
 *    the function it is handed and nothing else; hand it r_p at real q.
 *
 * 2. RESOLUTION. The long-range mode of a 5 nm silver film at 2 eV has
 *    q'' = 5.7e-9 /nm at q' = 1.0e-2 /nm: a line half a millionth of its own
 *    position wide, which any uniform scan steps straight over. So nothing is
 *    scanned: the peak is located by golden-section search inside a bracket
 *    around a known position, and each half-maximum crossing by stepping out
 *    geometrically from the peak (from 1e-13 of its position) and bisecting.
 *
 * 3. LOCALITY. The line is Lorentzian only close to the pole; further out the
 *    background and the neighbouring modes bend it. Only a LOCAL window is
 *    used: the peak is sought within `bracket` of the given centre (doubled,
 *    up to `limit`, if the peak sits on its edge) and the crossings within
 *    `limit` of the peak. A caller should make `limit` a fraction of the
 *    distance to the next mode. The half maximum is taken against zero, with
 *    no baseline fitted, so the agreement degrades as q''/q' and the
 *    background grow: parts in 1e6 for a long-range mode, parts in 1e3 for a
 *    lossy one. That residual is the Lorentzian approximation, not the solver.
 */
export interface LineWidth {
  /** Position of the maximum of |f|. */
  peak: number;
  /** Full width at half maximum, in the units of the argument. */
  fwhm: number;
}

/**
 * Peak and full width at half maximum of a single-peaked real function near
 * `centre`. See the banner above for the method and its three conditions.
 * NaN width if a half-maximum crossing is not found within `limit`.
 */
export function halfMaximumWidth(
  f: (x: number) => number,
  centre: number,
  bracket: number,
  limit: number,
): LineWidth {
  const sign = f(centre) < 0 ? -1 : 1;
  const h = (x: number): number => sign * f(x);
  const golden = (Math.sqrt(5) - 1) / 2;
  let half = Math.min(bracket, limit);
  let peak = centre;
  for (;;) {
    let a = centre - half;
    let b = centre + half;
    let c = b - golden * (b - a);
    let d = a + golden * (b - a);
    let fc = h(c);
    let fd = h(d);
    for (let i = 0; i < 200 && b - a > 4 * Number.EPSILON * Math.abs(centre); i++) {
      if (fc > fd) {
        b = d;
        d = c;
        fd = fc;
        c = b - golden * (b - a);
        fc = h(c);
      } else {
        a = c;
        c = d;
        fc = fd;
        d = a + golden * (b - a);
        fd = h(d);
      }
    }
    peak = 0.5 * (a + b);
    // A maximum on the edge of the bracket is the edge, not the peak.
    if (Math.abs(peak - centre) < 0.98 * half || half >= limit) break;
    half = Math.min(2 * half, limit);
  }
  const top = h(peak);
  const crossing = (direction: 1 | -1): number => {
    let step = 1e-13 * Math.max(Math.abs(peak), Number.MIN_VALUE);
    let inside = peak;
    let outside = peak + direction * step;
    while (h(outside) > top / 2) {
      inside = outside;
      step *= 2;
      if (step > limit) return Number.NaN;
      outside = peak + direction * step;
    }
    for (let i = 0; i < 80; i++) {
      const mid = 0.5 * (inside + outside);
      if (h(mid) > top / 2) inside = mid;
      else outside = mid;
    }
    return 0.5 * (inside + outside);
  };
  return { peak, fwhm: crossing(1) - crossing(-1) };
}
