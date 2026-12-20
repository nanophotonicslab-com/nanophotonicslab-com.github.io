/**
 * Tests for spp-mode-sweep.ts: the guided modes of a Drude multilayer followed
 * over photon energy, and the two lengths read off each.
 *
 * WHERE THE REFERENCE NUMBERS COME FROM. Nothing here is taken from a summary.
 *   (a) the single-interface closed form of `surface-plasmon.ts`
 *       (`interfaceLengthsNm`), which the sweep must reduce to at N = 2;
 *   (b) rows copied verbatim from two committed artifacts of the SP_propagation
 *       sources, `figures/film_vs_interface.csv` and
 *       `figures/multilayer_modes_2eV.csv`, inlined (as spp-multilayer.test.ts
 *       does, and for the same reason: the files live in a download folder
 *       outside this repository) so the strings can be diffed against them;
 *   (c) the Drude parameter sets of `scripts/spp/drude.py` that produced those
 *       files.
 *
 * Every comparison against (b) is made on a root the sweep reached by ENERGY
 * CONTINUATION from a seed at another energy: the windows below are chosen so
 * that no seed sits at 2 eV, the energy of both artifacts.
 */

import { describe, expect, it } from 'vitest';
import {
  BARRIER_EFOLDS_RESOLVED,
  type DrudeStackLayer,
  type ModeCurve,
  type ModeSample,
  barrierEfolds,
  drudeStack,
  halfMaximumWidth,
  isGuided,
  modeSample,
  seedEnergiesEv,
  sweepStackModes,
} from './spp-mode-sweep';
import { NoConvergenceError, complexRoot } from './spp-roots';
import {
  HBARC_EV_NM,
  epsilonDrude,
  interfaceLengthsNm,
  interfaceWavevectorPerNm,
} from './surface-plasmon';

/* ------------------------------------------------- Python parameter sets */

/** spp/drude.py: METALS, backed out of thesis Table 1.2. */
const METALS = {
  Au: { epsInf: 9.453, wpEv: 9.044, gammaEv: 0.0721 },
  Ag: { epsInf: 4.008, wpEv: 9.171, gammaEv: 0.0214 },
  Cu: { epsInf: 8.017, wpEv: 8.884, gammaEv: 0.1047 },
} as const;
type MetalName = keyof typeof METALS;

const AIR: DrudeStackLayer = { epsInf: 1, wpEv: 0, gammaEv: 0, name: 'air' };
/** SiO2 as n = 1.45 (eps = 2.1025), the value multilayer_modes_2eV.csv used. NOT 2.25. */
const SIO2 = (dNm: number): DrudeStackLayer => ({ epsInf: 1.45 ** 2, wpEv: 0, gammaEv: 0, dNm, name: 'SiO2' });
const metal = (name: MetalName, dNm?: number): DrudeStackLayer => ({ ...METALS[name], dNm, name });
const film = (name: MetalName, dNm: number): DrudeStackLayer[] => [AIR, metal(name, dNm), AIR];

const E_EV = 2.0;
const K0 = E_EV / HBARC_EV_NM;

/**
 * Window and sampling for the comparisons at 2 eV: 1..3 eV in 41 samples puts
 * a sample on 2 eV (index 20) and the uniform seeds on indices 3, 12, 22 and
 * 32 (resonance seeds, where a metal has one in the window, land elsewhere
 * again: Au 2.71 and 2.88 eV, Cu 2.87 eV). The 2 eV root is always a
 * continued one, which the first test below asserts.
 */
const WINDOW = { eMin: 1, eMax: 3, samples: 41 } as const;

function sweepAt2Ev(layers: DrudeStackLayer[]) {
  // Refinement off: only the uniform samples, so index 20 is 2 eV in every curve.
  return sweepStackModes(layers, WINDOW.eMin, WINDOW.eMax, { samples: WINDOW.samples, logGapTarget: 0 });
}

function at2Ev(curve: ModeCurve): ModeSample {
  const sample = curve.samples.find(s => Math.abs(s.energyEv - E_EV) < 1e-9);
  if (!sample) throw new Error('curve has no sample at 2 eV');
  return sample;
}

/** The curves that hold a 2 eV sample, ascending in Re q there. */
function modesAt2Ev(layers: DrudeStackLayer[]): ModeSample[] {
  return sweepAt2Ev(layers).curves
    .filter(c => c.samples.some(s => Math.abs(s.energyEv - E_EV) < 1e-9))
    .map(at2Ev)
    .sort((a, b) => a.q.re - b.q.re);
}

function rel(actual: number, expected: number): number {
  return Math.abs(actual - expected) / Math.abs(expected);
}

function expectRelative(actual: number, expected: number, tol: number, what = ''): void {
  const r = rel(actual, expected);
  expect(r, `${what} actual ${actual} vs ${expected} (rel ${r.toExponential(2)})`).toBeLessThan(tol);
}

function parseCsv(text: string): string[][] {
  return text.trim().split('\n').map(line => line.trim().split(','));
}

/* ========================================================================= */
describe('where the seeds go', () => {
  it('never puts one on 2 eV in the comparison window, for any of the three metals', () => {
    const step = (WINDOW.eMax - WINDOW.eMin) / (WINDOW.samples - 1);
    for (const name of ['Au', 'Ag', 'Cu'] as const) {
      const indices = seedEnergiesEv(film(name, 20), WINDOW.eMin, WINDOW.eMax)
        .map(e => Math.round((e - WINDOW.eMin) / step));
      expect(indices).not.toContain(20);
      expect(indices.length).toBeGreaterThanOrEqual(4);
    }
  });

  it('brackets every interface resonance and sits below every bulk plasma energy', () => {
    // Lab default metal in air on glass: resonances 9/sqrt(2) = 6.364 eV (air)
    // and 9/sqrt(3.25) = 4.992 eV (glass), bulk plasma energy 9 eV.
    const layers: DrudeStackLayer[] = [AIR, { epsInf: 1, wpEv: 9, gammaEv: 0.05, dNm: 25 }, { epsInf: 2.25, wpEv: 0, gammaEv: 0 }];
    const seeds = seedEnergiesEv(layers, 0.001, 10.62);
    for (const expected of [6.364 * 0.97, 6.364 * 1.03, 4.992 * 0.97, 4.992 * 1.03, 9 * 0.97]) {
      expect(seeds.some(e => Math.abs(e - expected) < 2e-3), `seed near ${expected}`).toBe(true);
    }
    expect(seedEnergiesEv(layers, 1, 3)).toHaveLength(4); // none of them in 1..3 eV
    expect(seedEnergiesEv(layers, 0.001, 10.62, [0.5], 0)).toEqual([0.001 + 0.5 * (10.62 - 0.001)]);
  });

  it('finds the air-side plasmon of a film on glass whatever the window', () => {
    // Bound only from its cut-off at the glass light line (about 5.65 eV) to
    // its resonance: uniform seeds alone missed it for two of these windows.
    const layers: DrudeStackLayer[] = [AIR, { epsInf: 1, wpEv: 9, gammaEv: 0.05, dNm: 25 }, { epsInf: 2.25, wpEv: 0, gammaEv: 0 }];
    for (const [eMin, eMax] of [[0.001, 10.62], [0.05, 8], [4, 7], [5, 9]]) {
      const narrow = sweepStackModes(layers, eMin, eMax).curves
        .filter(c => c.lowEnd === 'unbound' && c.samples[0].energyEv > 5);
      expect(narrow, `window ${eMin}..${eMax}`).toHaveLength(1);
      expect(narrow[0].samples[0].energyEv).toBeGreaterThan(5.5);
      expect(narrow[0].samples[narrow[0].samples.length - 1].energyEv).toBeLessThan(6.5);
    }
  });
});

/* ========================================================================= */
describe('N = 2: the sweep reduces to the single-interface closed form', () => {
  /**
   * The strongest anchor there is: `interfaceLengthsNm` was validated on its
   * own, and a two-medium stack has to give the same three lengths at every
   * energy the sweep samples. The window stops short of the resonance
   * (hbar omega_sp = 3.67 eV for this silver) so that every sample is inside
   * the closed form's own window Re eps2 < -eps1.
   *
   * Tolerance. The secant stops on a relative STEP of 1e-12 in q, and being
   * superlinear leaves q itself good to rounding. L = 1/(2 Im q) then carries
   * the rounding of q amplified by Re q / Im q, about 2e3 here: 1e-12 is
   * asserted for the depths and 1e-11 for L, and the measured worst cases are
   * well inside both.
   */
  const run = sweepStackModes([AIR, metal('Ag')], 1, 3.4);
  const flipped = sweepStackModes([metal('Ag'), AIR], 1, 3.4);

  it('finds exactly one mode, spanning the window', () => {
    expect(run.curves).toHaveLength(1);
    expect(run.curves[0].lowEnd).toBe('window');
    expect(run.curves[0].highEnd).toBe('window');
    expect(run.curves[0].samples.length).toBeGreaterThanOrEqual(run.energiesEv.length);
    expect(run.seedsLost).toBe(0);
  });

  it('reproduces L, zeta_top and zeta_bottom at every sample', () => {
    let worstL = 0;
    let worstZeta = 0;
    for (const s of run.curves[0].samples) {
      const ref = interfaceLengthsNm(s.energyEv, 1, epsilonDrude(METALS.Ag, s.energyEv));
      worstL = Math.max(worstL, rel(s.lPropNm, ref.lPropNm));
      worstZeta = Math.max(worstZeta, rel(s.zetaTopNm, ref.zetaDNm), rel(s.zetaBottomNm, ref.zetaMNm));
      expect(rel(s.lambdaSppNm, ref.lambdaSppNm)).toBeLessThan(1e-12);
    }
    expect(worstL).toBeLessThan(1e-11);
    expect(worstZeta).toBeLessThan(1e-12);
  });

  it('swaps top and bottom, and nothing else, when the stack is turned over', () => {
    expect(flipped.curves).toHaveLength(1);
    for (const s of flipped.curves[0].samples) {
      const ref = interfaceLengthsNm(s.energyEv, 1, epsilonDrude(METALS.Ag, s.energyEv));
      expect(rel(s.zetaTopNm, ref.zetaMNm)).toBeLessThan(1e-12);
      expect(rel(s.zetaBottomNm, ref.zetaDNm)).toBeLessThan(1e-12);
      expect(rel(s.lPropNm, ref.lPropNm)).toBeLessThan(1e-11);
    }
  });

  it('keeps the factor of two between the two conventions', () => {
    // L is an INTENSITY length, 1/(2 Im q); the depths are AMPLITUDE depths,
    // 1/Re kappa. Rebuilt here from q and kappa so a "unified" port fails.
    const stack = drudeStack([AIR, metal('Ag')]);
    for (const s of run.curves[0].samples.filter((_, i) => i % 25 === 0)) {
      const kap = stack.kappa(s.energyEv, s.q);
      expect(s.lPropNm * 2 * s.q.im).toBeCloseTo(1, 12);
      expect(s.zetaTopNm * kap[0].re).toBeCloseTo(1, 12);
      expect(s.zetaBottomNm * kap[1].re).toBeCloseTo(1, 12);
    }
  });

  it('ends where the closed form ends, at the surface-plasmon resonance', () => {
    // Re eps2 = -eps1 at E = wp / sqrt(epsInf + 1) (gamma << E): 4.0965 eV.
    // `isGuided` asks |Re q| > |Im q| instead, which is the same window to
    // second order in the loss, so the curve must stop within one sample of it.
    const wide = sweepStackModes([AIR, metal('Ag')], 1, 6, { logGapTarget: 0 });
    const curve = wide.curves[0];
    const step = wide.energiesEv[1] - wide.energiesEv[0];
    const eSp = Math.sqrt(METALS.Ag.wpEv ** 2 / (METALS.Ag.epsInf + 1) - METALS.Ag.gammaEv ** 2);
    expect(wide.curves).toHaveLength(1);
    expect(['unbound', 'overdamped']).toContain(curve.highEnd);
    expect(Math.abs(curve.samples[curve.samples.length - 1].energyEv - eSp)).toBeLessThan(step);
  });
});

/* ========================================================================= */
describe('figures/film_vs_interface.csv: air / metal / air at 2 eV', () => {
  /**
   * Verbatim rows. Columns: metal, mode, d_nm, Re q/k, L_SPP in um, zeta_air
   * in nm. The file is `np.geomspace(5, 300, 120)` written with `:.4g` for the
   * thickness and `:.6g` for the rest, so:
   *   - the d = 5 and d = 300 rows carry an EXACT thickness and are held to
   *     the six digits of the other columns;
   *   - every other row's thickness is rounded to four significant digits, so
   *     solving at the printed d is solving a film up to 5e-4 thinner or
   *     thicker. That moves L by about 3e-4 relative for the rows below; they
   *     are held to 1e-3, which measures the solver and not the rounding.
   */
  const ROWS_EXACT_D = `
Au,LRSPP,5,1.00038,11299.3,3578.72
Au,SRSPP,5,3.7365,0.211139,27.4006
Ag,LRSPP,5,1.00036,88340.4,3691.73
Ag,SRSPP,5,2.53594,1.74464,42.3362
Cu,LRSPP,5,1.00038,9174.39,3597.94
Cu,SRSPP,5,3.51948,0.172077,29.2294
Au,LRSPP,300,1.0487,14.0508,312.168
Au,SRSPP,300,1.04871,14.0357,312.137
Ag,LRSPP,300,1.03074,115.996,394.887
Ag,SRSPP,300,1.03074,115.981,394.884
Cu,LRSPP,300,1.04544,11.4904,323.275
Cu,SRSPP,300,1.04545,11.4811,323.253
`;
  const ROWS_ROUNDED_D = `
Au,LRSPP,12.23,1.00222,1704.77,1481.06
Au,SRSPP,12.23,1.79423,0.598347,66.1844
Ag,LRSPP,12.23,1.00206,11816,1537.58
Ag,SRSPP,12.23,1.39371,5.6236,101.629
Cu,LRSPP,12.23,1.00219,1366.69,1490.12
Cu,SRSPP,12.23,1.7178,0.49529,70.5481
Ag,LRSPP,99.76,1.02913,136.462,405.792
Ag,SRSPP,99.76,1.03243,99.6873,384.279
Ag,LRSPP,150.8,1.03056,118.736,396.081
Ag,SRSPP,150.8,1.03092,113.339,393.693
Au,LRSPP,150.8,1.04779,14.9584,315.219
Au,SRSPP,150.8,1.04964,13.2104,309.118
`;
  const ROWS_INTERFACE = `
Au,single interface,inf,1.0487,14.0432,312.152
Ag,single interface,inf,1.03074,115.988,394.885
Cu,single interface,inf,1.04545,11.4857,323.264
`;

  /**
   * Index 0 of the ascending-in-Re-q order is the long-range branch (verified
   * by field parity in spp-multilayer.test.ts); at d = 300 nm the two Re q
   * agree to five digits and it is Im q that tells them apart, so the pair is
   * ordered by propagation length there — long-range travels further.
   */
  function branch(layers: DrudeStackLayer[], mode: string): ModeSample {
    const modes = modesAt2Ev(layers);
    expect(modes, 'a symmetric film carries two branches at 2 eV').toHaveLength(2);
    const byLength = [...modes].sort((a, b) => b.lPropNm - a.lPropNm);
    return mode === 'LRSPP' ? byLength[0] : byLength[1];
  }

  it.each(parseCsv(ROWS_EXACT_D))('%s %s at d = %s nm (exact thickness)', (name, mode, d, re, l, zeta) => {
    const s = branch(film(name as MetalName, Number(d)), mode);
    expectRelative(s.q.re / K0, Number(re), 1e-5, 'Re q / k');
    expectRelative(s.lPropNm * 1e-3, Number(l), 1e-5, 'L_SPP');
    expectRelative(s.zetaTopNm, Number(zeta), 1e-5, 'zeta_air');
    expect(s.zetaBottomNm).toBeCloseTo(s.zetaTopNm, 6); // symmetric cladding
  });

  it.each(parseCsv(ROWS_ROUNDED_D))('%s %s at d = %s nm (thickness rounded in the file)', (name, mode, d, re, l, zeta) => {
    const s = branch(film(name as MetalName, Number(d)), mode);
    expectRelative(s.q.re / K0, Number(re), 1e-4, 'Re q / k');
    expectRelative(s.lPropNm * 1e-3, Number(l), 1e-3, 'L_SPP');
    expectRelative(s.zetaTopNm, Number(zeta), 1e-3, 'zeta_air');
  });

  it.each(parseCsv(ROWS_INTERFACE))('%s %s', (name, _mode, _d, re, l, zeta) => {
    const modes = modesAt2Ev([AIR, metal(name as MetalName)]);
    expect(modes).toHaveLength(1);
    expectRelative(modes[0].q.re / K0, Number(re), 1e-5, 'Re q / k');
    expectRelative(modes[0].lPropNm * 1e-3, Number(l), 1e-5, 'L_SPP');
    expectRelative(modes[0].zetaTopNm, Number(zeta), 1e-5, 'zeta_air');
  });
});

/* ========================================================================= */
describe('figures/multilayer_modes_2eV.csv: the 7-medium stack', () => {
  /** Byte copy. air | Ag 20 | SiO2 15 | Ag 20 | SiO2 15 | Ag 20 | air, SiO2 = 1.45^2. */
  const CSV = `
mode,q_lossless_1/um,Re_q_1/um,Im_q_1/um,Re_q_over_k,L_SPP_um,zeta_top_nm,zeta_bottom_nm
0,10.4152,10.4153,0.00293901,1.02761,170.126,417.027,417.027
1,10.5943,10.5942,0.00901284,1.04526,55.4764,324.265,324.265
2,32.1325,32.1321,0.153214,3.17026,3.26342,32.7958,32.7958
3,42.3864,42.3861,0.255328,4.18196,1.95826,24.2975,24.2975
`;
  const rows = parseCsv(CSV).slice(1).map(r => r.map(Number));
  const layers = [AIR, metal('Ag', 20), SIO2(15), metal('Ag', 20), SIO2(15), metal('Ag', 20), AIR];
  const modes = modesAt2Ev(layers);

  it('finds exactly the four modes of the file', () => {
    expect(modes).toHaveLength(rows.length);
  });

  it.each(rows)('mode %d: q, L and both depths to the six digits of the file', (index, _q0, reQ, imQ, reQk, lUm, zTop, zBottom) => {
    const s = modes[index];
    expectRelative(s.q.re * 1e3, reQ, 1e-5, 'Re q');
    expectRelative(s.q.im * 1e3, imQ, 1e-5, 'Im q');
    expectRelative(s.q.re / K0, reQk, 1e-5, 'Re q / k');
    expectRelative(s.lPropNm * 1e-3, lUm, 1e-5, 'L_SPP');
    expectRelative(s.zetaTopNm, zTop, 1e-5, 'zeta_top');
    expectRelative(s.zetaBottomNm, zBottom, 1e-5, 'zeta_bottom');
  });

  it('gives a different answer with SiO2 = 2.25, so the two artifacts cannot be mixed', () => {
    const other = layers.map(l => (l.name === 'SiO2' ? { ...l, epsInf: 2.25 } : l));
    const shifted = modesAt2Ev(other);
    expect(shifted).toHaveLength(4);
    expect(rel(shifted[2].q.re * 1e3, rows[2][2])).toBeGreaterThan(1e-2);
  });
});

/* ========================================================================= */
describe('the ordering the two views exist to show', () => {
  /**
   * Strict inequalities, no tolerance, no reference data. For a thin symmetric
   * metal film the long-range branch travels furthest and is the least
   * confined, the short-range branch the opposite, and the single interface
   * sits between them: L_LR > L_interface > L_SR, and the same for zeta, so
   * the ranking by CONFINEMENT (small zeta is tight) is the reverse of the
   * ranking by propagation. If the branch labels are ever swapped, every one
   * of these fails.
   */
  const cases: Array<[MetalName, number]> = [['Ag', 5], ['Ag', 20], ['Au', 10], ['Cu', 40]];

  // 1 to 2.4 eV: below the resonance of all three metals (Au 2.80, Cu 2.96).
  it.each(cases)('%s film, %d nm, at every sample from 1 to 2.4 eV', (name, dNm) => {
    const run = sweepStackModes(film(name, dNm), 1, 2.4, { samples: WINDOW.samples, logGapTarget: 0 });
    expect(run.curves).toHaveLength(2);
    // Index 0 in ascending Re q is the long-range branch.
    const [lr, sr] = [...run.curves].sort((a, b) => a.samples[0].q.re - b.samples[0].q.re);
    expect(lr.samples).toHaveLength(WINDOW.samples);
    expect(sr.samples).toHaveLength(WINDOW.samples);
    lr.samples.forEach((long, i) => {
      const short = sr.samples[i];
      expect(short.energyEv).toBe(long.energyEv);
      const single = interfaceLengthsNm(long.energyEv, 1, epsilonDrude(METALS[name], long.energyEv));
      expect(long.q.im).toBeLessThan(short.q.im);
      expect(long.lPropNm).toBeGreaterThan(single.lPropNm);
      expect(single.lPropNm).toBeGreaterThan(short.lPropNm);
      expect(long.zetaTopNm).toBeGreaterThan(single.zetaDNm);
      expect(single.zetaDNm).toBeGreaterThan(short.zetaTopNm);
    });
  });
});

/* ========================================================================= */
describe('thick films: continuation survives where the grid scan is blind', () => {
  const thicknesses = [20, 50, 99, 100, 150, 250, 400, 800];
  const single = interfaceLengthsNm(E_EV, 1, epsilonDrude(METALS.Ag, E_EV));
  const results = thicknesses.map(d => ({ d, modes: modesAt2Ev(film('Ag', d)) }));

  it('is the regime the scan cannot enumerate: realModes returns nothing from 100 nm', () => {
    const scan = (d: number) => drudeStack(film('Ag', d), 0).realModes(E_EV, K0 * 1.0000001, 0.6);
    expect(scan(99)).toHaveLength(2);
    expect(scan(100)).toHaveLength(0);
    expect(scan(250)).toHaveLength(0);
    expect(drudeStack(film('Ag', 250), 0).realModes(E_EV, K0 * 1.0000001, 0.6, 'TM', { n: 2_000_000 }))
      .toHaveLength(0);
  });

  it.each(results)('still finds both branches at d = $d nm', ({ modes }) => {
    expect(modes).toHaveLength(2);
    for (const s of modes) {
      expect(Number.isFinite(s.lPropNm) && s.lPropNm > 0).toBe(true);
      expect(Number.isFinite(s.zetaTopNm) && s.zetaTopNm > 0).toBe(true);
    }
  });

  it('adds thinner seed scans exactly when the barrier calls for them', () => {
    expect(sweepAt2Ev(film('Ag', 20)).thicknessScales).toEqual([1]);
    expect(sweepAt2Ev(film('Ag', 250)).thicknessScales.length).toBeGreaterThan(1);
    expect(barrierEfolds(film('Ag', 20), E_EV)).toBeLessThan(BARRIER_EFOLDS_RESOLVED);
    expect(barrierEfolds(film('Ag', 250), E_EV)).toBeGreaterThan(BARRIER_EFOLDS_RESOLVED);
    // kappa_metal of the air/Ag plasmon at 2 eV, times the thickness.
    const eps = epsilonDrude({ ...METALS.Ag, gammaEv: 0 }, E_EV).re;
    expect(barrierEfolds(film('Ag', 100), E_EV)).toBeCloseTo((100 * K0 * -eps) / Math.sqrt(-eps - 1), 10);
  });

  it('converges onto the single interface, both branches, all three lengths', () => {
    const spread = results.map(({ modes }) => Math.max(
      ...modes.map(s => Math.max(
        rel(s.lPropNm, single.lPropNm),
        rel(s.zetaTopNm, single.zetaDNm),
        rel(s.zetaBottomNm, single.zetaDNm),
      )),
    ));
    // Measured: 28, 1.9, 0.18, 0.17, 2.4e-2, 4.8e-4, 1.1e-6, 9.8e-7.
    expect(spread[0]).toBeGreaterThan(1); // 20 nm: nothing like an interface
    // Strictly closer with every step up to 400 nm ...
    for (let i = 1; i <= thicknesses.indexOf(400); i++) expect(spread[i]).toBeLessThan(spread[i - 1]);
    // ... and from there on the two roots are one double root to rounding,
    // which a secant resolves only to about 1e-9 in q. L = 1/(2 Im q) carries
    // that amplified by Re q / Im q ~ 2.4e3: a floor of about 1e-6 in L, at
    // which the film IS the interface for any purpose of a plot.
    expect(spread[thicknesses.indexOf(400)]).toBeLessThan(5e-6);
    expect(spread[thicknesses.indexOf(800)]).toBeLessThan(5e-6);
  });

  it('keeps each branch on its own parity from one end of the window to the other', () => {
    // H_y of a symmetric film is even or odd about the mid-plane. Deflation
    // alone let the two curves exchange roots (a 150 nm film swapped parity
    // between 1.0 and 1.2 eV); this is the test that sees it. The first curve
    // (lower Re q at the seed) is the long-range branch: even H_y, longer L.
    for (const dNm of [100, 150.8, 300]) {
      const layers = film('Ag', dNm);
      const stack = drudeStack(layers);
      const run = sweepAt2Ev(layers);
      expect(run.curves).toHaveLength(2);
      const signs = run.curves.map(curve => curve.samples.map(s => {
        const profile = stack.fieldProfile(s.energyEv, s.q, [-1e-6, dNm + 1e-6]);
        if (profile.pol !== 'TM') throw new Error('TM expected');
        const [top, bottom] = profile.hy;
        return Math.sign(top.re * bottom.re + top.im * bottom.im);
      }));
      expect(new Set(signs[0])).toEqual(new Set([1]));
      expect(new Set(signs[1])).toEqual(new Set([-1]));
      run.curves[0].samples.forEach((long, i) => {
        expect(long.lPropNm).toBeGreaterThan(run.curves[1].samples[i].lPropNm);
      });
    }
  });
});

/* ========================================================================= */
describe('what is and is not a point', () => {
  const dmd = film('Ag', 20);

  it('returns no curve, and no error, where there is no guided mode', () => {
    // Two dielectrics: nothing is bound to their interface.
    const run = sweepStackModes([AIR, { epsInf: 2.25, wpEv: 0, gammaEv: 0 }], 1, 3);
    expect(run.curves).toEqual([]);
    expect(run.seedsLost).toBe(0);
  });

  it('does find the TM modes of a dielectric slab: guided is not the same as plasmonic', () => {
    // A 300 nm glass slab in air guides by total internal reflection. Those
    // are bound TM modes of the stack and the sweep reports them; with no
    // loss anywhere they have a confinement and no propagation length.
    const run = sweepStackModes([AIR, { epsInf: 2.25, wpEv: 0, gammaEv: 0, dNm: 300 }, AIR], 1, 3);
    expect(run.curves.length).toBeGreaterThanOrEqual(1);
    for (const curve of run.curves) {
      for (const s of curve.samples) {
        const k = s.energyEv / HBARC_EV_NM;
        expect(s.q.re / k).toBeGreaterThan(1);
        expect(s.q.re / k).toBeLessThan(1.5);
        expect(Number.isNaN(s.lPropNm)).toBe(true);
        expect(s.zetaTopNm).toBeGreaterThan(0);
      }
    }
  });

  it('returns nothing for an empty or inverted window', () => {
    expect(sweepStackModes(dmd, 3, 1).curves).toEqual([]);
    expect(sweepStackModes(dmd, 0, 1).curves).toEqual([]);
    expect(sweepStackModes(dmd, Number.NaN, 1).curves).toEqual([]);
  });

  it('gives NaN, never Infinity, for the propagation length of a lossless stack', () => {
    const lossless = dmd.map(l => ({ ...l, gammaEv: 0 }));
    const run = sweepAt2Ev(lossless);
    expect(run.curves).toHaveLength(2);
    for (const curve of run.curves) {
      for (const s of curve.samples) {
        expect(Number.isNaN(s.lPropNm)).toBe(true);
        expect(Number.isFinite(s.zetaTopNm) && s.zetaTopNm > 0).toBe(true);
        expect(Number.isFinite(s.zetaBottomNm) && s.zetaBottomNm > 0).toBe(true);
      }
    }
  });

  it('never emits zero, a negative number or Infinity as a length', () => {
    const run = sweepStackModes(dmd, 0.05, 6);
    for (const curve of run.curves) {
      for (const s of curve.samples) {
        for (const value of [s.lPropNm, s.lambdaSppNm, s.zetaTopNm, s.zetaBottomNm]) {
          expect(Number.isFinite(value) && value > 0).toBe(true);
        }
      }
    }
  });

  it('emits only roots of the mode function that are bound and propagating', () => {
    const run = sweepStackModes(dmd, 0.05, 6);
    const stack = drudeStack(dmd);
    expect(run.curves.length).toBeGreaterThanOrEqual(2);
    for (const curve of run.curves) {
      let previous = -Infinity;
      for (const s of curve.samples) {
        expect(s.energyEv).toBeGreaterThan(previous); // ascending, no repeats
        previous = s.energyEv;
        expect(s.q.im).toBeGreaterThanOrEqual(0);
        expect(isGuided(stack, s.energyEv, s.q)).toBe('guided');
        const residual = Math.hypot(...Object.values(stack.dispersion(s.energyEv, s.q)));
        const scale = Math.hypot(...Object.values(stack.dispersion(s.energyEv, { re: s.q.re * 1.01, im: s.q.im * 1.01 })));
        expect(residual).toBeLessThan(1e-9 * scale);
      }
    }
  });

  it('names the end of a branch: the window, a resonance, or a light line', () => {
    // The two film branches reach the low edge of the window and stop for a
    // physical reason well short of the high edge; whatever else is found
    // near the resonance (the lossy fold of the upper branch) ends physically
    // at both ends. Nothing here is a solver failure.
    const run = sweepStackModes(dmd, 0.05, 6);
    const physical = ['unbound', 'overdamped'];
    const fromLowEdge = run.curves.filter(c => c.lowEnd === 'window');
    expect(fromLowEdge).toHaveLength(2);
    for (const curve of fromLowEdge) {
      expect(physical).toContain(curve.highEnd);
      expect(curve.samples[curve.samples.length - 1].energyEv).toBeLessThan(5);
    }
    for (const curve of run.curves.filter(c => c.lowEnd !== 'window')) {
      expect(physical).toContain(curve.lowEnd);
      expect(physical).toContain(curve.highEnd);
    }
    // On glass the air-side plasmon leaks into the substrate below a cut-off:
    // a branch that ends at the glass light line, not a solver failure.
    // (The lab's default Drude metal, hbar wp = 9 eV, gamma = 0.05 eV, 25 nm.)
    const glassStack: DrudeStackLayer[] = [
      AIR,
      { epsInf: 1, wpEv: 9, gammaEv: 0.05, dNm: 25 },
      { epsInf: 2.25, wpEv: 0, gammaEv: 0 },
    ];
    const onGlass = sweepStackModes(glassStack, 0.05, 8);
    const stack = drudeStack(glassStack);
    const cutOff = onGlass.curves.filter(c => c.lowEnd === 'unbound');
    expect(onGlass.curves.every(c => c.lowEnd !== 'gave-up' && c.highEnd !== 'gave-up')).toBe(true);
    expect(cutOff.length).toBeGreaterThanOrEqual(1);
    for (const curve of cutOff) {
      const first = curve.samples[0];
      const k = first.energyEv / HBARC_EV_NM;
      // Just outside the glass light line, and barely reaching into the glass.
      expect(first.q.re * first.q.re - first.q.im * first.q.im).toBeGreaterThan(2.25 * k * k);
      expect(first.q.re / k).toBeLessThan(1.6);
      expect(stack.kappa(first.energyEv, first.q)[2].re).toBeGreaterThan(0);
      expect(first.zetaBottomNm).toBeGreaterThan(first.zetaTopNm);
    }
  });

  it('reports a solver failure as gave-up, not as the end of the mode', () => {
    // No step may be bisected and the predictor must hit to 1e-9: every step
    // away from the seed is rejected, and the branch is in no way on its way
    // out, so both ends are the solver's doing and must say so.
    const run = sweepStackModes([AIR, metal('Ag')], 1, 3, { samples: 9, maxBisections: 0, maxIndexJump: 1e-9 });
    expect(run.curves.length).toBeGreaterThanOrEqual(1);
    for (const curve of run.curves) {
      expect(curve.lowEnd === 'gave-up' || curve.highEnd === 'gave-up').toBe(true);
    }
  });
});

/* ========================================================================= */
describe('the building blocks', () => {
  it('scales damping and thickness, and only those, in drudeStack', () => {
    const layers = film('Ag', 30);
    const stack = drudeStack(layers, 0.5, 0.25);
    expect(stack.thicknessesNm).toEqual([7.5]);
    expect(stack.eps(E_EV)[1]).toEqual(epsilonDrude({ ...METALS.Ag, gammaEv: METALS.Ag.gammaEv / 2 }, E_EV));
    expect(drudeStack(layers, 0).eps(E_EV)[1].im).toBe(0);
    expect(drudeStack([AIR, metal('Ag')]).nMedia).toBe(2);
  });

  it('mirrors a root with Im q < 0 onto its decaying twin, leaving the lengths alone', () => {
    const stack = drudeStack([AIR, metal('Ag')]);
    const q = interfaceWavevectorPerNm(E_EV, 1, epsilonDrude(METALS.Ag, E_EV));
    const forward = modeSample(stack, E_EV, q);
    const mirrored = modeSample(stack, E_EV, { re: -q.re, im: -q.im });
    expect(mirrored.q).toEqual(q);
    expect(mirrored).toEqual(forward);
  });

  it('classifies a root as guided, unbound or overdamped', () => {
    const stack = drudeStack([AIR, metal('Ag')]);
    const q = interfaceWavevectorPerNm(E_EV, 1, epsilonDrude(METALS.Ag, E_EV));
    expect(isGuided(stack, E_EV, q)).toBe('guided');
    // Real q inside the air light cone: k_z is real there, so Re kappa = 0.
    expect(isGuided(stack, E_EV, { re: 0.5 * K0, im: 0 })).toBe('unbound');
    expect(isGuided(stack, E_EV, { re: 2 * K0, im: 3 * K0 })).toBe('overdamped');
    // Decaying sheet, so isBound passes, but inside the air light cone.
    expect(stack.isBound(E_EV, { re: 0.5 * K0, im: 1e-6 })).toBe(true);
    expect(isGuided(stack, E_EV, { re: 0.5 * K0, im: 1e-6 })).toBe('unbound');
  });

  it('uses the same secant as the solver it wraps', () => {
    // Guard against the sweep growing a private root finder: the 2 eV root of
    // the single interface, re-solved with complexRoot from a 2% kick.
    const stack = drudeStack([AIR, metal('Ag')]);
    const q = modesAt2Ev([AIR, metal('Ag')])[0].q;
    const again = complexRoot(z => stack.dispersion(E_EV, z), { re: q.re * 1.02, im: q.im });
    expect(rel(again.re, q.re)).toBeLessThan(1e-12);
    expect(() => complexRoot(() => ({ re: 1, im: 0 }), 1)).toThrow(NoConvergenceError);
  });
});

/* ========================================================================= */
describe('Im q a second way: the line width of the loss function', () => {
  /**
   * Near a pole r_p ~ A/(q - q' - i q''), so Im r_p cut along REAL q at fixed
   * energy is a Lorentzian of half width q''. That gives Im q, and with it the
   * propagation length 1/(2 q'') = 1/FWHM, with no root finding at all — only
   * the reflection amplitude of the same stack. The mode solver's q'' has to
   * agree with it.
   *
   * The window, per mode: the peak is sought within 1e-3 q' of the solver's
   * q' (the solver contributes the POSITION only) and the half-maximum
   * crossings within 0.45 of the distance to the nearest other mode, or
   * within 0.3 q' when there is none.
   *
   * How well they should agree. The line is Lorentzian to leading order in
   * the loss; the residue A picks up a phase and the background a slope at
   * the next order, so the two agree to roughly q''/q', a little worse where
   * a neighbouring mode leans on the line. The bound asserted for each case
   * is the first power of ten above what was measured (in the trailing
   * comment), so a regression of either method shows.
   */
  const LAB = { epsInf: 1, wpEv: 9, gammaEv: 0.05 };
  const sevenMedia = [AIR, metal('Ag', 20), SIO2(15), metal('Ag', 20), SIO2(15), metal('Ag', 20), AIR];
  // [label, layers, energy, bound on |relative difference| for each mode in ascending Re q]
  const cases: Array<[string, DrudeStackLayer[], number, number[]]> = [
    ['air / Ag', [AIR, metal('Ag')], 2, [1e-4]], //                          5.8e-5
    ['air / Au', [AIR, metal('Au')], 2, [1e-2]], //                          1.6e-3
    ['air / Cu', [AIR, metal('Cu')], 2, [1e-2]], //                          2.7e-3
    ['air / Ag(5) / air', film('Ag', 5), 2, [1e-5, 1e-4]], //                8.9e-7, 5.0e-5
    ['air / Ag(20) / air', film('Ag', 20), 2, [1e-5, 1e-3]], //              6.9e-6, 1.3e-4
    ['air / Au(20) / air', film('Au', 20), 2, [1e-3, 1e-2]], //              1.6e-4, 2.5e-3
    ['air / Ag(60) / air', film('Ag', 60), 2, [1e-3, 1e-3]], //              4.9e-4, 5.7e-4
    ['air / lab metal(25) / air at 3 eV', [AIR, { ...LAB, dNm: 25 }, AIR], 3, [1e-4, 1e-3]], // 5.0e-5, 2.6e-4
    ['7 media', sevenMedia, 2, [1e-3, 1e-3, 1e-3, 1e-2]], //                 8.8e-4, 9.5e-4, 7.2e-4, 3.8e-3
  ];

  function modesAt(layers: DrudeStackLayer[], energyEv: number): ModeSample[] {
    // 41 samples over E -+ 1 eV: the requested energy is sample 20, and the
    // curves that cross it are the modes there.
    const run = sweepStackModes(layers, energyEv - 1, energyEv + 1, { samples: 41, logGapTarget: 0 });
    return run.curves
      .map(c => c.samples.find(s => Math.abs(s.energyEv - energyEv) < 1e-9))
      .filter((s): s is ModeSample => s !== undefined)
      .sort((a, b) => a.q.re - b.q.re);
  }

  function lineWidths(layers: DrudeStackLayer[], energyEv: number, eta = 0) {
    const stack = drudeStack(layers);
    const modes = modesAt(layers, energyEv);
    return modes.map((mode, i) => {
      const gap = Math.min(...modes.filter((_, j) => j !== i).map(o => Math.abs(o.q.re - mode.q.re)));
      const limit = Number.isFinite(gap) ? 0.45 * gap : 0.3 * mode.q.re;
      const width = halfMaximumWidth(
        q => stack.reflectionAmplitude(energyEv, { re: q, im: -eta }).im,
        mode.q.re,
        1e-3 * mode.q.re,
        limit,
      );
      return { mode, halfWidth: 0.5 * width.fwhm, peak: width.peak };
    });
  }

  it.each(cases)('%s: FWHM/2 of Im r_p on the real q axis is the solver\'s Im q', (label, layers, energyEv, bounds) => {
    const widths = lineWidths(layers, energyEv);
    expect(widths).toHaveLength(bounds.length);
    widths.forEach(({ mode, halfWidth, peak }, i) => {
      const difference = (halfWidth - mode.q.im) / mode.q.im;
      // Printed so the numbers can be read off a test run (vitest --reporter verbose).
      console.info(
        `[line width] ${label}, mode ${i}: q' = ${mode.q.re.toExponential(6)}, `
        + `q''(solver) = ${mode.q.im.toExponential(6)}, q''(FWHM/2) = ${halfWidth.toExponential(6)}, `
        + `relative difference ${difference.toExponential(2)}`,
      );
      expect(Math.abs(difference), `${label} mode ${i}`).toBeLessThan(bounds[i]);
      // The line sits on the pole: within a tenth of its own half width
      // (measured: 8e-4 for the sharpest line, 5e-2 for the broadest).
      expect(Math.abs(peak - mode.q.re)).toBeLessThan(0.1 * mode.q.im);
      // And the same statement as a length: L = 1/FWHM.
      expect(rel(1 / (2 * halfWidth), mode.lPropNm)).toBeLessThan(bounds[i]);
    });
  });

  it('resolves a line half a millionth of its own position wide', () => {
    // The long-range mode of 5 nm of silver: q''/q' = 5.6e-7. A uniform scan
    // of a thousand points across +-1e-3 q' has a spacing 3.6 line widths
    // wide and can step over the line entirely.
    const [longRange] = lineWidths(film('Ag', 5), 2);
    expect(longRange.mode.q.im / longRange.mode.q.re).toBeLessThan(1e-6);
    expect(rel(longRange.halfWidth, longRange.mode.q.im)).toBeLessThan(1e-5);
  });

  it('is broadened by exactly eta when read off the offset line q = k - i eta of the map', () => {
    // The reflection view samples below the real axis by eta so that sharp
    // poles stay visible. The pole is then q'' + eta away, and that is the
    // width the map shows: an eta of 2 q'' triples it and would cut the
    // propagation length to a third. The cross-check must use eta = 0.
    const [onAxis] = lineWidths(film('Ag', 20), 2);
    const eta = 2 * onAxis.mode.q.im;
    const [offAxis] = lineWidths(film('Ag', 20), 2, eta);
    expect(rel(offAxis.halfWidth, onAxis.mode.q.im + eta)).toBeLessThan(1e-4);
    expect(offAxis.halfWidth / onAxis.halfWidth).toBeGreaterThan(2.99);
  });

  it('measures a known Lorentzian exactly, and says so when the window is too small', () => {
    const lorentzian = (x: number) => 3 / ((x - 2) ** 2 + 1e-8 ** 2);
    const width = halfMaximumWidth(lorentzian, 2 + 3e-9, 1e-6, 1e-3);
    expect(Math.abs(width.peak - 2)).toBeLessThan(1e-12);
    expect(rel(width.fwhm, 2e-8)).toBeLessThan(1e-7);
    expect(rel(halfMaximumWidth(x => -lorentzian(x), 2, 1e-6, 1e-3).fwhm, 2e-8)).toBeLessThan(1e-7); // a dip
    expect(Number.isNaN(halfMaximumWidth(lorentzian, 2, 1e-9, 0.5e-8).fwhm)).toBe(true);
  });
});
