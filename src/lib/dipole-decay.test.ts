// Invariants + Kim (1988) Fig. 1 reference values for the dipole-OUTSIDE-sphere
// decay rates. Ported from the Spheres_dipoles validation package, whose
// dipole-decay.ts reproduces MNPBEM's @mieret/decayrate.m to ~1e-9.
import { describe, it, expect } from 'vitest';
import {
  decayRatesAt, decayRatesConverged, decayConverged, silverEpsilon, evToNm, type Cx,
  requiredLmax, requiredLmaxEstimate, requiredGapRatio, decayTailZ, DECAY_ELL_CAP, GAP_RATIO_CAP,
} from './dipole-decay';

// Kim Fig. 1: Ag sphere, a = 10 nm, λ = 413.3 nm, ε₂ = −4.42 + 0.73i, vacuum host,
// ℓ_max = 20. Radial = gammaPar/gammaParRad, tangential = gammaPerp/gammaPerpRad.
const EPS_AG: Cx = { re: -4.42, im: 0.73 };
const kim = (dOverA: number) => decayRatesAt(413.3, EPS_AG, 1, 10, dOverA * 10, 20);

describe('Dipole outside a sphere — Kim (1988) Fig. 1 reference table', () => {
  // [d/a, radial-total, radial-rad, tangential-total, tangential-rad] (README table)
  const TABLE: [number, number, number, number, number][] = [
    [2.0, 18.15, 2.486, 4.497, 0.5503],
    [2.5, 5.341, 1.689, 1.555, 0.7588],
    [3.0, 2.580, 1.384, 1.090, 0.8607],
    [4.0, 1.386, 1.161, 0.9778, 0.9439],
    [5.0, 1.150, 1.084, 0.9810, 0.9727],
    [9.0, 1.018, 1.014, 0.9953, 0.9945],
  ];
  it('matches the four published curves to <0.2%', () => {
    for (const [da, radTot, radRad, tanTot, tanRad] of TABLE) {
      const r = kim(da);
      expect(r.gammaPar).toBeCloseTo(radTot, radTot > 100 ? 0 : 2);
      expect(r.gammaParRad / radRad).toBeCloseTo(1, 2);
      expect(r.gammaPerp / tanTot).toBeCloseTo(1, 2);
      expect(r.gammaPerpRad / tanRad).toBeCloseTo(1, 2);
    }
  });
  it('captures the tangential-radiative near-surface dip (Kim ~0.038 at d/a≈1.3)', () => {
    // the distinctive image-dipole radiation cancellation
    expect(kim(1.3).gammaPerpRad).toBeLessThan(0.06);
    expect(kim(1.2).gammaPerpRad).toBeLessThan(0.15);
  });
});

describe('Decay-rate physical invariants', () => {
  it('far from the sphere every rate → 1 (bare dipole)', () => {
    const r = decayRatesAt(413.3, EPS_AG, 1, 10, 10 * 40, 20);   // d/a = 40
    for (const g of [r.gammaPar, r.gammaPerp, r.gammaParRad, r.gammaPerpRad])
      expect(g).toBeCloseTo(1, 2);
  });
  it('non-radiative channel is non-negative (γ ≥ γ_rad) for a lossy sphere', () => {
    for (const da of [1.2, 1.5, 2, 3, 5, 9]) {
      const r = kim(da);
      expect(r.gammaParNr).toBeGreaterThan(-1e-6);
      expect(r.gammaPerpNr).toBeGreaterThan(-1e-6);
    }
  });
  it('silverEpsilon/evToNm helpers give a metallic (Re ε < 0) Drude sphere', () => {
    const eps = silverEpsilon(evToNm(3.0));
    expect(eps.re).toBeLessThan(0);
    expect(eps.im).toBeGreaterThan(0);
  });
});

// The non-radiative sums live at ℓ ~ R/gap, far above ℓ ~ x. The kernel used to
// stop silently where h_ℓ overflowed float64 (ℓ ≈ 70–140) and so lost up to 98 %
// of γ_nr for a large sphere at a small gap.
describe('Convergence near the surface of a large sphere (no silent truncation)', () => {
  const nr = (a: number) => decayRatesConverged(413.3, EPS_AG, 1, a, a + 1);

  it('Kim Fig. 1 anchor (a = 10 nm, d/a = 1.02, ℓmax = 20) is unchanged', () => {
    const r = kim(1.02);
    expect(r.gammaPar.toExponential(8)).toBe('9.52963617e+4');
    expect(r.gammaParNr.toExponential(8)).toBe('9.52686767e+4');
    expect(r.gammaPerp.toExponential(8)).toBe('4.38668305e+4');
    // ...and that explicit cutoff is reported for what it is: far from converged
    expect(r.ellUsed).toBe(20);
    expect(decayConverged(r)).toBe(false);
    expect(r.tailFraction).toBeGreaterThan(0.5);
  });

  it('reproduces the converged radial γ_nr at a 1 nm gap, a = 10 … 500 nm', () => {
    // a ≤ 100: 50-digit mpmath sums of the same series. a = 500: an independent
    // extended-exponent evaluation at ℓmax = 6000 and 12000 (both 12778.39); the
    // mpmath figure quoted for it, 12685.04, was itself cut near ℓ ≈ 2300.
    const REF: [number, number][] = [[10, 13827.09], [20, 13237.73], [50, 12928.78], [100, 12840.19], [500, 12778.39]];
    for (const [a, ref] of REF) {
      const r = nr(a);
      expect(decayConverged(r)).toBe(true);
      expect(Math.abs(r.gammaParNr / ref - 1)).toBeLessThan(2e-4);
    }
  });

  it('saturates at the flat-surface limit as the sphere grows at fixed gap', () => {
    // The truncated kernel collapsed 13820 → 248 over this range. The converged
    // series falls gently and monotonically onto the half-space plateau,
    // (3/8)·Im[(ε−1)/(ε+1)]/(k·d)³ = 12742 non-retarded for a dipole ⟂ surface.
    const g = [10, 20, 50, 100, 500].map((a) => nr(a).gammaParNr);
    for (let i = 1; i < g.length; i++) {
      expect(g[i]).toBeLessThan(g[i - 1]);
      expect(g[i - 1] - g[i]).toBeLessThan(i === 1 ? 700 : g[i - 2] - g[i - 1]);   // steps shrink
    }
    const k = 2 * Math.PI / 413.3, dr = EPS_AG.re + 1;
    const planar = 0.375 * (EPS_AG.im * dr - (EPS_AG.re - 1) * EPS_AG.im) / (dr * dr + EPS_AG.im ** 2) / k ** 3;
    expect(planar).toBeCloseTo(12742, 0);
    expect(g[g.length - 1]).toBeGreaterThan(planar);
    expect(g[g.length - 1] / planar - 1).toBeLessThan(0.005);
    // tangential dipole: half the radial plateau
    expect(nr(500).gammaPerpNr / (planar / 2) - 1).toBeLessThan(0.005);
  });

  it('raising ℓmax keeps adding until the series has converged (no wall at ℓ ≈ 100)', () => {
    const at = (lmax: number) => decayRatesAt(413.3, EPS_AG, 1, 500, 501, lmax);
    const [g200, g2000, g6000, g12000] = [200, 2000, 6000, 12000].map(at);
    expect(g2000.gammaParNr).toBeGreaterThan(10 * g200.gammaParNr);
    expect(decayConverged(g200)).toBe(false);
    expect(decayConverged(g2000)).toBe(false);
    expect(decayConverged(g6000)).toBe(true);
    expect(g6000.ellUsed).toBe(6000);
    expect(Math.abs(g12000.gammaParNr / g6000.gammaParNr - 1)).toBeLessThan(1e-7);
    for (const v of Object.values(g12000)) expect(Number.isFinite(Number(v))).toBe(true);
  });

  it('the high-ℓ ratio form agrees with the direct formulas where both work', () => {
    for (const [lam, eps, nh, a, gap] of [
      [413.3, EPS_AG, 1, 100, 1], [650, { re: -15, im: 1 }, 1.33, 200, 5],
      [900, { re: 2.25, im: 0 }, 2, 150, 2], [400, { re: 12, im: 0.1 }, 1, 500, 30],
    ] as const) {
      const x = 2 * Math.PI * nh / lam * a;
      const direct = decayRatesAt(lam, eps, nh, a, a + gap, 60);
      const ratio = decayRatesAt(lam, eps, nh, a, a + gap, 60, { ellSwitch: Math.ceil(x) + 8 });
      for (const key of ['gammaPar', 'gammaPerp', 'gammaParRad', 'gammaPerpRad'] as const)
        expect(Math.abs(ratio[key] / direct[key] - 1)).toBeLessThan(1e-11);
    }
  });

  it('a cutoff below k·r′ is flagged: the radiative sums are not converged', () => {
    // far dipole, k·r′ ≈ 16: ℓmax = 8 loses most of the bare-dipole radiation
    expect(decayConverged(decayRatesAt(650, EPS_AG, 1, 20, 1620, 8))).toBe(false);
    const r = decayRatesConverged(650, EPS_AG, 1, 20, 1620);
    expect(decayConverged(r)).toBe(true);
    expect(r.gammaParRad).toBeCloseTo(1, 3);
    expect(r.gammaPerpRad).toBeCloseTo(1, 3);
  });

  it('reports the ceiling instead of hiding it', () => {
    const r = decayRatesConverged(413.3, EPS_AG, 1, 500, 501, { ellCap: 300 });
    expect(r.ellUsed).toBe(300);
    expect(decayConverged(r)).toBe(false);
    expect(r.tailFraction).toBeGreaterThan(0.5);
  });

  it('is exact where j₀ vanishes (x = 2π): the Bessel normalisation does not use it', () => {
    // λ = 400, n_host = 2, R = 200 → x = 2π. Lossless sphere: γ = γ_rad at every ℓmax.
    const glass = { re: 2.25, im: 0 };
    const a = decayRatesAt(400, glass, 2, 200, 201, 25);
    const b = decayRatesAt(400, glass, 2, 200, 201, 110);
    expect(Math.abs(a.gammaPar / b.gammaPar - 1)).toBeLessThan(1e-9);
    expect(Math.abs(b.gammaPar - b.gammaParRad)).toBeLessThan(1e-9);
  });
});

describe('requiredLmax — the quasi-static cutoff law ℓmax = z_δ / (2 ln(1 + d/a))', () => {
  const tail = (z: number) => Math.exp(-z) * (0.5 * z * z + z + 1);

  it('z_δ solves e^{−z}(z²/2 + z + 1) = δ', () => {
    for (const d of [0.5, 0.05, 0.03, 0.01, 1e-3, 1e-6, 1e-12]) expect(Math.abs(tail(decayTailZ(d)) / d - 1)).toBeLessThan(1e-10);
    // the rounded values quoted with the law
    expect(decayTailZ(0.01)).toBeCloseTo(8.4, 1);
    expect(decayTailZ(0.03)).toBeCloseTo(6.98, 1);
    expect(decayTailZ(0.05)).toBeCloseTo(6.3, 1);
    // looser tolerance → smaller z
    expect(decayTailZ(0.05)).toBeLessThan(decayTailZ(0.03));
    expect(decayTailZ(0.03)).toBeLessThan(decayTailZ(0.01));
  });

  // Ag, λ = 413.3 nm, ε = −4.42 + 0.73i, radial dipole, 1 nm gap.
  // measured = smallest cutoff within 1% of the converged rate (arbitrary precision);
  // law      = 8.4 / (2 ln(1 + d/a)), tabulated UN-CEILED and with z rounded to 8.4.
  const ROWS: [a: number, measured: number, law: number][] = [
    [10, 42, 44.07], [20, 84, 86.08], [50, 211, 212.09], [100, 420, 422.10], [500, 1927, 2102.1],
  ];

  it('reproduces the tabulated law', () => {
    // requiredLmax returns ceil(...), the table does not: ceil(44.07) = 45, not
    // 44, and so on down the column. So the table is compared with the un-ceiled
    // estimate (0.2% slack: the table used z = 8.4, the solver gives 8.406), and
    // the returned integer is checked to be exactly the ceiling of that estimate.
    for (const [a, , law] of ROWS) {
      const raw = requiredLmaxEstimate(a, 1, 0.01);
      expect(Math.abs(raw / law - 1)).toBeLessThan(2e-3);
      expect(requiredLmax(a, 1, 0.01)).toBe(Math.ceil(raw));
      expect(requiredLmax(a, 1, 0.01) - law).toBeGreaterThan(0);
      expect(requiredLmax(a, 1, 0.01) - law).toBeLessThan(2);
    }
  });

  it('agrees with the measured cutoffs', () => {
    // a/d = 10..100: the law runs 0.5–5% above the measurement (5% at a/d = 10,
    // where the integral approximation is coarsest). The a = 500 sweep stopped
    // at ℓ = 2200 with the tail still drifting, so its "measured" 1927 is low:
    // that row is only held to 10%.
    for (const [a, measured] of ROWS) {
      const rel = requiredLmaxEstimate(a, 1, 0.01) / measured - 1;
      expect(rel).toBeGreaterThan(0);
      expect(rel).toBeLessThan(a === 500 ? 0.10 : 0.06);
    }
  });

  it('is the exact form, not the a/d limit', () => {
    // gap = radius: z/(2 ln 2), where (z/2)(a/d) would give 5 / 4 / 4
    expect([0.01, 0.03, 0.05].map(d => requiredLmax(10, 10, d))).toEqual([7, 6, 5]);
    expect(requiredLmaxEstimate(10, 10, 0.01)).toBeGreaterThan(decayTailZ(0.01) / 2);
    // only the ratio matters
    expect(requiredLmaxEstimate(250, 250, 0.01)).toBeCloseTo(requiredLmaxEstimate(10, 10, 0.01), 12);
  });

  it('grows as the gap shrinks, as the radius grows and as the tolerance tightens', () => {
    const gaps = [50, 20, 10, 5, 2, 1, 0.5, 0.2];
    for (let i = 1; i < gaps.length; i++) {
      expect(requiredLmaxEstimate(25, gaps[i])).toBeGreaterThan(requiredLmaxEstimate(25, gaps[i - 1]));
      expect(requiredLmax(25, gaps[i])).toBeGreaterThanOrEqual(requiredLmax(25, gaps[i - 1]));
    }
    expect(requiredLmax(25, 0.2)).toBeGreaterThan(requiredLmax(25, 50));
    const radii = [5, 10, 25, 50, 100, 250, 500];
    for (let i = 1; i < radii.length; i++) {
      expect(requiredLmaxEstimate(radii[i], 1)).toBeGreaterThan(requiredLmaxEstimate(radii[i - 1], 1));
      expect(requiredLmax(radii[i], 1)).toBeGreaterThan(requiredLmax(radii[i - 1], 1));
    }
    expect(requiredLmax(25, 1, 0.01)).toBeGreaterThan(requiredLmax(25, 1, 0.03));
    expect(requiredLmax(25, 1, 0.03)).toBeGreaterThan(requiredLmax(25, 1, 0.05));
  });

  it('clamps instead of throwing or returning NaN', () => {
    // no finite cutoff: the cap comes back, visibly
    for (const [a, g, d] of [[10, 0, 0.01], [10, -1, 0.01], [0, 1, 0.01], [-5, 1, 0.01], [10, 1, 0], [NaN, 1, 0.01], [10, NaN, 0.01], [10, 1, NaN]])
      expect(requiredLmax(a, g, d)).toBe(DECAY_ELL_CAP);
    expect(requiredLmaxEstimate(10, 0)).toBe(Infinity);
    expect(requiredLmax(1e6, 1)).toBe(DECAY_ELL_CAP);     // law says ~4.2e6
    expect(requiredLmax(1, 1e9)).toBe(1);                  // far away: floor of 1
    expect(requiredLmax(10, 10, 1)).toBe(1);               // δ ≥ 1: nothing required
  });

  it('requiredGapRatio is the same law read backwards: d/a = exp(z_δ/2ℓmax) − 1', () => {
    const z1 = decayTailZ(0.01), z5 = decayTailZ(0.05);
    expect(requiredGapRatio(20, 0.01)).toBeCloseTo(Math.exp(z1 / 40) - 1, 12);
    // spot values (z₁% = 8.406, z₅% = 6.296)
    expect(requiredGapRatio(7, 0.01)).toBeCloseTo(0.823, 3);
    expect(requiredGapRatio(20, 0.01)).toBeCloseTo(0.234, 3);
    expect(requiredGapRatio(20, 0.05)).toBeCloseTo(Math.exp(z5 / 40) - 1, 12);
    expect(requiredGapRatio(20, 0.05)).toBeCloseTo(0.170, 3);
    expect(requiredGapRatio(212, 0.01)).toBeCloseTo(0.0200, 4);
    // more multipoles or a looser tolerance → the emitter may sit closer
    for (const L of [1, 2, 5, 20, 100, 1000]) {
      expect(requiredGapRatio(2 * L)).toBeLessThan(requiredGapRatio(L));
      expect(requiredGapRatio(L, 0.05)).toBeLessThan(requiredGapRatio(L, 0.03));
      expect(requiredGapRatio(L, 0.03)).toBeLessThan(requiredGapRatio(L, 0.01));
    }
  });

  it('round trip: requiredLmax at the gap requiredGapRatio returns gives the cutoff back', () => {
    // Both directions use the one z_δ. The un-ceiled estimate comes back to
    // rounding error; the ceiled integer is L, or L + 1 when that rounding
    // error lands just above the integer — which is what "up to the ceiling" means.
    for (const delta of [0.01, 0.03, 0.05, 1e-3]) {
      for (const L of [1, 2, 7, 20, 45, 212, 423, 2103, 5000]) {
        for (const a of [10, 137.5]) {
          const gap = a * requiredGapRatio(L, delta);
          expect(Math.abs(requiredLmaxEstimate(a, gap, delta) / L - 1)).toBeLessThan(1e-9);
          const back = requiredLmax(a, gap, delta);
          expect(back === L || back === L + 1).toBe(true);
        }
      }
    }
    // and the other way: at the cutoff requiredLmax recommends, the gap is allowed
    for (const ratio of [1, 0.1, 0.02, 0.001])
      expect(requiredGapRatio(requiredLmax(10, 10 * ratio))).toBeLessThanOrEqual(ratio);
  });

  it('requiredGapRatio clamps instead of returning NaN or Infinity', () => {
    for (const [L, d] of [[0, 0.01], [-3, 0.01], [NaN, 0.01], [20, 0], [20, -1], [20, NaN], [1e-6, 0.01]])
      expect(requiredGapRatio(L, d)).toBe(GAP_RATIO_CAP);
    expect(requiredGapRatio(Infinity)).toBe(0);
    expect(requiredGapRatio(20, 1)).toBe(0);
  });

  it('is an estimate of what the exact machinery measures', () => {
    // Summed to the recommended cutoff, the measured tail of the Kim sphere is
    // of the order of the tolerance asked for (the law ignores material and
    // retardation, hence the factor-3 window rather than equality).
    for (const gap of [1, 2, 5]) {
      const L = requiredLmax(10, gap, 0.01);
      const r = decayRatesAt(413.3, EPS_AG, 1, 10, 10 + gap, L);
      expect(r.tailFraction).toBeLessThan(0.03);
      expect(decayRatesAt(413.3, EPS_AG, 1, 10, 10 + gap, Math.ceil(L / 3)).tailFraction).toBeGreaterThan(0.03);
    }
  });
});
