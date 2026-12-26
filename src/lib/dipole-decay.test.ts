// Invariants + Kim (1988) Fig. 1 reference values for the dipole-OUTSIDE-sphere
// decay rates. Ported from the Spheres_dipoles validation package, whose
// dipole-decay.ts reproduces MNPBEM's @mieret/decayrate.m to ~1e-9.
import { describe, it, expect } from 'vitest';
import { decayRatesAt, decayRatesConverged, decayConverged, silverEpsilon, evToNm, type Cx } from './dipole-decay';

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
