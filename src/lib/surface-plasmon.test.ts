import { describe, it, expect } from 'vitest';
import {
  epsilonLossless,
  layerKappa,
  xRatioForPair,
  coth,
  dmdFilmResidual,
  singleInterfaceU,
  solveScalarRoots,
  HBARC_EV_NM as LIB_HBARC_EV_NM,
  vacuumWavenumberPerNm,
  epsilonDrude,
  sppBoundModeExists,
  interfaceWavevectorPerNm,
  interfaceKappaPerNm,
  interfaceLengthsNm,
  interfaceLengthsSmallLossNm,
  type DrudeLayer,
  type PlasmonLayer,
} from './surface-plasmon';

// Economou's figure 4 geometry, as carried by the tool's preset: a Drude metal
// film of hbar*wp = 9 eV between two vacuum half-spaces, 25 nm thick, which is
// kp*d = 1.140 in normalized units.
const WP = 9;
const HBARC_EV_NM = 197.3269804;
const METAL: PlasmonLayer = { epsInf: 1, wpEv: WP };
const VACUUM: PlasmonLayer = { epsInf: 1, wpEv: 0 };
const GLASS: PlasmonLayer = { epsInf: 2.25, wpEv: 0 };
const KPD = 25 * (WP / HBARC_EV_NM);

/**
 * Both branches of the DMD film at a given q, from the two field symmetries.
 * The sign of the exponential in equation (3.23a) selects the branch: the minus
 * sign carries the upper branch (Economou's I, above wp/sqrt2 over most of its
 * range) and the plus sign the lower one (his II, approaching wp/sqrt2 from
 * below). Both collapse onto the single-interface mode as the film thickens.
 */
function dmdBranches(q: number, kpThickness = KPD): { upper: number; lower: number } {
  const root = (sign: 1 | -1) => {
    const r = solveScalarRoots(
      u => dmdFilmResidual(q, u, METAL, VACUUM, WP, kpThickness, sign),
      1e-5, q * (1 - 1e-6), 1500,
    );
    expect(r.length).toBeGreaterThan(0);
    return sign > 0 ? r[r.length - 1] : r[0];
  };
  return { upper: root(-1), lower: root(1) };
}

describe('lossless Drude permittivity', () => {
  it('is epsInf for a dielectric at any energy', () => {
    expect(epsilonLossless(VACUUM, 1)).toBe(1);
    expect(epsilonLossless(GLASS, 5)).toBe(2.25);
  });

  it('crosses zero at the plasma energy and is negative below it', () => {
    expect(epsilonLossless(METAL, WP)).toBeCloseTo(0, 12);
    expect(epsilonLossless(METAL, WP / 2)).toBeCloseTo(-3, 12);
    expect(epsilonLossless(METAL, 2 * WP)).toBeCloseTo(0.75, 12);
  });
});

describe('transverse decay constant', () => {
  it('is null where the field is oscillatory rather than evanescent', () => {
    // Inside the light line of vacuum (q < u) there is no bound solution.
    expect(layerKappa(0.3, 0.9, VACUUM, WP)).toBeNull();
  });

  it('reduces to sqrt(q^2 - eps u^2) where it exists', () => {
    const q = 2, u = 0.5;
    expect(layerKappa(q, u, VACUUM, WP)).toBeCloseTo(Math.sqrt(4 - 0.25), 12);
    expect(layerKappa(q, u, GLASS, WP)).toBeCloseTo(Math.sqrt(4 - 2.25 * 0.25), 12);
  });

  it('grows without bound as q does, so modes localize at large wavevector', () => {
    const small = layerKappa(1, 0.5, VACUUM, WP)!;
    const large = layerKappa(10, 0.5, VACUUM, WP)!;
    expect(large).toBeGreaterThan(small);
    expect(large / 10).toBeCloseTo(1, 2);
  });
});

describe('coth', () => {
  it('matches 1/tanh away from the origin and is guarded at it', () => {
    expect(coth(1.3)).toBeCloseTo(1 / Math.tanh(1.3), 12);
    expect(coth(-2)).toBeCloseTo(1 / Math.tanh(-2), 12);
    expect(Number.isFinite(coth(0))).toBe(true);
    expect(coth(0)).toBeGreaterThan(0);
    expect(coth(-0.0)).toBeGreaterThan(0);
  });
});

describe('root finder', () => {
  it('finds every simple root of an analytic function', () => {
    const roots = solveScalarRoots(u => Math.sin(Math.PI * u), 0.5, 3.5, 400);
    expect(roots).toHaveLength(3);
    [1, 2, 3].forEach((expected, i) => expect(roots[i]).toBeCloseTo(expected, 9));
  });

  it('brackets to high precision, not just to the sampling step', () => {
    const roots = solveScalarRoots(u => u * u - 2, 0, 3, 12);
    expect(roots).toHaveLength(1);
    expect(roots[0]).toBeCloseTo(Math.SQRT2, 10);
  });

  it('does not invent a root across a gap where the residual is undefined', () => {
    // Jumps -1 -> +1 through an undefined window: no sign-change bracket exists.
    const roots = solveScalarRoots(u => (u < 1 ? -1 : u > 2 ? 1 : null), 0, 3, 300);
    expect(roots).toHaveLength(0);
  });

  it('merges duplicates and returns roots in ascending order', () => {
    const roots = solveScalarRoots(u => (u - 1) * (u - 1) * (u - 2), 0, 3, 500);
    expect(roots.every((r, i) => i === 0 || r > roots[i - 1])).toBe(true);
    expect(roots.filter(r => Math.abs(r - 1) < 1e-3).length).toBeLessThanOrEqual(1);
  });

  it('returns nothing for an inverted or degenerate interval', () => {
    expect(solveScalarRoots(u => u, 2, 1)).toEqual([]);
    expect(solveScalarRoots(u => u, 1, 1)).toEqual([]);
    expect(solveScalarRoots(u => u, Number.NaN, 1)).toEqual([]);
  });
});

describe('single interface (exact closed form)', () => {
  it('satisfies the dispersion relation kappa_m/eps_m + kappa_d/eps_d = 0', () => {
    for (const q of [0.5, 1, 2, 5]) {
      const u = singleInterfaceU(q, 1);
      const km = layerKappa(q, u, METAL, WP)!;
      const kd = layerKappa(q, u, VACUUM, WP)!;
      const epsM = epsilonLossless(METAL, u * WP);
      expect(km / epsM + kd / 1).toBeCloseTo(0, 9);
    }
  });

  it('approaches wp/sqrt(1 + eps_d) from below as q grows', () => {
    for (const [epsD, limit] of [[1, Math.SQRT1_2], [2.25, 1 / Math.sqrt(3.25)]] as const) {
      const far = singleInterfaceU(400, epsD);
      expect(far).toBeLessThan(limit);
      expect(far).toBeCloseTo(limit, 4);
      expect(singleInterfaceU(2, epsD)).toBeLessThan(far);
    }
  });

  it('stays below the light line of the dielectric', () => {
    for (const q of [0.2, 1, 3, 10]) expect(singleInterfaceU(q, 1)).toBeLessThan(q);
  });
});

describe('Economou figure 4 — Drude film between vacuum half-spaces', () => {
  it('yields two distinct bound branches per wavevector, both below the light line', () => {
    const { upper, lower } = dmdBranches(1.5);
    expect(upper).toBeGreaterThan(lower);
    expect(upper).toBeLessThan(1.5);
    expect(lower).toBeGreaterThan(0);
  });

  it('brackets the single-interface mode once both branches have formed', () => {
    for (const q of [1.2, 1.5, 2.0, 2.5]) {
      const { upper, lower } = dmdBranches(q);
      expect(upper).toBeGreaterThan(Math.SQRT1_2);
      expect(lower).toBeLessThan(Math.SQRT1_2);
    }
  });

  it('keeps the upper branch below wp/sqrt2 at small q, where it leaves the light line', () => {
    expect(dmdBranches(0.8).upper).toBeLessThan(Math.SQRT1_2);
  });

  it('reproduces the peak of branch I reported in the article', () => {
    // The article quotes a maximum of u = 0.7208 near q = 1.4 for kp*d = 1.140.
    let best = 0, argmax = 0;
    for (let q = 1.0; q <= 2.0; q += 0.005) {
      const u = dmdBranches(q).upper;
      if (u > best) { best = u; argmax = q; }
    }
    expect(best).toBeCloseTo(0.7208, 3);
    expect(argmax).toBeGreaterThan(1.3);
    expect(argmax).toBeLessThan(1.6);
  });

  it('collapses onto the single-interface mode as the film thickens', () => {
    const q = 2;
    const exact = singleInterfaceU(q, 1);
    for (const [kpd, tol] of [[5, 2e-3], [12, 1e-6], [25, 1e-9]] as const) {
      const { upper, lower } = dmdBranches(q, kpd);
      expect(Math.abs(upper - exact)).toBeLessThan(tol);
      expect(Math.abs(lower - exact)).toBeLessThan(tol);
    }
  });

  it('splits the two branches further apart as the film thins', () => {
    const q = 2;
    const gap = (kpd: number) => {
      const { upper, lower } = dmdBranches(q, kpd);
      return upper - lower;
    };
    expect(gap(0.5)).toBeGreaterThan(gap(1.14));
    expect(gap(1.14)).toBeGreaterThan(gap(3));
  });

  it('agrees with an independent solution of equation (3.23a)', () => {
    // Independent reference: solve (1-R)/(1+R) = ±exp(-K_m d) directly, with
    // R written out from scratch rather than through xRatioForPair.
    const reference = (q: number, sign: 1 | -1): number => {
      const residual = (u: number): number | null => {
        const epsM = 1 - 1 / (u * u);
        const kmSq = q * q - epsM * u * u;
        const kdSq = q * q - u * u;
        if (kmSq <= 0 || kdSq <= 0 || Math.abs(epsM) < 1e-10) return null;
        const km = Math.sqrt(kmSq);
        const R = -(km / epsM) / Math.sqrt(kdSq);
        if (Math.abs(1 + R) < 1e-10) return null;
        return (1 - R) / (1 + R) - sign * Math.exp(-km * KPD);
      };
      const r = solveScalarRoots(residual, 1e-5, q * (1 - 1e-6), 1500);
      return sign > 0 ? r[r.length - 1] : r[0];
    };
    for (const q of [0.8, 1.2, 1.8, 2.4, 3.0]) {
      const { upper, lower } = dmdBranches(q);
      expect(upper).toBeCloseTo(reference(q, -1), 9);
      expect(lower).toBeCloseTo(reference(q, 1), 9);
    }
  });
});

describe('reflection ratio', () => {
  it('is null where either medium carries an oscillatory field', () => {
    expect(xRatioForPair(0.3, 0.9, METAL, VACUUM, WP)).toBeNull();
  });

  it('is null at the bulk plasma frequency, where eps_metal vanishes', () => {
    // Guarding this pole is what keeps a spurious root off the branch.
    expect(xRatioForPair(2, 1, METAL, VACUUM, WP)).toBeNull();
  });

  it('vanishes at the single-interface mode, which is the thick-film limit', () => {
    const q = 2;
    const u = singleInterfaceU(q, 1);
    // There kappa_m/eps_m = -kappa_d/eps_d exactly, so R = 1 and x = 0 --- which
    // is what equation (3.23a) demands, since exp(-K_m d) -> 0 as d -> infinity.
    expect(xRatioForPair(q, u, METAL, VACUUM, WP)!).toBeCloseTo(0, 12);
  });
});

// ---------------------------------------------------------------------------
// Section 2 of the library: PHYSICAL units (eV, nm) and complex permittivity.
// Nothing below uses the normalized variables of the tests above.
// ---------------------------------------------------------------------------

// Drude fits (epsInf, hbar*wp [eV], hbar*gamma [eV]) against air at 2.0 eV. The
// reference lengths were computed independently and checked against an external
// Python implementation; they are rounded, hence the 1e-3 relative tolerance.
const AIR = 1;
const E_REF = 2.0;
const GOLD: DrudeLayer = { epsInf: 9.453, wpEv: 9.044, gammaEv: 0.0721 };
const SILVER: DrudeLayer = { epsInf: 4.008, wpEv: 9.171, gammaEv: 0.0214 };
const COPPER: DrudeLayer = { epsInf: 8.017, wpEv: 8.884, gammaEv: 0.1047 };

const REFERENCE = [
  {
    name: 'Au', layer: GOLD, eps: { re: -10.9689, im: 0.7362 },
    lambdaSppNm: 591.13,
    exact: { lPropNm: 14040, zetaDNm: 312.15, zetaMNm: 28.39 },
    smallLoss: { lPropNm: 13970, zetaDNm: 311.52, zetaMNm: 28.40 },
  },
  {
    name: 'Ag', layer: SILVER, eps: { re: -17.0164, im: 0.2250 },
    lambdaSppNm: 601.43,
    exact: { lPropNm: 115990, zetaDNm: 394.89, zetaMNm: 23.20 },
    smallLoss: { lPropNm: 115970, zetaDNm: 394.86, zetaMNm: 23.20 },
  },
  {
    name: 'Cu', layer: COPPER, eps: { re: -11.6604, im: 1.0301 },
    lambdaSppNm: 592.97,
    exact: { lPropNm: 11490, zetaDNm: 323.26, zetaMNm: 27.61 },
    smallLoss: { lPropNm: 11380, zetaDNm: 322.14, zetaMNm: 27.63 },
  },
] as const;

/** Relative agreement to `tol`. */
function expectRel(actual: number, expected: number, tol = 1e-3): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected) / Math.abs(expected)).toBeLessThan(tol);
}

const LENGTH_KEYS = ['lambdaSppNm', 'lPropNm', 'zetaDNm', 'zetaMNm'] as const;

describe('damped Drude permittivity (physical units)', () => {
  it('uses the same hbar*c as the rest of the suite', () => {
    expect(LIB_HBARC_EV_NM).toBe(HBARC_EV_NM);
    expect(vacuumWavenumberPerNm(HBARC_EV_NM)).toBeCloseTo(1, 14);
    expect(vacuumWavenumberPerNm(0)).toBeNaN();
    expect(vacuumWavenumberPerNm(-1)).toBeNaN();
  });

  it('reproduces the reference permittivities of Au, Ag and Cu at 2 eV', () => {
    for (const { layer, eps } of REFERENCE) {
      const value = epsilonDrude(layer, E_REF);
      expect(value.re).toBeCloseTo(eps.re, 3);
      expect(value.im).toBeCloseTo(eps.im, 3);
    }
  });

  it('has Im eps > 0 for a lossy metal, as exp(-i omega t) requires', () => {
    for (const E of [0.5, 2, 4, 8]) expect(epsilonDrude(GOLD, E).im).toBeGreaterThan(0);
  });

  it('reduces to the lossless form at zero damping', () => {
    const lossless: DrudeLayer = { ...GOLD, gammaEv: 0 };
    for (const E of [1, 2, 5]) {
      const value = epsilonDrude(lossless, E);
      expect(value.re).toBeCloseTo(epsilonLossless(lossless, E), 12);
      expect(value.im).toBe(0);
    }
  });

  it('returns a real epsInf for a pure dielectric', () => {
    expect(epsilonDrude({ epsInf: 2.25, wpEv: 0, gammaEv: 0.3 }, 2)).toEqual({ re: 2.25, im: 0 });
  });

  it('is NaN at a non-positive energy', () => {
    expect(epsilonDrude(GOLD, 0).re).toBeNaN();
    expect(epsilonDrude(GOLD, -1).im).toBeNaN();
  });
});

describe('single-interface SPP lengths (exact, complex permittivity)', () => {
  it('reproduces the reference wavelength, propagation length and depths', () => {
    for (const { layer, lambdaSppNm, exact } of REFERENCE) {
      const lengths = interfaceLengthsNm(E_REF, AIR, epsilonDrude(layer, E_REF));
      expectRel(lengths.lambdaSppNm, lambdaSppNm);
      expectRel(lengths.lPropNm, exact.lPropNm);
      expectRel(lengths.zetaDNm, exact.zetaDNm);
      expectRel(lengths.zetaMNm, exact.zetaMNm);
    }
  });

  it('is built from a forward-decaying q and evanescent kappas', () => {
    for (const { layer } of REFERENCE) {
      const eps2 = epsilonDrude(layer, E_REF);
      const k0 = vacuumWavenumberPerNm(E_REF);
      const q = interfaceWavevectorPerNm(E_REF, AIR, eps2);
      const kappa = interfaceKappaPerNm(E_REF, AIR, eps2);
      expect(q.im).toBeGreaterThan(0);
      expect(q.re).toBeGreaterThan(k0); // outside the light cone of the dielectric
      expect(kappa.dielectric.re).toBeGreaterThan(0);
      expect(kappa.metal.re).toBeGreaterThan(0);
    }
  });

  it('sits on the pole of r_p, kappa1/eps1 + kappa2/eps2 = 0, not on its zero', () => {
    for (const { layer } of REFERENCE) {
      const eps2 = epsilonDrude(layer, E_REF);
      const { dielectric: k1, metal: k2 } = interfaceKappaPerNm(E_REF, AIR, eps2);
      // kappa2 / eps2, written out by hand.
      const norm = eps2.re * eps2.re + eps2.im * eps2.im;
      const re = (k2.re * eps2.re + k2.im * eps2.im) / norm;
      const im = (k2.im * eps2.re - k2.re * eps2.im) / norm;
      const scale = Math.hypot(k1.re, k1.im) / AIR;
      expect(Math.abs(k1.re / AIR + re) / scale).toBeLessThan(1e-12);
      expect(Math.abs(k1.im / AIR + im) / scale).toBeLessThan(1e-12);
    }
  });

  it('quotes an intensity length along the interface and amplitude depths across it', () => {
    // The factor-2 asymmetry, pinned so that nobody "fixes" it silently.
    const eps2 = epsilonDrude(SILVER, E_REF);
    const q = interfaceWavevectorPerNm(E_REF, AIR, eps2);
    const kappa = interfaceKappaPerNm(E_REF, AIR, eps2);
    const lengths = interfaceLengthsNm(E_REF, AIR, eps2);
    expect(lengths.lPropNm * 2 * q.im).toBeCloseTo(1, 12);
    expect(lengths.zetaDNm * kappa.dielectric.re).toBeCloseTo(1, 12);
    expect(lengths.zetaMNm * kappa.metal.re).toBeCloseTo(1, 12);
  });
});

describe('single-interface SPP lengths (small-loss closed forms)', () => {
  it('reproduces the reference small-loss values', () => {
    for (const { layer, smallLoss } of REFERENCE) {
      const lengths = interfaceLengthsSmallLossNm(E_REF, AIR, epsilonDrude(layer, E_REF));
      expectRel(lengths.lPropNm, smallLoss.lPropNm);
      expectRel(lengths.zetaDNm, smallLoss.zetaDNm);
      expectRel(lengths.zetaMNm, smallLoss.zetaMNm);
    }
  });

  it('has zeta_d / zeta_m = |Re eps2| / eps1', () => {
    for (const eps1 of [1, 1.77, 2.25]) {
      for (const { layer } of REFERENCE) {
        const eps2 = epsilonDrude(layer, E_REF);
        const lengths = interfaceLengthsSmallLossNm(E_REF, eps1, eps2);
        expect(lengths.zetaDNm / lengths.zetaMNm).toBeCloseTo(Math.abs(eps2.re) / eps1, 10);
      }
    }
  });

  it('agrees with the exact values to about 1% for Ag at 2 eV', () => {
    const eps2 = epsilonDrude(SILVER, E_REF);
    const exact = interfaceLengthsNm(E_REF, AIR, eps2);
    const approx = interfaceLengthsSmallLossNm(E_REF, AIR, eps2);
    for (const key of LENGTH_KEYS) expectRel(approx[key], exact[key], 1e-2);
  });

  it('fails near the surface-plasmon resonance, where Re eps2 -> -eps1', () => {
    // Ag against air: Re eps2 = -1 at about 4.098 eV. At 4.09 eV, Re eps2 + 1 is
    // -0.020 and Im eps2 is 0.026, so the loss is no longer a small correction.
    // The closed forms send every length to zero there; the exact ones do not.
    const E = 4.09;
    const eps2 = epsilonDrude(SILVER, E);
    expect(sppBoundModeExists(AIR, eps2)).toBe(true);
    expect(Math.abs(eps2.re + AIR)).toBeLessThan(eps2.im);
    const exact = interfaceLengthsNm(E, AIR, eps2);
    const approx = interfaceLengthsSmallLossNm(E, AIR, eps2);
    for (const key of LENGTH_KEYS) {
      expect(Number.isFinite(exact[key])).toBe(true);
      expect(Number.isFinite(approx[key])).toBe(true);
      expect(Math.abs(approx[key] - exact[key]) / exact[key]).toBeGreaterThan(0.1);
      expect(approx[key]).toBeLessThan(exact[key]);
    }
  });
});

describe('single-interface SPP guards', () => {
  const expectAllNaN = (E: number, eps1: number, eps2: { re: number; im: number }) => {
    const exact = interfaceLengthsNm(E, eps1, eps2);
    const approx = interfaceLengthsSmallLossNm(E, eps1, eps2);
    for (const key of LENGTH_KEYS) {
      expect(exact[key]).toBeNaN();
      expect(approx[key]).toBeNaN();
    }
    const q = interfaceWavevectorPerNm(E, eps1, eps2);
    const kappa = interfaceKappaPerNm(E, eps1, eps2);
    for (const z of [q, kappa.dielectric, kappa.metal]) {
      expect(z.re).toBeNaN();
      expect(z.im).toBeNaN();
    }
  };

  it('returns NaN for every quantity where Re eps2 > -eps1', () => {
    // A dielectric, a weakly negative metal, and a lossy one above resonance.
    // Unguarded, the squared dispersion relation returns finite numbers for all
    // of these: they are the Brewster zero of r_p, not a surface mode.
    expectAllNaN(2, 1, { re: 2.25, im: 0 });
    expectAllNaN(2, 1, { re: -0.5, im: 0.1 });
    expectAllNaN(2, 2.25, { re: -2, im: 0.3 });
    expectAllNaN(4.5, AIR, epsilonDrude(SILVER, 4.5));
  });

  it('returns NaN on the boundary and just inside the forbidden side of it', () => {
    for (const eps1 of [1, 2.25]) {
      expectAllNaN(2, eps1, { re: -eps1, im: 0.05 });
      expectAllNaN(2, eps1, { re: -eps1 + 1e-9, im: 0.05 });
      expectAllNaN(2, eps1, { re: -eps1, im: 0 });
      // ...and a finite answer just on the bound side.
      const bound = interfaceLengthsNm(2, eps1, { re: -eps1 - 1e-6, im: 0.05 });
      for (const key of LENGTH_KEYS) {
        expect(Number.isFinite(bound[key])).toBe(true);
        expect(bound[key]).toBeGreaterThan(0);
      }
    }
  });

  it('returns NaN for a non-physical energy or dielectric', () => {
    const eps2 = epsilonDrude(GOLD, E_REF);
    expectAllNaN(0, AIR, eps2);
    expectAllNaN(-2, AIR, eps2);
    expectAllNaN(Number.NaN, AIR, eps2);
    expectAllNaN(2, 0, eps2);
    expectAllNaN(2, -1, eps2);
    expectAllNaN(2, AIR, { re: Number.NaN, im: 0 });
  });

  it('gives NaN, not Infinity, for the propagation length of a lossless metal', () => {
    const lossless: DrudeLayer = { ...GOLD, gammaEv: 0 };
    const eps2 = epsilonDrude(lossless, E_REF);
    expect(eps2.im).toBe(0);
    expect(interfaceWavevectorPerNm(E_REF, AIR, eps2).im).toBe(0);
    expect(interfaceLengthsNm(E_REF, AIR, eps2).lPropNm).toBeNaN();
    expect(interfaceLengthsSmallLossNm(E_REF, AIR, eps2).lPropNm).toBeNaN();
  });

  it('keeps finite, correct penetration depths for a lossless metal', () => {
    // Confinement is set by Re eps2 and survives zero damping; propagation
    // length is set by loss alone. Without loss the depths are exactly
    //   zeta_d = sqrt(|eps2| - eps1) / (eps1 k0),  zeta_m = sqrt(|eps2| - eps1) / (|eps2| k0).
    const lossless: DrudeLayer = { ...GOLD, gammaEv: 0 };
    for (const eps1 of [1, 2.25]) {
      const eps2 = epsilonDrude(lossless, E_REF);
      const k0 = E_REF / HBARC_EV_NM;
      const root = Math.sqrt(Math.abs(eps2.re) - eps1);
      const exact = interfaceLengthsNm(E_REF, eps1, eps2);
      expectRel(exact.zetaDNm, root / (eps1 * k0), 1e-12);
      expectRel(exact.zetaMNm, root / (Math.abs(eps2.re) * k0), 1e-12);
      expectRel(exact.lambdaSppNm, 2 * Math.PI / (k0 * Math.sqrt(eps1 * eps2.re / (eps1 + eps2.re))), 1e-12);
      const approx = interfaceLengthsSmallLossNm(E_REF, eps1, eps2);
      expectRel(approx.zetaDNm, exact.zetaDNm, 1e-12);
      expectRel(approx.zetaMNm, exact.zetaMNm, 1e-12);
    }
  });

  it('never returns Infinity', () => {
    for (const E of [0.2, 1, 2, 3, 4, 4.09, 4.1, 5, 9.171, 12]) {
      for (const gammaEv of [0, 0.0214, 0.5]) {
        const eps2 = epsilonDrude({ ...SILVER, gammaEv }, E);
        const all = [interfaceLengthsNm(E, AIR, eps2), interfaceLengthsSmallLossNm(E, AIR, eps2)];
        for (const lengths of all) {
          for (const key of LENGTH_KEYS) expect(Math.abs(lengths[key])).not.toBe(Infinity);
        }
      }
    }
  });
});
