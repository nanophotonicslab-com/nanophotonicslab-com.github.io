import { describe, it, expect } from 'vitest';
import {
  type Layer,
  REAL_MODES_AT_Q_N,
  REAL_MODES_N,
  Stack,
  epsRatioAt,
  epsZAt,
  epsAt,
  layerMatrix,
  propagationLengthNm,
} from './spp-multilayer';
import { NoConvergenceError } from './spp-roots';
import {
  HBARC_EV_NM,
  epsilonDrude,
  interfaceKappaPerNm,
  interfaceLengthsNm,
  interfaceWavevectorPerNm,
  vacuumWavenumberPerNm,
} from './surface-plasmon';
import { type Complex, cabs, cadd, cdiv, cmul, cneg, cscale, csqrt, csub } from './complex';

/**
 * PROVENANCE OF EVERY NUMBER IN THIS FILE. Nothing here is transcribed from a
 * prose report or a summary. Each expected value is one of:
 *
 *   (a) analytic and parameter-free — Math.SQRT2, Math.exp, a determinant
 *       identity, or a strict inequality that needs no tolerance at all;
 *   (b) re-derived from the Python sources under
 *       C:\Users\alvar\Downloads\SP_propagation\scripts — `spp/units.py`
 *       (HBAR_C_EV_NM = 197.3269804, k0 = E/hbar c), `spp/drude.py` (the
 *       METALS and DIELECTRICS parameter sets, copied below) and
 *       `make_multilayer_figures.py` (STACK_SPEC);
 *   (c) copied verbatim from a committed artifact under
 *       C:\Users\alvar\Downloads\SP_propagation\figures — the CSV text below
 *       is a byte copy of `multilayer_modes_2eV.csv` and of the named rows of
 *       `film_vs_interface.csv`, and two lines of `multilayer_validation.txt`.
 *
 * The artifact text is inlined rather than read with `fs` on purpose: those
 * files live outside this repository, in a download folder, and a unit test
 * that reaches into one is not reproducible for anybody else. Inlining the
 * exact bytes keeps the provenance auditable — diff the string against the
 * file — without coupling the suite to a path that is not committed.
 *
 * Tolerances. A CSV column carries SIX significant digits, so agreement better
 * than ~1e-6 relative cannot be asserted against one; where a row's `d_nm` is
 * itself rounded (to four significant digits) the thickness being solved for
 * differs from the one that produced the row and the tolerance is looser
 * still. Each block says which case it is.
 */

/* ------------------------------------------------- Python parameter sets */

/** spp/drude.py: DIELECTRICS. SiO2 is n = 1.45, NOT 2.25 — different artifact. */
const AIR = 1.0;
const SIO2 = 1.45 ** 2;

/** spp/drude.py: METALS, backed out of thesis Table 1.2. */
const METALS = {
  Au: { epsInf: 9.453, wpEv: 9.044, gammaEv: 0.0721 },
  Ag: { epsInf: 4.008, wpEv: 9.171, gammaEv: 0.0214 },
  Cu: { epsInf: 8.017, wpEv: 8.884, gammaEv: 0.1047 },
  /** "Ag_book_lossless": Gonçalves & Peres Figs. 3.8-3.9. */
  AgBookLossless: { epsInf: 1.0, wpEv: 9.2, gammaEv: 0 },
} as const;

/** make_multilayer_figures.py: E_EV. */
const E_EV = 2.0;
const K0 = E_EV / HBARC_EV_NM;

/** The metal permittivity at E with its damping scaled by `s` (`lossless()`). */
function metalEps(metal: { epsInf: number; wpEv: number; gammaEv: number }, s = 1) {
  return (energyEv: number): Complex => epsilonDrude({ ...metal, gammaEv: metal.gammaEv * s }, energyEv);
}

const air = (): Layer => ({ eps: AIR, name: 'air' });

/** make_multilayer_figures.py: STACK_SPEC, air | Ag20 | SiO2 15 | ... | air. */
const STACK_SPEC: Array<[string, number | 'metal', number | null]> = [
  ['air', AIR, null],
  ['Ag', 'metal', 20.0],
  ['SiO2', SIO2, 15.0],
  ['Ag', 'metal', 20.0],
  ['SiO2', SIO2, 15.0],
  ['Ag', 'metal', 20.0],
  ['air', AIR, null],
];

function buildSpec(dampingScale: number): Stack {
  return new Stack(
    STACK_SPEC.map(([name, material, dNm]) => ({
      name,
      dNm,
      eps: material === 'metal' ? metalEps(METALS.Ag, dampingScale) : material,
    })),
  );
}

/* --------------------------------------------------------------- helpers */

function expectRelative(actual: number, expected: number, tol: number, what = ''): void {
  const rel = Math.abs(actual - expected) / Math.abs(expected);
  expect(rel, `${what} actual ${actual} vs ${expected} (rel ${rel.toExponential(2)})`).toBeLessThan(tol);
}

function relativeComplex(a: Complex, b: Complex): number {
  return cabs(csub(a, b)) / cabs(b);
}

/** make_multilayer_figures.py: `scales = np.linspace(0, 1, 41)`. */
const DAMPING_SCALES = Array.from({ length: 41 }, (_, i) => i / 40);

/** Parse a verbatim CSV block into rows of strings. */
function parseCsv(text: string): string[][] {
  return text
    .trim()
    .split('\n')
    .map(line => line.trim().split(','));
}

/* ========================================================================= */
describe('Stack construction: the four validation rules of __post_init__', () => {
  it('needs at least two media', () => {
    expect(() => new Stack([{ eps: 1 }])).toThrow(RangeError);
    expect(() => new Stack([])).toThrow(/at least two media/);
  });

  it('requires the top and bottom media to be semi-infinite', () => {
    expect(() => new Stack([{ eps: 1, dNm: 10 }, { eps: 1 }])).toThrow(/semi-infinite/);
    expect(() => new Stack([{ eps: 1 }, { eps: 1, dNm: 10 }])).toThrow(/semi-infinite/);
    expect(() => new Stack([{ eps: 1, dNm: null }, { eps: 1 }])).not.toThrow();
  });

  it('requires every inner layer to have a finite positive thickness', () => {
    expect(() => new Stack([{ eps: 1 }, { eps: 1, name: 'core' }, { eps: 1 }])).toThrow(/"core" needs a finite dNm/);
    expect(() => new Stack([{ eps: 1 }, { eps: 1, dNm: 0 }, { eps: 1 }])).toThrow(RangeError);
    expect(() => new Stack([{ eps: 1 }, { eps: 1, dNm: -5 }, { eps: 1 }])).toThrow(RangeError);
    // Tightened from the Python, where `d_nm <= 0` lets both of these through.
    expect(() => new Stack([{ eps: 1 }, { eps: 1, dNm: Number.NaN }, { eps: 1 }])).toThrow(RangeError);
    expect(() => new Stack([{ eps: 1 }, { eps: 1, dNm: Infinity }, { eps: 1 }])).toThrow(RangeError);
  });

  it('requires one sheet entry per interface', () => {
    const layers = [{ eps: 1 }, { eps: 1, dNm: 5 }, { eps: 1 }];
    expect(() => new Stack(layers, [0])).toThrow(/one entry per interface \(2\)/);
    expect(() => new Stack(layers, [0, 0])).not.toThrow();
    expect(() => new Stack(layers, [null, null])).not.toThrow();
    expect(() => new Stack(layers)).not.toThrow();
  });
});

/* ========================================================================= */
describe('geometry', () => {
  const stack = buildSpec(1);

  it('counts media and collects the finite thicknesses', () => {
    expect(stack.nMedia).toBe(7);
    expect(stack.thicknessesNm).toEqual([20, 15, 20, 15, 20]);
  });

  it('puts the first interface at z = 0 and cumulates from there', () => {
    expect(stack.zInterfacesNm).toEqual([0, 20, 35, 55, 70, 90]);
    expect(stack.zInterfacesNm).toHaveLength(stack.nMedia - 1);
  });

  it('has a single interface and no thicknesses at N = 2', () => {
    const two = new Stack([air(), { eps: 1 }]);
    expect(two.thicknessesNm).toEqual([]);
    expect(two.zInterfacesNm).toEqual([0]);
  });

  it('assigns z to a medium the way np.searchsorted(side="right") does', () => {
    // z = 0 belongs to the FIRST FINITE layer, not to the top medium.
    expect(stack.layerIndexAt(-1e-9)).toBe(0);
    expect(stack.layerIndexAt(0)).toBe(1);
    expect(stack.layerIndexAt(19.9)).toBe(1);
    expect(stack.layerIndexAt(20)).toBe(2);
    expect(stack.layerIndexAt(89.9)).toBe(5);
    expect(stack.layerIndexAt(90)).toBe(6);
    expect(stack.layerIndexAt(1e6)).toBe(6);
  });

  it('describes itself the way Stack.describe does', () => {
    expect(stack.describe()).toBe('air / Ag(20 nm) / SiO2(15 nm) / Ag(20 nm) / SiO2(15 nm) / Ag(20 nm) / air');
  });
});

/* ========================================================================= */
describe('permittivity accessors and the anisotropy ratio', () => {
  it('accepts constants, complex constants and callables', () => {
    expect(epsAt({ eps: 2.25 }, E_EV)).toEqual({ re: 2.25, im: 0 });
    expect(epsAt({ eps: { re: -17, im: 0.9 } }, E_EV)).toEqual({ re: -17, im: 0.9 });
    expect(epsAt({ eps: metalEps(METALS.Ag) }, E_EV)).toEqual(epsilonDrude(METALS.Ag, E_EV));
  });

  it('falls back to eps for eps_z when the layer is isotropic', () => {
    const l: Layer = { eps: { re: -17.3, im: 0.9 } };
    expect(epsZAt(l, E_EV)).toEqual(epsAt(l, E_EV));
    expect(epsZAt({ eps: 1, epsZ: 4 }, E_EV)).toEqual({ re: 4, im: 0 });
  });

  it('makes the isotropic ratio EXACTLY 1, not eps divided by itself', () => {
    expect(epsRatioAt({ eps: { re: -17.018810249999998, im: 0.1234 } }, E_EV)).toEqual({ re: 1, im: 0 });
    // eps = 0 is reachable: a lossless Drude metal at its screened plasma
    // energy. eps/eps there is 0/0 = NaN for a layer that is perfectly
    // isotropic, which would poison every kappa in the stack.
    const screenedPlasmaEv = METALS.Ag.wpEv / Math.sqrt(METALS.Ag.epsInf);
    const epsAtPlasma = epsilonDrude({ ...METALS.Ag, gammaEv: 0 }, screenedPlasmaEv);
    expect(epsAtPlasma).toEqual({ re: 0, im: 0 });
    expect(epsRatioAt({ eps: metalEps(METALS.Ag, 0) }, screenedPlasmaEv)).toEqual({ re: 1, im: 0 });
    expect(cdiv(epsAtPlasma, epsAtPlasma).re).toBeNaN();
  });

  it('divides when eps_z really is given', () => {
    const ratio = epsRatioAt({ eps: 4, epsZ: 2 }, E_EV);
    expect(ratio.re).toBeCloseTo(2, 15);
    expect(ratio.im).toBe(0);
  });

  it('keeps an isotropic kappa bit-identical to the plain principal root', () => {
    const q = { re: 0.05, im: 0 };
    const eps = { re: -10, im: 0.5 };
    const stack = new Stack([air(), { eps, dNm: 20 }, air()]);
    const want = csqrt(csub(cmul(q, q), cscale(eps, K0 * K0)));
    // Exact equality: any injected 1e-17 anisotropy would break this.
    expect(stack.kappa(E_EV, q)[1]).toEqual(want);
  });

  it('keeps kappa finite for an inner layer with eps exactly 0', () => {
    const q = { re: 0.05, im: 0 };
    const stack = new Stack([air(), { eps: 0, dNm: 30 }, air()]);
    // kappa^2 = 1 * q^2 - 0 * k0^2, so kappa = q exactly.
    expect(stack.kappa(E_EV, q)[1]).toEqual({ re: 0.05, im: 0 });
    const f = stack.dispersion(E_EV, q);
    expect(Number.isFinite(f.re) && Number.isFinite(f.im)).toBe(true);
  });
});

/* ========================================================================= */
describe('the layer transfer matrix', () => {
  const eps: Complex = { re: -17.3, im: 0.9 };
  const kappa: Complex = { re: 0.031, im: -0.0042 };

  const det = (m: { m11: Complex; m12: Complex; m21: Complex; m22: Complex }) =>
    csub(cmul(m.m11, m.m22), cmul(m.m12, m.m21));

  it('has M22 = M11, so M11^2 - M12 M21 IS the determinant', () => {
    for (const pol of ['TM', 'TE'] as const) {
      const m = layerMatrix(eps, kappa, 37, pol);
      expect(m.m22).toEqual(m.m11);
    }
  });

  it('has det = eps^2 exp(-2a) for TM and exp(-2a) for TE', () => {
    // U = [[cosh, (eps/k) sinh], [(k/eps) sinh, cosh]] has det cosh^2 - sinh^2
    // = 1; the port returns eps exp(-a) U (TM) and exp(-a) U (TE), so the
    // determinant picks up the prefactor squared. No reference data needed.
    const d = 37;
    const a = kappa.re * d;
    const tm = det(layerMatrix(eps, kappa, d, 'TM'));
    const wantTm = cscale(cmul(eps, eps), Math.exp(-2 * a));
    expect(relativeComplex(tm, wantTm)).toBeLessThan(1e-14);
    const te = det(layerMatrix(eps, kappa, d, 'TE'));
    expect(te.re).toBeCloseTo(Math.exp(-2 * a), 15);
    expect(te.im).toBeCloseTo(0, 15);
  });

  it('composes: M(d1) M(d2) = eps M(d1 + d2) for TM, M(d1 + d2) for TE', () => {
    const d1 = 13;
    const d2 = 24;
    for (const pol of ['TM', 'TE'] as const) {
      const a = layerMatrix(eps, kappa, d1, pol);
      const b = layerMatrix(eps, kappa, d2, pol);
      const c = layerMatrix(eps, kappa, d1 + d2, pol);
      const product = {
        m11: cadd(cmul(a.m11, b.m11), cmul(a.m12, b.m21)),
        m12: cadd(cmul(a.m11, b.m12), cmul(a.m12, b.m22)),
        m21: cadd(cmul(a.m21, b.m11), cmul(a.m22, b.m21)),
        m22: cadd(cmul(a.m21, b.m12), cmul(a.m22, b.m22)),
      };
      const scale = pol === 'TM' ? eps : { re: 1, im: 0 };
      for (const key of ['m11', 'm12', 'm21', 'm22'] as const) {
        expect(
          relativeComplex(product[key], cmul(scale, c[key])),
          `${pol} ${key}`,
        ).toBeLessThan(1e-13);
      }
    }
  });

  it('takes the small-argument limit sinh(x) exp(-a)/kappa -> d exp(-a)', () => {
    // kappa = 0 exactly would be 0/0 without the guard.
    expect(layerMatrix({ re: 1, im: 0 }, { re: 0, im: 0 }, 50, 'TE').m12).toEqual({ re: 50, im: 0 });
    const tiny = layerMatrix({ re: 1, im: 0 }, { re: 1e-12, im: 0 }, 100, 'TE');
    expect(tiny.m12.re).toBeCloseTo(100, 6);
    expect(tiny.m11.re).toBeCloseTo(1, 9);
  });

  it('stays finite where the unscaled cosh overflows to Infinity', () => {
    // A 20 um layer of Ag: Re(kappa d) is large enough that Math.cosh of it is
    // Infinity. The exp(-a) scaling is the whole reason the matrix survives.
    const dNm = 20000;
    const kappaThick: Complex = { re: 0.0430960025, im: -0.0001 };
    expect(Math.cosh(kappaThick.re * dNm)).toBe(Infinity);
    const m = layerMatrix(eps, kappaThick, dNm, 'TM');
    for (const key of ['m11', 'm12', 'm21', 'm22'] as const) {
      expect(Number.isFinite(m[key].re) && Number.isFinite(m[key].im), key).toBe(true);
    }
  });
});

/* ========================================================================= */
describe('the two square-root branches', () => {
  /**
   * Choosing E = hbar c in eV makes k0 exactly 1 /nm, which turns the branch
   * questions into bare arithmetic. (This also pins k0 = E/197.3269804: with
   * any other constant the kappas below would not come out as integers.)
   */
  const E_UNIT_K0 = HBARC_EV_NM;

  it('gives k0 = 1 at E = hbar c, and k0(2 eV) = 2/197.3269804', () => {
    expect(vacuumWavenumberPerNm(E_UNIT_K0)).toBe(1);
    expect(vacuumWavenumberPerNm(2)).toBe(2 / HBARC_EV_NM);
  });

  it('overrides the OUTER media to -i csqrtUpper, not the principal root', () => {
    // eps1 = 1, eps2 = -0.5, q = i: inside the lossless gap, where the two
    // branches differ by a SIGN. The override must give -i sqrt(2), the
    // principal root gives +i sqrt(2); both make the mode function vanish
    // (it is odd under flipping both outer kappas at once), so only this
    // assertion separates them.
    const stack = new Stack([{ eps: 1 }, { eps: -0.5 }]);
    const q: Complex = { re: 0, im: 1 };
    const kap = stack.kappa(E_UNIT_K0, q);
    // The real parts are compared as magnitudes: they are zero either way, and
    // whether that zero is +0 or -0 records only which side of the branch cut
    // the radicand's rounding came from. csqrt keeps that sign (im = b/(2t), so
    // b = -0 gives -0), as msun and numpy do; an earlier formula always yielded
    // +0. Nothing downstream can see the difference. The SIGN OF im is the
    // assertion that matters -- it is what separates the two branches -- so
    // that one stays exact.
    expect(Math.abs(kap[0].re)).toBe(0);
    expect(kap[0].im).toBe(-Math.SQRT2);
    expect(Math.abs(kap[1].re)).toBe(0);
    expect(kap[1].im).toBe(-Math.SQRT1_2);
    expect(csqrt(csub(cmul(q, q), { re: 1, im: 0 }))).toEqual({ re: 0, im: Math.SQRT2 });
    // The residual really is zero there, which is exactly the trap.
    expect(cabs(stack.dispersion(E_UNIT_K0, q))).toBe(0);
    expect(stack.isBound(E_UNIT_K0, q)).toBe(false);
  });

  it('applies the same override on the TE path', () => {
    // The Python's field_profile rebuilt kappa for TE WITHOUT this correction,
    // so its TE fields disagreed with its own TE mode function.
    const stack = new Stack([{ eps: 1 }, { eps: -0.5 }]);
    const q: Complex = { re: 0, im: 1 };
    // Real part by magnitude, imaginary part exact -- see the TM case above.
    const kapTE = stack.kappa(E_UNIT_K0, q, 'TE')[0];
    expect(Math.abs(kapTE.re)).toBe(0);
    expect(kapTE.im).toBe(-Math.SQRT2);
  });

  it('gives the outer media Re kappa > 0 for a genuine bound mode', () => {
    // eps1 = 1, eps2 = -2, k0 = 1 -> q = sqrt(2), kappa1 = 1, kappa2 = 2.
    const stack = new Stack([{ eps: 1 }, { eps: -2 }]);
    const kap = stack.kappa(E_UNIT_K0, { re: Math.SQRT2, im: 0 });
    expect(kap[0].re).toBeCloseTo(1, 15);
    expect(kap[1].re).toBeCloseTo(2, 15);
    expect(kap[0].re).toBeGreaterThan(0);
    expect(kap[1].re).toBeGreaterThan(0);
    expect(stack.isBound(E_UNIT_K0, { re: Math.SQRT2, im: 0 })).toBe(true);
  });

  it('leaves INNER layers on the principal root, which can have Im kappa < 0', () => {
    // A lossy inner layer at real q has Im(kappa^2) < 0, so the principal root
    // has Im kappa < 0 — something csqrtUpper can never return. If the inner
    // branch were csqrtUpper this would be >= 0.
    const stack = new Stack([air(), { eps: { re: -10, im: 0.5 }, dNm: 20 }, air()]);
    const kap = stack.kappa(E_EV, { re: 0.05, im: 0 });
    expect(kap[1].im).toBeLessThan(0);
    expect(kap[1].re).toBeGreaterThan(0);
  });

  it('changes only by exp(2a) when an inner kappa flips sign, so the zeros stand', () => {
    // This is what "the mode function is even in the kappa of a finite layer"
    // actually means once the exp(-a) scaling is in: U(d) itself is even
    // (cosh is even, sinh/kappa is even, and kappa sinh flips twice), but the
    // scaling carries a = Re(kappa d), which flips with kappa. So
    //     M(-kappa) = exp(2a) M(kappa)
    // entrywise — a non-zero positive real factor that propagates linearly
    // through to F and therefore cannot move a zero. That, and not an
    // invariance of F itself, is why the inner layers need no branch choice.
    const dNm = 20;
    const q: Complex = { re: 0.05, im: 0.0001 };
    const eps: Complex = { re: -10, im: 0.5 };
    const kap = new Stack([air(), { eps, dNm }, air()]).kappa(E_EV, q)[1];
    const factor = Math.exp(2 * kap.re * dNm);
    for (const pol of ['TM', 'TE'] as const) {
      const a = layerMatrix(eps, kap, dNm, pol);
      const b = layerMatrix(eps, cneg(kap), dNm, pol);
      for (const key of ['m11', 'm12', 'm21', 'm22'] as const) {
        expect(relativeComplex(b[key], cscale(a[key], factor)), `${pol} ${key}`).toBeLessThan(1e-13);
      }
    }
  });
});

/* ========================================================================= */
describe('solving the dispersion relation is not finding a mode', () => {
  it('rejects the +eps1 kappa2 branch: the ZERO of r_p, not its pole', () => {
    // eps1 = 1, eps2 = -2, k0 = 1, q = sqrt(2). The closed form comes from
    // squaring eps2 kappa1 + eps1 kappa2 = 0, so BOTH kappa2 = +2 and
    // kappa2 = -2 satisfy the squared relation; only +2 decays.
    const eps1 = 1;
    const eps2 = -2;
    const kappa1 = 1;
    const kappa2 = 2;
    const spurious = -2;
    expect((eps2 * kappa1) ** 2 - (eps1 * kappa2) ** 2).toBe(0);
    expect((eps2 * kappa1) ** 2 - (eps1 * spurious) ** 2).toBe(0);
    // The unsquared pole condition separates them, with no tolerance at all.
    expect(eps2 * kappa1 + eps1 * kappa2).toBe(0);
    expect(eps2 * kappa1 + eps1 * spurious).toBe(-4);
    // And the port picks the physical one.
    const stack = new Stack([{ eps: eps1 }, { eps: eps2 }]);
    expect(stack.kappa(HBARC_EV_NM, { re: Math.SQRT2, im: 0 })[1].re).toBeGreaterThan(0);
  });

  it('has a root with Re kappa = 0 that isBound correctly refuses', () => {
    // Same structure, eps2 = -0.5: inside eps1 + Re eps2 > 0 the closed form
    // still returns a q (purely imaginary) and the residual is exactly zero,
    // but nothing decays away from the interface.
    const stack = new Stack([{ eps: 1 }, { eps: -0.5 }]);
    const q: Complex = { re: 0, im: 1 };
    expect(cabs(stack.dispersion(HBARC_EV_NM, q))).toBe(0);
    expect(stack.isBound(HBARC_EV_NM, q)).toBe(false);
    const depths = stack.penetrationDepthsNm(HBARC_EV_NM, q);
    expect(depths.topNm).toBeNaN();
    expect(depths.bottomNm).toBeNaN();
  });
});

/* ========================================================================= */
describe('reduction to N = 2: the independently validated closed form', () => {
  const epsAg = epsilonDrude(METALS.Ag, E_EV);
  const stack = new Stack([air(), { eps: metalEps(METALS.Ag), name: 'Ag' }]);
  const qClosed = interfaceWavevectorPerNm(E_EV, AIR, epsAg);

  it('makes the mode function vanish at the closed-form q', () => {
    // Tests the matrix, not the root finder: the residual at the closed-form q
    // is compared with the scale of F one percent away.
    const residual = cabs(stack.dispersion(E_EV, qClosed));
    const scale = cabs(stack.dispersion(E_EV, cscale(qClosed, 1.01)));
    expect(residual / scale).toBeLessThan(1e-11);
    expect(stack.isBound(E_EV, qClosed)).toBe(true);
  });

  it('reproduces the closed-form kappa in both media', () => {
    const kap = stack.kappa(E_EV, qClosed);
    const want = interfaceKappaPerNm(E_EV, AIR, epsAg);
    expect(relativeComplex(kap[0], want.dielectric)).toBeLessThan(1e-15);
    expect(relativeComplex(kap[1], want.metal)).toBeLessThan(1e-15);
  });

  it('reproduces interfaceLengthsNm from the stack', () => {
    const want = interfaceLengthsNm(E_EV, AIR, epsAg);
    const depths = stack.penetrationDepthsNm(E_EV, qClosed);
    expectRelative(depths.topNm, want.zetaDNm, 1e-15, 'zeta_d');
    expectRelative(depths.bottomNm, want.zetaMNm, 1e-15, 'zeta_m');
    expectRelative(propagationLengthNm(qClosed), want.lPropNm, 1e-15, 'L_SPP');
  });

  it('recovers the closed-form q with findMode from a 2% kick', () => {
    // make_multilayer_figures.py validation 1 seeds with q0 * 1.02.
    const q = stack.findMode(E_EV, cscale(qClosed, 1.02));
    expect(relativeComplex(q, qClosed)).toBeLessThan(1e-13);
    expect(q.re).toBeCloseTo(qClosed.re, 15);
  });

  it('matches the committed air/Ag number of multilayer_validation.txt line 1', () => {
    // "1. N=2 air/Ag at 2.0 eV: Eq. 1.32 q = 1.0447020156e-02+4.3107855879e-06j"
    const q = stack.findMode(E_EV, cscale(qClosed, 1.02));
    expectRelative(q.re, 1.0447020156e-2, 1e-10, 'Re q');
    expectRelative(q.im, 4.3107855879e-6, 1e-9, 'Im q');
  });

  it('reduces the reflection amplitude to the Fresnel r_p', () => {
    const q: Complex = { re: 0.5 * K0, im: 0 };
    const r = stack.reflectionAmplitude(E_EV, q);
    const kap = stack.kappa(E_EV, q);
    const i: Complex = { re: 0, im: 1 };
    const kz1 = cmul(i, kap[0]);
    const kz2 = cmul(i, kap[1]);
    // Book N.54: r_p = (kz1 eps2 - kz2 eps1)/(kz1 eps2 + kz2 eps1).
    const want = cdiv(
      csub(cmul(epsAg, kz1), cscale(kz2, AIR)),
      cadd(cmul(epsAg, kz1), cscale(kz2, AIR)),
    );
    expect(relativeComplex(r, want)).toBeLessThan(1e-14);
  });

  it('gives |r| = 1 under total internal reflection and a pole at the mode', () => {
    const glassAir = new Stack([{ eps: SIO2, name: 'SiO2' }, air()]);
    for (const nq of [1.05, 1.2, 1.4]) {
      expect(cabs(glassAir.reflectionAmplitude(E_EV, { re: K0 * nq, im: 0 }))).toBeCloseTo(1, 14);
    }
    expect(cabs(glassAir.reflectionAmplitude(E_EV, { re: K0 * 0.5, im: 0 }))).toBeLessThan(1);
    // The poles of r are the zeros of dispersion, so |r| blows up at the mode.
    const atMode = cabs(stack.reflectionAmplitude(E_EV, qClosed));
    const nearby = cabs(stack.reflectionAmplitude(E_EV, cscale(qClosed, 1.01)));
    expect(atMode / nearby).toBeGreaterThan(1e9);
  });
});

/* ========================================================================= */
describe('reduction to N = 3, layer splitting and stack reversal', () => {
  const epsAg = epsilonDrude(METALS.Ag, E_EV);
  const D = 30.0;
  const film = (eps: Complex | ((e: number) => Complex), d = D) =>
    new Stack([air(), { eps, dNm: d, name: 'Ag' }, air()]);

  /** The two lossless real roots, then continuation in gamma to the lossy pair. */
  function lossyFilmModes(dNm: number, sublayers = 1): Complex[] {
    const makeStack = (s: number) =>
      new Stack([
        air(),
        ...Array.from({ length: sublayers }, () => ({
          eps: metalEps(METALS.Ag, s),
          dNm: dNm / sublayers,
          name: 'Ag',
        })),
        air(),
      ]);
    const lossless = makeStack(0);
    const roots = lossless.realModes(E_EV, K0 * 1.00001, 0.3, 'TM', { n: 6000 });
    return roots.map(r => {
      const path = lossless.trackMode(E_EV, { re: r, im: 0 }, makeStack, DAMPING_SCALES);
      return path[path.length - 1];
    });
  }

  it('reproduces multilayer_validation.txt line 2 (air/Ag(30)/air, both modes)', () => {
    // "2. N=3 air/Ag(30)/air odd : q = 1.0237059938e-02+4.4453808907e-07j"
    // "2. N=3 air/Ag(30)/air even: q = 1.1069994730e-02+2.1135356804e-05j"
    const [odd, even] = lossyFilmModes(D);
    expectRelative(odd.re, 1.0237059938e-2, 1e-9, 'odd Re q');
    expectRelative(odd.im, 4.4453808907e-7, 1e-9, 'odd Im q');
    expectRelative(even.re, 1.1069994730e-2, 1e-9, 'even Re q');
    expectRelative(even.im, 2.1135356804e-5, 1e-9, 'even Im q');
  });

  it('is invariant under splitting the film into five 6 nm sublayers', () => {
    const roots = new Stack([air(), { eps: epsAg, dNm: D }, air()]).realModes(
      E_EV,
      K0 * 1.00001,
      0.3,
      'TM',
      { n: 6000 },
    );
    expect(roots.length).toBeGreaterThan(0);
    const three = film(epsAg);
    const seven = new Stack([
      air(),
      ...Array.from({ length: 5 }, () => ({ eps: epsAg, dNm: D / 5, name: 'Ag' })),
      air(),
    ]);
    expect(seven.nMedia).toBe(7);
    expect(seven.zInterfacesNm).toEqual([0, 6, 12, 18, 24, 30]);
    for (const r of roots) {
      const a = three.findMode(E_EV, { re: r * 1.001, im: 0 });
      const b = seven.findMode(E_EV, { re: r * 1.001, im: 0 });
      expect(relativeComplex(a, b)).toBeLessThan(1e-14);
    }
  });

  it('gives the same lossless real roots for the split film', () => {
    const lossless = epsilonDrude({ ...METALS.Ag, gammaEv: 0 }, E_EV);
    const a = film(lossless).realModes(E_EV, K0 * 1.00001, 0.3, 'TM', { n: 6000 });
    const b = new Stack([
      air(),
      ...Array.from({ length: 5 }, () => ({ eps: lossless, dNm: D / 5 })),
      air(),
    ]).realModes(E_EV, K0 * 1.00001, 0.3, 'TM', { n: 6000 });
    expect(b).toHaveLength(a.length);
    a.forEach((x, i) => expectRelative(b[i], x, 1e-14, `root ${i}`));
  });

  it('preserves the modes when the stack is reversed', () => {
    const layers: Layer[] = [
      { eps: SIO2, name: 'SiO2' },
      { eps: epsAg, dNm: 20, name: 'Ag' },
      { eps: SIO2, dNm: 15, name: 'SiO2' },
      { eps: AIR, name: 'air' },
    ];
    const forward = new Stack(layers);
    // Reversing means reversing the order AND moving the thickness that each
    // interface belongs to, so the outer media stay semi-infinite.
    const reversed = new Stack([
      { eps: AIR, name: 'air' },
      { eps: SIO2, dNm: 15, name: 'SiO2' },
      { eps: epsAg, dNm: 20, name: 'Ag' },
      { eps: SIO2, name: 'SiO2' },
    ]);
    const seed = interfaceWavevectorPerNm(E_EV, AIR, epsAg);
    const guess: Complex = { re: seed.re * 1.05, im: seed.im };
    const a = forward.findMode(E_EV, guess);
    const b = reversed.findMode(E_EV, guess);
    expect(relativeComplex(a, b)).toBeLessThan(1e-14);
    expect(forward.isBound(E_EV, a)).toBe(true);
    expect(reversed.isBound(E_EV, b)).toBe(true);
  });
});

/* ========================================================================= */
describe('the 7-medium stack against figures/multilayer_modes_2eV.csv', () => {
  /** Byte copy of figures/multilayer_modes_2eV.csv. */
  const CSV = `
mode,q_lossless_1/um,Re_q_1/um,Im_q_1/um,Re_q_over_k,L_SPP_um,zeta_top_nm,zeta_bottom_nm
0,10.4152,10.4153,0.00293901,1.02761,170.126,417.027,417.027
1,10.5943,10.5942,0.00901284,1.04526,55.4764,324.265,324.265
2,32.1325,32.1321,0.153214,3.17026,3.26342,32.7958,32.7958
3,42.3864,42.3861,0.255328,4.18196,1.95826,24.2975,24.2975
`;

  /**
   * modes_at_E() of make_multilayer_figures.py: the lossless real roots over
   * [k sqrt(eps_air) * 1.00001, 0.3] with n = 6000, then each one carried to
   * the lossy stack by continuation in the damping scale over linspace(0,1,41).
   */
  const lossless = buildSpec(0);
  const lossy = buildSpec(1);
  const qLossless = lossless.realModes(E_EV, K0 * Math.sqrt(AIR) * 1.00001, 0.3, 'TM', { n: 6000 });
  const qLossy = qLossless.map(q0 => {
    const path = lossless.trackMode(E_EV, { re: q0, im: 0 }, buildSpec, DAMPING_SCALES);
    return path[path.length - 1];
  });

  const rows = parseCsv(CSV).slice(1);

  it('finds exactly as many bound modes as the CSV has rows', () => {
    expect(qLossless).toHaveLength(rows.length);
    expect(qLossy.every(q => Number.isFinite(q.re) && Number.isFinite(q.im))).toBe(true);
    expect(qLossy.every(q => lossy.isBound(E_EV, q))).toBe(true);
  });

  it.each(rows.map(r => [Number(r[0]), r] as const))('matches every column of row %i', (i, row) => {
    const [, qL, reQ, imQ, reQoverK, lSpp, zetaTop, zetaBottom] = row.map(Number);
    const q = qLossy[i];
    const depths = lossy.penetrationDepthsNm(E_EV, q);
    // The file carries SIX significant digits (`f"{x:.6g}"`), so half a unit in
    // its last place is already up to 5e-6 relative; 1e-5 is the tightest
    // honest bound and every column here in fact agrees to better than 5e-6.
    expectRelative(qLossless[i] * 1e3, qL, 1e-5, 'q_lossless');
    expectRelative(q.re * 1e3, reQ, 1e-5, 'Re q');
    expectRelative(q.im * 1e3, imQ, 1e-5, 'Im q');
    expectRelative(q.re / K0, reQoverK, 1e-5, 'Re q / k');
    expectRelative(propagationLengthNm(q) * 1e-3, lSpp, 1e-5, 'L_SPP');
    expectRelative(depths.topNm, zetaTop, 1e-5, 'zeta_top');
    expectRelative(depths.bottomNm, zetaBottom, 1e-5, 'zeta_bottom');
  });

  it('has equal penetration on both sides, the stack being air-clad either way', () => {
    for (const q of qLossy) {
      const d = lossy.penetrationDepthsNm(E_EV, q);
      expect(d.topNm).toBeCloseTo(d.bottomNm, 12);
    }
  });
});

/* ========================================================================= */
describe('the film-versus-interface table, figures/film_vs_interface.csv', () => {
  /**
   * Verbatim rows of figures/film_vs_interface.csv. The d = 5 nm rows are the
   * first thickness of `np.geomspace(5, 300, 120)` and therefore the only ones
   * whose `d_nm` column is EXACT — every other row's thickness is rounded to
   * four significant digits by `f"{r[2]:.4g}"`, so solving at the printed d is
   * solving a slightly different film and a tight tolerance would be measuring
   * that rounding rather than the solver.
   */
  const ROWS_D5 = `
Au,LRSPP,5,1.00038,11299.3,3578.72
Au,SRSPP,5,3.7365,0.211139,27.4006
Ag,LRSPP,5,1.00036,88340.4,3691.73
Ag,SRSPP,5,2.53594,1.74464,42.3362
Cu,LRSPP,5,1.00038,9174.39,3597.94
Cu,SRSPP,5,3.51948,0.172077,29.2294
`;
  /** Two mid-range rows; see the note above on the rounded d_nm. */
  const ROWS_ROUNDED_D = `
Ag,LRSPP,12.23,1.00206,11816,1537.58
Ag,SRSPP,12.23,1.39371,5.6236,101.629
`;
  /** The dotted single-interface lines of the same figure. */
  const ROWS_INTERFACE = `
Au,single interface,inf,1.0487,14.0432,312.152
Ag,single interface,inf,1.03074,115.988,394.885
Cu,single interface,inf,1.04545,11.4857,323.264
`;

  const metalOf = (name: string) => METALS[name as 'Au' | 'Ag' | 'Cu'];

  /** q rebuilt from the row: Re q = k (Re q/k), Im q = 1e-3/(2 L_um). */
  const qFromRow = (reQoverK: number, lSppUm: number): Complex => ({
    re: K0 * reQoverK,
    im: 1e-3 / (2 * lSppUm),
  });

  it.each(parseCsv(ROWS_D5))(
    '%s %s at d = %s nm sits on a root of the N = 3 transfer matrix',
    (name, _mode, dText, reText, lText, zetaText) => {
      const dNm = Number(dText);
      const reQoverK = Number(reText);
      const lSppUm = Number(lText);
      const zetaNm = Number(zetaText);
      const eps = epsilonDrude(metalOf(name), E_EV);
      const stack = new Stack([air(), { eps, dNm, name }, air()]);
      const reference = qFromRow(reQoverK, lSppUm);
      // Seeded 0.1% away, the kick make_multilayer_figures.py uses for N = 3.
      const q = stack.findMode(E_EV, cscale(reference, 1.001));
      expect(stack.isBound(E_EV, q)).toBe(true);
      expectRelative(q.re / K0, reQoverK, 1e-5, 'Re q / k');
      expectRelative(propagationLengthNm(q) * 1e-3, lSppUm, 1e-5, 'L_SPP');
      expectRelative(stack.penetrationDepthsNm(E_EV, q).topNm, zetaNm, 1e-5, 'zeta_air');
    },
  );

  it.each(parseCsv(ROWS_ROUNDED_D))(
    '%s %s at d = %s nm (d_nm rounded in the file) still lands on the row',
    (name, _mode, dText, reText, lText, zetaText) => {
      const stack = new Stack([
        air(),
        { eps: epsilonDrude(metalOf(name), E_EV), dNm: Number(dText), name },
        air(),
      ]);
      const reference = qFromRow(Number(reText), Number(lText));
      const q = stack.findMode(E_EV, cscale(reference, 1.001));
      expectRelative(q.re / K0, Number(reText), 1e-4, 'Re q / k');
      expectRelative(propagationLengthNm(q) * 1e-3, Number(lText), 1e-3, 'L_SPP');
      expectRelative(stack.penetrationDepthsNm(E_EV, q).topNm, Number(zetaText), 1e-3, 'zeta_air');
    },
  );

  it.each(parseCsv(ROWS_INTERFACE))(
    '%s single interface (%s) reduces to the N = 2 closed form',
    (name, _mode, _dText, reText, lText, zetaText) => {
      const eps = epsilonDrude(metalOf(name), E_EV);
      const stack = new Stack([air(), { eps, name }]);
      const q = interfaceWavevectorPerNm(E_EV, AIR, eps);
      expectRelative(q.re / K0, Number(reText), 1e-5, 'Re q / k');
      expectRelative(propagationLengthNm(q) * 1e-3, Number(lText), 1e-5, 'L_SPP');
      expectRelative(stack.penetrationDepthsNm(E_EV, q).topNm, Number(zetaText), 1e-5, 'zeta_air');
    },
  );
});

/* ========================================================================= */
describe('the ordering the whole feature exists to show', () => {
  /**
   * For a thin symmetric metal film the long-range branch travels furthest and
   * is the least confined, the short-range branch the opposite, and the single
   * interface sits between them. Strict inequalities, no tolerance, and no
   * reference data: the two film roots come from a lossless real-axis scan
   * followed by continuation in the damping, and the interface from the
   * independently validated closed form. If the branch labels are ever swapped
   * the propagation-length curves come out exactly backwards and this is what
   * catches it.
   */
  const dNm = 5;
  const makeStack = (s: number) =>
    new Stack([air(), { eps: metalEps(METALS.Ag, s), dNm, name: 'Ag' }, air()]);
  const lossless = makeStack(0);
  const roots = lossless.realModes(E_EV, K0 * 1.0000001, 0.6, 'TM', { n: 8000 });
  const modes = roots.map(r => {
    const path = lossless.trackMode(E_EV, { re: r, im: 0 }, makeStack, DAMPING_SCALES);
    return path[path.length - 1];
  });
  const stack = makeStack(1);
  const epsAg = epsilonDrude(METALS.Ag, E_EV);
  const qInterface = interfaceWavevectorPerNm(E_EV, AIR, epsAg);
  const interfaceLengths = interfaceLengthsNm(E_EV, AIR, epsAg);

  it('finds exactly two branches, the long-range one nearer the light line', () => {
    expect(roots).toHaveLength(2);
    expect(roots[0] / K0).toBeGreaterThan(1);
    expect(roots[0]).toBeLessThan(roots[1]);
    expect(modes.every(q => stack.isBound(E_EV, q))).toBe(true);
  });

  it('orders the imaginary parts LR < interface < SR', () => {
    const [lr, sr] = modes;
    expect(lr.im).toBeGreaterThan(0);
    expect(lr.im).toBeLessThan(qInterface.im);
    expect(qInterface.im).toBeLessThan(sr.im);
  });

  it('orders the propagation lengths L_LR > L_interface > L_SR', () => {
    const [lr, sr] = modes;
    expect(propagationLengthNm(lr)).toBeGreaterThan(interfaceLengths.lPropNm);
    expect(interfaceLengths.lPropNm).toBeGreaterThan(propagationLengthNm(sr));
  });

  it('REVERSES the confinement ordering: zeta_LR > zeta_interface > zeta_SR', () => {
    const [lr, sr] = modes;
    const zetaLr = stack.penetrationDepthsNm(E_EV, lr).topNm;
    const zetaSr = stack.penetrationDepthsNm(E_EV, sr).topNm;
    expect(zetaLr).toBeGreaterThan(interfaceLengths.zetaDNm);
    expect(interfaceLengths.zetaDNm).toBeGreaterThan(zetaSr);
    // Least confined travels furthest, most confined travels least: the two
    // orderings are strictly opposite, which is the whole point of the figure.
    expect(propagationLengthNm(lr) > propagationLengthNm(sr)).toBe(zetaLr > zetaSr);
  });
});

/* ========================================================================= */
describe('loss scaling', () => {
  const dNm = 20;
  const makeStack = (gammaEv: number) =>
    new Stack([
      air(),
      { eps: epsilonDrude({ ...METALS.Ag, gammaEv }, E_EV), dNm, name: 'Ag' },
      air(),
    ]);
  const roots = makeStack(0).realModes(E_EV, K0 * 1.00001, 0.3, 'TM', { n: 6000 });

  it('gives Im q exactly zero at gamma = 0', () => {
    expect(roots.length).toBeGreaterThan(0);
    for (const r of roots) {
      const q = makeStack(0).findMode(E_EV, { re: r * 1.0001, im: 0 });
      expect(q.im).toBe(0);
      expect(propagationLengthNm(q)).toBeNaN(); // NaN, never Infinity
    }
  });

  it('makes Im q linear in gamma for small gamma', () => {
    const slopes = [1e-5, 2e-5, 4e-5].map(gammaEv => {
      const q = makeStack(gammaEv).findMode(E_EV, { re: roots[0] * 1.0001, im: 0 });
      expect(q.im).toBeGreaterThan(0);
      return q.im / gammaEv;
    });
    // The ratio Im q / gamma tends to a constant; doubling gamma twice must not
    // move it by more than a part in 1e3.
    expectRelative(slopes[1], slopes[0], 1e-3, 'slope at 2e-5');
    expectRelative(slopes[2], slopes[0], 1e-3, 'slope at 4e-5');
  });
});

/* ========================================================================= */
describe('argument order of the two real-axis scans', () => {
  /**
   * `realModes` takes the energy first and sweeps q; `realModesAtQ` takes q
   * FIRST and sweeps the energy. Nothing but this cross-check would notice a
   * swap, because both signatures are (number, number, number, pol, options).
   * Book Fig. 3.9: air / lossless 9.2 eV Drude Ag (50 nm) / air at 5.5 eV.
   */
  const stack = new Stack([
    air(),
    { eps: metalEps(METALS.AgBookLossless), dNm: 50.0, name: 'Ag' },
    air(),
  ]);
  const energyEv = 5.5;
  const roots = stack.realModes(energyEv, vacuumWavenumberPerNm(energyEv) * 1.0001, 0.2);

  it('reproduces multilayer_validation.txt line 4: q = 37.96, 45.96 1/um', () => {
    // "4. book Fig. 3.9 (d=50 nm, 5.5 eV, lossless 9.2 eV Drude):
    //     q = 37.96, 45.96 1/um (book: 38, 46)"
    expect(roots).toHaveLength(2);
    expect(roots.map(q => Number((q * 1e3).toFixed(2)))).toEqual([37.96, 45.96]);
  });

  it('scans back to the same energy with q passed FIRST', () => {
    for (const q of roots) {
      const lightLine = q * HBARC_EV_NM * (1 - 1e-9);
      const energies = stack.realModesAtQ(q, 0.02, Math.min(lightLine, METALS.AgBookLossless.wpEv));
      const nearest = energies.reduce((a, b) => (Math.abs(b - energyEv) < Math.abs(a - energyEv) ? b : a));
      expect(nearest).toBeCloseTo(energyEv, 9);
    }
  });

  it('uses the documented default grid sizes', () => {
    expect(REAL_MODES_N).toBe(4000);
    expect(REAL_MODES_AT_Q_N).toBe(3000);
    // A coarser grid can only ever find fewer roots, never different ones.
    const coarse = stack.realModes(energyEv, vacuumWavenumberPerNm(energyEv) * 1.0001, 0.2, 'TM', { n: 200 });
    for (const q of coarse) {
      expect(roots.some(r => Math.abs(r - q) / r < 1e-9)).toBe(true);
    }
  });
});

/* ========================================================================= */
describe('field profiles', () => {
  const epsAg = epsilonDrude(METALS.Ag, E_EV);

  it('decays away from the stack in both outer media', () => {
    const stack = new Stack([air(), { eps: epsAg, dNm: 20, name: 'Ag' }, air()]);
    const seed = interfaceWavevectorPerNm(E_EV, AIR, epsAg);
    const q = stack.findMode(E_EV, cscale(seed, 1.001));
    expect(stack.isBound(E_EV, q)).toBe(true);
    const z = [-2000, -1000, -500, 10, 520, 1020, 2020];
    const f = stack.fieldProfile(E_EV, q, z);
    if (f.pol !== 'TM') throw new Error('expected TM');
    const mag = f.ex.map(cabs);
    // Monotone decay outward on each side of the film.
    expect(mag[0]).toBeLessThan(mag[1]);
    expect(mag[1]).toBeLessThan(mag[2]);
    expect(mag[6]).toBeLessThan(mag[5]);
    expect(mag[5]).toBeLessThan(mag[4]);
    // If the outer branch were flipped these would GROW instead.
    expect(mag[0]).toBeLessThan(mag[2]);
  });

  it('normalises to max |Ex| = 1 with the common phase removed', () => {
    const stack = new Stack([air(), { eps: epsAg, dNm: 20, name: 'Ag' }, air()]);
    const q = stack.findMode(E_EV, cscale(interfaceWavevectorPerNm(E_EV, AIR, epsAg), 1.001));
    const z = Array.from({ length: 201 }, (_, i) => -200 + i * 2);
    const f = stack.fieldProfile(E_EV, q, z);
    if (f.pol !== 'TM') throw new Error('expected TM');
    const peak = Math.max(...f.ex.map(cabs));
    expect(peak).toBeCloseTo(1, 12);
    const at = f.ex.findIndex(c => cabs(c) === peak);
    expect(f.ex[at].im).toBeCloseTo(0, 12);
    expect(f.ex[at].re).toBeCloseTo(1, 12);
    expect(f.zNm).toEqual(z);
    expect(f.hy).toHaveLength(z.length);
    expect(f.ez).toHaveLength(z.length);
  });

  it('stays finite where the Python\'s bare cosh overflows to Infinity', () => {
    // 20 um of Ag. The mode solves (the mode function is scaled), and the
    // Python's unscaled field recursion cannot represent it: Math.cosh of the
    // layer argument is literally Infinity.
    const dNm = 20000;
    const stack = new Stack([air(), { eps: epsAg, dNm, name: 'Ag' }, air()]);
    const q = stack.findMode(E_EV, cscale(interfaceWavevectorPerNm(E_EV, AIR, epsAg), 1.0001));
    expect(Math.cosh(stack.kappa(E_EV, q)[1].re * dNm)).toBe(Infinity);
    const z = Array.from({ length: 41 }, (_, i) => -200 + i * 530);
    const f = stack.fieldProfile(E_EV, q, z);
    if (f.pol !== 'TM') throw new Error('expected TM');
    for (const component of [f.ex, f.hy, f.ez]) {
      for (const c of component) {
        expect(Number.isFinite(c.re) && Number.isFinite(c.im)).toBe(true);
      }
    }
    expect(Math.max(...f.ex.map(cabs))).toBeCloseTo(1, 12);
  });

  it('puts a node at the mid-plane for the long-range branch of a symmetric film', () => {
    // E_x is antisymmetric about z = d/2 for the odd (long-range) mode, so it
    // passes through zero there. Needs no reference data.
    const dNm = 5;
    const makeStack = (s: number) =>
      new Stack([air(), { eps: metalEps(METALS.Ag, s), dNm, name: 'Ag' }, air()]);
    const lossless = makeStack(0);
    const roots = lossless.realModes(E_EV, K0 * 1.0000001, 0.6, 'TM', { n: 8000 });
    const path = lossless.trackMode(E_EV, { re: roots[0], im: 0 }, makeStack, DAMPING_SCALES);
    const q = path[path.length - 1];
    const stack = makeStack(1);
    const f = stack.fieldProfile(E_EV, q, [dNm / 2, dNm / 4, -50], 'TM');
    if (f.pol !== 'TM') throw new Error('expected TM');
    expect(cabs(f.ex[0])).toBeLessThan(1e-9);
    expect(cabs(f.ex[1])).toBeGreaterThan(1e-9);
  });

  it('builds a TE profile that decays with the SAME kappa as the mode function', () => {
    // The fix for the Python's TE path, which rebuilt kappa without the outer
    // branch correction: here the profile's decay rate in the top medium must
    // be exactly Re(kappa_0) from `kappa(..., 'TE')`.
    const energyEv = 0.8;
    const k0 = vacuumWavenumberPerNm(energyEv);
    const slab = new Stack([air(), { eps: 12.25, dNm: 220, name: 'Si' }, { eps: SIO2, name: 'SiO2' }]);
    const roots = slab.realModes(
      energyEv,
      k0 * Math.sqrt(SIO2) * 1.000001,
      k0 * Math.sqrt(12.25) * 0.999999,
      'TE',
    );
    expect(roots).toHaveLength(1);
    const q: Complex = { re: roots[0], im: 0 };
    expect(slab.isBound(energyEv, q, 'TE')).toBe(true);
    const kap0 = slab.kappa(energyEv, q, 'TE')[0];
    const f = slab.fieldProfile(energyEv, q, [-400, -200], 'TE');
    if (f.pol !== 'TE') throw new Error('expected TE');
    expect(cabs(f.ey[0]) / cabs(f.ey[1])).toBeCloseTo(Math.exp(kap0.re * -200), 12);
    expect(f.hx).toHaveLength(2);
    expect(f.hz).toHaveLength(2);
  });

  it('finds a TM slab mode too, below the TE one', () => {
    const energyEv = 0.8;
    const k0 = vacuumWavenumberPerNm(energyEv);
    const slab = new Stack([air(), { eps: 12.25, dNm: 220, name: 'Si' }, { eps: SIO2, name: 'SiO2' }]);
    const lo = k0 * Math.sqrt(SIO2) * 1.000001;
    const hi = k0 * Math.sqrt(12.25) * 0.999999;
    const te = slab.realModes(energyEv, lo, hi, 'TE');
    const tm = slab.realModes(energyEv, lo, hi, 'TM');
    expect(tm).toHaveLength(1);
    expect(tm[0]).toBeLessThan(te[0]);
    expect(slab.isBound(energyEv, { re: tm[0], im: 0 }, 'TM')).toBe(true);
  });
});

/* ========================================================================= */
describe('intensity versus amplitude', () => {
  it('keeps propagationLengthNm an INTENSITY length and the depths AMPLITUDE depths', () => {
    // 1/(2 Im q) against 1/Re kappa: the factor 2 lives in one and not the
    // other, and interfaceLengthsNm agrees, which is the only cross-check that
    // can catch a port that unified them.
    const epsAg = epsilonDrude(METALS.Ag, E_EV);
    const q = interfaceWavevectorPerNm(E_EV, AIR, epsAg);
    const stack = new Stack([air(), { eps: epsAg, name: 'Ag' }]);
    expect(propagationLengthNm(q)).toBeCloseTo(1 / (2 * q.im), 6);
    const kap = stack.kappa(E_EV, q);
    expect(stack.penetrationDepthsNm(E_EV, q).topNm).toBeCloseTo(1 / kap[0].re, 9);
    // Not 1/(2 Re kappa) — that would be the intensity depth.
    expect(stack.penetrationDepthsNm(E_EV, q).topNm).not.toBeCloseTo(1 / (2 * kap[0].re), 6);
    const reference = interfaceLengthsNm(E_EV, AIR, epsAg);
    expectRelative(propagationLengthNm(q), reference.lPropNm, 1e-15);
    expectRelative(stack.penetrationDepthsNm(E_EV, q).topNm, reference.zetaDNm, 1e-15);
  });

  it('returns NaN rather than Infinity for a lossless propagation length', () => {
    expect(propagationLengthNm({ re: 0.01, im: 0 })).toBeNaN();
    expect(propagationLengthNm({ re: 0.01, im: -1e-9 })).toBeNaN();
    expect(propagationLengthNm({ re: 0.01, im: Number.NaN })).toBeNaN();
    expect(propagationLengthNm({ re: 0.01, im: 1e-9 })).toBeCloseTo(5e8, 6);
  });
});

/* ========================================================================= */
describe('failure channels: no mode, solver gave up, and never Infinity', () => {
  const epsAg = epsilonDrude(METALS.Ag, E_EV);

  it('returns an EMPTY array where no bound mode exists in the window', () => {
    // air / glass(50 nm) / air carries a guided TM mode just above the air
    // light line, but nothing at all above the glass light line.
    const glass = new Stack([air(), { eps: SIO2, dNm: 50, name: 'SiO2' }, air()]);
    expect(glass.realModes(E_EV, K0 * Math.sqrt(SIO2) * 1.0001, 0.3)).toEqual([]);
    expect(glass.realModesAtQ(K0 * 0.5, 1.0, 3.0)).toEqual([]);
  });

  it('THROWS rather than returning NaN when the secant gives up', () => {
    const glass = new Stack([air(), { eps: SIO2, dNm: 50, name: 'SiO2' }, air()]);
    expect(() => glass.findMode(E_EV, { re: 0.05, im: 0.001 }, 'TM', { maxIter: 1 }))
      .toThrow(NoConvergenceError);
  });

  it('leaves NaN from the first continuation failure onward', () => {
    const glass = new Stack([air(), { eps: SIO2, dNm: 50, name: 'SiO2' }, air()]);
    const path = glass.trackMode(E_EV, { re: 0.05, im: 0 }, () => glass, [0, 1, 2], 'TM', { maxIter: 1 });
    expect(path).toHaveLength(3);
    for (const q of path) {
      expect(q.re).toBeNaN();
      expect(q.im).toBeNaN();
    }
  });

  it('never reports a length as Infinity', () => {
    const stack = new Stack([air(), { eps: epsAg, dNm: 20, name: 'Ag' }, air()]);
    const q = stack.findMode(E_EV, cscale(interfaceWavevectorPerNm(E_EV, AIR, epsAg), 1.001));
    const lengths = [
      propagationLengthNm(q),
      stack.penetrationDepthsNm(E_EV, q).topNm,
      stack.penetrationDepthsNm(E_EV, q).bottomNm,
      propagationLengthNm({ re: 1, im: 0 }),
      stack.penetrationDepthsNm(E_EV, { re: 0, im: 1 }).topNm,
    ];
    for (const l of lengths) expect(l).not.toBe(Infinity);
    for (const l of lengths) expect(l).not.toBe(-Infinity);
  });
});

/* ========================================================================= */
describe('conducting sheets at the interfaces', () => {
  it('reads a constant, a callable and a missing entry', () => {
    const layers: Layer[] = [{ eps: 1 }, { eps: 1, dNm: 5 }, { eps: 1 }];
    const stack = new Stack(layers, [0.1, (e: number) => ({ re: 0, im: e })]);
    expect(stack.sheetAt(0, E_EV)).toEqual({ re: 0.1, im: 0 });
    expect(stack.sheetAt(1, E_EV)).toEqual({ re: 0, im: E_EV });
    expect(new Stack(layers).sheetAt(0, E_EV)).toEqual({ re: 0, im: 0 });
    expect(new Stack(layers, [null, null]).sheetAt(1, E_EV)).toEqual({ re: 0, im: 0 });
  });

  it('leaves the mode function untouched for a zero sheet', () => {
    const layers: Layer[] = [{ eps: 1 }, { eps: 1, dNm: 5 }, { eps: 1 }];
    const q: Complex = { re: 0.05, im: 0 };
    const bare = new Stack(layers).dispersion(E_EV, q);
    expect(new Stack(layers, [0, 0]).dispersion(E_EV, q)).toEqual(bare);
    expect(new Stack(layers, [null, null]).dispersion(E_EV, q)).toEqual(bare);
  });

  it('adds i (s/k0) psi_2 to psi_1 for TM and -i k0 s psi_1 to psi_2 for TE', () => {
    // N = 2, so the jump is the only thing between psi(0) and the bottom
    // boundary and the whole effect can be written out by hand.
    const q: Complex = { re: 0.05, im: 0 };
    const s = 0.1;
    const k0 = vacuumWavenumberPerNm(E_EV);
    const bareTm = new Stack([{ eps: 1 }, { eps: 1 }]);
    const sheetTm = new Stack([{ eps: 1 }, { eps: 1 }], [s]);
    const kap = bareTm.kappa(E_EV, q);
    // psi = (eps0, kappa0) -> (eps0 + i(s/k0) kappa0, kappa0); F = eps1 psi2 + kappa1 psi1.
    const psi1 = cadd({ re: 1, im: 0 }, cmul({ re: 0, im: s / k0 }, kap[0]));
    const want = cadd(kap[0], cmul(kap[1], psi1));
    expect(relativeComplex(sheetTm.dispersion(E_EV, q), want)).toBeLessThan(1e-14);
    expect(cabs(csub(sheetTm.dispersion(E_EV, q), bareTm.dispersion(E_EV, q)))).toBeGreaterThan(0);

    const bareTe = new Stack([{ eps: 1 }, { eps: 1 }]);
    const sheetTe = new Stack([{ eps: 1 }, { eps: 1 }], [s]);
    const kapTe = bareTe.kappa(E_EV, q, 'TE');
    // psi = (1, kappa0) -> (1, kappa0 - i k0 s); F = psi2 + kappa1 psi1.
    const wantTe = cadd(csub(kapTe[0], { re: 0, im: k0 * s }), kapTe[1]);
    expect(relativeComplex(sheetTe.dispersion(E_EV, q, 'TE'), wantTe)).toBeLessThan(1e-14);
  });
});
