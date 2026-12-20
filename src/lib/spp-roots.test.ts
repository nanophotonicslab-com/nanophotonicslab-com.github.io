import { describe, it, expect } from 'vitest';
import {
  BRENT_RTOL,
  BracketError,
  NoConvergenceError,
  brentq,
  complexRoot,
  linspace,
  realRoots,
  secondStartPoint,
  trackRoot,
} from './spp-roots';
import { type Complex, cabs, cadd, cmul, csqrt, csub, complex } from './complex';

/**
 * Every expected value below is either an analytic constant (Math.SQRT2,
 * Math.PI, the cube roots of unity from cos/sin) or a residual assertion. None
 * is transcribed from a report: a root finder is one of the few things that can
 * be tested without any physics at all, and that is the point of this suite —
 * the three solvers are exercised on functions whose roots are known in closed
 * form before they are let anywhere near a mode condition.
 */

/** exp(z), only needed to build a function with no zeros anywhere. */
const cexp = (z: Complex): Complex => ({
  re: Math.exp(z.re) * Math.cos(z.im),
  im: Math.exp(z.re) * Math.sin(z.im),
});

describe('linspace reproduces numpy', () => {
  it('lands exactly on both end points', () => {
    const x = linspace(0, 3, 2000);
    expect(x).toHaveLength(2000);
    expect(x[0]).toBe(0);
    expect(x[1999]).toBe(3);
  });

  it('spaces samples by (b - a)/(n - 1), not (b - a)/n', () => {
    const x = linspace(0, 1, 5);
    expect(x[1] - x[0]).toBeCloseTo(0.25, 15);
    expect(x).toEqual([0, 0.25, 0.5, 0.75, 1]);
  });

  it('degenerates safely', () => {
    expect(linspace(0, 1, 1)).toEqual([0]);
    expect(linspace(0, 1, 0)).toEqual([]);
  });
});

describe("Brent's method on analytic functions", () => {
  it('finds sqrt(2) as the root of x^2 - 2', () => {
    const root = brentq(x => x * x - 2, 0, 2, { xtol: 1e-14 });
    expect(root).toBeCloseTo(Math.SQRT2, 13);
  });

  it('finds pi as the root of sin on [3, 4]', () => {
    const root = brentq(Math.sin, 3, 4, { xtol: 1e-14 });
    expect(root).toBeCloseTo(Math.PI, 13);
  });

  it('solves cos(x) = x to machine precision', () => {
    const root = brentq(x => Math.cos(x) - x, 0, 1, { xtol: 1e-15 });
    expect(Math.abs(Math.cos(root) - root)).toBeLessThan(1e-15);
    expect(root).toBeGreaterThan(0);
    expect(root).toBeLessThan(1);
  });

  it('handles a cubic whose root is irrational', () => {
    const f = (x: number) => x * x * x - x - 2;
    const root = brentq(f, 1, 2, { xtol: 1e-14 });
    expect(Math.abs(f(root))).toBeLessThan(1e-13);
  });

  it('returns a bracket end that is already a root, without iterating', () => {
    let calls = 0;
    const f = (x: number) => {
      calls += 1;
      return x - 1;
    };
    expect(brentq(f, 1, 5)).toBe(1);
    // Two calls, not one: scipy evaluates both ends before testing either for
    // zero, and nothing beyond that — no iteration is entered.
    expect(calls).toBe(2);
    expect(brentq(x => x - 5, 1, 5)).toBe(5);
  });

  it('refuses an interval whose ends share a sign', () => {
    expect(() => brentq(x => x * x + 1, -5, 5)).toThrow(BracketError);
    expect(() => brentq(x => x * x - 2, 2, 3)).toThrow(BracketError);
  });

  it('refuses an interval with a non-finite end', () => {
    expect(() => brentq(x => 1 / (x - 1), 1, 2)).toThrow(BracketError);
    expect(() => brentq(() => Number.NaN, 0, 1)).toThrow(BracketError);
  });

  it('honours the xtol + rtol|x| error bound at every tolerance', () => {
    for (const xtol of [1e-2, 1e-6, 1e-10, 1e-14]) {
      const root = brentq(x => x * x - 2, 0, 2, { xtol });
      expect(Math.abs(root - Math.SQRT2)).toBeLessThanOrEqual(xtol + BRENT_RTOL * Math.abs(root));
    }
  });

  it('is genuinely less accurate with a loose xtol', () => {
    const loose = brentq(x => x * x - 2, 0, 2, { xtol: 0.5 });
    const tight = brentq(x => x * x - 2, 0, 2, { xtol: 1e-14 });
    expect(Math.abs(loose - Math.SQRT2)).toBeGreaterThan(Math.abs(tight - Math.SQRT2));
    expect(Math.abs(loose - Math.SQRT2)).toBeLessThanOrEqual(0.5);
  });

  it('scales the tolerance with |x|, as the real-axis scan asks it to', () => {
    // The scan passes xtol = 1e-14 max(1, |x|), so a root at 1e6 is resolved to
    // about 1e-8 and a root at 1e-6 still to about 1e-14.
    const big = brentq(x => x * x - 1e12, 0, 2e6, { xtol: 1e-14 * 1e6 });
    expect(Math.abs(big - 1e6)).toBeLessThanOrEqual(1e-8 + BRENT_RTOL * 1e6);
    const small = brentq(x => x * x - 1e-12, 0, 2e-6, { xtol: 1e-14 });
    expect(Math.abs(small - 1e-6)).toBeLessThanOrEqual(1e-14 + BRENT_RTOL * 1e-6);
  });

  it('rejects tolerances scipy would reject', () => {
    expect(() => brentq(x => x - 1, 0, 2, { xtol: 0 })).toThrow(RangeError);
    expect(() => brentq(x => x - 1, 0, 2, { xtol: -1e-12 })).toThrow(RangeError);
    expect(() => brentq(x => x - 1, 0, 2, { rtol: BRENT_RTOL / 2 })).toThrow(RangeError);
    expect(BRENT_RTOL).toBe(4 * Number.EPSILON);
  });

  it('throws rather than returning a half-converged iterate', () => {
    expect(() => brentq(x => x * x - 2, 0, 2, { maxIter: 1 })).toThrow(NoConvergenceError);
  });
});

describe('complex secant', () => {
  it('finds i as a root of z^2 + 1', () => {
    const root = complexRoot(z => cadd(cmul(z, z), complex(1)), complex(0.6, 1.2));
    expect(root.re).toBeCloseTo(0, 12);
    expect(root.im).toBeCloseTo(1, 12);
  });

  it('finds a complex cube root of unity', () => {
    const f = (z: Complex) => csub(cmul(cmul(z, z), z), complex(1));
    const root = complexRoot(f, complex(-0.4, 0.9));
    expect(root.re).toBeCloseTo(Math.cos((2 * Math.PI) / 3), 12);
    expect(root.im).toBeCloseTo(Math.sin((2 * Math.PI) / 3), 12);
  });

  it('stays on the real axis for a real function and real start', () => {
    const root = complexRoot(z => csub(cmul(z, z), complex(2)), complex(1));
    expect(root.re).toBeCloseTo(Math.SQRT2, 12);
    expect(root.im).toBe(0);
  });

  it('accepts a bare number as the start point', () => {
    const root = complexRoot(z => csub(cmul(z, z), complex(2)), 1);
    expect(root.re).toBeCloseTo(Math.SQRT2, 12);
  });

  describe('seeding', () => {
    it('derives the second start point from the first', () => {
      const seen: Complex[] = [];
      const f = (z: Complex) => {
        seen.push(z);
        return complex(1);
      };
      expect(() => complexRoot(f, complex(2, 3))).toThrow(NoConvergenceError);
      expect(seen[0]).toEqual({ re: 2, im: 3 });
      // x1 = x0 (1 + 1e-4) + 1e-12: the relative kick on both components, the
      // absolute offset on the real part alone.
      expect(seen[1].re - 2 * (1 + 1e-4)).toBeCloseTo(1e-12, 14);
      expect(seen[1].im).toBe(3 * (1 + 1e-4));
      expect(secondStartPoint({ re: 2, im: 3 })).toEqual(seen[1]);
    });

    it('still separates the two start points when the guess is zero', () => {
      const seen: Complex[] = [];
      const f = (z: Complex) => {
        seen.push(z);
        return complex(1);
      };
      expect(() => complexRoot(f, complex(0, 0))).toThrow(NoConvergenceError);
      // Without the absolute 1e-12 both points would be 0 and f1 == f0 would be
      // a division by zero rather than a flat secant.
      expect(seen[1]).toEqual({ re: 1e-12, im: 0 });
    });

    it('uses an explicit second start point when given one', () => {
      const seen: Complex[] = [];
      const f = (z: Complex) => {
        seen.push(z);
        return complex(1);
      };
      expect(() => complexRoot(f, complex(2), { x1: complex(7, -1) })).toThrow(NoConvergenceError);
      expect(seen[1]).toEqual({ re: 7, im: -1 });
    });
  });

  describe('failure semantics', () => {
    it('throws, and never returns NaN, when there is no root', () => {
      expect(() => complexRoot(() => complex(1), complex(1))).toThrow(NoConvergenceError);
    });

    it('respects the iteration cap', () => {
      const f = (z: Complex) => csub(cmul(cmul(z, z), z), complex(8));
      expect(() => complexRoot(f, complex(1.5, 0.5), { maxIter: 1 })).toThrow(NoConvergenceError);
      const root = complexRoot(f, complex(1.5, 0.5));
      expect(root.re).toBeCloseTo(2, 10);
      expect(root.im).toBeCloseTo(0, 10);
    });

    it('returns a looser root for a looser step tolerance', () => {
      const f = (z: Complex) => csub(cmul(z, z), complex(2));
      const loose = complexRoot(f, complex(1), { tol: 1e-3 });
      const tight = complexRoot(f, complex(1), { tol: 1e-15 });
      expect(Math.abs(loose.re - Math.SQRT2)).toBeGreaterThan(Math.abs(tight.re - Math.SQRT2));
      expect(loose.re).toBeCloseTo(Math.SQRT2, 4);
      expect(tight.re).toBeCloseTo(Math.SQRT2, 14);
    });
  });

  describe('the post-loop acceptance test is relative, not absolute', () => {
    /**
     * The bug the port does not reproduce. The Python accepts the last iterate
     * when |F| < 1e-10 in ABSOLUTE terms. F carries a product of permittivities
     * and an exponential over the layers, so a stack can make |F| uniformly
     * tiny; there the Python returns a point that is not a root of anything.
     */
    it('refuses a non-root whose |F| is below the Python absolute threshold', () => {
      // Only zero is at z = 50; probed at z = 1, forty-nine away from it.
      const f = (z: Complex) => cscaleTiny(csub(z, complex(50)));
      const residual = cabs(f(complex(1)));
      expect(residual).toBeLessThan(1e-10); // the Python would have returned 1
      expect(() => complexRoot(f, complex(1), { x1: complex(1) })).toThrow(NoConvergenceError);
    });

    it('refuses every iterate of a function with no zeros at all', () => {
      const visited: Complex[] = [];
      const f = (z: Complex) => {
        visited.push(z);
        return cscaleTiny(cexp(z));
      };
      expect(() => complexRoot(f, complex(0))).toThrow(NoConvergenceError);
      // The secant marches off to the left, where 1e-20 exp(x) is far below
      // 1e-10 — so the absolute test would have declared a root of a function
      // that has none. The relative test sees |F(1.01 x)| shrink with it.
      const smallest = Math.min(...visited.map(z => cabs(cscaleTiny(cexp(z)))));
      expect(smallest).toBeLessThan(1e-10);
      expect(visited.length).toBeGreaterThan(50);
    });

    it('still accepts a genuine root at a tiny function scale', () => {
      // Same 1e-20 prefactor, but the probe sits 1e-13 from the only zero.
      const f = (z: Complex) => cscaleTiny(csub(z, complex(2)));
      const start = complex(2 + 1e-13);
      const root = complexRoot(f, start, { x1: start });
      expect(root.re).toBeCloseTo(2, 12);
      expect(cabs(f(root))).toBeLessThan(1e-30);
    });
  });
});

/** A 1e-20 prefactor: the overall scale a stack of several metal layers can put on F. */
function cscaleTiny(z: Complex): Complex {
  return { re: z.re * 1e-20, im: z.im * 1e-20 };
}

describe('continuation', () => {
  it('follows a real root along a parameter', () => {
    const params = [1, 1.25, 1.5, 1.75, 2];
    const out = trackRoot((p, z) => csub(cmul(z, z), complex(p)), params, complex(1));
    expect(out).toHaveLength(params.length);
    params.forEach((p, i) => {
      expect(out[i].re).toBeCloseTo(Math.sqrt(p), 12);
      expect(out[i].im).toBeCloseTo(0, 12);
    });
  });

  it('follows a root into the complex plane as loss is switched on', () => {
    const params = [0, 0.2, 0.4, 0.6, 0.8, 1];
    const out = trackRoot((p, z) => csub(cmul(z, z), { re: 1, im: p }), params, complex(1));
    params.forEach((p, i) => {
      const expected = csqrt({ re: 1, im: p });
      expect(cabs(csub(out[i], expected))).toBeLessThan(1e-10);
    });
    expect(out[5].im).toBeGreaterThan(0);
  });

  it('pre-fills with NaN, breaks at the first failure, and does not retry', () => {
    const seen: number[] = [];
    const f = (p: number, z: Complex): Complex => {
      seen.push(p);
      if (p >= 2) return complex(1e3); // no zero: the secant stalls and throws
      return csub(cmul(z, z), complex(1 + p));
    };
    const out = trackRoot(f, [0, 1, 2, 3, 4], complex(1.2));

    expect(out).toHaveLength(5);
    expect(out[0].re).toBeCloseTo(1, 12);
    expect(out[1].re).toBeCloseTo(Math.SQRT2, 12);
    for (const i of [2, 3, 4]) {
      expect(out[i].re).toBeNaN();
      expect(out[i].im).toBeNaN();
      expect(out[i]).not.toBeNull();
      expect(out[i].re).not.toBe(0);
    }
    // The failure at p = 2 stops the sweep: 3 and 4 are never attempted.
    expect(seen).toContain(2);
    expect(seen).not.toContain(3);
    expect(seen).not.toContain(4);
  });

  it('seeds with the previous root, then with a linear extrapolation', () => {
    const firstGuess = new Map<number, Complex>();
    const f = (p: number, z: Complex): Complex => {
      if (!firstGuess.has(p)) firstGuess.set(p, z);
      return csub(z, complex(p)); // root is exactly p
    };
    const params = [1, 2, 4]; // unequal steps, so the predictor's slope matters
    const out = trackRoot(f, params, complex(0.5));

    expect(firstGuess.get(1)).toEqual({ re: 0.5, im: 0 }); // the caller's guess
    expect(firstGuess.get(2)?.re).toBeCloseTo(1, 12); // previous root, not 2
    // x1 + (x1 - x0)(p - p1)/(p1 - p0) = 2 + 1 * 2/1 = 4, the root itself.
    expect(firstGuess.get(4)?.re).toBeCloseTo(4, 12);
    expect(out.map(x => x.re)).toEqual([1, 2, 4]);
  });

  it('falls back to the previous root when two parameter values coincide', () => {
    const out = trackRoot((p, z) => csub(z, complex(p)), [1, 1, 3], complex(0.5));
    expect(out.map(x => x.re)).toEqual([1, 1, 3]);
    for (const x of out) expect(x.re).not.toBeNaN();
  });

  it('returns an empty array for an empty parameter list', () => {
    expect(trackRoot((_p, z) => z, [], complex(1))).toEqual([]);
  });
});

describe('real-axis scan', () => {
  it('finds every zero of sin that the grid resolves, in ascending order', () => {
    const roots = realRoots(Math.sin, 0.5, 10);
    expect(roots).toHaveLength(3);
    expect(roots[0]).toBeCloseTo(Math.PI, 12);
    expect(roots[1]).toBeCloseTo(2 * Math.PI, 12);
    expect(roots[2]).toBeCloseTo(3 * Math.PI, 12);
    expect(roots[0]).toBeLessThan(roots[1]);
    expect(roots[1]).toBeLessThan(roots[2]);
  });

  it('returns an empty array when there is no sign change', () => {
    expect(realRoots(x => x * x + 1, -5, 5)).toEqual([]);
    expect(realRoots(Math.exp, -5, 5)).toEqual([]);
  });

  it('returns an empty array when the only sign change is a pole', () => {
    expect(realRoots(x => 1 / (x - 2), 0, 3)).toEqual([]);
  });

  it('rejects a pole and keeps the zero', () => {
    // (x - 1)/(x - 2): a zero at 1 and a pole at 2, both strictly inside their
    // grid cells, both sign changes, only one of them a root.
    const roots = realRoots(x => (x - 1) / (x - 2), 0, 3);
    expect(roots).toHaveLength(1);
    expect(roots[0]).toBeCloseTo(1, 12);
  });

  it('rejects a pole sitting right next to the zero', () => {
    const roots = realRoots(x => (x - 1) / (x - 1.05), 0, 3);
    expect(roots).toHaveLength(1);
    expect(roots[0]).toBeCloseTo(1, 10);
    expect(roots.some(r => Math.abs(r - 1.05) < 1e-3)).toBe(false);
  });

  it('keeps the zero when loosening relTol would also admit the pole', () => {
    // The rejection is a judgement call with a knob: at relTol = 1 the pole
    // survives, which is exactly what the Python's 1e-6 is there to prevent.
    const permissive = realRoots(x => (x - 1) / (x - 2), 0, 3, { relTol: 1e30 });
    expect(permissive).toHaveLength(2);
    expect(permissive[1]).toBeCloseTo(2, 10);
  });

  it('returns a root that lands exactly on a grid sample, without Brent', () => {
    // linspace(0, 4, 5) = [0, 1, 2, 3, 4]; x - 2 vanishes at the sample itself.
    expect(realRoots(x => x - 2, 0, 4, { n: 5 })).toEqual([2]);
  });

  it('misses a root sitting exactly on the final grid sample', () => {
    // The scan only ever tests y[i] for an exact zero, never y[n-1], and
    // y[i] * y[i+1] < 0 is false when y[i+1] is 0. Faithful to the Python.
    expect(realRoots(x => x - 4, 0, 4, { n: 5 })).toEqual([]);
  });

  it('misses two roots closer together than the grid spacing', () => {
    // (b - a)/(n - 1) = 1.5e-3 here; the roots are 1e-4 apart, their sign
    // changes cancel inside one cell and the scan reports nothing. This is why
    // its output is never "all modes".
    expect(realRoots(x => (x - 1) * (x - 1.0001), 0, 3)).toEqual([]);
    const resolved = realRoots(x => (x - 1) * (x - 1.0001), 0, 3, { n: 200000 });
    expect(resolved).toHaveLength(2);
  });

  it('misses a root of even multiplicity, which never changes sign', () => {
    expect(realRoots(x => (x - 1) * (x - 1), 0, 3)).toEqual([]);
  });

  it('skips brackets where the function is not finite', () => {
    const f = (x: number) => (x < 1.5 ? Number.NaN : x - 2);
    const roots = realRoots(f, 0, 3);
    expect(roots).toHaveLength(1);
    expect(roots[0]).toBeCloseTo(2, 12);
  });

  it('degenerates safely', () => {
    expect(realRoots(x => x - 1, 0, 3, { n: 1 })).toEqual([]);
    expect(realRoots(x => x - 1, 0, 3, { n: 0 })).toEqual([]);
    expect(realRoots(x => x - 1, Number.NaN, 3)).toEqual([]);
  });

  it('is unchanged by a finer grid where the roots are already resolved', () => {
    const coarse = realRoots(Math.sin, 0.5, 10, { n: 500 });
    const fine = realRoots(Math.sin, 0.5, 10, { n: 8000 });
    expect(coarse).toHaveLength(fine.length);
    coarse.forEach((r, i) => expect(r).toBeCloseTo(fine[i], 11));
  });
});
