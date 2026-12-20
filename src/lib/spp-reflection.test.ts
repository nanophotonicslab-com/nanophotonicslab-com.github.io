import { describe, it, expect } from 'vitest';
import {
  type Complex, cabs, cadd, ccos, cdiv, cmul, cneg, cscale, csin, csqrt, csub,
} from './complex';
import { epsilonDrude, HBARC_EV_NM, type DrudeLayer } from './surface-plasmon';
import {
  type SheetLike,
  interfaceHy, k0PerNm, kz, lossFunction, rP, rPUniaxial, rS, rSlab, rpArrays, rpMap, rpRow, rpStack, tP, tS,
} from './spp-reflection';

/* ---------------------------------------------------------------- helpers */

const C = (re: number, im = 0): Complex => ({ re, im });
const ONE = C(1);
const dist = (a: Complex, b: Complex): number => cabs(csub(a, b));
const cexpI = (z: Complex): Complex => {
  const m = Math.exp(-z.im);
  return C(m * Math.cos(z.re), m * Math.sin(z.re));
};

/** Deterministic pseudo-random numbers in (-1, 1): the tests must not flake. */
function lcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x80000000 - 1;
  };
}

/* --------------------------------------------- fixtures, with provenance */

// Drude silver of the SP_propagation sources, scripts/spp/drude.py METALS["Ag"].
const AG: DrudeLayer = { epsInf: 4.008, wpEv: 9.171, gammaEv: 0.0214 };
const AG_LOSSLESS: DrudeLayer = { ...AG, gammaEv: 0 };
const VAC = C(1);
// Encapsulant of make_reflection_figures.py (EPS_ENC, n = 1.5). This is the
// value reflection_checks.txt was produced with; multilayer_modes_2eV.csv uses a
// different dielectric for a similar geometry and must not be mixed in here.
const ENC = C(2.25);
const E = 2.0;
const K = k0PerNm(E);
const EPS_AG = epsilonDrude(AG, E);
// Probe wavevectors of make_reflection_figures.py checks(): three propagating
// in vacuum, two evanescent.
const QS = [0.3, 0.9, 1.02, 1.5, 3.0].map(x => x * K);
// Wider probe set, after tests/test_spp.py (Q_ALL), with one change: the Python
// probes 1.5 k, which is EXACTLY grazing inside the n = 1.5 encapsulant
// (k_z = 0 there, up to rounding). At k_z = 0 the amplitudes of an interface
// between two identical media are 0/0, so every identity is only as good as
// sqrt(rounding) at that one point. It is probed on purpose in its own test
// below and kept out of the others.
const Q_EVAN = [1.05, 1.6, 2.5, 4.0, 8.0].map(x => x * K);
const Q_ALL = [0.2, 0.7, 0.99].map(x => x * K).concat(Q_EVAN);

/**
 * Local graphene sheet parameter s = Z0 sigma = pi alpha sigma / sigma0, a
 * test-local port of scripts/spp/materials2d.py graphene_s (intraband Drude
 * plus the broadened T = 0 interband term). Only a source of realistic complex
 * sheet values: it is not part of the library under test.
 */
function grapheneS(energyEv: number, fermiEv: number, gammaEv = 0.0165): Complex {
  const alpha = 1 / 137.035999084;
  // (4 EF / pi) * i / (E + i gamma)
  const intra = cscale(cdiv(C(0, 1), C(energyEv, gammaEv)), (4 * fermiEv) / Math.PI);
  const g = Math.max(gammaEv, 1e-6);
  const inter = C(
    0.5 + Math.atan((energyEv - 2 * fermiEv) / g) / Math.PI,
    -Math.log((energyEv + 2 * fermiEv) ** 2 / ((energyEv - 2 * fermiEv) ** 2 + g * g)) / (2 * Math.PI),
  );
  return cscale(cadd(intra, inter), Math.PI * alpha);
}

/** hBN permittivity, test-local port of materials2d.py hbn_eps (book Eq. 4.108, Table 4.1). */
const EV_PER_CM1 = 1.239841984e-4;
function hbnEps(energyEv: number, component: 'z' | 'perp'): Complex {
  const [epsInf, wTo, wLo, gamma] = component === 'z' ? [2.95, 780, 830, 4] : [4.87, 1370, 1610, 5];
  const w = energyEv / EV_PER_CM1;
  return cadd(C(epsInf), cdiv(C(epsInf * (wLo * wLo - wTo * wTo)), C(wTo * wTo - w * w, -w * gamma)));
}

/**
 * Independent reference: r_p by the characteristic (transfer) matrix. It shares
 * no code path with the recurrence under test beyond complex arithmetic.
 *
 * With z pointing down from the top medium, each medium carries
 * H = a e^{i kz z} + b e^{-i kz z} and W = H'/eps = i p (a e^{i kz z} - b e^{-i kz z}),
 * p = kz/eps. W is continuous at an interface; H jumps across a sheet by
 * H_below = H_above + i (s/k) W. Start from a purely transmitted wave below the
 * last interface, walk up, and read r off the top medium.
 */
function rpTransferMatrix(energyEv: number, q: number, eps: Complex[], dNm: number[], sheets: SheetLike[] = []): Complex {
  const k = k0PerNm(energyEv);
  const n = eps.length;
  const kzs = eps.map(e => kz(energyEv, e, q));
  const p = kzs.map((value, j) => cdiv(value, eps[j]));
  const sheetOverK = (i: number): Complex => {
    const s = sheets[i];
    const value = s === null || s === undefined ? C(0) : typeof s === 'number' ? C(s) : s;
    return cscale(value, 1 / k);
  };
  let h = C(1);
  let w = cmul(C(0, 1), p[n - 1]);
  for (let i = n - 2; i >= 0; i--) {
    // across interface i, from below to above: H_above = H_below - i (s/k) W
    h = csub(h, cmul(cmul(C(0, 1), sheetOverK(i)), w));
    if (i === 0) break;
    // up through layer i, from its bottom face to its top face
    const phi = cscale(kzs[i], dNm[i - 1]);
    const cosPhi = ccos(phi);
    const sinPhi = csin(phi);
    const hTop = csub(cmul(cosPhi, h), cmul(cdiv(sinPhi, p[i]), w));
    const wTop = cadd(cmul(cmul(p[i], sinPhi), h), cmul(cosPhi, w));
    h = hTop;
    w = wTop;
  }
  // top medium: H = A (1 + r), W = i p0 A (1 - r)
  const ip0h = cmul(cmul(C(0, 1), p[0]), h);
  return cdiv(csub(ip0h, w), cadd(ip0h, w));
}

/* ------------------------------------------------------ branch of k_z */

describe('kz: the Im k_z >= 0 branch', () => {
  it('squares to eps mu k^2 - q^2 and never has a negative imaginary part', () => {
    const rnd = lcg(7);
    for (let i = 0; i < 200; i++) {
      const eps = C(6 * rnd(), 6 * rnd());
      const q = C(0.05 * rnd(), 0.05 * rnd());
      const mu = 1 + 0.5 * rnd();
      const value = kz(E, eps, q, mu);
      const target = csub(cscale(eps, mu * K * K), cmul(q, q));
      expect(value.im).toBeGreaterThanOrEqual(0);
      expect(dist(cmul(value, value), target)).toBeLessThan(1e-13 * cabs(target));
    }
  });

  it('is NOT the principal root: a decaying bound mode has kz^2 below the real axis', () => {
    // Evanescent in vacuum with Im q > 0 (a mode that decays as it propagates):
    // k^2 - q^2 has negative imaginary part, the principal root then has
    // Im < 0 (a field growing away from the interface), and kz must flip it.
    const q = C(1.4 * K, 0.01 * K);
    const principal = csqrt(csub(C(K * K), cmul(q, q)));
    expect(principal.im).toBeLessThan(0);
    const value = kz(E, VAC, q);
    expect(value.im).toBeGreaterThan(0);
    expect(dist(value, cneg(principal))).toBe(0);
  });

  it('is a positive real number for a lossless propagating wave and i kappa for an evanescent one', () => {
    const propagating = kz(E, VAC, 0.5 * K);
    expect(propagating.im).toBe(0);
    expect(propagating.re).toBeCloseTo(K * Math.sqrt(1 - 0.25), 15);
    const evanescent = kz(E, VAC, 2 * K);
    expect(evanescent.re).toBe(0);
    expect(evanescent.im).toBeCloseTo(K * Math.sqrt(3), 15);
  });
});

/* --------------------------------------- single-interface identities */

describe('interfaceHy: identities for arbitrary complex arguments', () => {
  it('without a sheet: r_ba = -r_ab and t_ab t_ba = 1 - r_ab^2', () => {
    const rnd = lcg(11);
    for (let i = 0; i < 200; i++) {
      const pa = C(3 * rnd(), 3 * rnd());
      const pb = C(3 * rnd(), 3 * rnd());
      const { rAb, rBa, tAb, tBa } = interfaceHy(pa, pb);
      const scale = Math.max(1, cabs(rAb) ** 2);
      expect(dist(rBa, cneg(rAb))).toBeLessThan(1e-13 * scale);
      expect(dist(cmul(tAb, tBa), csub(ONE, cmul(rAb, rAb)))).toBeLessThan(1e-12 * scale);
    }
  });

  it('with a sheet: the H_y jump identities replace them', () => {
    const rnd = lcg(13);
    for (let i = 0; i < 200; i++) {
      const pa = C(3 * rnd(), 3 * rnd());
      const pb = C(3 * rnd(), 3 * rnd());
      const sk = C(2 * rnd(), 2 * rnd());
      const { rAb, rBa, tAb, tBa } = interfaceHy(pa, pb, sk);
      const scale = Math.max(1, cabs(rAb), cabs(rBa), cabs(tAb), cabs(tBa)) ** 2;
      const sum = cadd(rAb, rBa);
      // tangential E is continuous: t_ab = 1 - r_ba, t_ba = 1 - r_ab
      expect(dist(tAb, csub(ONE, rBa))).toBeLessThan(1e-12 * scale);
      expect(dist(tBa, csub(ONE, rAb))).toBeLessThan(1e-12 * scale);
      // the sheet current makes H_y jump: t_ab - (1 + r_ab) = -(s/k) p_b t_ab
      expect(dist(csub(tAb, cadd(ONE, rAb)), cneg(cmul(cmul(sk, pb), tAb)))).toBeLessThan(1e-12 * scale);
      // hence r_ab + r_ba = (s/k) p_b t_ab = (s/k) p_a t_ba
      expect(dist(sum, cmul(cmul(sk, pb), tAb))).toBeLessThan(1e-12 * scale);
      expect(dist(sum, cmul(cmul(sk, pa), tBa))).toBeLessThan(1e-12 * scale);
      // and the no-sheet t t = 1 - r^2 generalises to
      // t_ab t_ba - r_ab r_ba = 1 - (r_ab + r_ba)
      expect(dist(csub(cmul(tAb, tBa), cmul(rAb, rBa)), csub(ONE, sum))).toBeLessThan(1e-12 * scale);
    }
  });

  it('the sheet identities reduce to the plain ones at s = 0', () => {
    const pa = C(0.7, 0.1);
    const pb = C(-0.3, 2.0);
    const plain = interfaceHy(pa, pb);
    const zero = interfaceHy(pa, pb, C(0, 0));
    expect(zero).toEqual(plain);
  });
});

describe('fresnel amplitudes', () => {
  it('t_s = 1 + r_s (N.44), with and without a sheet', () => {
    const s = grapheneS(E, 0.4);
    for (const q of QS) {
      for (const sheet of [undefined, s]) {
        const r = rS(E, q, VAC, EPS_AG, { s: sheet });
        const t = tS(E, q, VAC, EPS_AG, { s: sheet });
        expect(dist(t, cadd(ONE, r))).toBeLessThan(1e-14);
      }
    }
  });

  it('the TE sheet term is k*s and the TM one is s/k', () => {
    // Normal incidence on a free-standing sheet in vacuum: kz1 = kz2 = k, so
    // r_s = -k s / (2k + k s) = -s/(2+s), and r_p = (k^2 s/k) / (2k + k^2 s/k) = s/(2+s).
    const s = C(0.3, 0.2);
    const expected = cdiv(s, cadd(C(2), s));
    expect(dist(rS(E, 0, VAC, VAC, { s }), cneg(expected))).toBeLessThan(1e-15);
    expect(dist(rP(E, 0, VAC, VAC, { s }), expected)).toBeLessThan(1e-15);
  });

  it('r_p without a sheet is the textbook (kz1 eps2 - kz2 eps1)/(kz1 eps2 + kz2 eps1)', () => {
    for (const q of QS) {
      const a = kz(E, VAC, q);
      const b = kz(E, EPS_AG, q);
      const expected = cdiv(csub(cmul(a, EPS_AG), b), cadd(cmul(a, EPS_AG), b));
      expect(dist(rP(E, q, VAC, EPS_AG), expected)).toBeLessThan(1e-14 * Math.max(1, cabs(expected)));
    }
  });

  it('t_p carries the PRINCIPAL root of eps1 mu2 / (mu1 eps2), not the Im >= 0 one', () => {
    // eps1/eps2 = 1/(2+i) lies below the real axis, so its principal root has
    // Im < 0 and the upper-half-plane root would be its negative.
    const eps2 = C(2, 1);
    const q = 0.4 * K;
    const a = kz(E, VAC, q);
    const b = kz(E, eps2, q);
    const bare = cdiv(cscale(cmul(a, eps2), 2), cadd(cmul(a, eps2), b));
    const factor = cdiv(tP(E, q, VAC, eps2), bare);
    expect(factor.re).toBeGreaterThan(0);
    expect(factor.im).toBeLessThan(0);
    expect(dist(cmul(factor, factor), cdiv(ONE, eps2))).toBeLessThan(1e-15);
  });
});

/* ----------------------------------------------------- missing sheets */

describe('a missing sheet is s = 0, never NaN', () => {
  const eps = [VAC, ENC, EPS_AG, ENC, VAC];
  const d = [10, 20, 10];

  it('null and undefined entries, a short array and no array all give the sheet-free result', () => {
    for (const q of Q_ALL) {
      const bare = rpArrays(E, q, eps, d);
      const variants: SheetLike[][] = [
        [null, null, null, null],
        [undefined, null, undefined, null],
        [0, null, 0.0, C(0, 0)],
        [null],
        [],
      ];
      for (const sheets of variants) {
        const value = rpArrays(E, q, eps, d, { sheets });
        expect(Number.isFinite(value.re) && Number.isFinite(value.im)).toBe(true);
        expect(value).toEqual(bare);
      }
    }
  });

  it('a null beside a real sheet leaves the real sheet in place', () => {
    const s = grapheneS(E, 0.3);
    for (const q of Q_ALL) {
      const mixed = rpArrays(E, q, eps, d, { sheets: [null, s, undefined, null] });
      const explicit = rpArrays(E, q, eps, d, { sheets: [0, s, 0, 0] });
      expect(Number.isFinite(mixed.re) && Number.isFinite(mixed.im)).toBe(true);
      expect(mixed).toEqual(explicit);
      expect(dist(mixed, rpArrays(E, q, eps, d))).toBeGreaterThan(1e-6);
    }
  });

  it('interfaceHy and the Fresnel amplitudes take null the same way', () => {
    expect(interfaceHy(C(0.7, 0.1), C(-0.3, 2), null)).toEqual(interfaceHy(C(0.7, 0.1), C(-0.3, 2), 0));
    expect(rP(E, QS[3], VAC, EPS_AG, { s: null })).toEqual(rP(E, QS[3], VAC, EPS_AG));
    expect(rS(E, QS[3], VAC, EPS_AG, { s: null })).toEqual(rS(E, QS[3], VAC, EPS_AG));
  });
});

/* ------------------------------------------------- shape of the stack */

describe('rpArrays argument checks', () => {
  it('rejects arrays that do not describe one stack', () => {
    expect(() => rpArrays(E, K, [VAC], [])).toThrow(RangeError);
    expect(() => rpArrays(E, K, [VAC, ENC, VAC], [])).toThrow(RangeError);
    expect(() => rpArrays(E, K, [VAC, VAC], [5])).toThrow(RangeError);
    expect(() => rpArrays(E, K, [VAC, ENC, VAC], [5], { epsZ: [VAC, ENC] })).toThrow(RangeError);
    expect(() => rpArrays(E, K, [VAC, VAC], [], { sheets: [0, 0] })).toThrow(RangeError);
  });
});

/* -------------------------------------------- reductions of the recurrence */

describe('recurrence: reductions that need no reference data', () => {
  it('two media: it is the single-interface r_p', () => {
    for (const q of Q_ALL) {
      expect(dist(rpArrays(E, q, [VAC, EPS_AG], []), rP(E, q, VAC, EPS_AG))).toBeLessThan(1e-13);
    }
  });

  it('Airy collapse: three media reduce to the closed two-interface form', () => {
    // r = (r01 + r12 P) / (1 + r01 r12 P), P = exp(2 i kz1 d), for an
    // asymmetric slab, so r12 is not -r01 and rSlab cannot stand in for it.
    const eps = [VAC, EPS_AG, ENC];
    for (const d of [3, 30, 150]) {
      for (const q of Q_ALL) {
        const r01 = rP(E, q, eps[0], eps[1]);
        const r12 = rP(E, q, eps[1], eps[2]);
        const phase = cexpI(cscale(kz(E, eps[1], q), 2 * d));
        const closed = cdiv(cadd(r01, cmul(r12, phase)), cadd(ONE, cmul(cmul(r01, r12), phase)));
        expect(dist(rpArrays(E, q, eps, [d]), closed)).toBeLessThan(1e-12 * Math.max(1, cabs(closed)));
      }
    }
  });

  it('Airy collapse with sheets on both faces: the general three-medium closed form', () => {
    const s0 = grapheneS(E, 0.4);
    const s1 = grapheneS(E, 0.25);
    const eps = [VAC, ENC, EPS_AG];
    const d = 12;
    for (const q of Q_ALL) {
      const p = eps.map(e => cdiv(kz(E, e, q), e));
      const top = interfaceHy(p[0], p[1], cscale(s0, 1 / K));
      const bottom = interfaceHy(p[1], p[2], cscale(s1, 1 / K));
      const phase = cexpI(cscale(kz(E, eps[1], q), 2 * d));
      const closed = cadd(top.rAb, cdiv(
        cmul(cmul(cmul(top.tAb, top.tBa), bottom.rAb), phase),
        csub(ONE, cmul(cmul(top.rBa, bottom.rAb), phase)),
      ));
      const value = rpArrays(E, q, eps, [d], { sheets: [s0, s1] });
      expect(dist(value, closed)).toBeLessThan(1e-12 * Math.max(1, cabs(closed)));
    }
  });

  it('seven media of vacuum reflect nothing', () => {
    const eps = Array.from({ length: 7 }, () => VAC);
    const d = [17, 17, 17, 17, 17];
    for (const q of Q_ALL) expect(cabs(rpArrays(E, q, eps, d))).toBeLessThan(1e-14);
  });

  it('seven media of the same dielectric reflect nothing', () => {
    const eps = Array.from({ length: 7 }, () => ENC);
    const d = [9, 9, 9, 9, 9];
    for (const q of Q_ALL) expect(cabs(rpArrays(E, q, eps, d))).toBeLessThan(1e-14);
  });

  it('seven media of the same LOSSY metal reflect nothing either', () => {
    const eps = Array.from({ length: 7 }, () => EPS_AG);
    const d = [5, 40, 3, 22, 11];
    for (const q of Q_ALL) expect(cabs(rpArrays(E, q, eps, d))).toBeLessThan(1e-14);
  });

  it('layers equal to the bottom medium: the single interface', () => {
    const eps = [VAC, EPS_AG, EPS_AG, EPS_AG, EPS_AG, EPS_AG, EPS_AG];
    const d = [25, 25, 25, 25, 25];
    for (const q of Q_ALL) {
      const expected = rP(E, q, VAC, EPS_AG);
      expect(dist(rpArrays(E, q, eps, d), expected)).toBeLessThan(1e-12 * Math.max(1, cabs(expected)));
    }
  });

  it('layers equal to the top medium: the single interface, moved down by their total thickness', () => {
    const eps = [VAC, VAC, VAC, VAC, VAC, VAC, EPS_AG];
    const d = [25, 25, 25, 25, 25];
    for (const q of Q_ALL) {
      const expected = cmul(rP(E, q, VAC, EPS_AG), cexpI(cscale(kz(E, VAC, q), 2 * 125)));
      expect(dist(rpArrays(E, q, eps, d), expected)).toBeLessThan(1e-12 * Math.max(1, cabs(expected)));
    }
  });

  it('splitting any layer into two sublayers of the same material changes nothing', () => {
    const eps = [VAC, ENC, EPS_AG, ENC, VAC];
    const d = [10, 20, 15];
    for (let layer = 0; layer < d.length; layer++) {
      for (const fraction of [0.1, 0.5, 0.83]) {
        const splitEps = eps.slice(0, layer + 2).concat(eps.slice(layer + 1));
        const splitD = d.slice(0, layer).concat([d[layer] * fraction, d[layer] * (1 - fraction)], d.slice(layer + 1));
        expect(splitEps).toHaveLength(eps.length + 1);
        for (const q of Q_ALL) {
          const whole = rpArrays(E, q, eps, d);
          expect(dist(rpArrays(E, q, splitEps, splitD), whole)).toBeLessThan(1e-12 * Math.max(1, cabs(whole)));
        }
      }
    }
  });

  it('grazing inside a layer (k_z = 0) is a removable 0/0: splitting holds on either side of it', () => {
    // q = n k in the encapsulant. Exactly there the split interface enc|enc has
    // p_a = p_b = 0. A part in a million away the identity is back.
    const eps = [VAC, ENC, EPS_AG, ENC, VAC];
    const d = [10, 20, 15];
    for (const offset of [-1e-6, 1e-6]) {
      const q = 1.5 * K * (1 + offset);
      const whole = rpArrays(E, q, eps, d);
      const split = rpArrays(E, q, [VAC, ENC, ENC, EPS_AG, ENC, VAC], [1, 9, 20, 15]);
      expect(dist(split, whole)).toBeLessThan(1e-9 * cabs(whole));
    }
  });

  it('splitting every layer at once, with a graphene sheet kept on its interface', () => {
    const s = grapheneS(E, 0.3);
    const eps = [VAC, ENC, EPS_AG, ENC, VAC];
    const d = [10, 20, 15];
    const sheets: SheetLike[] = [null, s, null, null];
    const splitEps = [VAC, ENC, ENC, EPS_AG, EPS_AG, ENC, ENC, VAC];
    const splitD = [4, 6, 7, 13, 5, 10];
    // interface 1 (enc|Ag) of the original is interface 2 of the split stack
    const splitSheets: SheetLike[] = [null, null, s];
    for (const q of Q_ALL) {
      const whole = rpArrays(E, q, eps, d, { sheets });
      const split = rpArrays(E, q, splitEps, splitD, { sheets: splitSheets });
      expect(dist(split, whole)).toBeLessThan(1e-12 * Math.max(1, cabs(whole)));
    }
  });

  it('a uniaxial layer with equal components is the isotropic one', () => {
    for (const q of Q_ALL) {
      const isotropic = rpArrays(E, q, [VAC, ENC, VAC], [40]);
      const uniaxial = rpArrays(E, q, [VAC, ENC, VAC], [40], { epsZ: [VAC, ENC, VAC] });
      expect(dist(uniaxial, isotropic)).toBeLessThan(1e-14);
    }
  });

  it('a symmetric stack reflects the same from both sides', () => {
    const eps = [VAC, ENC, EPS_AG, ENC, EPS_AG, ENC, VAC];
    const d = [10, 20, 15, 20, 10];
    for (const q of Q_ALL) {
      const forward = rpArrays(E, q, eps, d);
      const backward = rpArrays(E, q, eps.slice().reverse(), d.slice().reverse());
      expect(dist(forward, backward)).toBeLessThan(1e-12 * Math.max(1, cabs(forward)));
    }
  });

  it('a graphene sheet in vacuum, seen through a vacuum layer, is Eq. 4.37 with a phase', () => {
    const energy = 0.2;
    const k = k0PerNm(energy);
    const s = grapheneS(energy, 0.4);
    for (const x of [2, 20, 80]) {
      const q = x * k;
      const sheetOnly = rP(energy, q, VAC, VAC, { s });
      const expected = cmul(sheetOnly, cexpI(cscale(kz(energy, VAC, q), 60)));
      const value = rpArrays(energy, q, [VAC, VAC, VAC], [30], { sheets: [null, s] });
      expect(dist(value, expected)).toBeLessThan(1e-10 * cabs(expected));
      // Eq. 4.37: r = 1 / (1 - 2 i k / (s kappa)), kappa = sqrt(q^2 - k^2)
      const kappa = Math.sqrt(q * q - k * k);
      const eq437 = cdiv(ONE, csub(ONE, cdiv(C(0, 2 * k), cscale(s, kappa))));
      expect(dist(sheetOnly, eq437)).toBeLessThan(1e-12 * cabs(eq437));
    }
  });
});

/* ------------------------------------------------- physics of r_p */

describe('physics of r_p', () => {
  const d = [10, 20, 15, 20, 10];

  it('a lossless stack has a real r_p for evanescent incidence', () => {
    const metal = epsilonDrude(AG_LOSSLESS, E);
    const eps = [VAC, ENC, metal, ENC, metal, ENC, VAC];
    const values = Q_EVAN.map(q => rpArrays(E, q, eps, d));
    const largest = Math.max(...values.map(cabs));
    for (const value of values) expect(Math.abs(value.im)).toBeLessThan(1e-9 * largest);
  });

  it('a lossy stack is passive: Im r_p >= 0 beyond the light line, |r_p| <= 1 inside it', () => {
    const eps = [VAC, ENC, EPS_AG, ENC, EPS_AG, ENC, VAC];
    for (let i = 0; i < 400; i++) {
      const q = (1.001 + (12 - 1.001) * i / 399) * K;
      expect(lossFunction(rpArrays(E, q, eps, d))).toBeGreaterThanOrEqual(-1e-12);
    }
    for (let i = 0; i < 50; i++) {
      const q = (0.01 + 0.98 * i / 49) * K;
      expect(cabs(rpArrays(E, q, eps, d))).toBeLessThanOrEqual(1 + 1e-12);
    }
  });
});

/* -------------------------------- the committed artifact, line by line */

// SP_propagation/figures/reflection_checks.txt, written by
// scripts/make_reflection_figures.py checks(). Each test below rebuilds one
// recorded comparison. The artifact's agreement figures are near machine
// precision; the bounds asserted here are this port's own, set a few orders
// looser so that a different libm cannot trip them, and far below anything a
// wrong sign, branch or phase would produce (those errors are of order 1).
describe('reflection_checks.txt', () => {
  it('fixture check: the graphene sheet of the second line is the one the artifact prints', () => {
    // "recurrence vs N.54 (air/Ag, s = 0.0229-0.000345j)" is graphene_s(2 eV, E_F = 0.4 eV).
    const s = grapheneS(E, 0.4);
    expect(s.re.toPrecision(3)).toBe('0.0229');
    expect(s.im.toPrecision(3)).toBe('-0.000345');
  });

  it('recurrence vs N.54, air/Ag, without a sheet and with the graphene sheet', () => {
    for (const s of [C(0), grapheneS(E, 0.4)]) {
      const worst = Math.max(...QS.map(q => dist(
        rpArrays(E, q, [VAC, EPS_AG], [], { sheets: [s] }),
        rP(E, q, VAC, EPS_AG, { s }),
      )));
      expect(worst).toBeLessThan(1e-13);
    }
  });

  it('recurrence vs Eq. 4.123, air / Ag 30 nm / air', () => {
    const worst = Math.max(...QS.map(q => dist(
      rpArrays(E, q, [VAC, EPS_AG, VAC], [30]),
      rSlab(rP(E, q, VAC, EPS_AG), kz(E, EPS_AG, q), 30),
    )));
    expect(worst).toBeLessThan(1e-13);
  });

  it('recurrence vs Eqs. 4.122 + 4.123, uniaxial hBN 50 nm at 1500 cm^-1', () => {
    const energy = 1500 * EV_PER_CM1;
    const epsPerp = hbnEps(energy, 'perp');
    const epsZ = hbnEps(energy, 'z');
    // 1500 cm^-1 lies in the upper reststrahlen band: in-plane negative, out-of-plane positive.
    expect(epsPerp.re).toBeLessThan(0);
    expect(epsZ.re).toBeGreaterThan(0);
    const worst = Math.max(...[5e-3, 0.05, 0.2].map(q => {
      const { r, kappaE } = rPUniaxial(energy, q, epsPerp, epsZ);
      const recurrence = rpArrays(energy, q, [VAC, epsPerp, VAC], [50], { epsZ: [VAC, epsZ, VAC] });
      return dist(recurrence, rSlab(r, kappaE, 50));
    }));
    expect(worst).toBeLessThan(1e-13);
  });

  it('recurrence vs transfer matrix, 7 media with 2 graphene sheets', () => {
    const s = grapheneS(E, 0.3);
    const eps = [VAC, ENC, EPS_AG, ENC, EPS_AG, ENC, VAC];
    const d = [10, 20, 15, 20, 10];
    const sheets: SheetLike[] = [null, s, null, null, s, null];
    const relative = QS.map(q => {
      const recurrence = rpArrays(E, q, eps, d, { sheets });
      return dist(recurrence, rpTransferMatrix(E, q, eps, d, sheets)) / cabs(recurrence);
    });
    // The artifact records an agreement here several orders worse than on its
    // other lines. One probe is responsible: 1.5 k is exactly grazing inside
    // the n = 1.5 encapsulant (k_z = 0 up to rounding), where both formalisms
    // divide by it. Every other probe agrees to rounding.
    const grazing = 3;
    expect(QS[grazing]).toBe(1.5 * K);
    relative.forEach((value, index) => expect(value).toBeLessThan(index === grazing ? 1e-7 : 1e-12));
  });

  it('recurrence vs transfer matrix on random 7-media stacks with random sheets', () => {
    const palette = [ENC, VAC, C(4), EPS_AG, epsilonDrude({ epsInf: 9.453, wpEv: 9.044, gammaEv: 0.0721 }, E)];
    for (let seed = 0; seed < 8; seed++) {
      const rnd = lcg(100 + seed);
      const pick = <T,>(items: T[]): T => items[Math.min(items.length - 1, Math.floor((rnd() + 1) / 2 * items.length))];
      const eps = [VAC, ...Array.from({ length: 5 }, () => pick(palette)), pick([VAC, ENC])];
      const d = Array.from({ length: 5 }, () => 3 + 57 * (rnd() + 1) / 2);
      const sheets: SheetLike[] = Array.from({ length: 6 }, () => (rnd() < -0.4 ? grapheneS(E, 0.3) : null));
      for (const x of [0.5, 1.3, 3.0, 7.0]) {
        const recurrence = rpArrays(E, x * K, eps, d, { sheets });
        const reference = rpTransferMatrix(E, x * K, eps, d, sheets);
        expect(dist(recurrence, reference)).toBeLessThan(1e-7 * cabs(recurrence) + 1e-12);
      }
    }
  });

  // The nine modes the artifact lists at 2 eV, q in 1/um as printed (four
  // decimals). SPP_theory.md's prose speaks of eleven; the artifact has nine,
  // and the artifact is what is asserted.
  const FILMS: Record<string, { eps: Complex[]; d: number[]; modesPerUm: [number, number][] }> = {
    '1 film': {
      eps: [VAC, ENC, EPS_AG, ENC, VAC],
      d: [10, 20, 10],
      modesPerUm: [[10.2650, 0.0002], [12.6875, 0.0596]],
    },
    '2 films': {
      eps: [VAC, ENC, EPS_AG, ENC, EPS_AG, ENC, VAC],
      d: [10, 20, 15, 20, 10],
      modesPerUm: [[10.4665, 0.0019], [11.1424, 0.0209], [39.8963, 0.2376]],
    },
    '3 films': {
      eps: [VAC, EPS_AG, ENC, EPS_AG, ENC, EPS_AG, VAC],
      d: [20, 15, 20, 15, 20],
      modesPerUm: [[10.4182, 0.0030], [10.5971, 0.0091], [33.3915, 0.1616], [44.0076, 0.2676]],
    },
  };

  it('lists nine modes', () => {
    expect(Object.values(FILMS).reduce((count, film) => count + film.modesPerUm.length, 0)).toBe(9);
  });

  for (const [name, film] of Object.entries(FILMS)) {
    film.modesPerUm.forEach(([re, im]) => {
      it(`${name}: r_p has a pole at q = ${re.toFixed(4)}+${im.toFixed(4)}i 1/um`, () => {
        // The artifact prints q to four decimals, so the printed value sits
        // within half a unit of the last place of the pole, not on it. Polish
        // it with a secant iteration on 1/r_p (analytic, simple zero) and
        // require that the pole found (a) is a pole and (b) prints as recorded.
        const inverse = (q: Complex): Complex => cdiv(ONE, rpArrays(E, q, film.eps, film.d));
        let previous = C(re * 1e-3, im * 1e-3);
        let current = C(previous.re * (1 + 1e-7), previous.im + 1e-9);
        let fPrevious = inverse(previous);
        let fCurrent = inverse(current);
        const atPrinted = cabs(fPrevious);
        for (let iteration = 0; iteration < 40; iteration++) {
          const slope = csub(fCurrent, fPrevious);
          if (cabs(slope) === 0) break;
          const step = cmul(fCurrent, cdiv(csub(current, previous), slope));
          previous = current;
          fPrevious = fCurrent;
          current = csub(current, step);
          fCurrent = inverse(current);
          // converged to the rounding of q itself
          if (cabs(step) < 4 * Number.EPSILON * cabs(current)) break;
        }
        expect(cabs(fCurrent)).toBeLessThan(1e-12);
        expect((current.re * 1e3).toFixed(4)).toBe(re.toFixed(4));
        expect((current.im * 1e3).toFixed(4)).toBe(im.toFixed(4));
        // bound: the field decays into both outer media (vacuum), Re kappa > 0
        // with kappa = -i kz
        expect(kz(E, VAC, current).im).toBeGreaterThan(0);
        // and the printed value was already next to the pole
        expect(atPrinted).toBeLessThan(1e-2);
        expect(current.re).toBeGreaterThan(K);
      });
    });
  }
});

/* ------------------------------------------------------ stack wrappers */

describe('rpStack and rpMap', () => {
  const stack = {
    thicknesses: [10, 20, 10],
    eps: (energyEv: number) => [VAC, ENC, epsilonDrude(AG, energyEv), ENC, VAC],
    sheetAt: (i: number, energyEv: number) => (i === 1 ? grapheneS(energyEv, 0.3) : null),
  };

  it('rpStack evaluates the stack at the energy and defers to rpArrays', () => {
    for (const q of QS) {
      const expected = rpArrays(E, q, stack.eps(E), stack.thicknesses, { sheets: [null, grapheneS(E, 0.3), null, null] });
      expect(rpStack(stack, E, q)).toEqual(expected);
    }
  });

  it('rpMap has one row per energy and one column per wavevector', () => {
    const energies = [1.0, 2.0, 3.0];
    const map = rpMap(stack, energies, QS);
    expect(map).toHaveLength(energies.length);
    energies.forEach((energyEv, row) => {
      expect(map[row]).toHaveLength(QS.length);
      QS.forEach((q, column) => expect(map[row][column]).toEqual(rpStack(stack, energyEv, q)));
    });
  });

  it('rpRow agrees with rpArrays: random stacks, sheets, uniaxial layers, complex q', () => {
    const palette = [ENC, VAC, C(4), EPS_AG, C(-3, 0.4), C(1.7, 0.05)];
    for (let seed = 0; seed < 12; seed++) {
      const rnd = lcg(900 + seed);
      const unit = () => (rnd() + 1) / 2;
      const pick = <T,>(items: T[]): T => items[Math.min(items.length - 1, Math.floor(unit() * items.length))];
      const n = 2 + Math.floor(unit() * 6);
      const eps = Array.from({ length: n }, () => pick(palette));
      const d = Array.from({ length: n - 2 }, () => 2 + 60 * unit());
      const sheets: SheetLike[] = Array.from({ length: n - 1 }, () => (unit() < 0.3 ? grapheneS(E, 0.3) : unit() < 0.5 ? null : undefined));
      const epsZ = seed % 3 === 0 ? eps.map(e => C(e.re * (1 + 0.3 * unit()), e.im)) : undefined;
      const qIm = seed % 2 === 0 ? 0 : 0.02 * K * rnd();
      const qRe = Float64Array.from({ length: 9 }, (_, i) => (0.13 + 1.07 * i) * K);
      const outRe = new Float64Array(qRe.length);
      const outIm = new Float64Array(qRe.length);
      rpRow(E, qRe, qIm, eps, d, { sheets, epsZ }, outRe, outIm);
      qRe.forEach((q, i) => {
        const expected = rpArrays(E, C(q, qIm), eps, d, { sheets, epsZ });
        expect(dist(C(outRe[i], outIm[i]), expected)).toBeLessThan(1e-11 * Math.max(1, cabs(expected)));
      });
    }
  });

  it('rpRow rejects what rpArrays rejects, and outputs that are too short', () => {
    const out = new Float64Array(1);
    expect(() => rpRow(E, [K], 0, [VAC], [], {}, out, out)).toThrow(RangeError);
    expect(() => rpRow(E, [K], 0, [VAC, ENC, VAC], [], {}, out, out)).toThrow(RangeError);
    expect(() => rpRow(E, [K], 0, [VAC, VAC], [], { sheets: [0, 0] }, out, out)).toThrow(RangeError);
    expect(() => rpRow(E, [K, 2 * K], 0, [VAC, VAC], [], {}, out, out)).toThrow(RangeError);
  });

  it('k0PerNm is E / (hbar c)', () => {
    expect(k0PerNm(E)).toBe(E / HBARC_EV_NM);
  });
});
