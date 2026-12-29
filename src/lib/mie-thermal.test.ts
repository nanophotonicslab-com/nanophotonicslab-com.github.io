import { describe, expect, it } from 'vitest';
import { drudeNK } from './materials';
import { mieAt } from './mie';
import { electronLayer, outsideAmbientWater, readLayer, storeLayer } from './mie-thermal';

const defaults = { kappa: 100, g: 3, G: 105, metal: true };

describe('Mie thermal links', () => {
  it('leaves legacy links alone, including host conductivity', () => {
    const p = new URLSearchParams('tk=0.6&tl=342.4');
    expect(readLayer(p, 0, defaults)).toEqual(defaults);
    storeLayer(p, 0, defaults, defaults);
    expect(p.toString()).toBe('tk=0.6&tl=342.4');
  });
  it('keeps decimals, distinct g/G, zero coupling and layer order', () => {
    const p = new URLSearchParams();
    const layers = [{ ...defaults, kappa: 81.75, g: 0, G: 52.5 }, { ...defaults, g: 1.5, G: 141.5 }];
    layers.forEach((v, i) => storeLayer(p, i, defaults, v));
    const q = new URLSearchParams(p.toString());
    expect(layers.map((_, i) => readLayer(q, i, defaults))).toEqual(layers);
  });
  it('rejects invalid overrides individually and respects locked g', () => {
    for (const bad of ['', '-1', 'Infinity', '1e308', '3oops', 'NaN', '0x10', '1&t0g=2']) {
      const p = new URLSearchParams('t0kappa=0&t0G=42&t0g=' + bad);
      expect(readLayer(p, 0, defaults)).toEqual({ ...defaults, G: 42 });
    }
    expect(readLayer(new URLSearchParams('t0g=10&t0G=0'), 0, { ...defaults, metal: false, g: 0 }))
      .toEqual({ ...defaults, metal: false, g: 0 });
  });
});

describe('CW electron bath', () => {
  it.each([[342.4, 821.230, 0.418249], [274.4, 7350.381, 3.743518]])(
    'retains low-loss Drude at %f nm', (lambda, expected, rise) => {
      const [n, k] = drudeNK(lambda, { epsB: 1, wpEv: 9.17, gammaEv: 0.021 });
      expect(2 * n * k).toBeLessThan(0.2);
      expect(electronLayer(true, 3e16, 2 * n * k)).toBe(true);
      const { cabs } = mieAt(n, k, 1.33, 25, lambda);
      expect(cabs).toBeCloseTo(expected, 3);
      expect(cabs * 1e-18 * 1e9 / (3e16 * 4 * Math.PI * (25e-9) ** 3 / 3)).toBeCloseTo(rise, 6);
    });
  it('has no threshold at 0.2 and excludes ineligible or invalid layers', () => {
    for (const loss of [1e-6, 0.199, 0.2, 0.201, 2]) {
      expect(electronLayer(true, 3e16, loss)).toBe(true);
      expect(electronLayer(false, 3e16, loss)).toBe(false);
    }
    for (const bad of [0, -1, NaN, Infinity]) {
      expect(electronLayer(true, bad, 1)).toBe(false);
      expect(electronLayer(true, 1, bad)).toBe(false);
    }
  });
});

it('screens the water preset at ambient pressure, without inferring the medium from n alone', () => {
  expect(outsideAmbientWater(1.33, 0.6, 25, 99.99)).toBe(false);
  expect(outsideAmbientWater(1.33, 0.6, 25, 100)).toBe(true);
  expect(outsideAmbientWater(1.33, 0.6, 0, 20)).toBe(true);
  expect(outsideAmbientWater(1.33, 1, 25, 150)).toBe(false);
});
