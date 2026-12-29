import { describe, it, expect } from 'vitest';
import { compare51, compare101, OrderCheck } from './convergence';

const medium = { lossless: false, metalTM: false };
const flux = (R: number, T = 0.3) => ({ R, T });
describe('Li order check', () => {
  it('uses the larger of the R and T changes, and abstains on large shifts', () => {
    expect(compare51(flux(0), flux(.002), medium).status).toBe('consistent');
    expect(compare51(flux(0), flux(.005), medium).status).toBe('refine');
    expect(compare51(flux(0), flux(.001, .306), medium).status).toBe('unresolved');
  });

  it('checks metal TM again even for small changes and rejects false plateaus', () => {
    const metal = { ...medium, metalTM: true };
    const first = compare51(flux(.5), flux(.5018), metal);
    expect(first.status).toBe('refine');
    expect(compare101(first, flux(.5084), metal).status).toBe('unresolved');
    expect(compare101(first, flux(.5022), metal).status).toBe('consistent');
    expect(compare101(compare51(flux(.5), flux(.5), metal), flux(.5002), metal).status).toBe('consistent');
  });

  it('checks conservation only in lossless media and rejects invalid flux', () => {
    for (const f of [flux(-.01), flux(.71), flux(NaN), flux(.1, Infinity)]) {
      expect(compare51(f, f, medium).status).toBe('nonphysical');
    }
    const lossless = { ...medium, lossless: true };
    expect(compare51(flux(.4), flux(.4), lossless).status).toBe('nonphysical');
    expect(compare51(flux(.7), flux(.7), lossless).status).toBe('consistent');
  });

  it('refines selected wavelengths and preserves order and final flux', () => {
    const sweep = new OrderCheck([500, 530, 615, 700], medium);
    expect(sweep.consume([.1,.1,.1,.1],[.3,.3,.3,.3])).toEqual(sweep.grid);
    expect(sweep.consume([.104,.101,.12,.103],[.3,.3,.3,.3])).toEqual([500,700]);
    expect(sweep.consume([.105,.107],[.3,.3])).toBeNull();
    expect(sweep.checks.map(c=>c.order)).toEqual([101,51,51,101]);
    expect(sweep.checks.map(c=>c.R)).toEqual([.105,.101,.12,.107]);
    expect(sweep.checks.map(c=>c.status)).toEqual(['consistent','consistent','unresolved','unresolved']);
  });
});
