import { describe, expect, it } from 'vitest';
import ref from './calculators.fixture.json';
import {
  bandwidthTHz, broadened, divergence, gddFromStretch, hermiteH, laguerreL, onAxisPeak, peakPower,
  rayleighRange, sellmeierGVD, SHAPE_K, TBP,
} from './laser';
import { fromLam, toLambda } from './photon';
import { convert, MAGNITUDES, SYSTEMS, type Sys } from './units';

/** Relative agreement; toBeCloseTo is absolute and useless across these scales. */
const near = (got: number, want: number, rel: number) =>
  expect(Math.abs(got - want), `${got} vs ${want}`).toBeLessThanOrEqual(rel * Math.abs(want));

describe('Photon, against SciPy with CODATA 2018', () => {
  it.each(ref.photon)('converts $lam_nm nm to the other five quantities and back', want => {
    const got = fromLam(want.lam_nm * 1e-9);
    for (const key of Object.keys(want) as (keyof typeof want)[]) near(got[key], want[key], 1e-12);
    const fields = { lam: want.lam_nm, ev: want.E_eV, nu: want.nu_THz, om: want.omega_radFs, wn: want.wvnum_cm1, per: want.T_fs };
    for (const [field, value] of Object.entries(fields)) near(toLambda(field, value), want.lam_nm * 1e-9, 1e-12);
  });

  it('rejects values that are not a wavelength', () => {
    for (const v of [0, -1, NaN, Infinity]) expect(toLambda('lam', v)).toBeNaN();
  });
});

describe('Units, against SciPy with CODATA 2018', () => {
  const magnitudes = Object.keys(MAGNITUDES);

  it('has a reference for every quantity', () => {
    expect(Object.keys(ref.au).sort()).toEqual([...magnitudes].sort());
    expect(Object.keys(ref.esu).sort()).toEqual([...magnitudes].sort());
  });

  // 1e-9: the published uncertainties are below it, and the page shows eight digits
  it.each(magnitudes)('%s: atomic and Gaussian units in SI', m => {
    near(convert(1, m, 'au', 'si'), ref.au[m as keyof typeof ref.au], 1e-9);
    near(convert(1, m, 'esu', 'si'), ref.esu[m as keyof typeof ref.esu], 1e-9);
  });

  it('nano and femto are 1e-9 and 1e-15 of the SI unit, or of the gram for a mass', () => {
    for (const m of magnitudes) {
      const base = m === 'mass' ? 1e-3 : 1;
      near(convert(1, m, 'si_nano', 'si'), 1e-9 * base, 1e-12);
      near(convert(1, m, 'si_femto', 'si'), 1e-15 * base, 1e-12);
    }
  });

  it('round-trips between any two systems', () => {
    for (const m of magnitudes) for (const a of SYSTEMS) for (const b of SYSTEMS) {
      near(convert(convert(2.5, m, a, b as Sys), m, b as Sys, a), 2.5, 1e-12);
    }
  });
});

describe('Laser, against the Light Conversion Optics Toolbox (values recorded in commit b11b88a)', () => {
  it('10 nm at 800 nm: 94.203 fs transform-limited Gaussian', () => {
    near(TBP.gaussian / bandwidthTHz(800, 10) * 1e3, 94.203, 1e-4);
  });
  it('fused-silica GVD at 800 nm: 36.163 fs²/mm', () => near(sellmeierGVD('sio2', 800), 36.163, 1e-4));
  it('10 mm of it: 100 → 100.5 fs and 20 → 54 fs', () => {
    expect(broadened(100, 361.63)).toBeCloseTo(100.5, 1);
    expect(broadened(20, 361.63)).toBeCloseTo(54, 0);
  });
  it('Rayleigh range of a 10 µm waist at 800 nm: 0.393 mm', () => {
    expect(rayleighRange(0.8, 10, 1) / 1000).toBeCloseTo(0.393, 3);
  });
  it('2100 nm, 15 mm beam, M² 1.5, f = 1 m, 1 mJ, 100 fs: 3.562 J/cm² and 33.46 TW/cm²', () => {
    const w0_cm = divergence(2100e-9, 7.5e-3, 1.5) * 1 * 100;
    near(onAxisPeak(1e-3, w0_cm), 3.562, 1e-3);
    near(onAxisPeak(peakPower(1e-3, 100e-15), w0_cm), 33.46e12, 1e-3);
  });
});

describe('Laser, against SciPy, SymPy and closed forms', () => {
  it.each(ref.gvd)('GVD of $mat at $lam nm from the exact second derivative', r => {
    near(sellmeierGVD(r.mat, r.lam), r.fs2_per_mm, 1e-4);
  });
  it('an unknown material has no GVD', () => expect(sellmeierGVD('none', 800)).toBeNaN());
  it('pulse-shape factors', () => {
    near(TBP.gaussian, 2 * Math.LN2 / Math.PI, 1e-3);
    near(TBP.sech2, 4 * Math.log(1 + Math.SQRT2) ** 2 / Math.PI ** 2, 1e-3);
    near(SHAPE_K.gaussian, 2 * Math.sqrt(Math.LN2 / Math.PI), 1e-3);
    near(SHAPE_K.sech2, Math.log(1 + Math.SQRT2), 1e-3);
  });
  it('the stretch gives back the GDD that caused it', () => near(gddFromStretch(30, broadened(30, 850)), 850, 1e-12));
  it('divergence times Rayleigh range is the waist', () => near(divergence(0.8, 25, 1.3) * rayleighRange(0.8, 25, 1.3), 25, 1e-12));
  it.each(ref.laguerre)('L_%i^%i(%f)', (p, a, x, want) => near(laguerreL(p, a, x), want, 1e-12));
  it.each(ref.hermite)('H_%i(%f)', (n, x, want) => near(hermiteH(n, x), want, 1e-12));
});
