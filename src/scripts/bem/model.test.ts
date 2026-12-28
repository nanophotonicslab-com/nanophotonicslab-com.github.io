import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  fieldFor, fileStem, geometryError, inputError, nearestIndex, peakIndex, polarizationLabel, sameSolve,
  spectrumCsv, spectrumFor, summarizeWarnings, toSolveParams, type Inputs, type SpectrumPoint,
} from './model';
import { WHEEL } from './wheel';
import { niceStep } from './spectrum-chart';

const rod: Inputs = {
  shape: 'rod', radius: 20, length: 80, subdivisions: 1, material: 'au', epsMedium: 1.77,
  wlMin: 500, wlMax: 800, points: 4,
};
const point = (wavelength: number, x: number, y: number, warnings: SpectrumPoint['warnings'] = []): SpectrumPoint => ({
  wavelength, extinction: [x, y], scattering: [x / 4, y / 2],
  field: [new Float64Array([3, 0]), new Float64Array([4, 2])], warnings,
});
const points = [point(500, 100, 40), point(600, 800, 20), point(700, 200, 10)];

describe('inputs of the BEM page', () => {
  it('accepts the limits and refuses what lies outside them', () => {
    expect(inputError(rod)).toBeNull();
    expect(inputError({ ...rod, wlMin: 300, wlMax: 1200, points: 101 })).toBeNull();
    expect(inputError({ ...rod, wlMin: 290 })).toMatch(/between 300 and 1200/);
    expect(inputError({ ...rod, wlMin: 800 })).toMatch(/shorter/);
    expect(inputError({ ...rod, points: 1 })).toMatch(/whole number/);
    expect(inputError({ ...rod, points: 10.5 })).toMatch(/whole number/);
    expect(inputError({ ...rod, epsMedium: 0.5 })).toMatch(/permittivity/);
    expect(inputError({ ...rod, radius: NaN })).toMatch(/Radius/);
  });
  it('asks for a rod at least as long as it is thick, and ignores the length of a sphere', () => {
    expect(geometryError({ ...rod, length: 39 })).toMatch(/at least the diameter \(40 nm\)/);
    expect(geometryError({ ...rod, length: 40 })).toBeNull();
    expect(geometryError({ ...rod, shape: 'sphere', length: NaN })).toBeNull();
    expect(sameSolve({ ...rod, shape: 'sphere' }, { ...rod, shape: 'sphere', length: 300 })).toBe(true);
    expect(sameSolve(rod, { ...rod, length: 90 })).toBe(false);
  });
  it('hands the solver the aspect ratio and evenly spaced wavelengths', () => {
    expect(toSolveParams(rod)).toMatchObject({ aspectRatio: 2, wavelengths: [500, 600, 700, 800] });
  });
});

describe('polarizations', () => {
  it('names the axis of the rod, which is x', () => {
    expect(polarizationLabel('x', 'rod')).toContain('longitudinal');
    expect(polarizationLabel('y', 'rod')).toContain('transverse');
    expect(polarizationLabel('x', 'sphere')).toBe('x polarization');
  });
  it('averages cross-sections and takes the RMS of the fields', () => {
    const mean = spectrumFor(points, 'mean');
    expect(mean.extinction).toEqual([70, 410, 105]);
    expect(mean.scattering[0]).toBe(22.5);
    expect(mean.absorption[0]).toBe(47.5);
    const rms = fieldFor(points[0], 'mean');
    expect(rms[0]).toBeCloseTo(Math.sqrt(12.5), 12);
    expect(rms[1]).toBeCloseTo(Math.SQRT2, 12);
  });
  it('gives each polarization its own peak', () => {
    expect(peakIndex(spectrumFor(points, 'x').extinction)).toBe(1);
    expect(peakIndex(spectrumFor(points, 'y').extinction)).toBe(0);
    expect(peakIndex([])).toBe(-1);
  });
  it('snaps a click to a wavelength that was solved', () => {
    expect(nearestIndex([500, 600, 700], 640)).toBe(1);
    expect(nearestIndex([500, 600, 700], 9999)).toBe(2);
  });
});

describe('exports and warnings', () => {
  it('writes every polarization, the units and an interrupted sweep', () => {
    const lines = spectrumCsv(points, rod, 96, '0.1.3').trim().split('\n');
    const data = lines.filter(l => !l.startsWith('#'));
    expect(data[0]).toBe('wavelength_nm,C_ext_x,C_sca_x,C_abs_x,max_field_x,C_ext_y,C_sca_y,C_abs_y,max_field_y,C_ext_mean,C_sca_mean,C_abs_mean,max_field_mean');
    expect(data[1]).toBe('500,100,25,75,3,40,20,20,4,70,22.5,47.5,3.5355339');
    expect(data).toHaveLength(4);
    expect(lines).toContain('# Stopped after 3 of 4 wavelengths');
    expect(lines[1]).toBe('# Au nanorod, 80 × 40 nm; medium permittivity 1.77; 96 faces');
    expect(fileStem(rod, 'x')).toBe('bem-au-rod-80x40nm-x');
  });
  it('groups the warnings of the solver by kind', () => {
    const weak = [{ kind: 'WeakContrastWarning', text: 'long' }];
    expect(summarizeWarnings(points)).toEqual([]);
    expect(summarizeWarnings([point(320, 1, 1, weak), point(330, 1, 1, weak), point(340, 1, 1)]))
      .toEqual([expect.stringContaining('at 2 wavelengths between 320 and 330 nm')]);
  });
  it('spaces the ticks by 1, 2 or 5', () => {
    expect(niceStep(300, 5)).toBe(100);
    expect(niceStep(43000, 5)).toBe(10000);
    expect(niceStep(0.7, 5)).toBeCloseTo(0.2, 12);
  });
});

describe('the wheel the worker installs', () => {
  it('is the validated one, byte for byte', () => {
    const file = `public/wasm/${WHEEL}`;
    expect(existsSync(file)).toBe(true);
    expect(createHash('sha256').update(readFileSync(file)).digest('hex'))
      .toBe('dc722d13d8c786cd4262622c4c28bfbde587739904d998784854bce074dcb413');
  });
});
