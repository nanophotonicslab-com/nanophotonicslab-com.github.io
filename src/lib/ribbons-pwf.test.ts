import { expect, test } from 'vitest';
import rows from '../data/ribbons-pwf.json';
import { channels, csv } from './ribbons-pwf';

test('R3 grid and 10 nm reference', () => {
  expect(rows.map(s => [s.d_nm, s.energy_eV])).toEqual(
    [5, 10, 20, 40].flatMap(d => [0.1, 0.15, 0.2, 0.25, 0.3].map(e => [d, e])));
  expect(rows[7].cross_power).toBeCloseTo(0.2549564781204266, 14);
  expect(rows[7].tp.phase_rad).toBeCloseTo(-1.547722628528001, 14);
});

test.each(rows)('four-port balance at $d_nm nm and $energy_eV eV', s => {
  const { r, t, tp } = s;
  for (const k of channels) {
    const a = s[k];
    expect(a.power).toBeCloseTo(a.re ** 2 + a.im ** 2, 14);
    expect(a.phase_rad).toBeCloseTo(Math.atan2(a.im, a.re), 14);
  }
  expect(s.cross_power).toBeCloseTo(2 * tp.power, 14);
  expect(s.flux).toBeCloseTo(r.power + t.power + s.cross_power, 14);
  expect(s.flux).toBeCloseTo(1, 13);
  // Two distinct off-diagonal entries of S†S by symmetry.
  expect(r.re * t.re + r.im * t.im + tp.power).toBeCloseTo(0, 13);
  expect((r.re + t.re) * tp.re + (r.im + t.im) * tp.im).toBeCloseTo(0, 13);
});

test('fractional CSV preserves every transfer and phase', () => {
  const [header, ...lines] = csv(rows).trim().split('\r\n');
  expect(lines).toHaveLength(20);
  lines.forEach((line, i) => {
    const fields = line.split(',').map(Number);
    const get = (name: string) => fields[header.split(',').indexOf(name)];
    expect(get('cross_power')).toBe(rows[i].cross_power);
    for (const k of channels) expect(get(k + '_phase_rad')).toBe(rows[i][k].phase_rad);
  });
});
