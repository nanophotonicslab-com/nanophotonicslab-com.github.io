import samples from '../data/ribbons-pwf.json';

export type Sample = typeof samples[number];
export const channels = ['r', 't', 'tp'] as const;

export function csv(rows: Sample[]) {
  // Avoid case-only differences between d and D in spreadsheet imports.
  const header = ['gap_nm', 'width_nm', 'energy_eV', 'EF_eV', 'modes', 'nodes', 'nx',
    'qmin', 'qmax', 'q0', 'slope', 'cross_power', 'flux',
    ...channels.flatMap(k => ['re', 'im', 'phase_rad', 'power'].map(field => k + '_' + field))];
  const lines = rows.map(s => [
    s.d_nm, s.D_nm, s.energy_eV, s.EF_eV, s.modes, s.nodes, s.nx,
    s.qmin, s.qmax, s.q0, s.slope, s.cross_power, s.flux,
    ...channels.flatMap(k => {
      const a = s[k];
      return [a.re, a.im, a.phase_rad, a.power];
    }),
  ]);
  return [header, ...lines].map(row => row.join(',')).join('\r\n') + '\r\n';
}
