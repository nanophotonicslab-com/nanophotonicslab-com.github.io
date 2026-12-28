/** Conversion factors between SI, Gaussian CGS/ESU and Hartree atomic units. */

// CODATA 2018: atomic units in SI
const QE   = 1.602176634e-19;     // C (exact)
const AU_M = 5.29177210903e-11;   // m
const AU_KG = 9.1093837015e-31;   // kg
const AU_S  = 2.4188843265857e-17; // s
const AU_J  = 4.3597447222071e-18; // J
const AU_E  = 5.14220674763e11;   // V/m
const AU_T  = 2.35051756758e5;    // T
const I_AU  = AU_S ** 3 / AU_KG;

const STATC_TO_C  = 3.33564095198152e-10;
const STATV_CM    = 29979.2458;
const GAUSS_TO_T  = 1e-4;

// ===== Unit systems =====

export type Sys = 'si' | 'si_nano' | 'si_femto' | 'esu' | 'au';
export const SYSTEMS: Sys[] = ['si', 'si_nano', 'si_femto', 'esu', 'au'];

// ===== Magnitude definitions =====

export interface MagDef {
  units: Record<Sys, string>;
  scales: Record<Sys, number>;
}

export const MAGNITUDES: Record<string, MagDef> = {
  length: {
    units:  { si: 'm', si_nano: 'nm', si_femto: 'fm', esu: 'cm', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1e-2, au: AU_M },
  },
  time: {
    units:  { si: 's', si_nano: 'ns', si_femto: 'fs', esu: 's', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1, au: AU_S },
  },
  mass: {
    units:  { si: 'kg', si_nano: 'ng', si_femto: 'fg', esu: 'g', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-12, si_femto: 1e-18, esu: 1e-3, au: AU_KG },
  },
  energy: {
    units:  { si: 'J', si_nano: 'nJ', si_femto: 'fJ', esu: 'erg', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1e-7, au: AU_J },
  },
  charge: {
    units:  { si: 'C', si_nano: 'nC', si_femto: 'fC', esu: 'statC', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: STATC_TO_C, au: QE },
  },
  current: {
    units:  { si: 'A', si_nano: 'nA', si_femto: 'fA', esu: 'statA', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: STATC_TO_C, au: QE / AU_S },
  },
  efield: {
    units:  { si: 'V/m', si_nano: 'nV/m', si_femto: 'fV/m', esu: 'statV/cm', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: STATV_CM, au: AU_E },
  },
  bfield: {
    units:  { si: 'T', si_nano: 'nT', si_femto: 'fT', esu: 'G', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: GAUSS_TO_T, au: AU_T },
  },
  power: {
    units:  { si: 'W', si_nano: 'nW', si_femto: 'fW', esu: 'erg/s', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1e-7, au: AU_J / AU_S },
  },
  intensity: {
    units:  { si: 'W/m\u00B2', si_nano: 'nW/m\u00B2', si_femto: 'fW/m\u00B2', esu: 'erg/(s\u00B7cm\u00B2)', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1e-3, au: 1 / I_AU },
  },
  frequency: {
    units:  { si: 'Hz', si_nano: 'nHz', si_femto: 'fHz', esu: 'Hz', au: 'a.u.' },
    scales: { si: 1, si_nano: 1e-9, si_femto: 1e-15, esu: 1, au: 1 / AU_S },
  },
};

export function convert(value: number, magnitude: string, source: Sys, target: Sys): number {
  const { scales } = MAGNITUDES[magnitude];
  return value * scales[source] / scales[target];
}
