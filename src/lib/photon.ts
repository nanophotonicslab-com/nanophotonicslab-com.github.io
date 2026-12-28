/** Free-space photon relations, with the wavelength in metres as the common variable. */

// Exact SI values (CODATA 2018)
export const C = 299792458.0;             // m/s
export const H = 6.62607015e-34;          // J·s
export const EV = 1.602176634e-19;        // J/eV
export const HC_EV_NM = H * C / EV * 1e9; // eV·nm ≈ 1239.84

export function fromLam(lambdaM: number) {
  const lam_nm = lambdaM * 1e9;
  const E_eV = HC_EV_NM / lam_nm;
  const nu_THz = C / lambdaM / 1e12;
  const omega_radFs = 2 * Math.PI * C / lambdaM / 1e15;
  const wvnum_cm1 = 1 / (lambdaM * 100);
  const T_fs = (lambdaM / C) * 1e15;
  return { lam_nm, E_eV, nu_THz, omega_radFs, wvnum_cm1, T_fs };
}

export function toLambda(field: string, val: number): number {
  if (!isFinite(val) || val <= 0) return NaN;
  switch (field) {
    case 'lam': return val * 1e-9;                       // nm → m
    case 'ev':  return HC_EV_NM / val * 1e-9;            // eV → m
    case 'nu':  return C / (val * 1e12);                 // THz → m
    case 'om':  return (2 * Math.PI * C) / (val * 1e15); // rad/fs → m
    case 'wn':  return 1 / (val * 100);                  // cm⁻¹ → m
    case 'per': return (val * 1e-15) * C;                // fs → m
    default:    return NaN;
  }
}
