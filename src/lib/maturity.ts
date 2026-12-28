/**
 * Maturity labels: the single place that says what each label means, which one
 * every tool carries, and what that rests on. The Lab index, the "Model &
 * Assumptions" panel of each tool and the tests all read it from here.
 *
 * The keys are what the code uses; `label` is only what the reader sees.
 */

export type Maturity = 'stable' | 'beta' | 'experimental';

export const MATURITY: Record<Maturity, { label: string; definition: string }> = {
  stable: {
    label: 'Stable',
    definition:
      'The physics and the interface have settled: the model is validated against an independent '
      + 'reference, the controls and the export format are not expected to change, and further work '
      + 'on the tool is additive.',
  },
  beta: {
    label: 'Beta',
    definition:
      'The physics is implemented and checked, but the tool is still growing: views, presets or '
      + 'parameters may be added, and details of the interface may still move.',
  },
  experimental: {
    label: 'Experimental',
    definition:
      'One of the newest or heaviest tools, whose scope is still being established or whose '
      + 'practical range is bounded by the browser itself. Results are meaningful, but the tool '
      + 'should be treated as a first implementation rather than a settled one.',
  },
};

export const MATURITY_LEVELS = Object.keys(MATURITY) as Maturity[];

export type ToolFamily = 'Calculators' | 'Photonics Lab' | 'Toolkit';

export interface ToolMaturity {
  family: ToolFamily;
  level: Maturity;
  /** What has been checked, against what, and what has not. Shown to the user. */
  evidence: string;
}

/** Keyed by the tool's path under /lab/, as in TOOL_VERSIONS. */
export const TOOL_MATURITY: Record<string, ToolMaturity> = {
  photon: {
    family: 'Calculators',
    level: 'stable',
    evidence: 'Every conversion is tested against values computed independently with SciPy from the CODATA 2018 constants.',
  },
  electron: {
    family: 'Calculators',
    level: 'beta',
    evidence: 'Transition radiation is tested against an independent Python implementation; the PINEM and Smith–Purcell modules against published values and closed-form identities.',
  },
  laser: {
    family: 'Calculators',
    level: 'stable',
    evidence: 'Bandwidth, peak power, dispersion, beam and focus results are tested against the Light Conversion Optics Toolbox; the polynomials of the mode tab against SciPy. The chirp tab is only checked as the inverse of the dispersion one, and the nonlinear and brightness tabs have no automated tests.',
  },
  pulse: {
    family: 'Calculators',
    level: 'beta',
    evidence: 'Refractive index, GVD, TOD and zero-dispersion wavelength are tested against literature values for fused silica, N-BK7 and sapphire.',
  },
  materials: {
    family: 'Calculators',
    level: 'beta',
    evidence: 'The interpolation of the tables is tested against SciPy, and the file import and VO₂ mixing model by unit tests. The tabulated data are those of the cited authors.',
  },
  units: {
    family: 'Calculators',
    level: 'stable',
    evidence: 'Every factor is tested against values computed independently with SciPy from the CODATA 2018 constants.',
  },
  'mie-scattering': {
    family: 'Photonics Lab',
    level: 'stable',
    evidence: 'Cross-sections are tested against an independent arbitrary-precision Mie calculation, and dipole decay rates against the published curves of Kim, Leung and George (1988).',
  },
  cylinder: {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'The Bessel functions and the boundary-matching matrix are unit-tested, with reference values from SciPy. The spectra have no comparison with an external code in the test suite.',
  },
  'plasmonic-nanoparticles': {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'The nonlinear graphene response is tested against reference values, and the fitted polarizabilities for sign, limits and energy balance. The fits are approximate for large particles.',
  },
  photothermal: {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'Absorption comes from the tested Mie kernel, and the heating formula is tested against its closed form. No comparison with an external thermal solver.',
  },
  tweezers: {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'The asymmetry parameter is tested against an independent angular integral. Trap stiffness and depth are tested for scaling and sign, not against an external code.',
  },
  purcell: {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'Uses the decay-rate kernel tested against Kim, Leung and George (1988); the emitter quantities are tested in their limiting cases.',
  },
  heterostructures: {
    family: 'Photonics Lab',
    level: 'beta',
    evidence: 'Surface-plasmon modes are tested against closed-form equations and an independent transfer-matrix calculation, and the emission and LDOS module against PyRAMIDS.',
  },
  'bem-solver': {
    family: 'Toolkit',
    level: 'experimental',
    evidence: 'Spheres have been compared with exact Mie theory, and one gold nanorod (50 × 12.5 nm in water) with the Bempp library on identical meshes. The solver itself is not covered by the automated tests of the site.',
  },
  rcwa: {
    family: 'Toolkit',
    level: 'experimental',
    evidence: 'Relies on the validation of the inkstone library. Its integration here is not covered by the automated tests.',
  },
  bpm: {
    family: 'Toolkit',
    level: 'beta',
    evidence: 'Power conservation of a guided mode, free-space spreading and absorption at the edges are tested. No comparison with an external code in the test suite.',
  },
  imaging: {
    family: 'Toolkit',
    level: 'experimental',
    evidence: 'The rendered images are tested against DeepTrack2, and the motion models against their analytical statistics.',
  },
  'electrostatics-fd': {
    family: 'Toolkit',
    level: 'experimental',
    evidence: 'The Python library has its own test suite, run separately from the site’s. The limitations below list the results that no outside code has confirmed.',
  },
  assistant: {
    family: 'Toolkit',
    level: 'experimental',
    evidence: 'A search over course notes, not a calculation. It has no automated tests: check every answer against the passages it cites.',
  },
};
