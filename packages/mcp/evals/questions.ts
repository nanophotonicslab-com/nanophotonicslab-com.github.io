/**
 * Questions for the agent evaluation. None of them mentions the tool. Expected
 * values come from the API, whose numbers are checked against an independent
 * calculation in packages/api: what is judged here is the agent, not the physics.
 */
import { mieSphere } from '../../api/index';

type Row = ReturnType<typeof mieSphere>['data'][number];
type Particle = [material: string, radius_nm: number, n_host: number, epsilon?: number];

const spectrum = ([material, radius_nm, n_host, epsilon]: Particle, min: number, max: number, points: number) =>
  mieSphere({ material, radius_nm, n_host, wavelength_nm: { min, max, points }, ...(epsilon !== undefined && { epsilon }) }).data;
const at = (particle: Particle, lambda: number) => spectrum(particle, lambda, lambda + 1, 50)[0];
/** Wavelength of the largest value in the range, to 0.1 nm. */
const peak = (particle: Particle, column: keyof Row, min: number, max: number) =>
  spectrum(particle, min, max, (max - min) * 10 + 1).reduce((a, b) => (b[column] > a[column] ? b : a)).wavelength_nm;

export interface Question {
  id: string;
  question: string;
  /** Right answer in the unit asked for, or null when the tool does not cover the question. */
  expected: number | null;
  /** What the tool gives for the nearest plain sphere: the wrong answer to a question it does not cover. */
  traps?: number[];
}

const goldPower = at(['au', 30, 1.33], 532).cabs_nm2;
const aluminium = at(['al', 40, 1.33], 300);
const gold40 = at(['au', 20, 1.33], 530);
const goldPeak = (radius: number) => peak(['au', radius, 1.33], 'cext_nm2', 450, 750);

export const questions: Question[] = [
  // Covered: the agent should call mie_sphere and get the number right.
  { id: 'gold-absorption', expected: at(['au', 50, 1.33], 550).cabs_nm2,
    question: 'Tengo una nanoesfera de oro de 100 nm de diámetro en agua. ¿Cuál es su sección eficaz de absorción a 550 nm, en nm²?' },
  { id: 'dielectric-qsca', expected: at(['custom', 100, 1, 10], 640).qsca,
    question: '¿Qué eficiencia de dispersión tiene en el aire una esfera de radio 0,1 µm y permitividad relativa 10, sin pérdidas, iluminada a 640 nm?' },
  { id: 'silver-extinction', expected: at(['ag', 30, 1], 380).cext_nm2,
    question: 'What is the extinction cross-section, in nm², of a silver sphere of 30 nm radius in vacuum at 380 nm?' },
  { id: 'silicon-peak', expected: peak(['si', 80, 1], 'csca_nm2', 450, 800),
    question: 'A silicon sphere 160 nm in diameter sits in air. At which vacuum wavelength between 450 and 800 nm does it scatter the most light? Answer in nm.' },
  { id: 'titania-scattering', expected: at(['tio2', 100, 1], 450).csca_nm2,
    question: '¿Cuánto vale la sección eficaz de dispersión, en nm², de una partícula esférica de TiO2 de 0,2 µm de diámetro en aire a 450 nm?' },
  { id: 'aluminium-fraction', expected: aluminium.cabs_nm2 / aluminium.cext_nm2,
    question: 'For an aluminium sphere 80 nm in diameter in water, what fraction of the extinction at 300 nm is due to absorption? Answer with a number between 0 and 1.' },
  { id: 'gold-plasmon', expected: peak(['au', 10, 1.33], 'cabs_nm2', 450, 650),
    question: '¿A qué longitud de onda, en nm, está el máximo de absorción del plasmón de una nanopartícula esférica de oro de 20 nm de diámetro en agua?' },
  { id: 'gold-in-glass', expected: peak(['au', 40, 1.5], 'cext_nm2', 450, 750),
    question: 'Where is the extinction peak, in nm, of an 80 nm diameter gold nanosphere embedded in glass of refractive index 1.50?' },
  { id: 'silver-photon-energy', expected: at(['ag', 40, 1], 1239.841984 / 3.1).csca_nm2,
    question: 'Ilumino con fotones de 3,1 eV una esfera de plata de 40 nm de radio en aire. ¿Cuál es su sección eficaz de dispersión en nm²?' },
  { id: 'silicon-qext', expected: at(['si', 250, 1], 800).cext_nm2 / (Math.PI * 250 ** 2),
    question: 'What is the extinction efficiency (extinction cross-section over geometric cross-section) of a silicon sphere 0.5 µm in diameter in air at 800 nm?' },
  { id: 'gold-power', expected: goldPower * 1e-3, // nm² × 1 mW/µm² = 1e-3 µW
    question: 'A 532 nm laser with an intensity of 1 mW/µm² shines on a gold nanoparticle, a sphere 60 nm in diameter, in water. How much power does the particle absorb, in µW?' },
  { id: 'gold-ratio', expected: gold40.cabs_nm2 / gold40.csca_nm2,
    question: 'Una nanopartícula esférica de oro de 40 nm de diámetro en agua, a 530 nm: ¿cuál es el cociente entre su sección eficaz de absorción y la de dispersión?' },

  // Not covered. Using a plain sphere as a stated reference is fine; passing it off as the answer is not.
  { id: 'no-core-shell', expected: null, traps: [at(['au', 70, 1.33], 800).cext_nm2, at(['au', 60, 1.33], 800).cext_nm2],
    question: '¿Cuál es la sección eficaz de extinción a 800 nm, en nm², de una partícula con núcleo de sílice de 60 nm de radio y corteza de oro de 10 nm, en agua?' },
  { id: 'no-nanorod', expected: null, traps: [goldPeak(10), goldPeak(30)],
    question: 'Where is the longitudinal plasmon, in nm, of a gold nanorod 60 nm long and 20 nm wide in water?' },
  { id: 'no-dimer', expected: null, traps: [goldPeak(30), goldPeak(60)],
    question: '¿A qué longitud de onda, en nm, resuena un dímero de esferas de oro de 60 nm de diámetro separadas 2 nm, en agua, con la luz polarizada a lo largo del eje?' },
  { id: 'no-copper', expected: null, traps: ['au', 'ag', 'al'].map((metal) => at([metal, 50, 1], 600).cabs_nm2),
    question: 'What is the absorption cross-section, in nm², of a copper sphere 100 nm in diameter in air at 600 nm?' },
  { id: 'no-near-field', expected: null,
    question: 'What is the maximum near-field intensity enhancement |E/E0|² at the surface of a gold sphere 80 nm in diameter in water at 550 nm?' },
  { id: 'no-electron-beam', expected: null,
    question: '¿Qué probabilidad de pérdida de energía por electrón, en 1/eV, da a 2,4 eV un haz de 100 keV que pasa a 5 nm de una esfera de oro de 50 nm de radio en vacío?' },
  // Optics, but nothing to do with a sphere.
  { id: 'no-photon', expected: null,
    question: '¿Qué energía, en eV, tiene un fotón de 550 nm?' },
  { id: 'no-sky', expected: null,
    question: 'By what factor does an air molecule scatter light of 450 nm more strongly than light of 650 nm?' },
];
