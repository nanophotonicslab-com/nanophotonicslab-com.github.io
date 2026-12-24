/**
 * Single-sphere Mie calculation behind a published contract (openapi.json).
 *
 * This validates the input and labels the output; the physics is the page's own
 * engine, imported from src/lib, so the numbers cannot drift from the site.
 * Limits, material list and required fields are read from the contract rather
 * than repeated here.
 */
import { computeMie } from '../../src/lib/mie';
import { MATERIALS, interpolateNK } from '../../src/lib/materials';
import { TOOL_VERSIONS } from '../../src/lib/tool-versions';
import contract from './openapi.json';

export { contract };

export interface MieSphereRequest {
  material: string;
  epsilon?: number;
  radius_nm: number;
  n_host: number;
  wavelength_nm: { min: number; max: number; points: number };
}

/** Input outside the contract. `field` names the offending property. */
export class InputError extends Error {
  field: string;
  constructor(field: string, message: string) {
    super(message);
    this.field = field;
  }
}

/** The part of JSON Schema the request schema uses. */
interface Schema {
  type: string;
  enum?: string[];
  minimum?: number;
  maximum?: number;
  required?: string[];
  properties?: Record<string, Schema>;
}

function check(value: unknown, schema: Schema, field = ''): void {
  const fail = (message: string): never => { throw new InputError(field || 'body', message); };
  if (schema.type === 'object') {
    if (value === null || typeof value !== 'object' || Array.isArray(value)) return fail('must be an object');
    const properties = schema.properties ?? {};
    const path = (key: string) => (field ? `${field}.${key}` : key);
    for (const key of schema.required ?? []) {
      if (!Object.hasOwn(value, key)) throw new InputError(path(key), 'is required');
    }
    for (const [key, v] of Object.entries(value)) {
      if (!Object.hasOwn(properties, key)) throw new InputError(path(key), 'is not part of the contract');
      check(v, properties[key], path(key));
    }
  } else if (schema.enum) {
    if (!schema.enum.includes(value as string)) fail(`must be one of ${schema.enum.join(', ')}`);
  } else {
    if (typeof value !== 'number' || !Number.isFinite(value)) return fail('must be a finite number');
    if (schema.type === 'integer' && !Number.isInteger(value)) fail('must be an integer');
    const { minimum = -Infinity, maximum = Infinity } = schema;
    if (value < minimum || value > maximum) fail(`must be between ${minimum} and ${maximum}`);
  }
}

export function mieSphere(input: unknown) {
  check(input, contract.components.schemas.MieSphereRequest);
  const request = input as MieSphereRequest;
  const { material, epsilon, radius_nm, n_host, wavelength_nm: grid } = request;
  if ((material === 'custom') !== (epsilon !== undefined)) {
    throw new InputError('epsilon', "is required with material 'custom' and not allowed otherwise");
  }
  // The page rounds both to two decimals; more would make web_url a different sphere.
  for (const [field, v] of Object.entries({ radius_nm, n_host })) {
    if (Math.abs(v * 100 - Math.round(v * 100)) > 1e-9) throw new InputError(field, 'at most two decimals');
  }
  if (grid.min >= grid.max) throw new InputError('wavelength_nm', 'min must be below max');

  const table = epsilon === undefined ? MATERIALS[material].data : null;
  const nk = (lambdaNm: number): [number, number] =>
    table ? interpolateNK(table, lambdaNm) : [Math.sqrt(epsilon!), 0];
  const s = computeMie(nk, radius_nm, n_host, grid.min, grid.max, grid.points);

  const warnings: string[] = [];
  if (table) {
    const lo = table[0][0] * 1000, hi = table[table.length - 1][0] * 1000;
    if (grid.min < lo || grid.max > hi) {
      warnings.push(`Grid leaves the ${material} table (${lo.toFixed(1)}-${hi.toFixed(1)} nm); end values are held there, as on the page.`);
    }
  }

  // Same keys as serializeState() in src/pages/lab/mie-scattering.astro.
  const hash = new URLSearchParams({ exc: 'plane', geo: 'sphere', mat: material });
  if (epsilon !== undefined) hash.set('eps', String(epsilon));
  for (const [key, v] of Object.entries({ r: radius_nm, nh: n_host, lmin: grid.min, lmax: grid.max, pts: grid.points })) {
    hash.set(key, String(v));
  }

  return {
    input: request,
    engine: {
      repository: 'https://github.com/nanophotonicslab-com/nanophotonicslab-com.github.io',
      tool: 'mie-scattering',
      version: TOOL_VERSIONS['mie-scattering'].version,
    },
    units: {
      wavelength_nm: 'nm (vacuum)', energy_eV: 'eV', n: '1', k: '1',
      csca_nm2: 'nm^2', cext_nm2: 'nm^2', cabs_nm2: 'nm^2', qsca: '1',
    },
    warnings,
    web_url: `https://nanophotonicslab.com/lab/mie-scattering/#${hash}`,
    data: Array.from(s.lambda, (lambdaNm, i) => {
      const [n, k] = nk(lambdaNm);
      return {
        wavelength_nm: lambdaNm, energy_eV: s.energy[i], n, k,
        csca_nm2: s.csca[i], cext_nm2: s.cext[i], cabs_nm2: s.cabs[i], qsca: s.qsca[i],
      };
    }),
  };
}
