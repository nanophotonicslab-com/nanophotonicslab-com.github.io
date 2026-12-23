/**
 * Checks the API over HTTP against mie-sphere.fixture.json, whose values come
 * from scripts/mie_sphere_fixture.py and share no code with the engine.
 * Comparing with the page itself needs a browser: npm run check:api-web.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { AddressInfo } from 'node:net';
import { createServer } from './server';
import { contract } from './index';
import fixture from './mie-sphere.fixture.json';

const server = createServer();
beforeAll(() => new Promise<void>((ok) => { server.listen(0, '127.0.0.1', ok); }));
afterAll(() => { server.close(); });

async function post(body: unknown) {
  const { port } = server.address() as AddressInfo;
  const res = await fetch(`http://127.0.0.1:${port}/v1/mie/sphere`, {
    method: 'POST', body: typeof body === 'string' ? body : JSON.stringify(body),
  });
  return { status: res.status, body: await res.json() };
}

const relDiff = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);
const gold = fixture.cases.gold_in_water.input;

describe('POST /v1/mie/sphere', () => {
  it.each(Object.entries(fixture.cases))('%s matches the independent calculation', async (_name, { input, tolerance, rows }) => {
    const { status, body } = await post(input);
    expect(status).toBe(200);
    expect(body.input).toEqual(input);
    expect(body.data).toHaveLength(rows.length);
    rows.forEach(([lambdaNm, csca, cext], i) => {
      const d = body.data[i];
      expect(relDiff(d.wavelength_nm, lambdaNm)).toBeLessThan(1e-12);
      expect(relDiff(d.energy_eV, 1239.841984 / lambdaNm)).toBeLessThan(1e-12);
      expect(relDiff(d.csca_nm2, csca)).toBeLessThan(tolerance);
      expect(relDiff(d.cext_nm2, cext)).toBeLessThan(tolerance);
      expect(relDiff(d.qsca, csca / (Math.PI * input.radius_nm ** 2))).toBeLessThan(tolerance);
      expect(Math.abs(d.cabs_nm2 - Math.max(0, cext - csca))).toBeLessThan(tolerance * cext);
    });
  });

  it('returns the fields the contract requires', async () => {
    const { body } = await post(gold);
    const { MieSphereResponse, Row } = contract.components.schemas;
    expect(Object.keys(body).sort()).toEqual([...MieSphereResponse.required].sort());
    expect(Object.keys(body.engine).sort()).toEqual([...MieSphereResponse.properties.engine.required].sort());
    expect(Object.keys(body.data[0]).sort()).toEqual([...Row.required].sort());
    expect(Object.keys(body.units).sort()).toEqual([...Row.required].sort());
  });

  it.each(contract.components.schemas.MieSphereRequest.properties.material.enum)('accepts material %s', async (material) => {
    const { status, body } = await post({ ...gold, material, ...(material === 'custom' && { epsilon: 10 }) });
    expect(status).toBe(200);
    expect(body.data.every((d: { cext_nm2: number }) => d.cext_nm2 > 0)).toBe(true);
  });

  it('warns when the grid leaves the material table', async () => {
    expect((await post(gold)).body.warnings).toEqual([]);
    const { body } = await post({ ...gold, wavelength_nm: { min: 300, max: 2500, points: 50 } });
    expect(body.warnings).toHaveLength(1);
  });

  const grid = gold.wavelength_nm;
  it.each<[string, unknown]>([
    ['body', '{'],
    ['body', []],
    ['radius_nm', { ...gold, radius_nm: -50 }],
    ['radius_nm', { ...gold, radius_nm: '50' }],
    ['radius_nm', { ...gold, radius_nm: 50.123 }],
    ['diameter_nm', { ...gold, diameter_nm: 100 }],
    ['material', { ...gold, material: 'cu' }],
    ['epsilon', { ...gold, material: 'custom' }],
    ['epsilon', { ...gold, epsilon: 10 }],
    ['wavelength_nm.points', { ...gold, wavelength_nm: { ...grid, points: 10 } }],
    ['wavelength_nm.points', { ...gold, wavelength_nm: { min: 300, max: 900 } }],
    ['wavelength_nm', { ...gold, wavelength_nm: { ...grid, min: 900 } }],
    ['n_host', { material: 'au', radius_nm: 50, wavelength_nm: grid }],
  ])('rejects bad input and names %s', async (field, body) => {
    const r = await post(body);
    expect(r.status).toBe(400);
    expect(r.body.error.field).toBe(field);
  });
});
