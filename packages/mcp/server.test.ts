/**
 * Talks to the server the way an MCP host does: a separate process over stdio,
 * started from another folder. The numbers are packages/api's business and are
 * tested there; here they only have to arrive unchanged.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { tmpdir } from 'node:os';
import { Client } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';
import { contract, mieSphere } from '../api/index';
import fixture from '../api/mie-sphere.fixture.json';
import { version } from './package.json';
import { args, command } from './target';

const client = new Client({ name: 'test', version: '0' });
beforeAll(() => client.connect(new StdioClientTransport({ command, args, cwd: tmpdir() })));
afterAll(() => client.close());

const call = (input: Record<string, unknown>) => client.callTool({ name: 'mie_sphere', arguments: input });
const gold = fixture.cases.gold_in_water.input;

describe('MCP server', () => {
  it('offers one read-only tool with the input schema of the contract', async () => {
    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name)).toEqual(['mie_sphere']);
    expect(tools[0].annotations?.readOnlyHint).toBe(true);
    expect(tools[0].inputSchema).toMatchObject(contract.components.schemas.MieSphereRequest);
    expect(client.getServerVersion()).toMatchObject({ name: 'nanophotonics-lab', version });
    expect(client.getInstructions()).toContain('spherical nanoparticle');
    // Claude Code cuts descriptions at 4096 characters: https://code.claude.com/docs/en/mcp
    expect(tools[0].description!.length).toBeLessThanOrEqual(4096);
  });

  it.each(Object.entries(fixture.cases))('%s: returns what the API returns', async (_name, { input }) => {
    await client.listTools(); // the client then checks each result against outputSchema
    const { structuredContent, content } = await call(input);
    const { peaks, ...rest } = structuredContent as { peaks: unknown };
    expect(rest).toEqual(mieSphere(input));
    expect(peaks).toBeDefined();
    expect(JSON.parse((content[0] as { text: string }).text)).toEqual(structuredContent);
  });

  it('gives the largest of several peaks, and says when it is at an edge', async () => {
    // Two scattering peaks: 522 nm, and a higher one at 643 nm.
    const silicon = { material: 'si', radius_nm: 80, n_host: 1 };
    const peak = async (min: number, max: number) => {
      const { structuredContent } = await call({ ...silicon, wavelength_nm: { min, max, points: 200 } });
      return (structuredContent as { peaks: Record<string, { wavelength_nm: number; value: number; at_edge: boolean }> }).peaks.csca_nm2;
    };
    const whole = await peak(450, 800);
    expect(whole.at_edge).toBe(false);
    expect(Math.abs(whole.wavelength_nm - 642.7)).toBeLessThan(1.8); // one grid step
    expect((await peak(450, 600)).wavelength_nm).toBeLessThan(530);
    expect((await peak(700, 800)).at_edge).toBe(true);
  });

  it('answers a single wavelength in the first row, as the description says', async () => {
    const { structuredContent } = await call({ ...gold, wavelength_nm: { min: 550, max: 551, points: 50 } });
    const [row] = (structuredContent as ReturnType<typeof mieSphere>).data;
    const [, csca, cext] = fixture.cases.gold_in_water.rows.find(([lambdaNm]) => lambdaNm === 550)!;
    expect(row.wavelength_nm).toBe(550);
    expect(Math.abs(row.cabs_nm2 / (cext - csca) - 1)).toBeLessThan(1e-9);
  });

  it.each<[string, Record<string, unknown>]>([
    ['material', { ...gold, material: 'cu' }],
    ['diameter_nm', { ...gold, diameter_nm: 100 }],
    ['epsilon', { ...gold, material: 'custom' }],
    ['wavelength_nm.points', { ...gold, wavelength_nm: { min: 300, max: 900 } }],
    ['material', {}],
  ])('hands input errors to the agent, naming %s', async (field, input) => {
    const { isError, content } = await call(input);
    expect(isError).toBe(true);
    expect(JSON.parse((content[0] as { text: string }).text).error.field).toBe(field);
  });
});
