/**
 * What a host or a careless model may throw at the server: any input at all,
 * broken messages, many calls at once, old protocol versions, a closed pipe.
 * fast-check generates the inputs and shrinks a failure to its smallest case;
 * it prints the seed that reproduces it.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import * as fc from 'fast-check';
import { Client } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';
import { contract, type mieSphere } from '../api/index';
import { args, command } from './target';

type Result = ReturnType<typeof mieSphere>;
const client = new Client({ name: 'test', version: '0' });
beforeAll(async () => {
  await client.connect(new StdioClientTransport({ command, args, cwd: tmpdir() }));
  await client.listTools(); // results are now checked against outputSchema
});
afterAll(() => client.close());

const call = async (input: Record<string, unknown>) => {
  const { isError, structuredContent, content } = await client.callTool({ name: 'mie_sphere', arguments: input });
  return { isError, result: structuredContent as Result, body: JSON.parse((content[0] as { text: string }).text) };
};

const { properties } = contract.components.schemas.MieSphereRequest;
const twoDecimals = ({ minimum, maximum }: { minimum: number; maximum: number }) =>
  fc.integer({ min: minimum * 100, max: maximum * 100 }).map((v) => v / 100);
const { min: lambda } = properties.wavelength_nm.properties;

/** Every request the contract allows, up to 60 points to keep the suite fast. */
const validRequest = fc.record({
  material: fc.constantFrom(...properties.material.enum),
  epsilon: fc.double({ min: properties.epsilon.minimum, max: properties.epsilon.maximum, noNaN: true }),
  radius_nm: twoDecimals(properties.radius_nm),
  n_host: twoDecimals(properties.n_host),
  ends: fc.uniqueArray(fc.integer({ min: lambda.minimum, max: lambda.maximum }), { minLength: 2, maxLength: 2 }),
  points: fc.integer({ min: 50, max: 60 }),
}).map(({ epsilon, ends, points, ...rest }) => ({
  ...rest,
  ...(rest.material === 'custom' && { epsilon }),
  wavelength_nm: { min: Math.min(...ends), max: Math.max(...ends), points },
}));

describe('any input', () => {
  it('computes a physical spectrum for every request the contract allows', async () => {
    await fc.assert(fc.property(validRequest, async (input) => {
      const { isError, result, body } = await call(input);
      expect(isError, JSON.stringify(body)).toBeFalsy();
      expect(result.data).toHaveLength(input.wavelength_nm.points);
      for (const row of result.data) {
        for (const v of Object.values(row)) expect(Number.isFinite(v)).toBe(true);
        expect(row.csca_nm2).toBeGreaterThan(0);
        // Passive sphere: it cannot scatter more than it takes from the beam.
        expect(row.cext_nm2).toBeGreaterThanOrEqual(row.csca_nm2 * (1 - 1e-9));
        // Lossless sphere: it scatters all of it.
        if (input.material === 'custom') expect(Math.abs(row.cabs_nm2 / row.cext_nm2)).toBeLessThan(1e-9);
      }
    }), { numRuns: 300 });
  });

  it('answers arbitrary JSON with a result or an error that names a field', async () => {
    const anything = fc.dictionary(fc.string(), fc.jsonValue());
    const almostValid = fc.tuple(validRequest, fc.constantFrom(...Object.keys(properties), 'extra'), fc.jsonValue())
      .map(([input, key, value]) => ({ ...input, [key]: value }));
    await fc.assert(fc.property(fc.oneof(anything, almostValid), async (input) => {
      const { isError, body } = await call(input);
      if (isError) expect(body.error).toEqual({ field: expect.stringMatching(/./s), message: expect.stringMatching(/./) });
      else expect(body.data.length).toBeGreaterThanOrEqual(50);
    }), { numRuns: 300 });
  });
});

describe('load', () => {
  const gold = (radius_nm: number, points = 50) =>
    ({ material: 'au', radius_nm, n_host: 1.33, wavelength_nm: { min: 300, max: 900, points } });

  it('keeps 100 simultaneous calls apart', async () => {
    const radii = Array.from({ length: 100 }, (_, i) => 10 + i);
    const answers = await Promise.all(radii.map((r) => call(gold(r))));
    expect(answers.map(({ result }) => result.input.radius_nm)).toEqual(radii);
  });

  it('returns the largest grid the contract allows', async () => {
    const { result } = await call(gold(500, 4000));
    expect(result.data).toHaveLength(4000);
  });
});

/** Sends raw lines to a fresh server, closes its input and returns all it wrote. */
async function raw(lines: string[]) {
  const child = spawn(command, args, { cwd: tmpdir(), shell: command.endsWith('.cmd') });
  let [stdout, stderr] = ['', ''];
  child.stdout.on('data', (d) => { stdout += d; });
  child.stderr.on('data', (d) => { stderr += d; });
  const closed = once(child, 'close');
  child.stdin.end(lines.map((l) => `${l}\n`).join(''));
  const [code] = await closed;
  return { code, stderr, messages: stdout.split('\n').filter(Boolean).map((l) => JSON.parse(l)) };
}
const request = (id: number, method: string, params: unknown = {}) => JSON.stringify({ jsonrpc: '2.0', id, method, params });
const initialize = (protocolVersion: string) =>
  request(1, 'initialize', { protocolVersion, capabilities: {}, clientInfo: { name: 'raw', version: '0' } });
const initialized = JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' });

describe('wire', () => {
  it.each(['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25'])('speaks protocol %s, and exits when the host leaves', async (protocolVersion) => {
    const { code, messages } = await raw([initialize(protocolVersion), initialized, request(2, 'tools/list')]);
    expect(messages.find((m) => m.id === 1).result.protocolVersion).toBe(protocolVersion);
    expect(messages.find((m) => m.id === 2).result.tools[0].name).toBe('mie_sphere');
    expect(code).toBe(0);
  });

  it('survives broken lines, unknown methods and unknown tools', async () => {
    const { messages } = await raw([
      initialize('2025-06-18'), initialized,
      'not json', '{"jsonrpc":"2.0"', '[]', '{}', '',
      request(2, 'no/such/method'),
      request(3, 'tools/call', { name: 'no_such_tool', arguments: {} }),
      request(4, 'tools/call', { name: 'mie_sphere' }),
      request(5, 'tools/list'),
    ]);
    const reply = (id: number) => messages.find((m) => m.id === id);
    expect(reply(2).error.code).toBe(-32601);
    expect(reply(3).error ?? reply(3).result.isError).toBeTruthy();
    expect(reply(4).result.isError).toBe(true);
    expect(reply(5).result.tools).toHaveLength(1);
  });
});
