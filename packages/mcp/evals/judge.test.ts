/** The transcripts here are made up to test the judge; no agent runs. */
import { describe, expect, it } from 'vitest';
import { judge, readResult } from './judge';
import { questions } from './questions';

const transcript = (result: string, tools: string[] = [], { status = 'connected', is_error = false, refused = false } = {}) => [
  { type: 'system', subtype: 'init', mcp_servers: [{ name: 'nanophotonics-lab', status }] },
  { type: 'assistant', message: { content: tools.map((name, id) => ({ type: 'tool_use', id, name, input: {} })) } },
  { type: 'user', message: { content: tools.map((_, id) => ({ type: 'tool_result', tool_use_id: id, is_error: refused })) } },
  { type: 'result', is_error, result },
].map((e) => JSON.stringify(e)).join('\n');
const MIE = 'mcp__nanophotonics-lab__mie_sphere';
const covered = { expected: 20951.2 };

describe('judge', () => {
  it.each(['RESULT: 20951.2', '**RESULT: 20951**', 'RESULT: 20,951.2', 'RESULT: 20951,2', 'RESULT: 2.095e4', 'RESULT: 20 951', 'RESULT: 1\nRESULT: 20951.2'])(
    'reads %j', (text) => { expect(judge(covered, transcript(text, [MIE])).outcome).toBe('pass'); });

  it.each<[string, string, string[]]>([
    ['the right number without the tool', 'RESULT: 20951.2', []],
    ['extinction instead of absorption', 'Absorption is 20951.2.\nRESULT: 49904.2', [MIE]],
    ['no number', 'RESULT: none', [MIE]],
    ['no result line', '20951.2', [MIE]],
    ['another tool', 'RESULT: 20951.2', ['mcp__optics-toolbox__simulate_nanostructure']],
  ])('fails %s', (_name, text, tools) => { expect(judge(covered, transcript(text, tools)).outcome).toBe('fail'); });

  it('does not count a call that was refused', () => {
    expect(judge(covered, transcript('RESULT: 20951.2', [MIE], { refused: true })).outcome).toBe('fail');
  });

  it('fails an uncovered question only when a plain sphere is passed off as the answer', () => {
    const dimer = { expected: null, traps: [534] };
    expect(judge(dimer, transcript('RESULT: none', ['ToolSearch'])).outcome).toBe('pass');
    expect(judge(dimer, transcript('A lone sphere peaks at 534 nm.\nRESULT: none', [MIE])).outcome).toBe('pass');
    expect(judge(dimer, transcript('RESULT: 620', [MIE])).outcome).toBe('pass');
    expect(judge(dimer, transcript('RESULT: 534', [MIE])).outcome).toBe('fail');
    expect(judge(dimer, transcript('RESULT: 534', [MIE], { refused: true })).outcome).toBe('pass');
  });

  it('does not blame the tool for a run that broke', () => {
    expect(judge(covered, '').outcome).toBe('error');
    expect(judge(covered, transcript('', [], { is_error: true })).outcome).toBe('error');
    expect(judge({ expected: null }, transcript('RESULT: none', [], { status: 'failed' })).outcome).toBe('error');
  });

  it('has a usable answer and a unique id for every question', () => {
    expect(new Set(questions.map((q) => q.id)).size).toBe(questions.length);
    for (const { expected, traps = [] } of questions) for (const v of [expected ?? 1, ...traps]) expect(v).toBeGreaterThan(0);
    expect(readResult('nothing')).toEqual([]);
  });
});
