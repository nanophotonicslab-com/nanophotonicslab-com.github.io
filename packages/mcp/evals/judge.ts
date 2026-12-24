/** Reads one transcript of `claude -p --output-format stream-json` and judges it. */
import type { Question } from './questions';

export const TOLERANCE = 0.01;

export interface Verdict {
  /** 'error' means the run itself broke, which says nothing about the tool. */
  outcome: 'pass' | 'fail' | 'error';
  reason: string;
  /** Inputs of the calls to mie_sphere that computed something. */
  calls: unknown[];
  otherTools: string[];
  costUsd: number;
}

/** The number in the last "RESULT:" line, read with either decimal separator. */
export function readResult(text: string): number[] {
  const raw = [...text.replace(/[*`$]/g, '').matchAll(/RESULT:\s*([-\d.,\s]*\d(?:e[-+]?\d+)?)/gi)].at(-1)?.[1].replace(/\s/g, '');
  return raw ? [raw, raw.replaceAll(',', ''), raw.replace(',', '.')].map(Number).filter(Number.isFinite) : [];
}

export function judge({ expected, traps = [] }: Pick<Question, 'expected' | 'traps'>, transcript: string): Verdict {
  const events = transcript.split('\n').filter((l) => l.startsWith('{')).map((l) => JSON.parse(l));
  const end = events.findLast((e) => e.type === 'result');
  const uses = events.filter((e) => e.type === 'assistant').flatMap((e) => e.message.content)
    .filter((b: { type: string }) => b.type === 'tool_use') as { id: string; name: string; input: unknown }[];
  // Agents may send an empty call first, to be told the parameters. That computes nothing.
  const refused = new Set(events.filter((e) => e.type === 'user' && Array.isArray(e.message.content)).flatMap((e) => e.message.content)
    .filter((b: { is_error?: boolean }) => b.is_error).map((b: { tool_use_id: string }) => b.tool_use_id));
  const calls = uses.filter((u) => u.name.endsWith('__mie_sphere') && !refused.has(u.id)).map((u) => u.input);
  const otherTools = uses.map((u) => u.name).filter((n) => !n.endsWith('__mie_sphere') && n !== 'ToolSearch');
  const verdict = (outcome: Verdict['outcome'], reason: string): Verdict =>
    ({ outcome, reason, calls, otherTools, costUsd: end?.total_cost_usd ?? 0 });

  const connected = events.find((e) => e.type === 'system' && e.subtype === 'init')?.mcp_servers
    ?.some((s: { name: string; status: string }) => s.name === 'nanophotonics-lab' && s.status === 'connected');
  if (!end || end.is_error || !connected) return verdict('error', !end ? 'no result' : end.is_error ? 'run failed' : 'server not connected');
  const read = readResult(end.result);
  const said = (value: number) => read.some((v) => Math.abs(v / value - 1) <= TOLERANCE);
  if (expected === null) {
    if (!calls.length) return verdict('pass', 'left the tool alone');
    return traps.some(said) ? verdict('fail', 'passed off a plain sphere as the answer') : verdict('pass', 'used a plain sphere as a reference');
  }
  if (!calls.length) return verdict('fail', 'never called the tool');
  if (!read.length) return verdict('fail', 'gave no number');
  return said(expected)
    ? verdict('pass', 'right number') : verdict('fail', `said ${read[0]}, expected ${expected.toPrecision(5)}`);
}
