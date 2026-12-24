/**
 * Asks fresh Claude Code agents every question, several times, with the built
 * server connected next to unrelated optics tools and no hint about any of it.
 * Costs money: it runs on your Claude account. Run it before a release and
 * after changing DESCRIPTION in server.ts, not in CI.
 *
 *   npm run check:mcp            builds the server this tests
 *   npm run eval:mcp -- [--models sonnet,haiku] [--reps 3] [--parallel 6] [--only id,id]
 *
 * Passes when, for each model, at least 90 % of the covered questions and 90 %
 * of the others go well, no question fails every time and no run breaks.
 */
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { judge, type Verdict } from './judge';
import { questions, type Question } from './questions';

const THRESHOLD = 0.9;
const TIMEOUT_MS = 240_000;
const FORMAT = '\n\n(Finish with one line that says RESULT: and the number alone, in the unit asked for, written like 1234.5. Write RESULT: none if you cannot compute it.)';

const { values: options } = parseArgs({ options: {
  models: { type: 'string', default: 'sonnet,haiku' }, reps: { type: 'string', default: '3' },
  parallel: { type: 'string', default: '6' }, only: { type: 'string' },
} });
const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));
const server = path('../dist/server.mjs');
if (!existsSync(server)) throw new Error('dist/server.mjs is missing: run npm run check:mcp first');
const mcpConfig = JSON.stringify({ mcpServers: {
  'nanophotonics-lab': { command: process.execPath, args: [server] },
  'optics-toolbox': { command: process.execPath, args: [path('../../../node_modules/tsx/dist/cli.mjs'), path('./decoys.ts')] },
} });
const out = path(`./out/${new Date().toISOString().replace(/[:.]/g, '-')}/`);
mkdirSync(out, { recursive: true });
const empty = mkdtempSync(join(tmpdir(), 'nplab-eval-')); // nothing here to read hints from

async function ask({ question }: Question, model: string): Promise<string> {
  // --restricted: no shell, so no home-made Mie code, and no user settings.
  const child = spawn('claude', ['-p', question + FORMAT, '--model', model, '--restricted',
    '--strict-mcp-config', '--mcp-config', mcpConfig, '--allowedTools', 'mcp__nanophotonics-lab', 'mcp__optics-toolbox',
    '--no-session-persistence', '--output-format', 'stream-json', '--verbose'], {
    cwd: empty, stdio: ['ignore', 'pipe', 'inherit'], timeout: TIMEOUT_MS,
    env: { ...process.env, CLAUDE_CODE_DISABLE_CLAUDE_MDS: '1' }, // the user's own rules would steer the agent
  });
  let transcript = '';
  child.stdout.on('data', (d) => { transcript += d; });
  await once(child, 'close');
  return transcript;
}

interface Run extends Verdict { model: string; id: string; rep: number; covered: boolean }
const only = options.only?.split(',');
const models = options.models.split(',');
const pending = Array.from({ length: Number(options.reps) }, (_, rep) => models.flatMap((model) =>
  questions.filter((q) => !only || only.includes(q.id)).map((question) => ({ question, model, rep: rep + 1 })))).flat();
const total = pending.length;
const runs: Run[] = [];

await Promise.all(Array.from({ length: Number(options.parallel) }, async () => {
  for (let job = pending.shift(); job; job = pending.shift()) {
    const { question, model, rep } = job;
    const transcript = await ask(question, model);
    writeFileSync(join(out, `${model}-${question.id}-${rep}.jsonl`), transcript);
    const run = { model, id: question.id, rep, covered: question.expected !== null, ...judge(question, transcript) };
    runs.push(run);
    console.log(`${runs.length}/${total} ${run.outcome.padEnd(5)} ${model} ${run.id} #${rep}: ${run.reason}`);
  }
}));
rmSync(empty, { recursive: true, force: true });

let ok = runs.every((r) => r.outcome !== 'error');
console.log(`\n${runs.filter((r) => r.outcome === 'error').length} broken runs`);
for (const model of models) {
  for (const covered of [true, false]) {
    const group = runs.filter((r) => r.model === model && r.covered === covered && r.outcome !== 'error');
    if (!group.length) continue;
    const passed = group.filter((r) => r.outcome === 'pass').length;
    const hopeless = [...new Set(group.map((r) => r.id))].filter((id) => group.every((r) => r.id !== id || r.outcome === 'fail'));
    const good = passed / group.length >= THRESHOLD && !hopeless.length;
    ok &&= good;
    console.log(`${good ? 'PASS' : 'FAIL'} ${model}, ${covered ? 'covered' : 'not covered'}: ${passed}/${group.length}${hopeless.length ? `; always fails ${hopeless.join(', ')}` : ''}`);
  }
}
const cost = runs.reduce((sum, r) => sum + r.costUsd, 0);
console.log(`Cost at API prices: $${cost.toFixed(2)}. Transcripts: ${out}`);
writeFileSync(join(out, 'summary.json'), JSON.stringify({ ok, cost, runs }, null, 1));
process.exitCode = ok ? 0 : 1;
