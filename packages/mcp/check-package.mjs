/**
 * Builds what users will install, installs it in an empty folder the way they
 * would, and runs the whole test suite against each copy:
 *   - the npm package, through the command npm creates
 *   - the Claude Desktop bundle, through the command in its manifest
 * Leaves both files in build/. Publishes nothing.
 *
 *   npm run check:mcp
 */
import { execFileSync } from 'node:child_process';
import { deepStrictEqual } from 'node:assert';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const MCPB = '@anthropic-ai/mcpb@2.1.2';
const here = fileURLToPath(new URL('.', import.meta.url));
const root = fileURLToPath(new URL('../../', import.meta.url));
const out = join(here, 'build');
const windows = process.platform === 'win32';
const run = (command, args, options = {}) =>
  execFileSync(command, args, { cwd: here, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], ...options });
const npm = (...args) => run('npm', args, { shell: windows }); // npm is a .cmd there
const mcpb = (...args) => run('npx', ['--yes', MCPB, ...args], { shell: windows });

function test(label, target) {
  console.log(`\n${label}: ${target.join(' ')}`);
  execFileSync(process.execPath, [join(root, 'node_modules/vitest/vitest.mjs'), 'run', 'packages/mcp'], {
    cwd: root, stdio: 'inherit', env: { ...process.env, MCP_TARGET: JSON.stringify(target) },
  });
}

const temp = mkdtempSync(join(tmpdir(), 'nplab-mcp-'));
try {
  run(process.execPath, ['build.mjs']);
  const pkg = JSON.parse(readFileSync(join(here, 'package.json'), 'utf8'));

  // npm. --offline proves the package needs nothing else from the registry.
  const [packed] = JSON.parse(npm('pack', '--json', '--ignore-scripts', '--pack-destination', out));
  deepStrictEqual(packed.files.map((f) => f.path).sort(), [
    'README.md', 'dist/LICENSE', 'dist/THIRD_PARTY_LICENSES.txt', 'dist/server.mjs', 'package.json',
  ]);
  const installed = join(temp, 'npm');
  mkdirSync(installed);
  npm('install', '--prefix', installed, '--offline', '--no-audit', '--no-fund', join(out, packed.filename));
  const [bin] = Object.keys(pkg.bin);
  test('npm package', [join(installed, 'node_modules/.bin', windows ? `${bin}.cmd` : bin)]);

  // Claude Desktop. Unpacked and compared, so the packing tool is not trusted blindly.
  const [stage, bundle, unpacked] = [join(out, 'mcpb'), join(out, `nanophotonics-lab-${pkg.version}.mcpb`), join(temp, 'mcpb')];
  mcpb('validate', join(stage, 'manifest.json'));
  mcpb('pack', stage, bundle);
  mcpb('unpack', bundle, unpacked);
  const contents = (dir) => readdirSync(dir).sort().map((f) => [f, readFileSync(join(dir, f), 'base64')]);
  deepStrictEqual(contents(unpacked), contents(stage));
  const { command, args } = JSON.parse(readFileSync(join(unpacked, 'manifest.json'), 'utf8')).server.mcp_config;
  test('Claude Desktop bundle', [command === 'node' ? process.execPath : command, ...args.map((a) => a.replace('${__dirname}', unpacked))]);

  console.log(`\nBoth packages pass. They are in ${out}`);
} finally {
  rmSync(temp, { recursive: true, force: true });
}
