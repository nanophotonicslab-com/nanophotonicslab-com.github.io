/**
 * Bundles the server and everything it imports into dist/server.mjs, so that
 * neither npm nor Claude Desktop has to install dependencies, and stages the
 * folder that becomes the Claude Desktop bundle (.mcpb).
 */
import { build } from 'esbuild';
import { copyFileSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = fileURLToPath(new URL('../../', import.meta.url));
const pkg = JSON.parse(readFileSync(`${here}package.json`, 'utf8'));
const [dist, stage] = [`${here}dist/`, `${here}build/mcpb/`];
for (const dir of [dist, stage]) {
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
}

const { metafile } = await build({
  entryPoints: [`${here}server.ts`],
  outfile: `${dist}server.mjs`,
  absWorkingDir: root,
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node20',
  banner: { js: '#!/usr/bin/env node' },
  metafile: true,
  logLevel: 'warning',
});

// The bundle redistributes its dependencies, so their licences go with it.
const bundled = Object.values(metafile.outputs)[0].inputs;
const packages = new Set(Object.keys(bundled)
  .filter((file) => bundled[file].bytesInOutput > 0)
  .map((file) => file.match(/^(.*node_modules\/(?:@[^/]+\/)?[^/]+)\//)?.[1])
  .filter(Boolean));
const licences = [...packages].sort().map((dir) => {
  const { name, version, license } = JSON.parse(readFileSync(`${root}${dir}/package.json`, 'utf8'));
  const file = readdirSync(`${root}${dir}`).find((f) => /^licen[cs]e/i.test(f));
  if (!file) throw new Error(`${name} is bundled but ships no licence file`);
  return `${name} ${version} (${license})\n\n${readFileSync(`${root}${dir}/${file}`, 'utf8').trim()}\n`;
});
writeFileSync(`${dist}THIRD_PARTY_LICENSES.txt`, licences.join(`\n${'-'.repeat(72)}\n\n`));
copyFileSync(`${root}LICENSE`, `${dist}LICENSE`);


copyFileSync(`${root}public/icon-512.png`, `${stage}icon.png`);
for (const file of readdirSync(dist)) copyFileSync(`${dist}${file}`, `${stage}${file}`);
writeFileSync(`${stage}manifest.json`, `${JSON.stringify({
  manifest_version: '0.3',
  name: 'nanophotonics-lab',
  display_name: 'Nanophotonics Lab',
  version: pkg.version,
  description: pkg.description,
  author: { name: 'Jose Ramon Martinez Saavedra', url: 'https://nanophotonicslab.com' },
  repository: { type: 'git', url: pkg.repository.url.replace(/^git\+/, '') },
  homepage: pkg.homepage,
  license: pkg.license,
  icon: 'icon.png',
  server: {
    type: 'node',
    entry_point: 'server.mjs',
    mcp_config: { command: 'node', args: ['${__dirname}/server.mjs'] },
  },
  tools: [{ name: 'mie_sphere', description: 'Mie scattering, extinction and absorption cross-sections of a homogeneous sphere.' }],
  compatibility: { platforms: ['darwin', 'win32', 'linux'], runtimes: { node: pkg.engines.node } },
}, null, 2)}\n`);
