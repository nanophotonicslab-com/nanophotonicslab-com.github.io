import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { MATURITY, MATURITY_LEVELS, TOOL_MATURITY } from './maturity';
import { TOOL_VERSIONS } from './tool-versions';

const slugs = Object.keys(TOOL_MATURITY);
const read = (path: string) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const pagePath = (slug: string) =>
  [`pages/lab/${slug}.astro`, `pages/lab/${slug}/index.astro`]
    .find(p => existsSync(new URL(`../${p}`, import.meta.url)));

describe('maturity registry', () => {
  it('covers the tools that have a version, and only those', () => {
    expect([...slugs].sort()).toEqual(Object.keys(TOOL_VERSIONS).sort());
  });

  it.each(slugs)('%s: its page shows its own entry', slug => {
    const path = pagePath(slug);
    expect(path).toBeDefined();
    const page = read(path!);
    // the Imaging modules render the panel through SolverDocs
    expect(page).toMatch(slug === 'imaging' ? /<SolverDocs / : new RegExp(`<ModelInfo slug="${slug}">`));
  });

  it.each(slugs)('%s: has a card in the Lab index', slug => {
    expect(read('pages/lab/index.astro')).toContain(`slug: '${slug}'`);
  });

  it('groups the tools as the menu of the Lab does', () => {
    const menu = read('components/LabToolsBar.astro');
    for (const [, family, tools] of menu.matchAll(/label: '([^']+)',\s+tools: \[(.*?)\n    \]/gs)) {
      const listed = [...tools.matchAll(/lab\/([\w-]+)\//g)].map(m => m[1]).sort();
      expect(slugs.filter(s => TOOL_MATURITY[s].family === family).sort(), family).toEqual(listed);
    }
  });

  // The manuscript and the README quote these numbers: changing a label means changing them too.
  it('counts 19 tools: 4 Mature, 10 Stable, 5 Beta', () => {
    expect(MATURITY_LEVELS.map(level => MATURITY[level].label)).toEqual(['Mature', 'Stable', 'Beta']);
    const count = (family?: string) => MATURITY_LEVELS.map(level =>
      slugs.filter(s => TOOL_MATURITY[s].level === level && (!family || TOOL_MATURITY[s].family === family)).length);
    expect(count()).toEqual([4, 10, 5]);
    expect(count('Calculators')).toEqual([3, 3, 0]);
    expect(count('Photonics Lab')).toEqual([1, 6, 0]);
    expect(count('Toolkit')).toEqual([0, 1, 5]);
  });
});
