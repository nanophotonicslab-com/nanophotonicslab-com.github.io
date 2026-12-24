/**
 * Compare the API with the page: open each fixture case in a headless Chrome,
 * take the CSV the page's own button exports, and compare every value.
 *
 *   npm run check:api-web                               # the live site
 *   npm run check:api-web -- http://localhost:4321      # a local build or dev server
 *
 * A local check, not a CI gate. Uses the Chrome already on the machine;
 * set CHROME_PATH to choose another.
 */
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { mieSphere } from './index';
import fixture from './mie-sphere.fixture.json';

const SITE = 'https://nanophotonicslab.com';
const base = (process.argv[2] ?? SITE).replace(/\/$/, '');
const TIMEOUT_MS = 30_000;
/** CSV column order, with the decimals the page prints. */
const COLUMNS = [
  ['wavelength_nm', 4], ['energy_eV', 6], ['csca_nm2', 6], ['cext_nm2', 6], ['cabs_nm2', 6], ['qsca', 8],
] as const;

async function captureCsv(browser: string, url: string): Promise<string> {
  const tab = await (await fetch(`${browser}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((ok, ko) => { ws.onopen = ok; ws.onerror = ko; });
  let id = 0;
  const waiting = new Map<number, (message: any) => void>();
  ws.onmessage = ({ data }) => { const m = JSON.parse(data); waiting.get(m.id)?.(m); };
  const cdp = (method: string, params = {}) => new Promise<any>((ok) => {
    waiting.set(++id, ok);
    ws.send(JSON.stringify({ id, method, params }));
  });
  const read = async (expression: string) => (await cdp('Runtime.evaluate', { expression })).result?.result?.value;

  await cdp('Network.enable');
  await cdp('Network.setBlockedURLs', { urls: ['*umami*'] }); // stay out of the site's analytics
  await cdp('Page.enable');
  // Keep the CSV in memory instead of downloading it.
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `
    const make = URL.createObjectURL.bind(URL);
    URL.createObjectURL = (b) => { b.text().then((t) => { window.__csv = t; }); return make(b); };
    HTMLAnchorElement.prototype.click = function () {};
  ` });
  await cdp('Page.navigate', { url });
  for (let i = 0; i < 60; i++) {
    await sleep(250);
    if (await read(`document.readyState === 'complete' && !!document.getElementById('dl-csv')`)) break;
  }
  await sleep(1500); // the page restores the hash and recomputes on animation frames
  await read(`document.getElementById('dl-csv').click()`);
  for (let i = 0; i < 20; i++) {
    const csv = await read('window.__csv');
    if (csv) { ws.close(); return csv; }
    await sleep(250);
  }
  throw new Error(`no CSV from ${url}`);
}

const profile = mkdtempSync(join(tmpdir(), 'nplab-chrome-'));
const chrome = spawn(process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
  '--disable-extensions', '--disable-sync', '--disable-breakpad', '--use-mock-keychain', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });
const closed = new Promise((ok) => chrome.on('close', ok));

try {
  const browser = await new Promise<string>((ok, ko) => {
    let log = '';
    chrome.stderr.on('data', (d) => {
      log += d;
      const m = log.match(/ws:\/\/([^/]+)\/devtools/);
      if (m) ok(`http://${m[1]}`);
    });
    chrome.on('error', ko);
    chrome.on('exit', () => ko(new Error(`Chrome exited early: ${log}`)));
  });
  // One tab at a time: Chrome stops animation frames in background tabs, and the
  // page computes on them.
  for (const [name, { input }] of Object.entries(fixture.cases)) {
    const { web_url, data } = mieSphere(input);
    const url = web_url.replace(SITE, base);
    const csv = await Promise.race([
      captureCsv(browser, url),
      sleep(TIMEOUT_MS, null, { ref: false }).then(() => { throw new Error(`timed out on ${url}`); }),
    ]);
    const rows = csv.trim().split('\n').slice(3).map((l) => l.split(',').map(Number));
    let differ = 0;
    data.forEach((row, i) => COLUMNS.forEach(([key, decimals], j) => {
      const web = rows[i]?.[j] ?? NaN;
      // One unit in the last printed decimal: rounding may fall either way.
      if (!(Math.abs(row[key] - web) <= 10 ** -decimals)) differ++;
    }));
    const ok = rows.length === data.length && differ === 0;
    if (!ok) process.exitCode = 1;
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${rows.length} rows, ${differ} values differ`);
  }
} finally {
  chrome.kill();
  await closed;
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
