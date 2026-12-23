/**
 * HTTP front end for the calculation in index.ts, on the loopback interface only.
 * Run with: npm run api -- [port]      (default 8080)
 */
import http from 'node:http';
import { pathToFileURL } from 'node:url';
import { InputError, mieSphere } from './index';

const MAX_BODY = 10_000;

export function createServer(): http.Server {
  return http.createServer(async (req, res) => {
    const send = (status: number, body: unknown) => {
      res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify(body));
    };
    const error = (status: number, field: string, message: string) => send(status, { error: { field, message } });
    if (req.url !== '/v1/mie/sphere') return error(404, 'path', 'unknown route');
    if (req.method !== 'POST') return error(405, 'method', 'use POST');
    try {
      let raw = '';
      for await (const chunk of req) {
        raw += chunk;
        if (raw.length > MAX_BODY) return error(413, 'body', 'too large');
      }
      let input: unknown;
      try { input = JSON.parse(raw); } catch { throw new InputError('body', 'is not valid JSON'); }
      send(200, mieSphere(input));
    } catch (e) {
      if (e instanceof InputError) return error(400, e.field, e.message);
      console.error(e);
      error(500, 'server', 'internal error');
    }
  });
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const port = Number(process.argv[2] ?? 8080);
  createServer().listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}/v1/mie/sphere`));
}
