/**
 * The server the tests talk to: the source by default, or the command in
 * MCP_TARGET (a JSON array). check-package.mjs uses the latter to run the same
 * tests against the npm package and the Claude Desktop bundle once installed.
 */
import { fileURLToPath } from 'node:url';

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));

export const [command, ...args]: string[] = process.env.MCP_TARGET
  ? JSON.parse(process.env.MCP_TARGET)
  : [process.execPath, path('../../node_modules/tsx/dist/cli.mjs'), path('./server.ts')];
