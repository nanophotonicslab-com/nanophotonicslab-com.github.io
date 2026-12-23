# Nanophotonics Lab MCP server (local)

Lets an AI agent run the calculation in [`packages/api`](../api/) over the
[Model Context Protocol](https://modelcontextprotocol.io). It offers one read-only tool,
`mie_sphere`: scattering, extinction and absorption cross-sections of a homogeneous sphere
versus wavelength. The schemas, limits and numbers are the API's. It runs on your machine:
nothing here is deployed with the site.

To add it to Claude Code, from the root of this repository and after `npm install`:

```sh
claude mcp add nanophotonics-lab -- "$PWD/node_modules/.bin/tsx" "$PWD/packages/mcp/server.ts"
```

Any other MCP host takes the same command and argument, as absolute paths. Do not start it
through `npm run`: npm prints a banner on stdout, which carries the protocol.

Then ask in plain words, for example: *what is the absorption cross-section at 550 nm of a
gold sphere 100 nm in diameter, in water?* The answer is 20 951 nm².

What the agent reads to choose and call the tool is `DESCRIPTION` in `server.ts`. If you
change the scope of the API, change that text too: it says what the tool does **not** cover.
