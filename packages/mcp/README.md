# Nanophotonics Lab MCP server

Lets an AI agent compute how a sphere scatters and absorbs light, with the engine behind
[nanophotonicslab.com](https://nanophotonicslab.com/lab/mie-scattering/). It speaks the
[Model Context Protocol](https://modelcontextprotocol.io) and offers one read-only tool,
`mie_sphere`: exact Mie scattering, extinction and absorption cross-sections of a
homogeneous sphere versus wavelength.

It runs on your machine. It needs no account, opens no network connection and reads no files.

## Install

**Claude Desktop:** open `nanophotonics-lab-<version>.mcpb`.

**Claude Code** (Node 20 or later):

```sh
claude mcp add nanophotonics-lab -- npx -y @nanophotonicslab/mcp
```

**Any other MCP host:** command `npx`, arguments `-y @nanophotonicslab/mcp`.

Then ask in plain words, for example: *what is the absorption cross-section at 550 nm of a
gold sphere 100 nm in diameter, in water?* The answer is 20 951 nm².

## What it covers

| | |
|---|---|
| Material | gold, silver, silicon, aluminium, TiO₂, or a constant real permittivity from 1 to 50 |
| Radius | 10 to 500 nm |
| Medium | transparent, refractive index 1 to 2.5 |
| Wavelength | 100 to 10 000 nm in vacuum, 50 to 4000 points |

Outside a material's measured range the end value is held, and the answer says so. It does
not cover core–shell particles, other shapes, substrates, near fields or electron beams.

Every answer carries a link that opens the same calculation on the site. The numbers are
those of the site when this version was released.

## Development

The calculation, its limits and its schemas live in [`packages/api`][api]; this package adds
the text an agent reads to choose and call the tool, `DESCRIPTION` in `server.ts`. If the
scope of the API changes, change that text too.

| Command, from the repository root | What it checks |
|---|---|
| `npm test` | The server from source: contract, random and broken input, load, protocol versions |
| `npm run check:mcp` | The same tests on the npm package and the Claude Desktop bundle, built and installed in an empty folder. Leaves both in `packages/mcp/build/` |
| `npm run eval:mcp` | Whether real agents choose the tool, get the number right and leave it alone when it does not apply. Runs on your Claude account and costs money |

To release: change `version` in `package.json`, run `check:mcp` and `eval:mcp`, publish the
`.tgz` from `build/` with `npm publish <file>` and attach the `.mcpb` to a GitHub release.

[api]: https://github.com/nanophotonicslab-com/nanophotonicslab-com.github.io/tree/main/packages/api
