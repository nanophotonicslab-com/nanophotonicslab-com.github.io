/**
 * MCP server (stdio) that lets an agent run the calculation in packages/api.
 * It holds no physics and no limits of its own: both schemas and the result
 * come from there. What it adds is for the agent: the text it reads to decide
 * when and how to call the tool, and the largest value of each cross-section.
 */
import { fromJsonSchema, McpServer, type jsonSchemaValidator } from '@modelcontextprotocol/server';
import { StdioServerTransport } from '@modelcontextprotocol/server/stdio';
import { contract, InputError, mieSphere } from '../api/index';
import { version } from './package.json';

// OpenAPI 3.1 schemas are JSON Schema; only the root of the references changes.
const { schemas } = JSON.parse(
  JSON.stringify(contract).replaceAll('#/components/schemas/', '#/$defs/'),
).components;

const DESCRIPTION = `Compute how a single homogeneous sphere scatters and absorbs light: exact Mie scattering, extinction and absorption cross-sections (nm^2) and scattering efficiency versus wavelength. Same engine and numbers as nanophotonicslab.com/lab/mie-scattering.

Use it for any quantitative question about the optical response of a spherical nanoparticle (gold, silver, silicon, aluminium, TiO2, or a constant real permittivity) in a transparent medium: cross-section at a wavelength, plasmon or Mie resonance position, spectrum, absorption versus scattering. Prefer it to estimating or to writing your own Mie code.

Do not use it for core-shell or multilayer particles, rods or other shapes, dimers, substrates, absorbing media, other materials, near fields, angular patterns or electron-beam excitation. Say it is not covered instead of approximating with a sphere.

How to call it:
- radius_nm is the RADIUS. Halve a diameter first, and convert to nm.
- n_host is the refractive index of the medium: 1 for air or vacuum, 1.33 for water.
- wavelength_nm is the vacuum wavelength grid. For one wavelength L use {min: L, max: L+1, points: 50} and read the first row. For a visible spectrum use {min: 300, max: 900, points: 61}. Every point adds a row to the answer: stay at 200 points or fewer unless the user needs more.
- epsilon goes only with material "custom".

Reading the result: "data" has one row per wavelength and "units" gives the units. "peaks" has the largest value of each cross-section on the grid; take maxima from there, not by scanning "data". A peak is only as precise as the grid step (repeat on a narrower range to refine it), and one with at_edge true may continue outside the range. Pass on any "warnings". Give the user "web_url", which opens the same calculation on the web. On an input error the answer names the field to fix.`;

const server = new McpServer(
  { name: 'nanophotonics-lab', version },
  { instructions: 'Nanophotonics Lab calculations. Use for quantitative questions about light scattering, absorption or extinction by a spherical nanoparticle (Mie theory, plasmon resonance, cross-sections).' },
);

// Input is checked once, by the API: its errors name the field and list what is
// allowed, where the SDK's say only that something is wrong with "data".
const checkedByApi: jsonSchemaValidator = {
  getValidator: () => (input) => ({ valid: true, data: input as never, errorMessage: undefined }),
};

// Models misread long tables: asked for a maximum, one took the first local
// peak out of 200 rows every time (evals/, silicon-peak).
const PEAK_COLUMNS = ['csca_nm2', 'cext_nm2', 'cabs_nm2'] as const;
const peakSchema = {
  type: 'object',
  required: ['wavelength_nm', 'value', 'at_edge'],
  properties: {
    wavelength_nm: { type: 'number' },
    value: { type: 'number' },
    at_edge: { type: 'boolean', description: 'The largest value is at an end of the grid, so it may not be a peak' },
  },
};
const outputSchema = {
  ...schemas.MieSphereResponse,
  required: [...schemas.MieSphereResponse.required, 'peaks'],
  properties: {
    ...schemas.MieSphereResponse.properties,
    peaks: {
      type: 'object',
      description: 'Largest value of each cross-section on the grid',
      required: PEAK_COLUMNS,
      properties: Object.fromEntries(PEAK_COLUMNS.map((column) => [column, peakSchema])),
    },
  },
  $defs: schemas,
};

function withPeaks({ data, ...rest }: ReturnType<typeof mieSphere>) {
  const peaks = Object.fromEntries(PEAK_COLUMNS.map((column) => {
    const i = data.reduce((best, row, j) => (row[column] > data[best][column] ? j : best), 0);
    return [column, { wavelength_nm: data[i].wavelength_nm, value: data[i][column], at_edge: i === 0 || i === data.length - 1 }];
  }));
  return { ...rest, peaks, data }; // before the long table, where it is seen first
}

const text = (body: unknown) => [{ type: 'text' as const, text: JSON.stringify(body) }];

server.registerTool('mie_sphere', {
  title: 'Mie cross-sections of a sphere (Nanophotonics Lab)',
  description: DESCRIPTION,
  inputSchema: fromJsonSchema(schemas.MieSphereRequest, checkedByApi),
  outputSchema: fromJsonSchema(outputSchema),
  annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
}, (input) => {
  try {
    const result = withPeaks(mieSphere(input));
    return { content: text(result), structuredContent: result };
  } catch (e) {
    if (!(e instanceof InputError)) throw e;
    return { content: text({ error: { field: e.field, message: e.message } }), isError: true };
  }
});

await server.connect(new StdioServerTransport());
