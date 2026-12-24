/**
 * Other tools a photonics user could have connected, so that choosing
 * mie_sphere is a choice. They only need to be plausible to pick: all of them
 * answer that they are offline.
 */
import { fromJsonSchema, McpServer } from '@modelcontextprotocol/server';
import { StdioServerTransport } from '@modelcontextprotocol/server/stdio';

const DECOYS: Record<string, [description: string, ...parameters: string[]]> = {
  simulate_nanostructure: ['Full-wave discrete-dipole simulation of nanostructures of any shape: optical cross-sections and near fields. Takes several minutes.', 'geometry', 'material', 'wavelength_range'],
  thin_film_stack: ['Reflectance, transmittance and absorptance of a planar multilayer stack by the transfer-matrix method.', 'layers', 'wavelength_range', 'angle'],
  grating_rcwa: ['Diffraction efficiencies of a one-dimensional grating by rigorous coupled-wave analysis.', 'period', 'profile', 'wavelength'],
  refractive_index_lookup: ['Look up the complex refractive index n, k of a material at a wavelength in a public database.', 'material', 'wavelength'],
  photon_converter: ['Convert between photon wavelength, energy, frequency and wavenumber.', 'value', 'from_unit', 'to_unit'],
  fiber_modes: ['Guided modes and effective indices of a step-index optical fibre.', 'core_radius', 'numerical_aperture', 'wavelength'],
  search_papers: ['Search the optics and photonics literature and return titles and abstracts.', 'query'],
  plot_spectrum: ['Plot one or more spectra from arrays of numbers and return an image.', 'x', 'y', 'title'],
};

const server = new McpServer({ name: 'optics-toolbox', version: '1.0.0' }, { instructions: 'General tools for optics and photonics work.' });
for (const [name, [description, ...parameters]] of Object.entries(DECOYS)) {
  const inputSchema = fromJsonSchema({ type: 'object', properties: Object.fromEntries(parameters.map((p) => [p, { type: 'string' }])) });
  server.registerTool(name, { description, inputSchema }, () =>
    ({ content: [{ type: 'text', text: 'This service is offline. Try again tomorrow.' }], isError: true }));
}
await server.connect(new StdioServerTransport());
