/** The Python side of the BEM worker: thin glue over the public API of nplab_bem. */
export const SOLVER_PYTHON = `
import json, warnings
import numpy as np
import nplab_bem as nb

def _web_mesh(p):
    if p['shape'] == 'sphere':
        return nb.sphere_mesh(radius=p['radius'], subdivisions=p['subdivisions'])
    return nb.rod_mesh(radius=p['radius'], aspect_ratio=p['aspectRatio'], subdivisions=p['subdivisions'])

def web_mesh(params, reply):
    mesh = _web_mesh(json.loads(params))
    reply(np.asarray(mesh.vertices, dtype=np.float64).ravel(),
          np.asarray(mesh.faces, dtype=np.int32).ravel(), int(mesh.n_faces), int(mesh.n_vertices))

def web_sweep(params, report):
    p = json.loads(params)
    mesh, eps_m = _web_mesh(p), p['epsMedium']
    metal = nb.gold if p['material'] == 'au' else nb.silver
    eps = [metal(lam) for lam in p['wavelengths']]
    # solve() uses 7 points per face below a contrast of 0.5 and 4 above. A sweep that
    # crosses that value keeps 7 throughout, so that the rule adds no step to the spectrum.
    weak = [abs(e / eps_m - 1) < 0.5 for e in eps]
    order = 7 if any(weak) else None
    for lam, e in zip(p['wavelengths'], eps):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nb.solve(mesh, e, eps_medium=eps_m, wavelength=lam, quad_order=order)
            field = [np.ascontiguousarray(r.surface_fields(pol_index=k)[1]) for k in (0, 1)]
        kinds = {w.category.__name__: str(w.message) for w in caught
                 if issubclass(w.category, (UserWarning, RuntimeWarning))}
        report(json.dumps(dict(
            wavelength=lam, extinction=r.extinction_by_pol, scattering=r.scattering_by_pol,
            warnings=[dict(kind=k, text=t) for k, t in kinds.items()])), field[0], field[1])
`;
