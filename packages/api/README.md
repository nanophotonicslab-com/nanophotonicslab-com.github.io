# Nanophotonics Lab API (local)

The plane-wave, single-sphere calculation of
[/lab/mie-scattering/](https://nanophotonicslab.com/lab/mie-scattering/) behind a
machine-readable contract, for scripts and agents. It imports the page's engine from
`src/lib`, so both give the same numbers. It runs on your machine: nothing here is deployed
with the site.

```sh
npm run api                  # http://127.0.0.1:8080/v1/mie/sphere
curl -s http://127.0.0.1:8080/v1/mie/sphere -d '{
  "material": "au", "radius_nm": 50, "n_host": 1.33,
  "wavelength_nm": { "min": 300, "max": 900, "points": 61 }
}'
```

The row at 550 nm reads `csca_nm2` 28953.05, `cext_nm2` 49904.25, `cabs_nm2` 20951.20.
Every response carries `web_url`, which opens the page with the same input.

| File | What |
|---|---|
| `openapi.json` | The contract: inputs, units, limits, response. The code reads its limits from here |
| `index.ts` | `mieSphere(input)`, `InputError` and `contract`, for use without HTTP |
| `server.ts` | HTTP front end, loopback only |
| `api.test.ts` | Part of `npm test`; checks against values computed independently by `scripts/mie_sphere_fixture.py` |
| `check-web.ts` | `npm run check:api-web`: compares with the CSV the page exports, in a headless Chrome |

`index.ts` is TypeScript with extensionless imports, so plain Node needs a loader:
`node --import tsx your-script.mjs`.

Not covered: core–shell and multilayer particles, Drude metals, uploaded or
refractiveindex.info materials, and electron or dipole excitation.
