"""Reference values for packages/api, independent of the TypeScript engine.

Textbook coefficients (Bohren & Huffman, Absorption and Scattering of Light by
Small Particles, eq. 4.53) from arbitrary-precision Bessel functions, with
SciPy's not-a-knot spline for the permittivity. Only the tabulated n,k in
src/data/optical-constants.ts is shared with the site.

usage: uv run --no-project --with mpmath==1.4.1 --with scipy==1.18.1 python scripts/mie_sphere_fixture.py
"""
import json
import re
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.interpolate import CubicSpline

mp.mp.dps = 40
HC = 1239.841984  # eV nm, same constant as the web
ROOT = Path(__file__).resolve().parent.parent

CASES = {
    "gold_in_water": dict(material="au", radius_nm=50, n_host=1.33,
                          wavelength_nm=dict(min=300, max=900, points=61)),
    "silicon_in_air": dict(material="si", radius_nm=100, n_host=1,
                           wavelength_nm=dict(min=400, max=800, points=51)),
    "eps10_in_air": dict(material="custom", epsilon=10, radius_nm=100, n_host=1,
                         wavelength_nm=dict(min=400, max=1200, points=51)),
    "silver_in_air": dict(material="ag", radius_nm=30, n_host=1,
                          wavelength_nm=dict(min=300, max=800, points=51)),
    "aluminium_in_water": dict(material="al", radius_nm=40, n_host=1.33,
                               wavelength_nm=dict(min=200, max=700, points=51)),
    "titania_in_air": dict(material="tio2", radius_nm=100, n_host=1,
                           wavelength_nm=dict(min=350, max=850, points=51)),
    # Corner of the contract: size parameter x = 78.5 at 100 nm.
    "large_high_index": dict(material="custom", epsilon=50, radius_nm=500, n_host=2.5,
                             wavelength_nm=dict(min=100, max=1000, points=50)),
}
# The engine starts its downward recurrence only 16 orders above |m|x, which
# costs up to 3e-5 when |m|x is in the hundreds.
TOLERANCE = {"large_high_index": 1e-4}


def table(material):
    text = (ROOT / "src/data/optical-constants.ts").read_text()
    block = re.search(rf"^  {material}: \{{.*?^  \}},", text, re.S | re.M).group(0)
    return np.array([[float(v) for v in row.split(",")]
                     for row in re.findall(r"\[([\d.]+, [\d.]+, [\d.]+)\]", block)])


def index_function(case):
    if case["material"] == "custom":
        return lambda lam: mp.sqrt(case["epsilon"])
    t = table(case["material"])[::-1]
    spline = CubicSpline(HC / (t[:, 0] * 1000), (t[:, 1] + 1j * t[:, 2]) ** 2)
    return lambda lam: mp.sqrt(mp.mpc(complex(spline(HC / lam))))


def psi(n, z):
    return mp.sqrt(mp.pi * z / 2) * mp.besselj(n + 0.5, z)


def xi(n, z):
    return mp.sqrt(mp.pi * z / 2) * mp.hankel1(n + 0.5, z)


def deriv(f, n, z):
    return f(n - 1, z) - n * f(n, z) / z


def cross_sections(index, n_host, radius, lam):
    k = 2 * mp.pi * mp.mpf(n_host) / mp.mpf(lam)
    x, m = k * radius, index / mp.mpf(n_host)
    sca = ext = mp.mpf(0)
    for n in range(1, int(x + 4 * mp.cbrt(x) + 2) + 12):
        pm, dpm = psi(n, m * x), deriv(psi, n, m * x)
        px, dpx = psi(n, x), deriv(psi, n, x)
        hx, dhx = xi(n, x), deriv(xi, n, x)
        a = (m * pm * dpx - px * dpm) / (m * pm * dhx - hx * dpm)
        b = (pm * dpx - m * px * dpm) / (pm * dhx - m * hx * dpm)
        sca += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
        ext += (2 * n + 1) * mp.re(a + b)
    f = 2 * mp.pi / k ** 2
    return float(f * sca), float(f * ext)


def main():
    cases = []
    for name, case in CASES.items():
        w, index = case["wavelength_nm"], index_function(case)
        rows = []
        for i in range(w["points"]):
            lam = w["min"] + (w["max"] - w["min"]) * i / (w["points"] - 1)
            rows.append(json.dumps([lam, *cross_sections(index(lam), case["n_host"], case["radius_nm"], lam)]))
        cases.append(f'  "{name}": {{\n   "input": {json.dumps(case)},\n'
                     f'   "tolerance": {TOLERANCE.get(name, 1e-9)},\n   "rows": [\n    '
                     + ",\n    ".join(rows) + "\n   ]\n  }")
    header = ' "generator": "scripts/mie_sphere_fixture.py",\n "columns": ["wavelength_nm", "csca_nm2", "cext_nm2"],\n'
    (ROOT / "packages/api/mie-sphere.fixture.json").write_text(
        "{\n" + header + ' "cases": {\n' + ",\n".join(cases) + "\n }\n}\n")


if __name__ == "__main__":
    main()
