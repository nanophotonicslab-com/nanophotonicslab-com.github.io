"""Reference values for the Photon, Units and Laser calculators, independent of the TypeScript.

Constants come from SciPy's CODATA 2018 table; SciPy 1.15 and later carry CODATA 2022, so the
version is pinned. Refractive-index derivatives are exact (SymPy) and polynomials are SciPy's.

usage: uv run --no-project --with scipy==1.14.1 --with sympy==1.13.3 python scripts/calculators_fixture.py
"""
import json
from pathlib import Path

import sympy as sp
from scipy import constants as k
from scipy.constants import physical_constants as pc
from scipy.special import eval_genlaguerre, eval_hermite

assert "2018" in k._codata.__doc__ + k.__doc__, "needs a SciPy with CODATA 2018"


def photon(lam_nm):
    lam = lam_nm * 1e-9
    return dict(lam_nm=lam_nm, E_eV=k.h * k.c / lam / k.e, nu_THz=k.c / lam * 1e-12,
                omega_radFs=2 * k.pi * k.c / lam * 1e-15, wvnum_cm1=0.01 / lam, T_fs=lam / k.c * 1e15)


au = {name: pc[f"atomic unit of {key}"][0] for name, key in dict(
    length="length", time="time", mass="mass", energy="energy", charge="charge", current="current",
    efield="electric field", bfield="mag. flux density").items()}
au["power"] = au["energy"] / au["time"]
au["intensity"] = au["energy"] / au["time"] / au["length"] ** 2
au["frequency"] = 1 / au["time"]
statC = 0.1 / k.c  # C, exact by the definition of the Gaussian unit
esu = dict(length=1e-2, time=1, mass=1e-3, energy=1e-7, charge=statC, current=statC, efield=k.c * 1e-4,
           bfield=1e-4, power=1e-7, intensity=1e-3, frequency=1)

SELLMEIER = {  # Malitson 1965; SCHOTT N-BK7
    "sio2": [(0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2), (0.8974794, 9.896161**2)],
    "bk7": [(1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653)],
}


def gvd(mat, lam_nm):
    x = sp.Symbol("x", positive=True)
    n = sp.sqrt(1 + sum(B * x**2 / (x**2 - C) for B, C in SELLMEIER[mat]))
    c = k.c * 1e-9  # µm/fs
    return float((x**3 / (2 * sp.pi * c**2) * sp.diff(n, x, 2)).subs(x, lam_nm / 1000)) * 1000


out = dict(
    source=f"SciPy {__import__('scipy').__version__} (CODATA 2018), SymPy {sp.__version__}",
    photon=[photon(l) for l in (10.6e3, 800, 532, 121.567)],
    au=au, esu=esu,
    gvd=[dict(mat=m, lam=l, fs2_per_mm=gvd(m, l)) for m in SELLMEIER for l in (400, 800, 1550)],
    laguerre=[[p, a, x, float(eval_genlaguerre(p, a, x))] for p, a, x in ((0, 2, .7), (1, 0, 1.3), (3, 2, 2.1), (5, 1, .4))],
    hermite=[[n, x, float(eval_hermite(n, x))] for n, x in ((0, .3), (1, .3), (4, -1.2), (7, .8))],
)
path = Path(__file__).resolve().parent.parent / "src/lib/calculators.fixture.json"
path.write_text(json.dumps(out, indent=1) + "\n")
print(path, out["source"])
