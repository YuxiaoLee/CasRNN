"""Mesh check of the 2D screen cavity: level-0 quasi-BIC (no carriers) at a finer uniform mesh.

    python mesh_check.py 2.5          # DX in nm; writes runs/<cav>_dx<DX>/
"""
import os
import sys

import numpy as np

import screen2d as S
import lum_common as lc

dx_nm = float(sys.argv[1])
cav = sys.argv[2] if len(sys.argv) > 2 else 'Q210'
f = 5.0 / dx_nm
assert abs(f - round(f)) < 1e-9, 'DX must divide 5 nm'
f = int(round(f))
S.DX = dx_nm * 1e-9
S.P_CELLS, S.W_CELLS, S.H_CELLS = 200 * f, 100 * f, 80 * f
S.NOTCH = {k: (v[0] * f, v[1] * f) for k, v in S.NOTCH.items()}
S.TOP_CELLS = 20 * f if cav != 'Q740' else 10 * f   # level 0 has no carriers; regions() only
                                                   # needs the top layer thinner than the notch
S.runs_dir = lambda c: os.path.join(S.HERE, 'runs', f'{c}_dx{dx_nm:g}')
os.makedirs(S.runs_dir(cav), exist_ok=True)
fdtd = lc.open_fdtd()
try:
    w, G, res = S.level0(fdtd, cav)
finally:
    fdtd.close()
print(f'{cav} dx {dx_nm:g} nm: lambda0 {2 * np.pi * S.C0 / w * 1e9:.2f} nm, Q {w / G:.1f}, '
      f'resid {res:.1e}', flush=True)
