"""
Generator of ``files/nfwe_kernel_references.npz``, the references of ``test_kernel_compiled.py`` (not a test; pytest
does not collect it). Needs mpmath.

Points: the unit elliptical NFW (kappa_s = r_s = 1, centre 0) at five regions of 1,500 points each, drawn with
``numpy.random.default_rng(1)`` in this order (the regions of the research project's
``test_nfw_kernel_compiled.py``):

- ``switch_q_near1``: 0.97 < xi < 0.995 (the kernel's branch switch), 1 - q log-uniform in [1e-16, 1e-2];
- ``switch_q_any``:   0.97 < xi < 0.995, q uniform in [0.2, 1];
- ``xi_0.9_1.1``:     0.9 < xi < 1.1, q from either of the two above;
- ``inner``:          1e-10 < xi < 0.9 (log-uniform), q either;
- ``outer``:          1.1 < xi < 1e3 (log-uniform), q either;

xi^2 = x'^2 + y'^2 / q^2 in the profile frame, frame angle uniform, position angle phi uniform in [-180, 180] deg. The
fp64 sky point (dy, dx) is the stored input.

Reference: the deflection of the exact model at the stored fp64 sky point, evaluated with mpmath at 50 digits: the sky
point rotated into the frame in 50 digits, the Heyrovsky & Karamazov (2024) closed form in complex arithmetic
(``closed_alpha`` below; the research project checked it against independent Keeton (2001) integrals to 1e-32), rotated
back in 50 digits. Stored as double-double: ``ref_*_hi`` = the nearest double, ``ref_*_lo`` = the nearest double of the
remainder.

Measured (2026-12-03, JAX 0.12.0.1, CPU, PyAutoLens#909 port): the worst kernel error over these points and three
compiled forms of the test was 71.1 eps CA (form a); over seeds 1 to 5 and 200,000 adversarial points (0.97 < xi < 0.995, 1 - q < 1e-3) and
four compiled forms the worst was 84.5 eps CA, against NFWE_NOISE_FACTOR = 512 (CA = the table's global sup |alpha|
for the profile's q). The test asserts error <= 256 eps CA (half the allowance).

usage: python make_kernel_references.py [--workers 8]
"""

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "files" / "nfwe_kernel_references.npz"
N_PER_REGION = 1500
SEED = 1
REGIONS = (
    ("switch_q_near1", 0.97, 0.995, False, "near1"),
    ("switch_q_any", 0.97, 0.995, False, "any"),
    ("xi_0.9_1.1", 0.9, 1.1, False, "both"),
    ("inner", 1e-10, 0.9, True, "both"),
    ("outer", 1.1, 1e3, True, "both"),
)


def draw(rng, n, lo, hi, logu, qmode):
    if qmode == "near1":
        q = 1 - 10 ** rng.uniform(-16, -2, n)
    elif qmode == "any":
        q = rng.uniform(0.2, 1.0, n)
    else:
        q = np.where(
            rng.random(n) < 0.5,
            1 - 10 ** rng.uniform(-16, -2, n),
            rng.uniform(0.2, 1.0, n),
        )
    xi = (
        10 ** rng.uniform(math.log10(lo), math.log10(hi), n)
        if logu
        else rng.uniform(lo, hi, n)
    )
    th = rng.uniform(0, 2 * np.pi, n)
    xf, yf = xi * np.cos(th), q * xi * np.sin(th)
    phi = rng.uniform(-180, 180, n)
    c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
    dx, dy = c * xf - s * yf, s * xf + c * yf
    return q, phi, dx, dy


def closed_alpha(x, y, q, dps=60):
    """(alpha_x', alpha_y') of the unit elliptical NFW in its frame (HK24 closed form, complex arithmetic)."""
    import mpmath as mp

    with mp.workdps(dps):
        x, y, q = mp.mpf(x), mp.mpf(y), mp.mpf(q)
        e2 = 1 - q * q
        z = mp.mpc(x, y)
        if x == 0 and y == 0:
            return mp.mpf(0), mp.mpf(0)
        xi = mp.sqrt(x * x + y * y / (q * q))
        s = 1 - xi * xi
        if abs(s) < mp.mpf("1e-20"):
            F = mp.fsum(s**k / (2 * k + 1) for k in range(0, 10))
        elif s > 0:
            F = mp.log((1 + mp.sqrt(s)) / xi) / mp.sqrt(s)
        else:
            F = mp.atan(mp.sqrt(-s)) / mp.sqrt(-s)
        den = q * x * x + y * y
        f3 = mp.atan(x * y * (1 - q) / den) if den != 0 else mp.mpf(0)
        N = F * mp.mpc(q * q * x, y) + q * z * (
            mp.log(abs(z)) - mp.log(1 + q) - 1j * f3
        )
        a = 4 * N / (z * z - e2)
        return a.real, -a.imag


def reference(args):
    """Double-double (y_hi, y_lo, x_hi, x_lo) of the sky deflection at one stored point."""
    import mpmath as mp

    dx, dy, q, phi = args
    mp.mp.dps = 50
    ph = mp.mpf(phi) * mp.pi / 180
    cm, sm = mp.cos(ph), mp.sin(ph)
    xr = cm * mp.mpf(dx) + sm * mp.mpf(dy)
    yr = -sm * mp.mpf(dx) + cm * mp.mpf(dy)
    ax, ay = closed_alpha(xr, yr, q, dps=50)
    out = []
    for v in (sm * ax + cm * ay, cm * ax - sm * ay):
        hi = float(v)
        out += [hi, float(v - mp.mpf(hi))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    cols = {k: [] for k in ("q", "phi", "dx", "dy", "region")}
    for i, (_name, lo, hi, logu, qmode) in enumerate(REGIONS):
        q, phi, dx, dy = draw(rng, N_PER_REGION, lo, hi, logu, qmode)
        for k, v in (("q", q), ("phi", phi), ("dx", dx), ("dy", dy)):
            cols[k].append(v)
        cols["region"].append(np.full(N_PER_REGION, i, np.int8))
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    with Pool(a.workers) as pool:
        ref = np.array(
            pool.map(
                reference,
                list(
                    zip(
                        cols["dx"].tolist(),
                        cols["dy"].tolist(),
                        cols["q"].tolist(),
                        cols["phi"].tolist(),
                    )
                ),
                chunksize=64,
            )
        )
    np.savez_compressed(
        OUT,
        **cols,
        region_names=np.array([r[0] for r in REGIONS]),
        ref_y_hi=ref[:, 0],
        ref_y_lo=ref[:, 1],
        ref_x_hi=ref[:, 2],
        ref_x_lo=ref[:, 3],
    )
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(ref)} points)")


if __name__ == "__main__":
    main()
