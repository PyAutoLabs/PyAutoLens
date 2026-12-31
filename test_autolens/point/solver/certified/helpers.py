"""
Shared helpers of the certified point solver tests (not a test module).
"""

import json
import math
from pathlib import Path

import numpy as np

import autogalaxy as ag
import autolens as al

FILES = Path(__file__).resolve().parent / "files"


def ell_comps_from_q(q, angle_deg=0.0):
    """ell_comps of an axis ratio q at a position angle (the library's convention, fac = (1 - q) / (1 + q))."""
    fac = (1.0 - q) / (1.0 + q)
    a = math.radians(2.0 * angle_deg)
    return (fac * math.sin(a), fac * math.cos(a))


def tracer_of(*mass_profiles, lens_redshift=0.5, source_redshifts=(1.0,)):
    """A tracer with every mass profile in one lens galaxy and empty source galaxies at the given redshifts."""
    lens = al.Galaxy(
        redshift=lens_redshift, **{f"mass_{i}": p for i, p in enumerate(mass_profiles)}
    )
    return al.Tracer(
        galaxies=[lens] + [al.Galaxy(redshift=z) for z in source_redshifts]
    )


def isothermal_shear_tracer(einstein_radius=1.6):
    return tracer_of(
        al.mp.Isothermal(
            centre=(0.0, 0.0),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=30.0),
            einstein_radius=einstein_radius,
        ),
        al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02),
    )


def solve_and_result_from(solver, **kwargs):
    """
    The positions of ``solver.solve`` and the ``solve_result`` they came from.

    ``solve`` makes the ``solve_result`` call itself. A traced test which calls both compiles the whole search twice.
    """
    results = []
    solve_result = solver.solve_result

    def recorded(**kwargs):
        results.append(solve_result(**kwargs))
        return results[-1]

    solver.solve_result = recorded
    try:
        positions = solver.solve(**kwargs)
    finally:
        del solver.solve_result

    (result,) = results
    return positions, result


def load_problem(name):
    return json.loads((FILES / f"{name}.json").read_text())


def tracer_from_record(record):
    """The tracer of a regression file (galaxies and cosmology), built through the public library classes."""
    out = []
    for g in record["galaxies"]:
        kwargs = {
            f"mass_{i}": getattr(al.mp, m["class"])(
                **{
                    k: (tuple(v) if isinstance(v, list) else v)
                    for k, v in m["kwargs"].items()
                }
            )
            for i, m in enumerate(g["mass"])
        }
        out.append(al.Galaxy(redshift=g["redshift"], **kwargs))
    cosmology = getattr(ag.cosmology, record["cosmology"]["class"])(
        **record["cosmology"]["kwargs"]
    )
    return al.Tracer(galaxies=out, cosmology=cosmology)


def match_one_to_one(expected, returned, tol):
    """
    Greedy one-to-one matching of expected (n, 2) to returned (m, 2) points by distance. Returns (pairs, unmatched
    expected indices, unmatched returned indices).
    """
    expected = np.asarray(expected, float).reshape(-1, 2)
    returned = np.asarray(returned, float).reshape(-1, 2)
    if len(expected) == 0 or len(returned) == 0:
        return [], list(range(len(expected))), list(range(len(returned)))
    d = np.hypot(*(expected[:, None] - returned[None]).transpose(2, 0, 1))
    pairs, used_e, used_r = [], set(), set()
    for k in np.argsort(d, axis=None):
        i, j = np.unravel_index(k, d.shape)
        if i in used_e or j in used_r or d[i, j] > tol:
            continue
        pairs.append((int(i), int(j), float(d[i, j])))
        used_e.add(i)
        used_r.add(j)
    return (
        pairs,
        [i for i in range(len(expected)) if i not in used_e],
        [j for j in range(len(returned)) if j not in used_r],
    )
