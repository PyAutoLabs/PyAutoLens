"""
The NFW-centre screen of the certified solver's finish and of its polar repair.

An NFW centre c solves the implemented lens map whenever beta = c - alpha_rest(c) (alpha_NFW(c) = 0), but it is the
cusp: the kernel's Jacobian there is a convention (the exact magnification tends to 0), so a weak NFW gives a spurious
|mu| of order 10. A Newton point that converges onto c without passing the ball test must not be returned, and its
cell must count as unresolved (the flag). The finish is driven directly with one final cell about c; each test also
runs with the screen switched off (monkeypatched) to show that the point would otherwise be returned.
"""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autoarray as aa
import autolens as al
from autolens.point.solver.certified import adapters as AD
from autolens.point.solver.certified import finish as FN
from autolens.point.solver.certified import solver as S

from test_autolens.point.solver.certified.helpers import ell_comps_from_q, tracer_of

NFW_CENTRE = (0.3, -0.2)
HOST = al.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=0.5, rs=10.0, b0=1.5)
SHEAR = al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02)
NFWS = {
    "spherical": al.mp.NFWSph(centre=NFW_CENTRE, kappa_s=1e-3, scale_radius=5.0),
    "elliptical": al.mp.NFW(
        centre=NFW_CENTRE,
        ell_comps=ell_comps_from_q(0.7, 30.0),
        kappa_s=1e-3,
        scale_radius=5.0,
    ),
}
# a zero-core SIE 5 mas from the NFW centre: its cell is uncertified, so the polar repair runs about it
SIE_NEAR = al.mp.Isothermal(
    centre=(0.304, -0.203), ell_comps=ell_comps_from_q(0.8, 10.0), einstein_radius=0.002
)


def _no_nfw_centres(params):
    return jnp.zeros((0, 2))


def _finish_about_the_nfw_centre(profiles):
    """The finish on one final cell (side s_stop) holding the NFW centre, the source placed so that the centre solves
    the implemented map."""
    rest = [p for p in profiles if p.__class__ not in (al.mp.NFWSph, al.mp.NFW)]
    analysis = AD.analyse(tracer_of(*profiles))
    params = AD.params_from(analysis.profiles, analysis.structure)
    # the repair is off by default (phase 2); this module tests its NFW-centre screen, so it is turned on
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, repair=True
    )
    plan = solver._plan(analysis.structure)
    bounds, lammin = S._bound_objects()

    alpha_rest = sum(
        np.asarray(
            p.deflections_yx_2d_from(grid=aa.Grid2DIrregular([list(NFW_CENTRE)]))
        )[0]
        for p in rest
    )
    beta = jnp.asarray(np.asarray(NFW_CENTRE) - alpha_rest)
    R = float(plan.sides[-1]) / math.sqrt(3)
    g = np.asarray(NFW_CENTRE) + np.array([0.002, -0.001])
    cell = np.stack(
        [g + R * np.array([math.sin(t), math.cos(t)]) for t in (0.3, 2.394, 4.489)]
    )
    V = np.repeat(cell[None], plan.K_newton, 0)
    valid = np.zeros(plan.K_newton, bool)
    valid[0] = True
    dfp = bounds.delta_fp(params, plan.half, 1.0, plan.n_profiles)
    finish = jax.jit(
        lambda p, b, v, m, d: FN.finish(plan, p, p, bounds, lammin, b, 1.0, v, m, d)
    )
    out = finish(params, beta, jnp.asarray(V), jnp.asarray(valid), dfp)
    out = jax.tree_util.tree_map(np.asarray, out)
    at_centre = out["image_valid"] & (
        np.hypot(*(out["images"] - np.asarray(NFW_CENTRE)).T) < 1e-9
    )
    return out, plan, at_centre


def _assert_screened(out, at_centre):
    assert np.hypot(*(out["newton_x"][0] - np.asarray(NFW_CENTRE))) < 1e-12
    assert not out["ball_ok_mask"][0]
    assert (
        abs(out["mu_all"][0]) > 0.1
    )  # the kernel's (spurious) magnification at the cusp
    assert out["atc_mask"][0]
    assert out["unresolved_mask"][0]
    assert int(out["n_unresolved"]) >= 1
    assert not at_centre.any()


def test__newton_point_on_an_elliptical_nfw_centre_is_not_returned_and_flags():
    """The spherical NFW's screen is checked in the repair test below (same finish, plus the repair)."""
    out, _plan, at_centre = _finish_about_the_nfw_centre(
        [HOST, SHEAR, NFWS["elliptical"]]
    )

    _assert_screened(out, at_centre)


def test__without_the_screen_the_nfw_centre_would_be_returned(monkeypatch):
    # spherical only: the elliptical finish costs ~20 s to compile
    monkeypatch.setattr(FN, "_nfw_centres", _no_nfw_centres)

    out, _plan, at_centre = _finish_about_the_nfw_centre(
        [HOST, SHEAR, NFWS["spherical"]]
    )

    assert not out["atc_mask"][0]
    assert at_centre[0]


def test__newton_point_on_a_spherical_nfw_centre_and_the_repair_return_no_point_on_it():
    out, plan, at_centre = _finish_about_the_nfw_centre(
        [HOST, SHEAR, SIE_NEAR, NFWS["spherical"]]
    )

    assert (
        out["images"].shape[0] > plan.K_newton
    )  # the repair ran (zero-core entry present)
    _assert_screened(out, at_centre)


def test__without_the_repair_screen_the_repair_would_return_the_nfw_centre(monkeypatch):
    repair = FN.repair_polar

    def repair_without_nfw_screen(*args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(FN, "_nfw_centres", _no_nfw_centres)
            return repair(*args, **kwargs)

    monkeypatch.setattr(FN, "repair_polar", repair_without_nfw_screen)

    out, plan, at_centre = _finish_about_the_nfw_centre(
        [HOST, SHEAR, SIE_NEAR, NFWS["spherical"]]
    )

    assert out["atc_mask"][0]  # the finish's own screen still holds
    returned = np.nonzero(at_centre)[0]
    assert (
        len(returned) == 1 and returned[0] >= plan.K_newton
    )  # an (uncertified) repair image on the centre
    assert not out["image_certified"][returned[0]]
