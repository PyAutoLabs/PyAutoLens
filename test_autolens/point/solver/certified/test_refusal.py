"""
Refusals of the certified point solver: static (an unsupported class, mass in two planes, mass fields, a galaxy subclass)
at call time, and the
traced parameter-domain rule (q < 0.2 for the elliptical dPIE and the elliptical NFW, ra = rs, negative amplitudes),
concrete and under ``jax.jit``; fp64 is required.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autogalaxy as ag
import autolens as al
from autolens import exc

from test_autolens.point.solver.certified.helpers import (
    ell_comps_from_q,
    solve_and_result_from,
    tracer_of,
)

SOURCE = (0.05, 0.03)


@pytest.fixture(name="solver", scope="module")
def make_solver():
    """
    Without the local refinement, which is nearly half of what is traced and compiled: no source here is refined,
    because a refused model never is and the valid ones have no cell for it.
    """
    return al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )


class _GalaxySubclass(al.Galaxy):
    """A galaxy subclass: it could deflect differently from the sum of its mass profiles, so it is refused."""


def _isothermal():
    return al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.05, 0.02), einstein_radius=1.2
    )


@pytest.mark.parametrize(
    "tracer, reason",
    [
        (
            tracer_of(
                al.mp.PowerLaw(centre=(0.0, 0.0), einstein_radius=1.2, slope=2.1)
            ),
            "unsupported mass profile class",
        ),
        (
            al.Tracer(
                galaxies=[
                    al.Galaxy(redshift=0.5, mass=_isothermal()),
                    al.Galaxy(
                        redshift=0.8,
                        mass=al.mp.IsothermalSph(
                            centre=(0.5, 0.0), einstein_radius=0.1
                        ),
                    ),
                    al.Galaxy(redshift=1.0),
                ]
            ),
            "mass in 2 planes",
        ),
        (
            al.Tracer(
                galaxies=[
                    al.Galaxy(redshift=0.5, mass=_isothermal()),
                    al.Galaxy(redshift=1.0),
                ],
                fields=[
                    ag.MassField(
                        redshift=0.5,
                        mass=al.mp.IsothermalSph(
                            centre=(0.0, 0.0), einstein_radius=0.6
                        ),
                    )
                ],
            ),
            "mass field",
        ),
        (
            al.Tracer(
                galaxies=[
                    _GalaxySubclass(redshift=0.5, mass=_isothermal()),
                    al.Galaxy(redshift=1.0),
                ]
            ),
            "unsupported galaxy class",
        ),
    ],
    ids=["power_law", "two_planes", "mass_field", "galaxy_subclass"],
)
def test__static_refusal(solver, tracer, reason):
    reasons = solver.refusal_reasons_from(tracer)
    assert any(reason in r for r in reasons)

    with pytest.raises(exc.CertifiedSolverUnsupported, match=reason):
        solver.solve(tracer=tracer, source_plane_coordinate=SOURCE)

    result = solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCE)
    assert bool(result.refused) and bool(result.flag)
    assert result.refusal_reasons == reasons
    assert not np.asarray(result.image_mask).any()
    assert np.all(np.isinf(np.asarray(result.positions)))
    assert any(reason in c for c in result.causes())


def _domain_tracer(q_edpie, q_nfwe, ra, rs, b0, kappa_s):
    """One structure for every domain case: a cored elliptical dPIE and an elliptical NFW."""
    return tracer_of(
        al.mp.dPIEMassB0(
            centre=(0.0, 0.0),
            ell_comps=ell_comps_from_q(q_edpie, 30.0),
            ra=ra,
            rs=rs,
            b0=b0,
        ),
        al.mp.NFW(
            centre=(0.4, -0.3),
            ell_comps=ell_comps_from_q(q_nfwe, 70.0),
            kappa_s=kappa_s,
            scale_radius=8.0,
        ),
    )


VALID = dict(q_edpie=0.7, q_nfwe=0.8, ra=0.1, rs=8.0, b0=1.0, kappa_s=0.1)
CASES = {
    "valid": ({}, False),
    "edpie_q_0.19": ({"q_edpie": 0.19}, True),
    "nfwe_q_0.19": ({"q_nfwe": 0.19}, True),
    "both_q_0.2_exactly": ({"q_edpie": 0.2, "q_nfwe": 0.2}, False),
    "ra_equal_rs": ({"ra": 8.0}, True),
    "edpie_negative_b0": ({"b0": -1.0}, True),
    "nfwe_negative_kappa_s": ({"kappa_s": -0.1}, True),
}


@pytest.fixture(name="under_jit", scope="module")
def make_under_jit(solver):
    """One compiled function for every traced case: (solve_result.refused, solve positions)."""

    def refused_and_positions(values):
        positions, result = solve_and_result_from(
            solver, tracer=_domain_tracer(*values), source_plane_coordinate=SOURCE
        )
        return result.refused, positions.array

    return jax.jit(refused_and_positions)


@pytest.mark.parametrize("case", list(CASES))
def test__traced_domain_rule_under_jit(under_jit, case):
    change, expected = CASES[case]
    kw = {**VALID, **change}
    values = jnp.array(
        [kw[k] for k in ("q_edpie", "q_nfwe", "ra", "rs", "b0", "kappa_s")]
    )

    refused, positions = under_jit(values)

    assert bool(refused) is expected
    # the traced solve fails closed: a refused model gives NaN in every row
    assert bool(np.all(np.isnan(np.asarray(positions)))) is expected


@pytest.mark.parametrize("case", ["edpie_q_0.19", "nfwe_q_0.19"])
def test__concrete_solve_raises_on_domain_refusal(solver, case):
    tracer = _domain_tracer(**{**VALID, **CASES[case][0]})

    with pytest.raises(exc.CertifiedSolverRefused, match="refused"):
        solver.solve(tracer=tracer, source_plane_coordinate=SOURCE)

    result = solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCE)
    assert bool(result.refused) and bool(result.flag)
    assert result.refusal_reasons == ()
    assert not np.asarray(result.image_mask).any()


def test__q_exactly_0p2_is_not_refused_concrete(solver):
    tracer = _domain_tracer(**{**VALID, "q_edpie": 0.2, "q_nfwe": 0.2})

    result = solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCE)

    assert not bool(result.refused)


def test__refused_is_a_fit_exception():
    import autofit as af

    assert issubclass(exc.CertifiedSolverRefused, af.exc.FitException)
    assert not issubclass(exc.CertifiedSolverUnsupported, af.exc.FitException)


def test__x64_off_raises(solver):
    tracer = tracer_of(_isothermal())

    with jax.enable_x64(False):
        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCE)

    assert jax.config.jax_enable_x64


def test__mass_field_was_left_out_before_the_refusal(solver):
    """The field deflects: with it the true images differ by far more than the solver's tolerance from those of the
    galaxies alone, so solving without the refusal would have returned wrong images unflagged.
    """
    lens = al.Galaxy(redshift=0.5, mass=_isothermal())
    field = ag.MassField(
        redshift=0.5, mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=0.6)
    )
    with_field = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)], fields=[field])
    without = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)])
    grid = al.Grid2DIrregular([[1.2, 0.3]])

    shift = np.asarray(with_field.traced_grid_2d_list_from(grid=grid)[-1]) - np.asarray(
        without.traced_grid_2d_list_from(grid=grid)[-1]
    )

    assert np.hypot(*shift[0]) > 0.1
    assert solver.refusal_reasons_from(with_field)
    assert solver.refusal_reasons_from(without) == ()


def _values(**change):
    kw = {**VALID, **change}
    return jnp.array(
        [kw[k] for k in ("q_edpie", "q_nfwe", "ra", "rs", "b0", "kappa_s")]
    )


def test__traced_solve_of_a_refused_model_is_all_nan(under_jit):
    positions = np.asarray(under_jit(_values(q_edpie=0.19))[1])

    assert positions.size and np.all(np.isnan(positions))


def test__traced_solve_of_a_valid_model_is_its_concrete_result(solver, under_jit):
    positions = np.asarray(under_jit(_values())[1])
    result = solver.solve_result(
        tracer=_domain_tracer(**VALID), source_plane_coordinate=SOURCE
    )

    assert not bool(result.flag)
    expected = np.asarray(result.positions)
    np.testing.assert_array_equal(np.isinf(positions), np.isinf(expected))
    np.testing.assert_allclose(positions, expected, rtol=0, atol=1e-10)
    assert not np.isnan(positions).any()


def test__refused_result_returns_no_image_although_its_search_found_some(solver):
    from autolens.point.solver.certified import adapters as AD

    # a negative NFW amplitude: refused, but its search still finds images (q < 0.2 overflows and finds none)
    tracer = _domain_tracer(**{**VALID, "kappa_s": -0.1})
    analysis = AD.analyse(tracer)
    params = AD.params_from(analysis.profiles, analysis.structure)
    raw = solver._solve_batch(
        params, analysis.structure, jnp.asarray([SOURCE]), jnp.ones(1)
    )

    result = solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCE)

    assert bool(raw["refused"][0]) and np.asarray(raw["image_valid"][0]).any()
    assert bool(result.refused) and bool(result.flag)
    assert not np.asarray(result.image_mask).any()
    assert not np.asarray(result.certified).any()
    assert np.all(np.isinf(np.asarray(result.positions)))
    assert np.all(np.isnan(np.asarray(result.magnifications)))
    # a statically refused model of the same kind has the same number of rows, with and without the local refinement
    static = tracer_of(
        al.mp.PowerLaw(centre=(0.0, 0.0), einstein_radius=1.2, slope=2.1)
    )
    refused = solver.solve_result(tracer=static, source_plane_coordinate=SOURCE)
    assert refused.positions.shape == result.positions.shape

    default = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0
    )
    refused = default.solve_result(tracer=static, source_plane_coordinate=SOURCE)
    solved = jax.eval_shape(
        lambda: default.solve_result(
            tracer=tracer_of(_isothermal()), source_plane_coordinate=SOURCE
        )
    )
    assert refused.positions.shape == solved.positions.shape
    assert solved.positions.shape[0] > result.positions.shape[0]
