"""
Refusals of the certified point solver: static (an unsupported profile, mass in two planes, a subclass of a galaxy or
mass field) at call time, and the traced parameter-domain rule (q < 0.2 for the elliptical dPIE and the elliptical
NFW, ra = rs, negative amplitudes), concrete and under ``jax.jit``; fp64 is required. Shear in a mass field, which was
once refused, is solved.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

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


class _MassFieldSubclass(al.MassField):
    """A mass field subclass, refused for the same reason (a ``LineOfSightField`` is one)."""


def _isothermal():
    return al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.05, 0.02), einstein_radius=1.2
    )


def _shear():
    return al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03)


def _tracer_with(*fields, **lens_profiles):
    return al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, mass=_isothermal(), **lens_profiles),
            al.Galaxy(redshift=1.0),
        ],
        fields=list(fields),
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
            _tracer_with(al.MassField(redshift=0.3, shear=_shear())),
            "mass in 2 planes",
        ),
        (
            _tracer_with(_MassFieldSubclass(redshift=0.5, shear=_shear())),
            "unsupported mass field class",
        ),
        (
            _tracer_with(al.MassField(redshift=0.5, sheet=al.mp.MassSheet(kappa=0.1))),
            "unsupported mass profile class",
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
    ids=[
        "power_law",
        "two_planes",
        "field_at_another_redshift",
        "field_subclass",
        "field_profile",
        "galaxy_subclass",
    ],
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


def test__mass_field_is_solved_as_the_same_mass_on_the_lens_galaxy(solver):
    """Including with a second field at the target plane, which does not deflect the light that reaches it."""
    tracer = _tracer_with(
        al.MassField(redshift=0.5, shear=_shear()),
        al.MassField(redshift=1.0, shear=_shear()),
    )

    positions = solver.solve(tracer=tracer, source_plane_coordinate=SOURCE)
    on_galaxy = solver.solve(
        tracer=_tracer_with(shear=_shear()), source_plane_coordinate=SOURCE
    )

    assert len(positions) == 4
    np.testing.assert_allclose(
        np.asarray(positions), np.asarray(on_galaxy), rtol=0, atol=1e-12
    )
    # every image satisfies the tracer's own lens equation, which images found without the shear would not
    traced = np.asarray(tracer.traced_grid_2d_list_from(grid=positions)[-1])
    np.testing.assert_allclose(traced, [SOURCE] * 4, rtol=0, atol=1e-8)


def test__traced_shear_in_a_field_and_traced_h0(solver):
    """
    A model with free shear in a ``MassField`` and a free ``H0``: the jitted fit has the value of the concrete one, and
    its gradient with respect to the shear is its finite difference.
    """
    import autofit as af

    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=_isothermal()),
            source=af.Model(al.Galaxy, redshift=1.0, point_0=al.ps.PointSolved),
        ),
        fields=af.Model(
            al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear)
        ),
        cosmology=af.Model(al.cosmo.FlatLambdaCDM, H0=af.UniformPrior(0.0, 150.0)),
    )
    assert model.prior_count == 3
    values = {"gamma_1": 0.05, "gamma_2": -0.03, "H0": 70.0}
    vector = np.array([values[path[-1]] for path in model.paths])
    shear = [model.paths.index(path) for path in model.paths if path[-1] != "H0"]

    images = solver.solve(
        tracer=_tracer_with(shear=_shear()), source_plane_coordinate=SOURCE
    )
    dataset = al.PointDataset(
        name="point_0",
        positions=al.Grid2DIrregular(np.asarray(images) + 0.01),
        positions_noise_map=al.ArrayIrregular([0.05] * len(images)),
    )

    def log_likelihood(vector, xp=np):
        return al.AnalysisPoint(
            dataset=dataset, solver=solver, use_jax=xp is jnp
        ).log_likelihood_function(model.instance_from_vector(vector, xp=xp))

    value, gradient = jax.jit(
        jax.value_and_grad(lambda vector: log_likelihood(vector, xp=jnp))
    )(jnp.asarray(vector))

    assert float(value) == pytest.approx(float(log_likelihood(vector)), rel=1e-8)
    for index in shear:
        step = np.zeros(3)
        step[index] = 1e-5
        difference = log_likelihood(vector + step) - log_likelihood(vector - step)
        assert abs(difference) > 1e-6
        assert float(gradient[index]) == pytest.approx(difference / 2e-5, rel=1e-4)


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
