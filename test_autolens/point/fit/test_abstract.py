from types import SimpleNamespace

import numpy as np
import pytest

import autogalaxy as ag
import autolens as al
from autolens.point.fit.abstract import _tracer_is_traced


def test__magnifications_at_positions__multi_plane_calculation(gal_x1_mp):
    g0 = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.0))
    g1 = al.Galaxy(redshift=1.0, point_0=al.ps.PointFlux(flux=1.0))
    g2 = al.Galaxy(redshift=2.0, point_1=al.ps.PointFlux(flux=2.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])

    data = al.ArrayIrregular([1.0])
    noise_map = al.ArrayIrregular([3.0])
    positions = al.Grid2DIrregular([(2.0, 0.0)])

    fit_0 = al.FitFluxes(
        name="point_0",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    od_0 = ag.LensCalc.from_tracer(tracer, use_multi_plane=True, plane_j=1)
    magnification_0 = abs(od_0.magnification_2d_via_hessian_from(grid=positions))

    assert fit_0.magnifications_at_positions[0] == magnification_0

    fit_1 = al.FitFluxes(
        name="point_1",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    od_1 = ag.LensCalc.from_tracer(tracer, use_multi_plane=True, plane_j=2)
    magnification_1 = abs(od_1.magnification_2d_via_hessian_from(grid=positions))

    assert fit_1.magnifications_at_positions[0] == magnification_1

    assert fit_0.magnifications_at_positions[0] != pytest.approx(
        fit_1.magnifications_at_positions.array[0], 1.0e-1
    )


def _sie_tracer_and_positions():
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.0, ell_comps=(0.0, 0.1)
        ),
    )
    source = al.Galaxy(
        redshift=1.0, point_0=al.ps.PointFlux(centre=(0.0, 0.0), flux=1.0)
    )

    tracer = al.Tracer(galaxies=[lens, source])

    # Hand-supplied image positions: outside the critical curve (positive parity, minimum) and inside it
    # (negative parity, saddle point).
    positions = al.Grid2DIrregular([(0.0, 1.8), (0.0, -0.6)])

    return tracer, positions


def _assert_mixed_parity(fit):
    signed = fit.signed_magnifications_at_positions
    unsigned = fit.magnifications_at_positions

    assert isinstance(signed, al.ArrayIrregular)
    assert isinstance(unsigned, al.ArrayIrregular)

    signed = np.asarray(signed.array)
    unsigned = np.asarray(unsigned.array)

    assert signed[0] > 0.0
    assert signed[1] < 0.0
    assert signed == pytest.approx(np.array([2.571428571, -1.2]), 1.0e-4)
    assert (unsigned == np.abs(signed)).all()


def test__signed_magnifications_at_positions__mixed_parity__numpy():
    tracer, positions = _sie_tracer_and_positions()

    fit = al.FitFluxes(
        name="point_0",
        data=al.ArrayIrregular([1.0, 1.0]),
        noise_map=al.ArrayIrregular([1.0, 1.0]),
        positions=positions,
        tracer=tracer,
    )

    _assert_mixed_parity(fit)


def test__signed_magnifications_at_positions__mixed_parity__jax():
    jnp = pytest.importorskip("jax.numpy")

    tracer, positions = _sie_tracer_and_positions()

    fit = al.FitFluxes(
        name="point_0",
        data=al.ArrayIrregular([1.0, 1.0]),
        noise_map=al.ArrayIrregular([1.0, 1.0]),
        positions=positions,
        tracer=tracer,
        xp=jnp,
    )

    assert fit.use_jax is True

    _assert_mixed_parity(fit)

    fit_np = al.FitFluxes(
        name="point_0",
        data=al.ArrayIrregular([1.0, 1.0]),
        noise_map=al.ArrayIrregular([1.0, 1.0]),
        positions=positions,
        tracer=tracer,
    )

    assert np.asarray(fit.signed_magnifications_at_positions.array) == pytest.approx(
        fit_np.signed_magnifications_at_positions.array, 1.0e-8
    )


def test__steps_are_memoised_inside_a_trace_when_the_galaxy_class_is_not_registered_with_jax():
    """
    A likelihood put in `jax.jit` directly, without a `Fitness` which registers the model's classes with JAX: the fit
    must still find that its tracer is traced, or each read of the solve (3 to 8 per likelihood) solves again.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    class UnregisteredGalaxy(al.Galaxy):
        """A class no other test can have registered."""

    def fit_from(einstein_radius):
        return al.FitPositionsSource(
            name="point_0",
            data=al.Grid2DIrregular([(0.0, 1.0), (0.0, 2.0)]),
            noise_map=al.ArrayIrregular([0.5, 1.0]),
            tracer=al.Tracer(
                galaxies=[
                    UnregisteredGalaxy(
                        redshift=0.5,
                        mass=al.mp.IsothermalSph(einstein_radius=einstein_radius),
                    ),
                    al.Galaxy(redshift=1.0, point_0=al.ps.Point(centre=(0.1, 0.1))),
                ]
            ),
            solver=None,
            xp=jnp,
        )

    fit_outside = fit_from(1.6)

    def f(einstein_radius):
        fit = fit_from(einstein_radius)

        assert (
            fit.signed_magnifications_at_positions
            is fit.signed_magnifications_at_positions
        )

        # A fit built outside the trace has no tracer to find.
        assert not _tracer_is_traced(fit_outside)

        return fit.signed_magnifications_at_positions.array

    jax.make_jaxpr(f)(1.6)


@pytest.mark.parametrize(
    "attribute",
    [
        {0: 1.0, "unit": 2.0},
        {al.Galaxy(redshift=0.5): 1.0, al.Galaxy(redshift=1.0): 2.0},
        np,
    ],
    ids=["dict_with_unsortable_keys", "dict_keyed_by_objects", "module"],
)
def test__tracer_is_traced__profile_with_an_attribute_jax_cannot_flatten(attribute):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    class UserMass(al.mp.IsothermalSph):
        def __init__(self, centre=(0.0, 0.0), einstein_radius=1.0):
            super().__init__(centre=centre, einstein_radius=einstein_radius)
            # The last attribute, which the search opens first.
            self.table = attribute

    def fit_from(einstein_radius):
        return al.FitPositionsSource(
            name="point_0",
            data=al.Grid2DIrregular([(0.0, 1.0), (0.0, 2.0)]),
            noise_map=al.ArrayIrregular([0.5, 1.0]),
            tracer=al.Tracer(
                galaxies=[
                    al.Galaxy(
                        redshift=0.5, mass=UserMass(einstein_radius=einstein_radius)
                    ),
                    al.Galaxy(redshift=1.0, point_0=al.ps.Point(centre=(0.1, 0.1))),
                ]
            ),
            solver=None,
            xp=jnp,
        )

    fit_outside = fit_from(1.6)

    def f(einstein_radius):
        fit = fit_from(einstein_radius)

        assert _tracer_is_traced(fit)
        assert not _tracer_is_traced(fit_outside)

        return fit.log_likelihood

    assert float(jax.jit(f)(1.6)) == pytest.approx(
        float(fit_outside.log_likelihood), rel=1.0e-10
    )


def test__tracer_is_traced__passes_over_an_object_which_raises_when_opened():
    jax = pytest.importorskip("jax")

    class RaisesWhenOpened:
        @property
        def __dict__(self):
            raise RuntimeError("cannot be opened")

    def f(value):
        for item, expected in ((value, True), (1.0, False)):
            # In both orders, so that the object is opened before the other item is found.
            for items in ([item, RaisesWhenOpened()], [RaisesWhenOpened(), item]):
                fit = SimpleNamespace(tracer={0: items, "unit": None})
                assert _tracer_is_traced(fit) is expected
        return value

    jax.make_jaxpr(f)(1.0)
