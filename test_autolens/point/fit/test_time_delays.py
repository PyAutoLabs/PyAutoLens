import numpy as np
from scipy.optimize import minimize_scalar
import pytest

import autofit as af
import autolens as al


def test__fit_time_delays__all_residual_quantities_computed_correctly_with_mock_tracer():
    tracer = al.m.MockTracerPoint(
        profile=al.ps.Point(),
        time_delays=al.ArrayIrregular([2.0, 2.0]),
    )

    data = al.ArrayIrregular([1.0, 2.0])
    noise_map = al.ArrayIrregular([3.0, 1.0])
    positions = al.Grid2DIrregular([(0.0, 0.0), (3.0, 4.0)])

    fit = al.FitTimeDelays(
        name="point_0",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    assert fit.data.in_list == [1.0, 2.0]
    assert fit.noise_map.in_list == [3.0, 1.0]
    assert fit.model_time_delays.in_list == [2.0, 2.0]
    assert fit.residual_map.in_list == [0.0, 1.0]
    assert fit.normalized_residual_map.in_list == [0.0, 1.0]
    assert fit.chi_squared_map.in_list == [0.0, 1.0]
    assert fit.chi_squared == pytest.approx(1.0, 1.0e-4)
    assert fit.noise_normalization == pytest.approx(5.87297, 1.0e-4)
    assert fit.log_likelihood == pytest.approx(-3.43648935, 1.0e-4)


def test__fit_time_delays__model_time_delays_correct_with_real_isothermal_tracer(
    gal_x1_mp,
):
    point_source = al.ps.Point(centre=(0.1, 0.1))
    galaxy_point_source = al.Galaxy(redshift=1.0, point_0=point_source)
    tracer = al.Tracer(
        galaxies=[gal_x1_mp, galaxy_point_source], cosmology=al.cosmo.Planck15()
    )

    data = al.ArrayIrregular([1.0, 2.0])
    noise_map = al.ArrayIrregular([3.0, 1.0])
    positions = al.Grid2DIrregular([(0.0, 0.0), (3.0, 4.0)])

    fit = al.FitTimeDelays(
        name="point_0",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    assert fit.model_time_delays.in_list[1] == pytest.approx(-573.994580905, 1.0e-4)
    # The position (0.0, 0.0) sits exactly on the IsothermalSph centre, where the deflection is 0 by convention
    # (PyAutoGalaxy#771); it was the arbitrary arctan2(0, 0) value (0, 2 * einstein_radius) before.
    assert fit.log_likelihood == pytest.approx(-18307.316595965, 1.0e-4)


def test__fit_time_delays_solved__solved_reference_time_equals_brute_force_scan():
    tracer = al.m.MockTracerPoint(
        profile=al.ps.PointSolved(),
        time_delays=al.ArrayIrregular([10.0, 12.0, 15.0]),
    )

    positions = al.Grid2DIrregular([(0.0, 1.5), (0.0, -1.3), (1.4, 0.05)])
    data = al.ArrayIrregular([1.0, 4.0, 6.0])
    noise_map = al.ArrayIrregular([0.5, 0.5, 1.0])

    fit = al.FitTimeDelaysSolved(
        name="point_0",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    model_delays = fit.model_data.array

    def chi_squared(reference_time):
        return np.sum(
            (data.array - (model_delays + reference_time)) ** 2 / noise_map.array**2
        )

    brute_force = minimize_scalar(chi_squared)

    assert fit.solved_reference_time == pytest.approx(brute_force.x, 1.0e-6)
    assert fit.chi_squared == pytest.approx(chi_squared(fit.solved_reference_time), 1.0e-8)


def test__fit_time_delays_solved__works_with_point_flux_profile_too():
    # Time-delay fitting does not read any attribute of the paired profile (the model
    # delays come from the tracer alone), so FitTimeDelaysSolved is not restricted to
    # PointSolved -- it works with any profile that can be name-paired.
    tracer = al.m.MockTracerPoint(
        profile=al.ps.PointFlux(flux=1.0),
        time_delays=al.ArrayIrregular([2.0, 2.0]),
    )

    positions = al.Grid2DIrregular([(0.0, 0.0), (3.0, 4.0)])
    data = al.ArrayIrregular([1.0, 2.0])
    noise_map = al.ArrayIrregular([3.0, 1.0])

    fit = al.FitTimeDelaysSolved(
        name="point_0",
        data=data,
        noise_map=noise_map,
        positions=positions,
        tracer=tracer,
    )

    assert np.isfinite(float(fit.log_likelihood))


def test__fit_time_delays_solved__marginalization_and_normalization_constants_pinned():
    # Codex-review finding 9: pin each likelihood term to its closed form.
    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.0))
    tracer = al.Tracer(
        galaxies=[lens, al.Galaxy(redshift=1.0, point_0=al.ps.PointSolved())]
    )
    positions = al.Grid2DIrregular([(0.0, 1.5), (0.0, -1.3), (1.4, 0.05)])
    data = al.ArrayIrregular([10.0, 14.5, 21.0])
    noise_map = al.ArrayIrregular([0.5, 0.7, 0.4])

    fit = al.FitTimeDelaysSolved(
        name="point_0", data=data, noise_map=noise_map, positions=positions, tracer=tracer
    )

    tau = 1.0 / noise_map.array**2.0
    assert fit.marginalization_term == pytest.approx(
        -0.5 * np.log(np.sum(tau) / (2.0 * np.pi)), rel=1e-10
    )
    assert fit.noise_normalization == pytest.approx(
        np.sum(np.log(2.0 * np.pi * noise_map.array**2.0)), rel=1e-10
    )
    assert fit.log_likelihood == pytest.approx(
        -0.5 * (fit.chi_squared + fit.noise_normalization) + fit.marginalization_term,
        rel=1e-10,
    )


@pytest.mark.parametrize("fit_time_delays_cls", [al.FitTimeDelays, al.FitTimeDelaysSolved])
def test__analysis_point__time_delays_of_two_sources_in_different_planes(
    fit_time_delays_cls,
):
    """
    A double source plane lens: each dataset is fitted with the delays of a source in its own plane. Those of the
    first source are compared to a two-plane tracer without the second one.
    """
    cosmology = al.cosmo.Planck15()
    positions = al.Grid2DIrregular([(1.4, 0.3), (-0.9, -0.5), (0.2, -1.3)])

    def lens_from(einstein_radius):
        return al.Galaxy(
            redshift=0.3,
            mass=al.mp.Isothermal(
                einstein_radius=einstein_radius, ell_comps=(0.1, 0.05)
            ),
        )

    galaxies = [
        lens_from(1.4),
        al.Galaxy(
            redshift=0.8,
            mass=al.mp.IsothermalSph(einstein_radius=0.3),
            point_0=al.ps.Point(centre=(0.1, 0.0)),
        ),
        al.Galaxy(redshift=2.0, point_1=al.ps.Point(centre=(0.0, 0.1))),
    ]
    tracer = al.Tracer(galaxies=galaxies, cosmology=cosmology)
    scaling_factor = cosmology.scaling_factor_between_redshifts_from(
        redshift_0=0.3, redshift_1=0.8, redshift_final=2.0
    )

    delays_0 = al.Tracer(
        galaxies=[lens_from(1.4 * scaling_factor), al.Galaxy(redshift=0.8)],
        cosmology=cosmology,
    ).time_delays_from(grid=positions)
    delays_1 = tracer.time_delays_from(grid=positions)

    for name, delays in (("point_0", delays_0), ("point_1", delays_1)):
        # The observed delays have an unknown reference time.
        dataset = al.PointDataset(
            name=name,
            positions=positions,
            positions_noise_map=0.05,
            time_delays=al.ArrayIrregular(np.array(delays) + 5.0),
            time_delays_noise_map=al.ArrayIrregular([0.5, 1.0, 2.0]),
        )
        analysis = al.AnalysisPoint(
            dataset=dataset,
            solver=None,
            fit_positions_cls=al.FitPositionsSource,
            fit_time_delays_cls=fit_time_delays_cls,
            cosmology=cosmology,
            use_jax=False,
        )
        instance = af.ModelInstance({"galaxies": galaxies})
        fit = analysis.fit_from(instance=instance)

        assert fit.time_delays.model_data.array == pytest.approx(
            np.array(delays), rel=1.0e-8
        )
        assert fit.time_delays.chi_squared == pytest.approx(0.0, abs=1.0e-10)
        assert analysis.log_likelihood_function(instance=instance) == pytest.approx(
            fit.positions.log_likelihood + fit.time_delays.log_likelihood, rel=1.0e-12
        )


def test__fit_time_delays__no_plane_for_the_point_source_of_a_multi_plane_tracer__raises():
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=redshift) for redshift in (0.3, 0.8, 2.0)]
    )

    fit = al.FitTimeDelays(
        name="point_0",
        data=al.ArrayIrregular([0.0, 1.0]),
        noise_map=al.ArrayIrregular([1.0, 1.0]),
        tracer=tracer,
        positions=al.Grid2DIrregular([(1.4, 0.3), (-0.9, -0.5)]),
        profile=al.ps.Point(centre=(0.1, 0.0)),
    )

    with pytest.raises(al.exc.PointExtractionException, match="named point_0"):
        fit.log_likelihood
