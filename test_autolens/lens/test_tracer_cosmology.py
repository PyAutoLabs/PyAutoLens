"""
The cosmology of a `Tracer` is that of its mass profiles with physical parameters, unless they were given one.
"""

import numpy as np
import pytest

import autofit as af
import autolens as al

from autolens.lens import tracer_util

grid = al.Grid2DIrregular([(1.0, 0.5), (0.3, -1.2)])

COSMOLOGY = al.cosmo.FlatLambdaCDM(H0=50.0, Om0=0.3)


def galaxies_from(cosmology=None, redshift=0.5):
    halo = al.mp.NFWM200Sph(
        mass_at_200=1.0e13, redshift_object=redshift, cosmology=cosmology
    )
    return [al.Galaxy(redshift=redshift, mass=halo), al.Galaxy(redshift=1.0)]


def test__halo_without_a_cosmology_has_that_of_the_tracer():
    galaxies = galaxies_from()
    tracer = al.Tracer(galaxies=galaxies, cosmology=COSMOLOGY)
    tracer_explicit = al.Tracer(
        galaxies=galaxies_from(cosmology=COSMOLOGY), cosmology=COSMOLOGY
    )

    assert tracer.deflections_yx_2d_from(grid=grid) == pytest.approx(
        np.array(tracer_explicit.deflections_yx_2d_from(grid=grid)), rel=1.0e-12
    )

    # The mass which was input is recovered in the cosmology of the tracer. It was 1.36e13 when the
    # halo was always that of Planck15.
    assert tracer.galaxies[0].mass.mass_at_200_solar_masses(
        redshift_object=0.5, redshift_source=1.0, cosmology=COSMOLOGY
    ) == pytest.approx(1.0e13, rel=1.0e-6)

    assert galaxies[0].mass.cosmology_in_use is not COSMOLOGY


def test__default_cosmology__galaxies_are_those_which_were_input():
    galaxies = galaxies_from()

    assert al.Tracer(galaxies=galaxies).galaxies is galaxies


def test__halo_given_another_cosmology_raises():
    with pytest.raises(al.exc.ProfileException, match="cosmology"):
        al.Tracer(
            galaxies=galaxies_from(cosmology=al.cosmo.Planck15()), cosmology=COSMOLOGY
        )


def test__fields_have_the_cosmology_of_the_tracer():
    field = al.MassField(redshift=0.5, halo=al.mp.NFWM200Sph())
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=1.0)], fields=[field], cosmology=COSMOLOGY
    )

    assert tracer.fields[0].halo.cosmology_in_use is COSMOLOGY


def test__tracer_from_dict_has_the_same_lensing():
    from autonerves.dictable import from_dict, to_dict

    tracer = al.Tracer(galaxies=galaxies_from(), cosmology=COSMOLOGY)
    loaded = from_dict(to_dict(tracer))

    assert loaded.galaxies[0].mass.kappa_s == tracer.galaxies[0].mass.kappa_s
    assert loaded.galaxies[0].mass.cosmology is None


def test__tracer_util__functions_use_the_input_cosmology_for_the_halos():
    galaxies = galaxies_from()
    tracer = al.Tracer(galaxies=galaxies, cosmology=COSMOLOGY)

    traced = tracer_util.traced_grid_2d_list_from(
        planes=[al.Galaxies([galaxy]) for galaxy in galaxies],
        grid=grid,
        cosmology=COSMOLOGY,
    )[-1]

    assert np.array(traced) == pytest.approx(
        np.array(tracer.traced_grid_2d_list_from(grid=grid)[-1]), rel=1.0e-12
    )

    assert np.array(
        tracer_util.time_delays_from(
            galaxies=al.Galaxies(galaxies), grid=grid, cosmology=COSMOLOGY
        )
    ) == pytest.approx(np.array(tracer.time_delays_from(grid=grid)), rel=1.0e-12)


def test__subhalo_behind_the_lens__traced_centre_is_kept():
    lens, source = galaxies_from()
    subhalo = al.Galaxy(
        redshift=0.7,
        mass=al.mp.NFWM200Sph(centre=(1.0, 0.5), redshift_object=0.7),
    )

    galaxies = tracer_util.galaxies_with_traced_subhalo_from(
        galaxies=[lens, subhalo, source], subhalo=subhalo, cosmology=COSMOLOGY
    )
    tracer = al.Tracer(galaxies=galaxies, cosmology=COSMOLOGY)

    assert galaxies[1].mass.centre != (1.0, 0.5)
    assert tracer.galaxies[1].mass.centre == galaxies[1].mass.centre
    assert tracer.galaxies[1].mass.cosmology_in_use is COSMOLOGY


def test__free_cosmology_in_a_model__set_once_for_the_whole_lens(masked_imaging_7x7):
    cosmology = af.Model(al.cosmo.FlatLambdaCDM)
    cosmology.Om0 = af.UniformPrior(lower_limit=0.1, upper_limit=0.5)

    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.NFWM200Sph),
            source=af.Model(al.Galaxy, redshift=1.0),
        ),
        cosmology=cosmology,
    )

    # centre (x2), mass_at_200 and Om0.
    assert model.prior_count == 4

    instance = model.instance_from_prior_medians()
    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    tracer = analysis.tracer_via_instance_from(instance=instance)

    assert tracer.cosmology.Om0 == pytest.approx(0.3, 1.0e-8)
    assert tracer.galaxies[0].mass.cosmology_in_use is tracer.cosmology


def test__free_cosmology__jax_gradient_of_a_tracer_matches_finite_differences():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    galaxies = galaxies_from()

    def deflections_sum_from(om0, xp=jnp):
        tracer = al.Tracer(galaxies=galaxies, cosmology=al.cosmo.Planck18(Om0=om0))
        return xp.sum(tracer.deflections_yx_2d_from(grid=grid, xp=xp).array ** 2.0)

    with jax.enable_x64(True):
        gradient = float(jax.jit(jax.grad(deflections_sum_from))(0.3))

    finite_difference = (
        deflections_sum_from(0.3001, xp=np) - deflections_sum_from(0.2999, xp=np)
    ) / 0.0002

    assert gradient == pytest.approx(finite_difference, rel=1.0e-5)


def test__time_delays_from__no_cosmology__uses_the_default():
    galaxies = al.Galaxies(
        [
            al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.0)),
            al.Galaxy(redshift=1.0),
        ]
    )
    grid = al.Grid2DIrregular([(1.2, 0.0), (-0.8, 0.0)])

    time_delays = tracer_util.time_delays_from(galaxies=galaxies, grid=grid)

    assert time_delays == pytest.approx(
        tracer_util.time_delays_from(
            galaxies=galaxies, grid=grid, cosmology=al.cosmo.default_cosmology()
        ),
        rel=1.0e-8,
    )
