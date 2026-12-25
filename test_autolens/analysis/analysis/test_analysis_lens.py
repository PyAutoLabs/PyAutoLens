from pathlib import Path
import pytest

import autofit as af
import autolens as al

directory = Path(__file__).resolve().parent


def test__tracer_for_instance(analysis_imaging_7x7):
    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                light=al.lp.SersicSph(intensity=2.0),
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            source=al.Galaxy(redshift=1.0),
        )
        + af.Collection(
            extra_galaxyp=al.Galaxy(
                redshift=0.5,
                light=al.lp.SersicSph(intensity=0.1),
                mass=al.mp.IsothermalSph(einstein_radius=0.2),
            )
        ),
    )

    instance = model.instance_from_unit_vector([])
    tracer = analysis_imaging_7x7.tracer_via_instance_from(instance=instance)

    assert tracer.galaxies[0].redshift == 0.5
    assert tracer.galaxies[0].light.intensity == 2.0
    assert tracer.galaxies[0].mass.centre == pytest.approx((0.0, 0.0), 1.0e-4)
    assert tracer.galaxies[0].mass.einstein_radius == 1.0
    assert tracer.galaxies[2].redshift == 0.5
    assert tracer.galaxies[2].light.intensity == 0.1
    assert tracer.galaxies[2].mass.einstein_radius == 0.2


def test__tracer_for_instance__subhalo_redshift_rescale_used(analysis_imaging_7x7):
    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            subhalo=al.Galaxy(redshift=0.25, mass=al.mp.NFWSph(centre=(0.1, 0.2))),
            source=al.Galaxy(redshift=1.0),
        )
    )

    instance = model.instance_from_unit_vector([])
    tracer = analysis_imaging_7x7.tracer_via_instance_from(instance=instance)

    assert tracer.galaxies[1].mass.centre == pytest.approx((0.1, 0.2), 1.0e-4)

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            subhalo=al.Galaxy(redshift=0.75, mass=al.mp.NFWSph(centre=(0.1, 0.2))),
            source=al.Galaxy(redshift=1.0),
        )
    )

    instance = model.instance_from_unit_vector([])
    tracer = analysis_imaging_7x7.tracer_via_instance_from(instance=instance)

    assert tracer.galaxies[1].mass.centre == pytest.approx((-0.19959, -0.39919), 1.0e-4)


def _model_with_subhalo_behind_lens():
    return af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            subhalo=al.Galaxy(
                redshift=0.75,
                mass=al.mp.IsothermalSph(centre=(0.1, 0.2), einstein_radius=0.1),
            ),
            source=al.Galaxy(
                redshift=1.0, bulge=al.lp.SersicSph(centre=(0.1, 0.1), intensity=1.0)
            ),
        )
    )


def test__tracer_for_instance__subhalo_centre_is_traced_from_the_model_centre_every_time(
    analysis_imaging_7x7,
):
    """
    One instance is used to make many tracers. Each must trace the image-plane centre of the model, so making a
    tracer must not change the instance.
    """
    instance = _model_with_subhalo_behind_lens().instance_from_unit_vector([])

    centres = [
        analysis_imaging_7x7.tracer_via_instance_from(instance=instance)
        .galaxies[1]
        .mass.centre
        for _ in range(3)
    ]

    assert centres[0] == pytest.approx((-0.19959, -0.39919), 1.0e-4)
    assert centres[1] == centres[0]
    assert centres[2] == centres[0]
    assert instance.galaxies.subhalo.mass.centre == (0.1, 0.2)


def test__tracer_for_instance__subhalo_is_traced_with_the_cosmology_of_the_model(
    masked_imaging_7x7,
):
    """
    A model with a cosmology is ray-traced with it, whatever that of the analysis, so its subhalo centre must be too.
    """
    model = _model_with_subhalo_behind_lens()
    model.galaxies.source.redshift = 2.0

    def tracer_from(cosmology, model_cosmology=None):
        if model_cosmology is not None:
            model.cosmology = model_cosmology

        analysis = al.AnalysisImaging(
            dataset=masked_imaging_7x7, cosmology=cosmology, use_jax=False
        )
        return analysis.tracer_via_instance_from(
            instance=model.instance_from_unit_vector([])
        )

    cosmology = al.cosmo.FlatLambdaCDM(H0=67.66, Om0=0.9)

    tracer_planck = tracer_from(cosmology=al.cosmo.Planck15())
    tracer_analysis = tracer_from(cosmology=cosmology)
    tracer_model = tracer_from(
        cosmology=al.cosmo.Planck15(), model_cosmology=cosmology
    )

    assert tracer_model.cosmology.Om0 == 0.9
    assert tracer_model.galaxies[1].mass.centre == tracer_analysis.galaxies[1].mass.centre
    assert tracer_model.galaxies[1].mass.centre != pytest.approx(
        tracer_planck.galaxies[1].mass.centre, rel=1.0e-2
    )


def test__positions_likelihood_with_zero_penalty__does_not_change_likelihood_of_subhalo_behind_lens(
    masked_imaging_7x7,
):
    """
    The positions penalty makes a tracer from the same instance as the fit. When the penalty is zero, the
    likelihood must be the same as it is without positions.
    """
    model = _model_with_subhalo_behind_lens()

    def log_likelihood_from(positions_likelihood_list):
        analysis = al.AnalysisImaging(
            dataset=masked_imaging_7x7,
            positions_likelihood_list=positions_likelihood_list,
            use_jax=False,
        )
        return analysis.log_likelihood_function(
            instance=model.instance_from_unit_vector([])
        )

    positions_likelihood = al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 0.0), (-1.0, 0.0)]), threshold=100.0
    )

    assert log_likelihood_from([positions_likelihood]) == log_likelihood_from(None)


def test__tracer_for_instance__fields_collection_is_folded_into_tracer_fields(
    analysis_imaging_7x7,
):
    """
    A model may declare an external field beside its galaxies, as
    `af.Collection(galaxies=..., fields=af.Collection(field=af.Model(al.MassField, ...)))`.

    The field must land in `tracer.fields`, and never in `tracer.galaxies`: a `MassField` is
    not a galaxy, and every per-galaxy surface downstream is keyed on that distinction.
    """
    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            source=al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=1.0)),
        ),
        fields=af.Collection(
            field=af.Model(
                al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear)
            )
        ),
    )

    instance = model.instance_from_prior_medians()
    tracer = analysis_imaging_7x7.tracer_via_instance_from(instance=instance)

    assert len(tracer.fields) == 1
    assert isinstance(tracer.fields[0], al.MassField)
    assert tracer.fields[0].redshift == 0.5
    assert all(not isinstance(galaxy, al.MassField) for galaxy in tracer.galaxies)
    assert len(list(tracer.galaxies)) == 2


def test__log_likelihood_function__a_field_shear_matches_the_galaxy_attached_shear(
    analysis_imaging_7x7,
):
    """
    The point of the whole feature: an external shear held by a `MassField` must give the
    same likelihood as the identical shear attached to the lens galaxy. Both instances are
    built at the same prior-median parameter values, so the two models are the same physics
    expressed two ways.
    """
    shear = af.Model(al.mp.ExternalShear)

    field_model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            source=al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=1.0)),
        ),
        fields=af.Collection(field=af.Model(al.MassField, redshift=0.5, shear=shear)),
    )

    galaxy_model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
                shear=shear,
            ),
            source=al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=1.0)),
        ),
    )

    field_likelihood = analysis_imaging_7x7.log_likelihood_function(
        instance=field_model.instance_from_prior_medians()
    )
    galaxy_likelihood = analysis_imaging_7x7.log_likelihood_function(
        instance=galaxy_model.instance_from_prior_medians()
    )

    assert field_likelihood == pytest.approx(galaxy_likelihood, 1.0e-8)


def test__tracer_via_instance_from__bare_field_is_folded_into_tracer_fields(
    analysis_imaging_7x7,
):
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.Isothermal),
            source=af.Model(al.Galaxy, redshift=1.0, bulge=al.lp.Sersic),
        ),
        fields=af.Model(
            al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear)
        ),
    )
    instance = model.instance_from_prior_medians()

    tracer = analysis_imaging_7x7.tracer_via_instance_from(instance=instance)

    assert tracer.fields == [instance.fields]
    assert all(field is not instance.fields for field in tracer.galaxies)


def test__log_likelihood__bare_and_collection_fields_agree(masked_imaging_7x7):
    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    galaxies = af.Collection(
        lens=al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.0)),
        source=al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=1.0)),
    )
    field = af.Model(
        al.MassField,
        redshift=0.5,
        shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.06),
    )
    flat = af.Collection(galaxies=galaxies, fields=field).instance_from_prior_medians()
    collection = af.Collection(
        galaxies=galaxies, fields=af.Collection(field=field)
    ).instance_from_prior_medians()
    assert analysis.log_likelihood_function(flat) == pytest.approx(
        analysis.log_likelihood_function(collection), rel=0, abs=1.0e-8
    )
