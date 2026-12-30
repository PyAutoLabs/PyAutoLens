import copy
import warnings
import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag
import autolens as al


def test__model_image__without_psf_blurring__slim_values_and_log_likelihood_correct(
    masked_imaging_7x7_no_blur,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )
    tracer = al.Tracer(galaxies=[g0])

    fit = al.FitImaging(dataset=masked_imaging_7x7_no_blur, tracer=tracer)

    assert fit.model_data.slim == pytest.approx(
        np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 1.0e-4
    )
    assert fit.log_likelihood == pytest.approx(-14.6337, 1.0e-4)


def test__model_image__with_psf_blurring__blurred_slim_values_and_log_likelihood_correct(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )
    tracer = al.Tracer(galaxies=[g0])

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.model_data.slim == pytest.approx(
        np.array([1.33, 1.16, 1.0, 1.16, 1.0, 1.0, 1.0, 1.0, 1.0]), 1.0e-1
    )
    assert fit.log_likelihood == pytest.approx(-14.52960, 1.0e-4)


def test__figure_of_merit__two_sersic_light_profiles__no_inversion(masked_imaging_7x7):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        disk=al.lp.Sersic(centre=(0.05, 0.05), intensity=2.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-648.4814555620, 1.0e-4)


def test__figure_of_merit__basis_profiles_no_inversion__same_result_as_standard_profiles(
    masked_imaging_7x7,
):
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
            al.lp.Sersic(centre=(0.05, 0.05), intensity=2.0),
        ]
    )
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-648.4814555620, 1.0e-4)


def test__figure_of_merit__pixelization_inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    g0 = al.Galaxy(redshift=0.5, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[al.Galaxy(redshift=0.5), g0])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-13.7037782882, 1.0e-4)


def test__figure_of_merit__light_profile_with_pixelization_inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    galaxy_light = al.Galaxy(
        redshift=0.5, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0)
    )
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[galaxy_light, galaxy_pix])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-20.0248681208, 1.0e-4)


def test__figure_of_merit__linear_light_profiles__inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
        disk=al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_linear, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-16.9731347648, 1.0e-4)


def test__figure_of_merit__linear_basis_profiles__inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
        ]
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_linear, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-16.97313476, 1.0e-4)


def test__figure_of_merit__linear_basis_with_regularization__inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
        ],
        regularization=al.reg.Constant(coefficient=1.0),
    )
    g0_basis = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_basis, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    # The 7x7 mask's central pixel sits exactly on the IsothermalSph centre, where the deflection is 0 by convention
    # (PyAutoGalaxy#771); it was the arbitrary arctan2(0, 0) value (0, 2 * einstein_radius) before.
    assert fit.figure_of_merit == pytest.approx(-40.0169682672, 1.0e-4)


def test__figure_of_merit__linear_profiles_with_pixelization__inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
            al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
        ]
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0_linear, galaxy_pix])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-13.5914765821, 1.0e-4)


def test__figure_of_merit__operated_light_profiles__no_inversion__expected_log_likelihood(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_operated.Sersic(centre=(0.05, 0.05), intensity=1.0),
    )

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-745.25961066, 1.0e-4)


def test__figure_of_merit__linear_operated_light_profiles__inversion__expected_log_evidence(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear_operated.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_linear_operated.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
    )

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-14.933306470, 1.0e-4)


def test__figure_of_merit__covariance_noise_matrix__expected_log_likelihood(
    masked_imaging_covariance_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        disk=al.lp.Sersic(centre=(0.05, 0.05), intensity=2.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_covariance_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-775.003133428, 1.0e-4)


# --- sub_2 oversampling variants ---


def test__figure_of_merit__sub_2_oversampling__two_sersic_profiles__no_inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        disk=al.lp.Sersic(intensity=2.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-41.60614104506, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__basis_profiles__no_inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp.Sersic(intensity=1.0),
            al.lp.Sersic(intensity=2.0),
        ]
    )
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-41.60614104506277, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__pixelization_inversion__expected_log_evidence(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    g0 = al.Galaxy(redshift=0.5, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[al.Galaxy(redshift=0.5), g0])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-13.7037782882, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__light_with_pixelization__expected_log_evidence(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    galaxy_light = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[galaxy_light, galaxy_pix])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-13.831926904, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__linear_light_profiles__inversion__expected_log_evidence(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(sersic_index=1.0),
        disk=al.lp_linear.Sersic(sersic_index=4.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_linear, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-18.47282483, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__linear_basis_profiles__inversion__expected_log_evidence(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(sersic_index=1.0),
            al.lp_linear.Sersic(sersic_index=4.0),
        ]
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_linear, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-18.4728248395, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__linear_basis_with_regularization__inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(sersic_index=1.0),
            al.lp_linear.Sersic(sersic_index=4.0),
        ],
        regularization=al.reg.Constant(coefficient=1.0),
    )
    g0_basis = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0_basis, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-18.6460595449, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__linear_profiles_with_pixelization__inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp_linear.Sersic(sersic_index=1.0),
            al.lp_linear.Sersic(sersic_index=4.0),
        ]
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=basis,
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0_linear, galaxy_pix])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-13.5947602775, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__operated_light_profiles__no_inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp_operated.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-51.32884812, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__linear_operated_profiles__inversion(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):
    dataset = al.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
    )
    masked_imaging_7x7 = dataset.apply_mask(mask=mask_2d_7x7)

    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear_operated.Sersic(sersic_index=1.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(
        redshift=1.0, bulge=al.lp_linear_operated.Sersic(sersic_index=4.0)
    )

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-14.532352248, 1.0e-4)


def test__figure_of_merit__sub_2_oversampling__covariance_noise_matrix__expected_log_likelihood(
    masked_imaging_covariance_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        disk=al.lp.Sersic(centre=(0.05, 0.05), intensity=2.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_covariance_7x7, tracer=tracer)

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-775.0031334280, 1.0e-4)


def test__fit__sky__background_sky_level_subtracted_from_data__expected_log_likelihood(
    masked_imaging_7x7,
):
    masked_imaging_7x7 = copy.copy(masked_imaging_7x7)
    masked_imaging_7x7.data -= 100.0

    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        disk=al.lp.Sersic(centre=(0.05, 0.05), intensity=2.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(
        dataset=masked_imaging_7x7,
        tracer=tracer,
        dataset_model=al.DatasetModel(background_sky_level=5.0),
    )

    assert fit.figure_of_merit == pytest.approx(-18050.8847818, 1.0e-4)


def test__fit__grid_offset__shifts_model_to_match_offset_galaxy_positions__expected_log_likelihood(
    masked_imaging_7x7,
):
    # Numerical value changes slightly due to precision in grid values
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0),
        disk=al.lp.Sersic(centre=(-1.05, -2.05), intensity=2.0),
        mass_profile=al.mp.IsothermalSph(centre=(-1.05, -2.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(
        redshift=1.0, bulge=al.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0)
    )

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(
        dataset=masked_imaging_7x7,
        tracer=tracer,
        dataset_model=al.DatasetModel(grid_offset=(1.0, 2.0)),
    )

    assert fit.figure_of_merit == pytest.approx(-648.48145556, 1.0e-4)


def test__fit__grid_offset__with_linear_profiles_and_pixelization__expected_log_evidence(
    masked_imaging_7x7,
):
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(centre=(-1.0, -2.0), sersic_index=1.0),
        disk=al.lp_linear.Sersic(centre=(-1.0, -2.0), sersic_index=4.0),
        mass_profile=al.mp.IsothermalSph(centre=(-1.0, -2.0), einstein_radius=1.0),
    )
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0_linear, galaxy_pix])
    fit = al.FitImaging(
        dataset=masked_imaging_7x7,
        tracer=tracer,
        dataset_model=al.DatasetModel(grid_offset=(1.0, 2.0)),
    )

    assert fit.figure_of_merit == pytest.approx(-13.594760251, 1.0e-4)


def test__galaxy_image_dict__normal_light_profiles__images_match_individual_galaxy_images(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))
    g2 = al.Galaxy(redshift=1.0)

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    image_2d_list = tracer.image_2d_list_from(grid=masked_imaging_7x7.grids.lp)

    assert fit.galaxy_image_dict[g0] == pytest.approx(image_2d_list[0].array, 1.0e-4)
    assert fit.galaxy_image_dict[g1] == pytest.approx(image_2d_list[1].array, 1.0e-4)
    assert (fit.galaxy_image_dict[g2] == np.zeros(9)).all()


def test__galaxy_image_dict__mixed_linear_and_pixelization__image_values_correct(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g2 = al.Galaxy(redshift=1.0)
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)
    galaxy_pix_1 = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0, g0_linear, g2, galaxy_pix_0, galaxy_pix_1])
    masked_imaging_7x7.data[0] = 3.0
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    image_2d_list = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
                mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
            ),
            al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0)),
            al.Galaxy(redshift=1.0),
        ]
    ).image_2d_list_from(grid=masked_imaging_7x7.grids.lp)

    assert fit.galaxy_image_dict[g0] == pytest.approx(image_2d_list[0].array, 1.0e-4)
    assert fit.galaxy_image_dict[g0_linear][4] == pytest.approx(-27.926926, 1.0e-4)
    assert fit.galaxy_image_dict[galaxy_pix_0][4] == pytest.approx(0.94954435552, 1.0e-4)
    assert fit.galaxy_image_dict[galaxy_pix_1][4] == pytest.approx(0.94954436798, 1.0e-4)
    assert (fit.galaxy_image_dict[g2] == np.zeros(9)).all()


def test__galaxy_model_image_dict__normal_light_profiles__model_images_match_blurred_images(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0))
    g2 = al.Galaxy(redshift=1.0)

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    blurred_image_2d_list = tracer.blurred_image_2d_list_from(
        grid=masked_imaging_7x7.grids.lp,
        psf=masked_imaging_7x7.psf,
        blurring_grid=masked_imaging_7x7.grids.blurring,
    )

    assert fit.galaxy_model_image_dict[g0] == pytest.approx(
        blurred_image_2d_list[0].array, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[g1] == pytest.approx(
        blurred_image_2d_list[1].array, 1.0e-4
    )
    assert (fit.galaxy_model_image_dict[g2] == np.zeros(9)).all()
    assert fit.model_data.native == pytest.approx(
        fit.galaxy_model_image_dict[g0].native.array
        + fit.galaxy_model_image_dict[g1].native.array,
        1.0e-4,
    )


def test__galaxy_model_image_dict__linear_light_profiles__model_images_sum_to_model_data(
    masked_imaging_7x7,
):
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1_linear = al.Galaxy(redshift=1.0, bulge=al.lp_linear.Sersic())
    g2 = al.Galaxy(redshift=1.0)

    tracer = al.Tracer(galaxies=[g0_linear, g1_linear, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    # The 7x7 mask's central pixel sits exactly on the IsothermalSph centre, where the deflection is 0 by convention
    # (PyAutoGalaxy#771); it was the arbitrary arctan2(0, 0) value (0, 2 * einstein_radius) before.
    assert fit.galaxy_model_image_dict[g0_linear][4] == pytest.approx(
        -1.49948268e00, 1.0e-2
    )
    assert fit.galaxy_model_image_dict[g1_linear][4] == pytest.approx(
        2.9986612047, 1.0e-2
    )
    assert (fit.galaxy_model_image_dict[g2] == np.zeros(9)).all()
    assert fit.model_data == pytest.approx(
        fit.galaxy_model_image_dict[g0_linear].array
        + fit.galaxy_model_image_dict[g1_linear].array,
        1.0e-4,
    )


def test__galaxy_model_image_dict__pixelization_only__reconstruction_image_sums_to_model_data(
    masked_imaging_7x7,
):
    g0_no_light = al.Galaxy(
        redshift=0.5, mass_profile=al.mp.IsothermalSph(einstein_radius=1.0)
    )
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0_no_light, galaxy_pix_0])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert (fit.galaxy_model_image_dict[g0_no_light].array == np.zeros(9)).all()
    assert fit.galaxy_model_image_dict[galaxy_pix_0].array[4] == pytest.approx(
        1.259965886, 1.0e-4
    )
    assert fit.model_data == pytest.approx(
        fit.galaxy_model_image_dict[galaxy_pix_0].array, 1.0e-4
    )


def test__galaxy_model_image_dict__mixed_linear_and_pixelization__all_contributions_correct(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g2 = al.Galaxy(redshift=1.0)
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)
    galaxy_pix_1 = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0, g0_linear, g2, galaxy_pix_0, galaxy_pix_1])
    masked_imaging_7x7.data[0] = 3.0
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    blurred_image_2d_list = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0),
                mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
            ),
            al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0)),
            al.Galaxy(redshift=1.0),
        ]
    ).blurred_image_2d_list_from(
        grid=masked_imaging_7x7.grids.lp,
        psf=masked_imaging_7x7.psf,
        blurring_grid=masked_imaging_7x7.grids.blurring,
    )

    assert fit.galaxy_model_image_dict[g0] == pytest.approx(
        blurred_image_2d_list[0].array, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[g0_linear][4] == pytest.approx(-9.31143037, 1.0e-4)
    assert fit.galaxy_model_image_dict[galaxy_pix_0][4] == pytest.approx(0.94918443, 1.0e-4)
    assert fit.galaxy_model_image_dict[galaxy_pix_1][4] == pytest.approx(0.94918442, 1.0e-4)
    assert (fit.galaxy_model_image_dict[g2] == np.zeros(9)).all()


def test__subtracted_image_of_galaxies_dict__single_plane_with_multiple_galaxies__each_subtraction_correct(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=2.0))
    g2 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=3.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    g0_image = g0.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )
    g1_image = g1.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )
    g2_image = g2.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )

    assert fit.subtracted_images_of_galaxies_dict[g0] == pytest.approx(
        masked_imaging_7x7.data.array - g1_image.array - g2_image.array, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_dict[g1] == pytest.approx(
        masked_imaging_7x7.data.array - g0_image.array - g2_image.array, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_dict[g2] == pytest.approx(
        masked_imaging_7x7.data.array - g0_image.array - g1_image.array, 1.0e-4
    )


@pytest.mark.parametrize("dataset_model", [None, al.DatasetModel(background_sky_level=0.2)])
def test__subtracted_images_of_galaxies_dict__sky__equal_those_of_autogalaxy(
    masked_imaging_7x7, dataset_model
):
    """
    The maps show one galaxy only, so the sky is subtracted from them as well. The adapt images of a pipeline are the
    S/N maps.
    """
    g0 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    g1 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=2.0))

    kwargs = dict(dataset=masked_imaging_7x7, dataset_model=dataset_model)
    fit = al.FitImaging(tracer=al.Tracer(galaxies=[g0, g1]), **kwargs)
    fit_ag = ag.FitImaging(galaxies=[g0, g1], **kwargs)

    sky = 0.0 if dataset_model is None else 0.2
    np.testing.assert_allclose(
        fit.subtracted_images_of_galaxies_dict[g0].array,
        masked_imaging_7x7.data.array
        - sky
        - fit.galaxy_model_image_dict[g1].array,
        rtol=1.0e-12,
    )

    for name in (
        "subtracted_images_of_galaxies_dict",
        "subtracted_signal_to_noise_maps_of_galaxies_dict",
    ):
        for galaxy in (g0, g1):
            np.testing.assert_allclose(
                getattr(fit, name)[galaxy].array,
                getattr(fit_ag, name)[galaxy].array,
                rtol=1.0e-12,
            )


def test__subtracted_image_of_galaxies_dict__three_planes_with_lensing__each_subtraction_correct(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=2.0))
    g2 = al.Galaxy(redshift=2.0, bulge=al.lp.Sersic(intensity=3.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    blurred_image_2d_list = tracer.blurred_image_2d_list_from(
        grid=masked_imaging_7x7.grids.lp,
        psf=masked_imaging_7x7.psf,
        blurring_grid=masked_imaging_7x7.grids.blurring,
    )

    assert fit.subtracted_images_of_galaxies_dict[g0] == pytest.approx(
        masked_imaging_7x7.data.array
        - blurred_image_2d_list[1].array
        - blurred_image_2d_list[2].array,
        1.0e-4,
    )
    assert fit.subtracted_images_of_galaxies_dict[g1] == pytest.approx(
        masked_imaging_7x7.data.array
        - blurred_image_2d_list[0].array
        - blurred_image_2d_list[2].array,
        1.0e-4,
    )
    assert fit.subtracted_images_of_galaxies_dict[g2] == pytest.approx(
        masked_imaging_7x7.data.array
        - blurred_image_2d_list[0].array
        - blurred_image_2d_list[1].array,
        1.0e-4,
    )


def test__model_images_of_planes_list__mixed_profiles__each_plane_image_matches_galaxy_contributions(
    masked_imaging_7x7_sub_2,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1_linear = al.Galaxy(redshift=0.75, bulge=al.lp_linear.Sersic())
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    galaxy_pix_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)
    galaxy_pix_1 = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[g0, g1_linear, galaxy_pix_0, galaxy_pix_1])
    fit = al.FitImaging(dataset=masked_imaging_7x7_sub_2, tracer=tracer)

    assert fit.model_images_of_planes_list[0] == pytest.approx(
        fit.galaxy_model_image_dict[g0].array, 1.0e-4
    )
    assert fit.model_images_of_planes_list[1] == pytest.approx(
        fit.galaxy_model_image_dict[g1_linear].array, 1.0e-4
    )
    assert fit.model_images_of_planes_list[2] == pytest.approx(
        fit.galaxy_model_image_dict[galaxy_pix_0].array
        + fit.galaxy_model_image_dict[galaxy_pix_1].array,
        1.0e-4,
    )
    assert fit.model_images_of_planes_list[2][0] == pytest.approx(1.5614163282, 1.0e-4)


def test__subtracted_images_of_planes_list__three_distinct_redshift_planes__each_plane_subtraction_correct(
    masked_imaging_7x7_no_blur,
):
    g0 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    g1 = al.Galaxy(redshift=0.75, bulge=al.lp.Sersic(intensity=2.0))
    g2 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=3.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7_no_blur, tracer=tracer)

    assert fit.subtracted_images_of_planes_list[0].slim[0] == pytest.approx(0.200638, 1.0e-4)
    assert fit.subtracted_images_of_planes_list[1].slim[0] == pytest.approx(0.360511, 1.0e-4)
    assert fit.subtracted_images_of_planes_list[2].slim[0] == pytest.approx(0.520383, 1.0e-4)


def test__subtracted_images_of_planes_list__three_planes__sub_2_oversampling__subtraction_correct(
    masked_imaging_7x7_no_blur_sub_2,
):
    g0 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    g1 = al.Galaxy(redshift=0.75, bulge=al.lp.Sersic(intensity=2.0))
    g2 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=3.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7_no_blur_sub_2, tracer=tracer)

    assert fit.subtracted_images_of_planes_list[2].slim[0] == pytest.approx(
        0.475542485138, 1.0e-4
    )


def test__subtracted_images_of_planes_list__two_galaxies_at_same_redshift__subtraction_correct(
    masked_imaging_7x7_no_blur,
):
    g0 = al.Galaxy(redshift=0.5, bulge=al.lp.Sersic(intensity=1.0))
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=2.0))
    g2 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=3.0))

    tracer = al.Tracer(galaxies=[g0, g1, g2])
    fit = al.FitImaging(dataset=masked_imaging_7x7_no_blur, tracer=tracer)

    assert fit.subtracted_images_of_planes_list[0].slim[0] == pytest.approx(0.200638, 1.0e-4)
    assert fit.subtracted_images_of_planes_list[1].slim[0] == pytest.approx(0.840127, 1.0e-4)


def test__unmasked_blurred_images__two_plane_tracer__unmasked_images_match_tracer_output(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        mass_profile=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    g1 = al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=1.0))

    tracer = al.Tracer(galaxies=[g0, g1])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    unmasked_blurred_image = tracer.unmasked_blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp, psf=masked_imaging_7x7.psf
    )
    assert (fit.unmasked_blurred_image == unmasked_blurred_image).all()

    unmasked_blurred_image_of_planes_list = tracer.unmasked_blurred_image_2d_list_from(
        grid=masked_imaging_7x7.grids.lp, psf=masked_imaging_7x7.psf
    )
    assert (
        unmasked_blurred_image_of_planes_list[0]
        == fit.unmasked_blurred_image_of_planes_list[0]
    ).all()
    assert (
        unmasked_blurred_image_of_planes_list[1]
        == fit.unmasked_blurred_image_of_planes_list[1]
    ).all()


def test__tracer_linear_light_profiles_to_light_profiles__solved_intensities_replace_linear_profiles(
    masked_imaging_7x7,
):
    g0 = al.Galaxy(
        redshift=0.5, bulge=al.lp.Sersic(centre=(0.05, 0.05), intensity=1.0)
    )
    g0_linear = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=1.0),
        mass_profile=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0),
    )
    g1_linear = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_linear.Sersic(centre=(0.05, 0.05), sersic_index=4.0),
    )

    tracer = al.Tracer(galaxies=[g0, g0_linear, g1_linear])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.tracer.galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)

    tracer_converted = fit.tracer_linear_light_profiles_to_light_profiles

    assert tracer_converted.galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)
    assert tracer_converted.galaxies[1].bulge.intensity == pytest.approx(
        -5.830442986, 1.0e-4
    )
    assert tracer_converted.galaxies[2].bulge.intensity == pytest.approx(
        0.135755913, 1.0e-4
    )


def test__total_mappers__no_pixelization__returns_zero(masked_imaging_7x7):
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5),
            al.Galaxy(redshift=1.0),
            al.Galaxy(redshift=2.0),
        ]
    )
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.total_mappers == 0


def test__total_mappers__one_pixelization__returns_one(masked_imaging_7x7):
    pixelization = al.Pixelization(mesh=al.mesh.RectangularUniform())
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5),
            al.Galaxy(redshift=1.0),
            al.Galaxy(redshift=2.0, pixelization=pixelization),
        ]
    )
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.total_mappers == 1


def test__total_mappers__three_pixelizations_across_planes__returns_three(
    masked_imaging_7x7,
):
    pixelization = al.Pixelization(mesh=al.mesh.RectangularUniform())
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, pixelization=pixelization),
            al.Galaxy(redshift=1.0, pixelization=pixelization),
            al.Galaxy(redshift=2.0, pixelization=pixelization),
        ]
    )
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.total_mappers == 3


def test__mask_padding__off_centre_mask__same_likelihood_as_centred():
    """
    When the mask is close to the image edge and the PSF kernel footprint
    extends beyond the image boundary, the blurring mask is automatically
    padded. This test verifies that the padded fit produces the same
    log-likelihood as an equivalent centred fit that requires no padding.
    """
    pixel_scales = 0.2

    psf = al.Convolver.from_gaussian(
        shape_native=(11, 11), pixel_scales=pixel_scales, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(
            centre=(0.0, 0.0), intensity=0.1,
            effective_radius=0.3, sersic_index=2.0,
        ),
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        light=al.lp.Exponential(
            centre=(0.0, 0.0), intensity=0.3, effective_radius=0.2,
        ),
    )
    tracer_centred = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    sim = al.SimulatorImaging(
        exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False,
    )

    # --- Centred fit on a large grid: no padding needed ---
    grid_large = al.Grid2D.uniform(
        shape_native=(51, 51), pixel_scales=pixel_scales, over_sample_size=1,
    )
    dataset_centred = sim.via_tracer_from(tracer=tracer_centred, grid=grid_large)
    dataset_centred.noise_map = al.Array2D.ones(
        shape_native=(51, 51), pixel_scales=pixel_scales,
    )
    mask_centred = al.Mask2D.circular(
        shape_native=(51, 51), pixel_scales=pixel_scales,
        radius=0.6, centre=(0.0, 0.0),
    )
    masked_centred = dataset_centred.apply_mask(mask=mask_centred)
    fit_centred = al.FitImaging(dataset=masked_centred, tracer=tracer_centred)

    # --- Off-centre fit on a small grid: triggers padding ---
    offset = (0.0, 1.2)
    lens_off = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(
            centre=offset, intensity=0.1,
            effective_radius=0.3, sersic_index=2.0,
        ),
        mass=al.mp.Isothermal(centre=offset, einstein_radius=1.0),
    )
    source_off = al.Galaxy(
        redshift=1.0,
        light=al.lp.Exponential(
            centre=offset, intensity=0.3, effective_radius=0.2,
        ),
    )
    tracer_off = al.Tracer(galaxies=[lens_off, source_off])

    grid_small = al.Grid2D.uniform(
        shape_native=(21, 21), pixel_scales=pixel_scales, over_sample_size=1,
    )
    dataset_off = sim.via_tracer_from(tracer=tracer_off, grid=grid_small)
    dataset_off.noise_map = al.Array2D.ones(
        shape_native=(21, 21), pixel_scales=pixel_scales,
    )
    mask_off = al.Mask2D.circular(
        shape_native=(21, 21), pixel_scales=pixel_scales,
        radius=0.6, centre=offset,
    )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        masked_off = dataset_off.apply_mask(mask=mask_off)
        fit_off = al.FitImaging(dataset=masked_off, tracer=tracer_off)
        padding_occurred = any("Mask padded" in str(x.message) for x in w)

    assert padding_occurred, "Expected mask padding to be triggered for the off-centre mask"

    assert fit_centred.chi_squared == pytest.approx(0.0, abs=1e-4)
    assert fit_off.chi_squared == pytest.approx(0.0, abs=1e-4)
    assert fit_off.log_likelihood == pytest.approx(
        fit_centred.log_likelihood, abs=1e-4,
    )



def test__galaxy_image_dicts__add_ordinary_and_linear_light(masked_imaging_7x7):
    galaxy = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=0.1),
        disk=al.lp_linear.Gaussian(sigma=1.0),
    )
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=al.Tracer(galaxies=[galaxy]))
    ordinary = galaxy.bulge.image_2d_from(grid=fit.grids.lp)
    linear = fit.inversion.mapped_reconstructed_data
    assert np.any(ordinary.array)
    assert np.any(linear.array)

    np.testing.assert_allclose(
        fit.galaxy_image_dict[galaxy].array, ordinary.array + linear.array
    )
    np.testing.assert_allclose(
        fit.galaxy_model_image_dict[galaxy].array, fit.model_data.array
    )


# The lazy sparse operator (`dataset.sparse_operator_for`) reached through `fit.sparse_operator`,
# which the lens fit's `tracer_to_inversion` passes to every per-plane `DatasetInterface`.

LAZY_ON = aa.Settings(lazy_sparse_operator="auto")
LAZY_OFF = aa.Settings(lazy_sparse_operator="off")


@pytest.fixture(name="no_ambient_setup")
def make_no_ambient_setup(monkeypatch):
    # An ambient `PYAUTO_SETUP=auto` turns the lazy policy on; these tests set it explicitly.
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)


def _lens_pixelized_source_tracer():
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )

    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=0.1),
        mass=al.mp.IsothermalSph(einstein_radius=0.2),
    )
    source = al.Galaxy(redshift=1.0, pixelization=pixelization)

    return al.Tracer(galaxies=[lens, source])


def test__sparse_operator__lazy_policy_on__pixelized_source__matches_dense_built_once_and_reused(
    masked_imaging_7x7, no_ambient_setup
):
    pytest.importorskip("numba")

    tracer = _lens_pixelized_source_tracer()

    fit_dense = al.FitImaging(
        dataset=masked_imaging_7x7, tracer=tracer, settings=LAZY_OFF
    )

    assert fit_dense.sparse_operator is None
    assert isinstance(fit_dense.inversion, aa.InversionImagingMapping)
    assert masked_imaging_7x7._lazy_sparse_operator is None

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer, settings=LAZY_ON)

    operator = fit.sparse_operator

    assert operator is not None
    assert masked_imaging_7x7.sparse_operator is None
    assert masked_imaging_7x7._lazy_sparse_operator is operator
    assert fit.inversion.dataset.sparse_operator is operator
    assert not isinstance(fit.inversion, aa.InversionImagingMapping)

    assert fit.figure_of_merit == pytest.approx(fit_dense.figure_of_merit, rel=1.0e-6)

    # A second fit reuses the operator cached on the dataset rather than building another.
    fit_again = al.FitImaging(
        dataset=masked_imaging_7x7, tracer=tracer, settings=LAZY_ON
    )

    assert fit_again.sparse_operator is operator
    assert fit_again.figure_of_merit == pytest.approx(fit.figure_of_merit, rel=1.0e-12)


def test__sparse_operator__lazy_policy_on__cached_per_fit(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    calls = []

    original = aa.Imaging.sparse_operator_for

    def counting(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(aa.Imaging, "sparse_operator_for", counting)

    fit = al.FitImaging(
        dataset=masked_imaging_7x7,
        tracer=_lens_pixelized_source_tracer(),
        settings=LAZY_ON,
    )

    fit.sparse_operator
    fit.sparse_operator

    assert len(calls) == 1
    assert calls[0]["needs_operator"] is True
    assert calls[0]["settings"] is LAZY_ON


def test__sparse_operator__lazy_policy_on__parametric_and_mge_only_builds_nothing(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    built = []
    monkeypatch.setattr(
        aa.Imaging, "apply_sparse_operator_cpu", lambda self: built.append(1)
    )

    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=0.1),
        mass=al.mp.IsothermalSph(einstein_radius=0.2),
    )
    source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_basis.Basis(
            profile_list=[
                al.lp_linear.Gaussian(sigma=0.5),
                al.lp_linear.Gaussian(sigma=1.5),
            ]
        ),
    )

    for galaxies in ([lens, al.Galaxy(redshift=1.0, bulge=al.lp.Sersic())], [lens, source]):
        fit = al.FitImaging(
            dataset=masked_imaging_7x7,
            tracer=al.Tracer(galaxies=galaxies),
            settings=LAZY_ON,
        )

        assert fit.sparse_operator is None
        fit.figure_of_merit

    assert built == []
    assert masked_imaging_7x7._lazy_sparse_operator is None


def test__sparse_operator__lazy_policy_on__jax_xp_builds_nothing(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    pytest.importorskip("jax")

    import jax.numpy as jnp

    built = []
    monkeypatch.setattr(
        aa.Imaging, "apply_sparse_operator_cpu", lambda self: built.append(1)
    )

    fit = al.FitImaging(
        dataset=masked_imaging_7x7,
        tracer=_lens_pixelized_source_tracer(),
        settings=LAZY_ON,
        xp=jnp,
    )

    assert fit.sparse_operator is None
    assert built == []


def test__sparse_operator__linear_light_only__attached_operator_unchanged(
    masked_imaging_7x7, no_ambient_setup
):
    pytest.importorskip("numba")

    dataset = masked_imaging_7x7.apply_sparse_operator_cpu()

    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_linear.Sersic(),
        mass=al.mp.IsothermalSph(einstein_radius=0.2),
    )
    source = al.Galaxy(redshift=1.0, bulge=al.lp_linear.Exponential())

    tracer = al.Tracer(galaxies=[lens, source])

    for settings in (None, LAZY_ON):
        fit = al.FitImaging(dataset=dataset, tracer=tracer, settings=settings)

        # No mappers, yet the attached operator is still passed to the inversion, as before.
        assert fit.total_mappers == 0
        assert fit.sparse_operator is dataset.sparse_operator
        assert fit.inversion.dataset.sparse_operator is dataset.sparse_operator

        fit_dense = al.FitImaging(
            dataset=masked_imaging_7x7, tracer=tracer, settings=settings
        )

        assert fit.figure_of_merit == pytest.approx(
            fit_dense.figure_of_merit, rel=1.0e-6
        )


def test__sparse_operator__lazy_default__two_pixelized_sources_match_dense(
    masked_imaging_7x7, no_ambient_setup
):
    """
    The lazy sparse operator is on by default, so a NumPy fit with two pixelized source planes takes the
    numba multi-mapper route (`InversionImagingSparseNumba._data_vector_multi_mapper`), which must match the
    dense mapping-matrix route.
    """
    pytest.importorskip("numba")

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )

    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=0.2)),
            al.Galaxy(redshift=1.0, pixelization=pixelization),
            al.Galaxy(redshift=2.0, pixelization=pixelization),
        ]
    )

    masked_imaging_7x7._lazy_sparse_operator = None

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)
    fit_dense = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer, settings=LAZY_OFF)

    assert fit.sparse_operator is not None
    assert isinstance(fit_dense.inversion, aa.InversionImagingMapping)

    # All that enters the evidence agrees to rounding.
    inversion, dense = fit.inversion, fit_dense.inversion

    assert inversion.curvature_matrix == pytest.approx(
        dense.curvature_matrix, rel=1.0e-10, abs=1.0e-12
    )
    assert fit.chi_squared == pytest.approx(fit_dense.chi_squared, rel=1.0e-10)
    assert inversion.regularization_term == pytest.approx(
        dense.regularization_term, rel=1.0e-10
    )
    assert inversion.log_det_regularization_matrix_term == pytest.approx(
        dense.log_det_regularization_matrix_term, rel=1.0e-10
    )

    # The difference between the levels of the two sources is held at 1.0e-10 of the curvature, so the rounding of the
    # curvature matrix (1.0e-16) changes `log det(F + H)` by up to 1.0e-6.
    assert fit.figure_of_merit == pytest.approx(fit_dense.figure_of_merit, abs=1.0e-6)
