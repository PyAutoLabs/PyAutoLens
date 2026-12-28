import autolens as al
import numpy as np
import pytest


def test__perfect_fit__chi_squared_0(tmp_path):
    grid = al.Grid2D.uniform(
        shape_native=(51, 51), pixel_scales=0.1, over_sample_size=1
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    source_galaxy = al.Galaxy(
        redshift=1.0, light=al.lp.Exponential(centre=(0.1, 0.1), intensity=0.5)
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.ones(shape=(7, 2)),
        transformer_class=al.TransformerDFT,
        exposure_time=300.0,
        noise_if_add_noise_false=1.0,
        noise_sigma=None,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    file_path = tmp_path / "simulate_and_fit"
    file_path.mkdir()

    from autoarray.dataset.plot.interferometer_plots import fits_interferometer

    fits_interferometer(
        dataset=dataset,
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        uv_wavelengths_path=file_path / "uv_wavelengths.fits",
        overwrite=True,
    )

    real_space_mask = al.Mask2D.all_false(
        shape_native=(51, 51),
        pixel_scales=0.1,
    )

    dataset = al.Interferometer.from_fits(
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        uv_wavelengths_path=file_path / "uv_wavelengths.fits",
        real_space_mask=real_space_mask,
        transformer_class=al.TransformerDFT,
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer,
    )

    assert fit.chi_squared == pytest.approx(0.0)

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(7, 7)),
        regularization=al.reg.Constant(coefficient=0.0001),
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    source_galaxy = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer,
    )
    assert abs(fit.chi_squared) < 1.0e-4


def test__simulate_interferometer_data_and_fit__known_likelihood():
    mask = al.Mask2D.circular(radius=3.0, shape_native=(31, 31), pixel_scales=0.2)

    grid = al.Grid2D.from_mask(mask=mask, over_sample_size=1)

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(16, 16)),
        regularization=al.reg.Constant(coefficient=1.0),
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)
    source_galaxy_1 = al.Galaxy(redshift=2.0, pixelization=pixelization)
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy_0, source_galaxy_1])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.ones(shape=(7, 2)),
        transformer_class=al.TransformerDFT,
        exposure_time=300.0,
        noise_seed=1,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    fit = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer,
    )

    assert fit.figure_of_merit == pytest.approx(7.8810720181, 1.0e-2)


def test__simulate_interferometer_data_and_fit__linear_light_profiles_agree_with_standard_light_profiles():
    grid = al.Grid2D.uniform(
        shape_native=(51, 51), pixel_scales=0.1, over_sample_size=1
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(intensity=0.2, sersic_index=4.0),
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.array(
            [
                [0.04, 200.0, 0.3, 400000.0, 60000000.0],
                [0.00003, 500.0, 600000.0, 0.1, 75555555],
            ]
        ),
        transformer_class=al.TransformerDFT,
        exposure_time=300.0,
        noise_if_add_noise_false=1.0,
        noise_sigma=None,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    fit = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer,
    )

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    source_galaxy_linear = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_linear.Sersic(sersic_index=1.0),
        disk=al.lp_linear.Sersic(sersic_index=4.0),
    )

    tracer_linear = al.Tracer(galaxies=[lens_galaxy_linear, source_galaxy_linear])

    # The profiles are nearly degenerate given two visibilities, so their exact intensities are only recovered if the
    # value added to the diagonal of the curvature matrix is tiny compared to it.
    fit_linear = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer_linear,
        settings=al.Settings(no_regularization_add_to_curvature_diag_value=1.0e-8),
    )

    assert fit_linear.inversion.reconstruction == pytest.approx(
        np.array([0.1, 0.1, 0.2]), 1.0e-4
    )
    assert fit_linear.linear_light_profile_intensity_dict[
        lens_galaxy_linear.light
    ] == pytest.approx(0.1, 1.0e-2)
    assert fit_linear.linear_light_profile_intensity_dict[
        source_galaxy_linear.bulge
    ] == pytest.approx(0.1, 1.0e-2)
    assert fit_linear.linear_light_profile_intensity_dict[
        source_galaxy_linear.disk
    ] == pytest.approx(0.2, 1.0e-2)
    assert fit.log_likelihood == pytest.approx(fit_linear.log_likelihood)

    lens_galaxy_image = lens_galaxy.image_2d_from(grid=dataset.grids.lp)

    assert fit_linear.galaxy_image_dict[lens_galaxy_linear] == pytest.approx(
        lens_galaxy_image.array, 1.0e-4
    )

    traced_grid_2d_list = tracer.traced_grid_2d_list_from(grid=dataset.grids.lp)

    source_galaxy_image = source_galaxy.image_2d_from(grid=traced_grid_2d_list[1])

    assert fit_linear.galaxy_image_dict[source_galaxy_linear] == pytest.approx(
        source_galaxy_image.array, 1.0e-4
    )

    lens_galaxy_visibilities = lens_galaxy.visibilities_from(
        grid=dataset.grids.lp, transformer=dataset.transformer
    )

    assert fit_linear.galaxy_model_visibilities_dict[
        lens_galaxy_linear
    ].array == pytest.approx(lens_galaxy_visibilities.array, 1.0e-4)

    source_galaxy_visibilities = source_galaxy.visibilities_from(
        grid=traced_grid_2d_list[1], transformer=dataset.transformer
    )

    assert fit_linear.galaxy_model_visibilities_dict[
        source_galaxy_linear
    ].array == pytest.approx(source_galaxy_visibilities.array, 1.0e-4)


def test__simulate_interferometer_data_and_fit__linear_light_profiles_and_pixelization():
    grid = al.Grid2D.uniform(
        shape_native=(51, 51), pixel_scales=0.1, over_sample_size=1
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=100.0),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.2, sersic_index=4.0),
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.array(
            [
                [0.04, 200.0, 0.3, 400000.0, 60000000.0],
                [0.00003, 500.0, 600000.0, 0.1, 75555555],
            ]
        ),
        transformer_class=al.TransformerDFT,
        exposure_time=300.0,
        noise_if_add_noise_false=1.0,
        noise_sigma=None,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=0.01),
    )

    source_galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer_linear = al.Tracer(galaxies=[lens_galaxy_linear, source_galaxy_pix])

    # The regression values are of the dense mapping-matrix route, so the lazy sparse operator (on by
    # default) is switched off: on this near-degenerate 2-visibility dataset the positive-only
    # reconstruction of the sparse route differs beyond the tolerance. The values are also of a tiny fixed value on
    # the diagonal of the curvature matrix.
    fit_linear = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer_linear,
        settings=al.Settings(
            lazy_sparse_operator="off",
            no_regularization_add_to_curvature_diag_value=1.0e-8,
        ),
    )

    assert fit_linear.inversion.reconstruction == pytest.approx(
        np.array(
            [
                102.21688734,
                0.61507474,
                0.61369673,
                0.61727889,
                0.55279219,
                0.55418069,
                0.55482003,
                0.49375700,
                0.49858010,
                0.49588652,
            ]
        ),
        1.0e-2,
    )
    assert fit_linear.figure_of_merit == pytest.approx(-20.0131598295, 1.0e-4)
