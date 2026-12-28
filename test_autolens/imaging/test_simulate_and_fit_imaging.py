import autolens as al
import numpy as np
import pytest


def test__perfect_fit__chi_squared_0(tmp_path):

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2, over_sample_size=1)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0, light=al.lp.Exponential(centre=(0.1, 0.1), intensity=0.5)
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    file_path = tmp_path / "simulate_and_fit"
    file_path.mkdir()

    from autoarray.dataset.plot.imaging_plots import fits_imaging

    fits_imaging(
        dataset=dataset,
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        psf_path=file_path / "psf.fits",
        overwrite=True,
    )

    dataset = al.Imaging.from_fits(
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        psf_path=file_path / "psf.fits",
        pixel_scales=0.2,
        over_sample_size_lp=1
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.8
    )

    masked_dataset = dataset.apply_mask(mask=mask)

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitImaging(dataset=masked_dataset, tracer=tracer)

    assert fit.chi_squared == pytest.approx(0.0, 1e-4)


def _perfect_lens_fit_dataset(tracer, grid):
    """Helper: simulate noiseless imaging through a tracer and unit noise map."""
    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=grid.pixel_scales[0], sigma=0.05, normalize=True
    )
    simulator = al.SimulatorImaging(
        exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False
    )
    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=grid.pixel_scales
    )
    return dataset


def test__perfect_fit__sim_offset_lens_and_source__fit_with_dataset_model_grid_offset__chi_squared_zero():
    """Sim a lens system shifted away from origin; fit with origin-centred profiles +
    DatasetModel.grid_offset."""
    grid = al.Grid2D.uniform(shape_native=(31, 31), pixel_scales=0.2, over_sample_size=1)
    offset = (0.3, 0.2)

    lens_sim = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=offset, intensity=0.1, effective_radius=0.3),
        mass=al.mp.Isothermal(centre=offset, einstein_radius=1.0),
    )
    src_sim = al.Galaxy(
        redshift=1.0,
        light=al.lp.Sersic(
            centre=(offset[0] + 0.05, offset[1] + 0.05),
            intensity=0.5,
            effective_radius=0.3,
        ),
    )
    tracer_sim = al.Tracer(galaxies=[lens_sim, src_sim])
    dataset = _perfect_lens_fit_dataset(tracer_sim, grid)
    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=2.5
    )
    masked = dataset.apply_mask(mask=mask)

    lens_fit = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.0, 0.0), intensity=0.1, effective_radius=0.3),
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0),
    )
    src_fit = al.Galaxy(
        redshift=1.0,
        light=al.lp.Sersic(
            centre=(0.05, 0.05), intensity=0.5, effective_radius=0.3
        ),
    )
    tracer_fit = al.Tracer(galaxies=[lens_fit, src_fit])
    dataset_model = al.DatasetModel(grid_offset=offset)
    fit = al.FitImaging(
        dataset=masked, tracer=tracer_fit, dataset_model=dataset_model
    )

    assert fit.chi_squared == pytest.approx(0.0, abs=1e-4)


def test__perfect_fit__sim_rotated_lens_mass__fit_with_dataset_model_grid_rotation__chi_squared_zero():
    """Sim a strong lens with a rotated mass ellipse; fit with axis-aligned mass +
    DatasetModel.grid_rotation_angle. The source centre is pre-rotated by -theta about
    the origin to compensate for the grid rotation."""
    import numpy as np

    grid = al.Grid2D.uniform(shape_native=(51, 51), pixel_scales=0.1, over_sample_size=1)
    theta = 10.0
    src_centre = (0.05, 0.05)

    lens_sim = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0),
            einstein_radius=1.2,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=theta),
        ),
    )
    src_sim = al.Galaxy(
        redshift=1.0,
        light=al.lp.SersicCore(
            centre=src_centre,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=theta + 30.0),
            intensity=0.5,
            effective_radius=0.1,
        ),
    )
    tracer_sim = al.Tracer(galaxies=[lens_sim, src_sim])
    dataset = _perfect_lens_fit_dataset(tracer_sim, grid)
    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.1, radius=2.0
    )
    masked = dataset.apply_mask(mask=mask)

    # Rotate the source centre by -theta about the origin (compensating for the
    # grid rotation by +theta).
    cos_t = np.cos(-np.deg2rad(theta))
    sin_t = np.sin(-np.deg2rad(theta))
    src_centre_rotated = (
        src_centre[1] * sin_t + src_centre[0] * cos_t,
        src_centre[1] * cos_t - src_centre[0] * sin_t,
    )

    lens_fit = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0),
            einstein_radius=1.2,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=0.0),
        ),
    )
    src_fit = al.Galaxy(
        redshift=1.0,
        light=al.lp.SersicCore(
            centre=src_centre_rotated,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=30.0),
            intensity=0.5,
            effective_radius=0.1,
        ),
    )
    tracer_fit = al.Tracer(galaxies=[lens_fit, src_fit])
    dataset_model = al.DatasetModel(grid_rotation_angle=-theta)
    fit = al.FitImaging(
        dataset=masked, tracer=tracer_fit, dataset_model=dataset_model
    )

    assert fit.chi_squared == pytest.approx(0.0, abs=1e-4)


def test__perfect_fit__sim_offset_and_rotated_lens__fit_with_dataset_model_offset_and_rotation__chi_squared_zero():
    """Combined offset + rotation for the strong-lens use case relevant to Hannah's
    multi-band JWST fits: sim with shifted-and-rotated lens, fit at identity profiles +
    DatasetModel carrying both transforms."""
    import numpy as np

    grid = al.Grid2D.uniform(shape_native=(51, 51), pixel_scales=0.1, over_sample_size=1)
    offset = (0.2, 0.1)
    theta = 8.0

    # In the simulated data frame: profiles have centres at (cy+oy, cx+ox) where
    # the (cy, cx) is the "model frame" centre rotated by +theta about the offset.
    cos_t = np.cos(np.deg2rad(theta))
    sin_t = np.sin(np.deg2rad(theta))

    def to_sim_frame(model_centre):
        # Rotate by +theta about origin, then add offset.
        y_rot = model_centre[1] * sin_t + model_centre[0] * cos_t
        x_rot = model_centre[1] * cos_t - model_centre[0] * sin_t
        return (y_rot + offset[0], x_rot + offset[1])

    model_lens_centre = (0.0, 0.0)
    model_src_centre = (0.05, 0.05)

    lens_sim = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=to_sim_frame(model_lens_centre),
            einstein_radius=1.0,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=theta),
        ),
    )
    src_sim = al.Galaxy(
        redshift=1.0,
        light=al.lp.SersicCore(
            centre=to_sim_frame(model_src_centre),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=theta + 20.0),
            intensity=0.4,
            effective_radius=0.1,
        ),
    )
    tracer_sim = al.Tracer(galaxies=[lens_sim, src_sim])
    dataset = _perfect_lens_fit_dataset(tracer_sim, grid)
    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.1, radius=2.0
    )
    masked = dataset.apply_mask(mask=mask)

    lens_fit = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=model_lens_centre,
            einstein_radius=1.0,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=0.0),
        ),
    )
    src_fit = al.Galaxy(
        redshift=1.0,
        light=al.lp.SersicCore(
            centre=model_src_centre,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=20.0),
            intensity=0.4,
            effective_radius=0.1,
        ),
    )
    tracer_fit = al.Tracer(galaxies=[lens_fit, src_fit])
    dataset_model = al.DatasetModel(grid_offset=offset, grid_rotation_angle=-theta)
    fit = al.FitImaging(
        dataset=masked, tracer=tracer_fit, dataset_model=dataset_model
    )

    assert fit.chi_squared == pytest.approx(0.0, abs=1e-4)


def test__simulate_imaging_data_and_fit__known_likelihood():

    grid = al.Grid2D.uniform(shape_native=(31, 31), pixel_scales=0.2)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(16, 16)),
        regularization=al.reg.Constant(coefficient=(1.0)),
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        disk=al.lp.Sersic(centre=(0.2, 0.2), intensity=0.2),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy_0 = al.Galaxy(redshift=1.0, pixelization=pixelization)
    source_galaxy_1 = al.Galaxy(redshift=2.0, pixelization=pixelization)
    tracer = al.Tracer(
        galaxies=[lens_galaxy, source_galaxy_0, source_galaxy_1]
    )

    simulator = al.SimulatorImaging(exposure_time=300.0, psf=psf, noise_seed=1)

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=2.005
    )

    masked_dataset = dataset.apply_mask(mask=mask)

    fit = al.FitImaging(dataset=masked_dataset, tracer=tracer,
                        settings=al.Settings(use_border_relocator=True)
                        )

    assert fit.figure_of_merit == pytest.approx(587.5318604298, 1.0e-2)


def test__simulate_imaging_data_and_fit__linear_light_profiles_agree_with_standard_light_profiles():

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2, over_sample_size=1)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.1),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(intensity=0.2, sersic_index=4.0),
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.805
    )

    masked_dataset = dataset.apply_mask(mask=mask)
    masked_dataset = masked_dataset.apply_over_sampling(
        over_sample_size_lp=1
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitImaging(dataset=masked_dataset, tracer=tracer)

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy_linear = al.Galaxy(
        redshift=1.0,
        bulge=al.lp_linear.Sersic(sersic_index=1.0),
        disk=al.lp_linear.Sersic(sersic_index=4.0),
    )

    tracer_linear = al.Tracer(
        galaxies=[lens_galaxy_linear, source_galaxy_linear]
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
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
    assert fit.log_likelihood == fit_linear.figure_of_merit
    assert fit_linear.figure_of_merit == pytest.approx(-45.02798, 1.0e-4)

    lens_galaxy_image = lens_galaxy.blurred_image_2d_from(
        grid=masked_dataset.grids.lp,
        psf=masked_dataset.psf,
        blurring_grid=masked_dataset.grids.blurring,
    )

    assert fit_linear.galaxy_model_image_dict[lens_galaxy_linear] == pytest.approx(
        lens_galaxy_image.array, 1.0e-4
    )
    assert fit_linear.model_images_of_planes_list[0] == pytest.approx(
        lens_galaxy_image.array, 1.0e-4
    )

    traced_grid_2d_list = tracer.traced_grid_2d_list_from(grid=masked_dataset.grids.lp)
    traced_blurring_grid_2d_list = tracer.traced_grid_2d_list_from(
        grid=masked_dataset.grids.blurring
    )

    source_galaxy_image = source_galaxy.blurred_image_2d_from(
        grid=traced_grid_2d_list[1],
        psf=masked_dataset.psf,
        blurring_grid=traced_blurring_grid_2d_list[1],
    )

    assert fit_linear.galaxy_model_image_dict[source_galaxy_linear] == pytest.approx(
        source_galaxy_image.array, 1.0e-4
    )

    assert fit_linear.model_images_of_planes_list[1] == pytest.approx(
        source_galaxy_image.array, 1.0e-4
    )


def test__simulate_imaging_data_and_fit__linear_light_profiles_and_pixelization():

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2, over_sample_size=1)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=100.0),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(intensity=0.2, sersic_index=4.0),
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.805
    )

    masked_dataset = dataset.apply_mask(mask=mask)
    masked_dataset = masked_dataset.apply_over_sampling(
        over_sample_size_lp=1
    )

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=0.01),
    )

    source_galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer_linear = al.Tracer(
        galaxies=[lens_galaxy_linear, source_galaxy_pix]
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        settings=al.Settings(use_border_relocator=True)
    )

    assert fit_linear.inversion.reconstruction[0:2] == pytest.approx(
        np.array(
            [
                99.993447113, 0.114229460,
            ]
        ),
        1.0e-4,
    )
    assert fit_linear.figure_of_merit == pytest.approx(-78.4827990423, 1.0e-4)

    lens_galaxy_image = lens_galaxy.blurred_image_2d_from(
        grid=masked_dataset.grids.lp,
        psf=masked_dataset.psf,
        blurring_grid=masked_dataset.grids.blurring,
    )

    assert fit_linear.galaxy_model_image_dict[lens_galaxy_linear] == pytest.approx(
        lens_galaxy_image.array, 1.0e-2
    )
    assert fit_linear.model_images_of_planes_list[0] == pytest.approx(
        lens_galaxy_image.array, 1.0e-2
    )

    assert fit_linear.galaxy_model_image_dict[source_galaxy_pix][0] == pytest.approx(
        0.0524952137, 1.0e-4
    )

    assert fit_linear.model_images_of_planes_list[1][0] == pytest.approx(
        0.052495213, 1.0e-4
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        settings=al.Settings(
            use_positive_only_solver=True,
        ),
    )

    assert fit_linear.inversion.reconstruction == pytest.approx(
        np.array(
            [
                100.01548,
                0.0,
                0.0,
                0.0,
                0.0,
                1.13328604,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
        abs=1.0e-1,
    )
    assert fit_linear.figure_of_merit == pytest.approx(-76.5784286141, 1.0e-4)


def test__simulate_imaging_data_and_fit__linear_light_profiles_and_pixelization__sub_2():

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2, over_sample_size=2)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=100.0),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(intensity=0.2, sersic_index=4.0),
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.805
    )

    dataset = al.Imaging(
        data=dataset.data,
        psf=dataset.psf,
        noise_map=dataset.noise_map,
        over_sample_size_lp=2,
        over_sample_size_pixelization=2
    )

    masked_dataset = dataset.apply_mask(mask=mask)

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=0.01),
    )

    source_galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    tracer_linear = al.Tracer(
        galaxies=[lens_galaxy_linear, source_galaxy_pix]
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        settings=al.Settings(use_border_relocator=True)
    )

    assert fit_linear.inversion.reconstruction[0:2] == pytest.approx(
        np.array(
            [
                99.974074623,  0.251662353,
            ]
        ),
        1.0e-4,
    )

    assert fit_linear.figure_of_merit == pytest.approx(-78.7305753634, 1.0e-4)

    lens_galaxy_image = lens_galaxy.blurred_image_2d_from(
        grid=masked_dataset.grids.lp,
        psf=masked_dataset.psf,
        blurring_grid=masked_dataset.grids.blurring,
    )

    assert fit_linear.galaxy_model_image_dict[lens_galaxy_linear] == pytest.approx(
        lens_galaxy_image.array, 1.0e-2
    )
    assert fit_linear.model_images_of_planes_list[0] == pytest.approx(
        lens_galaxy_image.array, 1.0e-2
    )

    assert fit_linear.galaxy_model_image_dict[source_galaxy_pix][0] == pytest.approx(
        0.134961296372, 1.0e-4
    )

    assert fit_linear.model_images_of_planes_list[1][0] == pytest.approx(
        0.134961296, 1.0e-4
    )

    assert fit_linear.subtracted_images_of_planes_list[1][0] == pytest.approx(
        0.34355239059, 1.0e-4
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        settings=al.Settings(
            use_positive_only_solver=True,
        ),
    )

    assert fit_linear.inversion.reconstruction == pytest.approx(
        np.array(
            [
                100.01548,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
        abs=1.0e-1,
    )
    # `log det H` grounds the most regularized pixel, not the first (PyAutoArray#769; was -77.7481420588).
    assert fit_linear.figure_of_merit == pytest.approx(-77.7485772255, abs=1.0e-4)


def test__simulate_imaging_data_and_fit__linear_light_profiles_and_pixelization__delaunay_split():

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2, over_sample_size=2)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.1, 0.1), intensity=100.0),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(intensity=0.1, sersic_index=1.0),
        disk=al.lp.Sersic(intensity=0.2, sersic_index=4.0),
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.81
    )

    dataset = al.Imaging(
        data=dataset.data,
        psf=dataset.psf,
        noise_map=dataset.noise_map,
        over_sample_size_lp=2,
        over_sample_size_pixelization=2
    )

    masked_dataset = dataset.apply_mask(mask=mask)

    lens_galaxy_linear = al.Galaxy(
        redshift=0.5,
        light=al.lp_linear.Sersic(centre=(0.1, 0.1)),
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.8),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=25, zeroed_pixels=5),
        regularization=al.reg.AdaptSplit(inner_coefficient=0.01, outer_coefficient=0.1, signal_scale=0.1),
    )

    source_galaxy_pix = al.Galaxy(redshift=1.0, pixelization=pixelization)

    image_mesh = al.image_mesh.Overlay(shape=(7, 7))

    image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(
        mask=masked_dataset.mask,
    )

    adapt_images = al.AdaptImages(
        galaxy_image_dict={source_galaxy_pix: masked_dataset.data},
        galaxy_image_plane_mesh_grid_dict={source_galaxy_pix: image_plane_mesh_grid},
    )

    tracer_linear = al.Tracer(
        galaxies=[lens_galaxy_linear, source_galaxy_pix]
    )

    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        adapt_images=adapt_images,
        settings=al.Settings(use_positive_only_solver=False),
    )

    assert fit_linear.inversion.reconstruction[0:3] == pytest.approx(
        np.array(
            [
                1.00179573e+02,  2.48155062e-01,  9.29480328e-01
            ]
        ),
        1.0e-4,
    )

    # `AdaptSplit` counts rays smoothly (PyAutoArray#802; was -183.2198897648, which `smooth_counts=False` gives).
    assert fit_linear.figure_of_merit == pytest.approx(-189.5768884887, 1.0e-4)

    lens_galaxy_image = lens_galaxy.blurred_image_2d_from(
        grid=masked_dataset.grids.lp,
        blurring_grid=masked_dataset.grids.blurring,
        psf=masked_dataset.psf
    )

    assert fit_linear.galaxy_model_image_dict[lens_galaxy_linear] == pytest.approx(
        lens_galaxy_image, 1.0e-2
    )
    assert fit_linear.model_images_of_planes_list[0] == pytest.approx(
        lens_galaxy_image, 1.0e-2
    )

    assert fit_linear.galaxy_model_image_dict[source_galaxy_pix][0] == pytest.approx(
            0.1579414189, 1.0e-4
    )

    assert fit_linear.model_images_of_planes_list[1][0] == pytest.approx(
        0.157941418946, 1.0e-4
    )

    assert fit_linear.subtracted_images_of_planes_list[1][0] == pytest.approx(
        0.180023598175, 1.0e-4
    )


    fit_linear = al.FitImaging(
        dataset=masked_dataset,
        tracer=tracer_linear,
        adapt_images=adapt_images,
        settings=al.Settings(
            use_positive_only_solver=True,
            use_edge_zeroed_pixels=True
        ),
    )

    assert fit_linear.inversion.reconstruction[0:2] == pytest.approx(
        np.array(
            [
                99.9796866570790,
                0.7558039170090
            ]
        ),
        1.0e-4,
    )
    # `AdaptSplit` counts rays smoothly (PyAutoArray#802; was -183.3456123393, which `smooth_counts=False` gives).
    assert fit_linear.figure_of_merit == pytest.approx(-189.7026168138, 1.0e-4)


def test__fit_figure_of_merit__mge_mass_model(
    masked_imaging_7x7, masked_imaging_covariance_7x7, tmp_path
):

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2,
                             over_sample_size=8)

    psf = al.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=0.2, sigma=0.75, normalize=True
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light_0=al.lp.Gaussian(intensity=1.0),
        light_1=al.lp.Gaussian(intensity=2.0),
        mass_0=al.mp.Gaussian(intensity=1.0, mass_to_light_ratio=3.0),
        mass_1=al.mp.Gaussian(intensity=2.0, mass_to_light_ratio=4.0),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0, light=al.lp.Exponential(centre=(0.1, 0.1), intensity=0.5)
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    dataset = al.SimulatorImaging(exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False)

    dataset = dataset.via_tracer_from(tracer=tracer, grid=grid)
    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=0.2
    )

    file_path = tmp_path / "simulate_and_fit"
    file_path.mkdir()

    from autoarray.dataset.plot.imaging_plots import fits_imaging

    fits_imaging(
        dataset=dataset,
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        psf_path=file_path / "psf.fits",
        overwrite=True,
    )

    dataset = al.Imaging.from_fits(
        data_path=file_path / "data.fits",
        noise_map_path=file_path / "noise_map.fits",
        psf_path=file_path / "psf.fits",
        pixel_scales=0.2,
        over_sample_size_lp=8
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=0.2, radius=0.805
    )

    masked_dataset = dataset.apply_mask(mask=mask)

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lmp.Gaussian(intensity=1.0, mass_to_light_ratio=3.0),
            al.lmp.Gaussian(intensity=2.0, mass_to_light_ratio=4.0),
        ]
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        bulge=basis,
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitImaging(dataset=masked_dataset, tracer=tracer)

    # The value is actually not zero before the blurring grid assumes a sub_size=1
    # and does not use the iterative grid, which has a small impact on the chi-squared

    assert fit.chi_squared == pytest.approx(5.706423629698664e-05, 1e-4)

    masked_dataset = masked_dataset.apply_over_sampling(
        over_sample_size_lp=8
    )

    basis = al.lp_basis.Basis(
        profile_list=[
            al.lmp_linear.Gaussian(intensity=1.0, mass_to_light_ratio=3.0),
            al.lmp_linear.Gaussian(intensity=2.0, mass_to_light_ratio=4.0),
        ]
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        bulge=basis,
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    fit = al.FitImaging(dataset=masked_dataset, tracer=tracer)

    # The value is actually not zero before the blurring grid assumes a sub_size=1
    # and does not use the iterative grid, which has a small impact on the chi-squared

    assert fit.chi_squared == pytest.approx(3.295535243634485e-05, 1e-4)

def test__perfect_fit__chi_squared_0__oversampled_psf():
    # Simulate with an oversampled PSF (convolution at 2x the image resolution)
    # and fit the same tracer with the same PSF at s=2: exact round trip.
    s = 2
    pixel_scales = 0.2

    grid = al.Grid2D.uniform(
        shape_native=(21, 21), pixel_scales=pixel_scales, over_sample_size=s
    )

    kernel_n = 11
    c = (np.arange(kernel_n) - (kernel_n - 1) / 2.0) * (pixel_scales / s)
    yy, xx = np.meshgrid(-c, c, indexing="ij")
    kernel = np.exp(-0.5 * (yy**2 + xx**2) / 0.15**2)
    psf = al.Convolver(
        kernel=al.Array2D.no_mask(values=kernel, pixel_scales=pixel_scales / s),
        normalize=True,
        convolve_over_sample_size=s,
    )

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(centre=(0.0, 0.0), intensity=0.5, effective_radius=0.4),
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0),
    )
    source_galaxy = al.Galaxy(
        redshift=1.0,
        light=al.lp.Exponential(centre=(0.05, 0.05), intensity=0.3, effective_radius=0.2),
    )
    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorImaging(
        exposure_time=300.0, psf=psf, add_poisson_noise_to_data=False
    )
    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    assert dataset.data.shape_native == (21, 21)

    dataset.noise_map = al.Array2D.ones(
        shape_native=dataset.data.shape_native, pixel_scales=pixel_scales
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.data.shape_native, pixel_scales=pixel_scales, radius=1.8
    )

    masked = al.Imaging(
        data=dataset.data,
        noise_map=dataset.noise_map,
        psf=psf,
        over_sample_size_lp=s,
        over_sample_size_pixelization=s,
        convolve_over_sample_size_lp=s,
        convolve_over_sample_size_pixelization=s,
    ).apply_mask(mask=mask)

    fit = al.FitImaging(dataset=masked, tracer=tracer)

    assert fit.chi_squared == pytest.approx(0.0, abs=1.0e-10)


# Every way a grid is moved relative to the frame the lens is defined in. The offset puts no sub-pixel exactly on a
# profile centre, where the light is singular and rounding errors would give a non-zero chi-squared.
SIMULATED_TRANSFORMS = {
    "none": al.DatasetModel(),
    "offset": al.DatasetModel(grid_offset=(0.23, -0.17)),
    "rotation": al.DatasetModel(grid_rotation_angle=25.0),
    "linear_map": al.DatasetModel(grid_linear_map=((1.0, 0.1), (-0.05, 0.9))),
    "flip": al.DatasetModel(grid_linear_map=((-1.0, 0.0), (0.0, 1.0))),
    "all": al.DatasetModel(
        grid_offset=(0.23, -0.17),
        grid_rotation_angle=25.0,
        grid_linear_map=((1.0, 0.1), (-0.05, 0.9)),
    ),
}


def _asymmetric_tracer():
    """
    Off-centre and elliptical, so an offset, rotation, flip or linear map which is lost or has the wrong sign changes
    the image.
    """
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                light=al.lp.Sersic(
                    centre=(0.1, -0.1),
                    ell_comps=(0.2, 0.1),
                    intensity=0.2,
                    effective_radius=0.4,
                ),
                mass=al.mp.Isothermal(
                    centre=(0.1, -0.1), ell_comps=(0.1, -0.2), einstein_radius=1.0
                ),
            ),
            al.Galaxy(
                redshift=1.0,
                light=al.lp.Exponential(
                    centre=(0.15, 0.1), intensity=0.5, effective_radius=0.3
                ),
            ),
        ]
    )


def _simulate_and_mask(grid, convolve_over_sample_size, noise=False):
    """
    An imaging dataset simulated on `grid` via `via_tracer_from`, masked so the edge of the image is included.

    Without noise the noise map is tiny, so any difference between the simulated and fitted image gives a large
    chi-squared.
    """
    s = convolve_over_sample_size

    # An asymmetric and wide kernel, so the padding outside the image matters and a flipped PSF would be noticed.
    kernel = np.zeros((5, 5))
    kernel[1:, 1:] = np.arange(1.0, 17.0).reshape(4, 4)

    psf = al.Convolver(
        kernel=al.Array2D.no_mask(values=kernel, pixel_scales=0.2 / s),
        normalize=True,
        convolve_over_sample_size=s,
    )

    dataset = al.SimulatorImaging(
        exposure_time=3000.0,
        psf=psf,
        background_sky_level=0.1,
        add_poisson_noise_to_data=noise,
        noise_seed=1,
    ).via_tracer_from(tracer=_asymmetric_tracer(), grid=grid)

    noise_map = (
        dataset.noise_map
        if noise
        else al.Array2D.full(
            fill_value=1.0e-3, shape_native=dataset.shape_native, pixel_scales=0.2
        )
    )

    return al.Imaging(
        data=dataset.data,
        noise_map=noise_map,
        psf=psf,
        over_sample_size_lp=s,
        over_sample_size_pixelization=s,
        convolve_over_sample_size_lp=s,
        convolve_over_sample_size_pixelization=s,
    ).apply_mask(
        mask=al.Mask2D.circular(
            shape_native=dataset.shape_native, pixel_scales=0.2, radius=1.9
        )
    )


def _chi_squared(dataset, dataset_model):
    return al.FitImaging(
        dataset=dataset, tracer=_asymmetric_tracer(), dataset_model=dataset_model
    ).chi_squared


@pytest.mark.parametrize("convolve_over_sample_size", [1, 2])
@pytest.mark.parametrize("name", SIMULATED_TRANSFORMS)
def test__simulate_and_fit__transformed_grid__chi_squared_zero(
    name, convolve_over_sample_size
):
    """
    The simulator and the fit use one `DatasetModel`: simulating on its transformed grid and fitting with it is exact.
    """
    dataset_model = SIMULATED_TRANSFORMS[name]

    grid = al.Grid2D.uniform(
        shape_native=(21, 21),
        pixel_scales=0.2,
        over_sample_size=convolve_over_sample_size,
    )

    dataset = _simulate_and_mask(
        grid=dataset_model.transformed_grid_from(grid),
        convolve_over_sample_size=convolve_over_sample_size,
    )

    assert _chi_squared(dataset, dataset_model) == pytest.approx(0.0, abs=1.0e-10)

    # The test can fail: the chi-squared is large if the data was simulated with any other transform.
    for other_name, other in SIMULATED_TRANSFORMS.items():
        if other_name != name:
            assert _chi_squared(dataset, other) > 1.0e3


def test__simulate_and_fit__grid_minus_offset__chi_squared_zero():
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.2, over_sample_size=1)

    dataset = _simulate_and_mask(grid=grid - 0.2, convolve_over_sample_size=1)

    assert _chi_squared(
        dataset, al.DatasetModel(grid_offset=(0.2, 0.2))
    ) == pytest.approx(0.0, abs=1.0e-10)
    assert _chi_squared(dataset, al.DatasetModel()) > 1.0e3


def test__simulate_and_fit__noise__chi_squared_of_one_per_pixel():
    """
    With Poisson noise and a background sky, the simulator's noise map describes the noise it added.
    """
    dataset_model = SIMULATED_TRANSFORMS["all"]

    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.2, over_sample_size=1)

    dataset = _simulate_and_mask(
        grid=dataset_model.transformed_grid_from(grid),
        convolve_over_sample_size=1,
        noise=True,
    )

    total_pixels = dataset.data.shape[0]

    assert _chi_squared(dataset, dataset_model) / total_pixels == pytest.approx(
        1.0, abs=0.25
    )
    assert _chi_squared(dataset, al.DatasetModel()) / total_pixels > 1.5
