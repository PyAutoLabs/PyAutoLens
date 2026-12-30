import numpy as np
import pytest

import autolens as al


def _simulator_tracer_and_grid():
    grid = al.Grid2D.uniform(
        shape_native=(21, 21), pixel_scales=0.1, over_sample_size=1
    )

    psf = al.Convolver.from_gaussian(
        shape_native=(7, 7), sigma=0.3, pixel_scales=0.1, normalize=True
    )

    simulator = al.SimulatorImaging(
        exposure_time=300.0,
        psf=psf,
        add_poisson_noise_to_data=False,
        noise_if_add_noise_false=0.0,
    )

    lens_galaxy = al.Galaxy(redshift=0.5, mass=al.mp.Isothermal(centre=(0.01, 0.02), einstein_radius=0.8))
    source_galaxy = al.Galaxy(
        redshift=1.0, light=al.lp.Sersic(centre=(0.1, 0.1), intensity=0.3)
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    return simulator, tracer, source_galaxy, grid


def test__via_deflections_and_galaxies_from__padded_deflections__matches_via_tracer_from_at_edges():
    simulator, tracer, source_galaxy, grid = _simulator_tracer_and_grid()

    padded_grid = grid.padded_grid_from(
        kernel_shape_native=simulator.psf.kernel.shape_native
    )

    dataset = simulator.via_deflections_and_galaxies_from(
        deflections=tracer.deflections_yx_2d_from(grid=grid),
        galaxies=[source_galaxy],
        padded_deflections=tracer.deflections_yx_2d_from(grid=padded_grid),
    )

    dataset_via_tracer = simulator.via_tracer_from(tracer=tracer, grid=grid)

    data = dataset.data.native.array
    data_via_tracer = dataset_via_tracer.data.native.array

    assert data.shape == (21, 21)

    peak = np.max(np.abs(data_via_tracer))

    edges = [(0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)]

    for index in edges:
        assert data[index] == pytest.approx(
            data_via_tracer[index], rel=1.0e-6, abs=1.0e-6 * peak
        )

    assert data == pytest.approx(data_via_tracer, rel=1.0e-6, abs=1.0e-6 * peak)


def test__via_deflections_and_galaxies_from__padded_deflections_wrong_shape__raises():
    simulator, tracer, source_galaxy, grid = _simulator_tracer_and_grid()

    with pytest.raises(al.exc.DatasetException):
        simulator.via_deflections_and_galaxies_from(
            deflections=tracer.deflections_yx_2d_from(grid=grid),
            galaxies=[source_galaxy],
            padded_deflections=tracer.deflections_yx_2d_from(grid=grid),
        )


def test__via_deflections_and_galaxies_from__default__unpadded_path_unchanged():
    simulator, tracer, source_galaxy, grid = _simulator_tracer_and_grid()

    deflections = tracer.deflections_yx_2d_from(grid=grid)

    dataset = simulator.via_deflections_and_galaxies_from(
        deflections=deflections, galaxies=[source_galaxy]
    )

    deflected_grid = al.Grid2D(
        values=grid - deflections, mask=grid.mask, over_sample_size=1
    )

    dataset_via_image = simulator.via_image_from(
        image=source_galaxy.image_2d_from(grid=deflected_grid)
    )

    assert (dataset.data.array == dataset_via_image.data.array).all()


@pytest.mark.parametrize(
    "dataset_model",
    [
        al.DatasetModel(),
        al.DatasetModel(grid_offset=(0.13, -0.08), grid_rotation_angle=25.0),
    ],
)
def test__via_source_image_from__matches_via_tracer_from_at_edges(dataset_model):
    # The source image samples the same light profile the tracer's source galaxy carries, so the two routes
    # differ only by the source-plane interpolation; a smooth (n=1) source keeps that small. Before the fix the
    # image was zero-padded, a no-op against the convolver's own zero boundary, so the edge pixels missed the flux
    # the PSF blurs in from outside the image (max edge difference ~6% of the peak here).
    simulator, _, _, grid = _simulator_tracer_and_grid()
    grid = dataset_model.transformed_grid_from(grid)

    source_light = al.lp.SersicSph(
        centre=(0.0, 0.0), intensity=1.0, effective_radius=0.4, sersic_index=1.0
    )
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.01, 0.02), einstein_radius=0.6),
            ),
            al.Galaxy(redshift=1.0, light=source_light),
        ]
    )

    source_plane_grid = al.Grid2D.uniform(shape_native=(201, 201), pixel_scales=0.02)
    source_image = source_light.image_2d_from(grid=source_plane_grid)

    dataset = simulator.via_source_image_from(
        tracer=tracer, grid=grid, source_image=source_image
    )
    reference = simulator.via_tracer_from(tracer=tracer, grid=grid)

    data = dataset.data.native.array
    ref = reference.data.native.array

    assert data.shape == grid.shape_native

    diff = np.abs(data - ref)
    edges = max(diff[0].max(), diff[-1].max(), diff[:, 0].max(), diff[:, -1].max())

    assert edges < 1.0e-3 * ref.max()


@pytest.mark.parametrize("use_real_space_convolution", [True, False])
@pytest.mark.parametrize("in_basis", [False, True])
def test__via_source_image_from__operated_lens_light_is_included_and_not_convolved(
    in_basis, use_real_space_convolution
):
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.1, over_sample_size=1)
    simulator = al.SimulatorImaging(
        exposure_time=1.0,
        psf=al.Convolver.from_gaussian(
            shape_native=(7, 7), sigma=0.2, pixel_scales=0.1, normalize=True
        ),
        background_sky_level=0.0,
        use_real_space_convolution=use_real_space_convolution,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )
    source_image = al.Array2D.ones(shape_native=(11, 11), pixel_scales=0.05)
    operated = al.lp_operated.Gaussian(centre=(0.3, -0.2), intensity=1.0, sigma=0.2)
    lens = dict(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=0.3, effective_radius=0.4),
        mass=al.mp.IsothermalSph(einstein_radius=0.6),
    )

    # The operated light of the source galaxy is ignored, as the source image takes its place.
    source = al.Galaxy(redshift=1.0, point=al.lp_operated.Gaussian(intensity=9.0))

    without, dataset = (
        simulator.via_source_image_from(
            tracer=al.Tracer(galaxies=[al.Galaxy(**lens, **point), source]),
            grid=grid,
            source_image=source_image,
        ).data.native.array
        for point in (
            {},
            {"point": al.lp_basis.Basis([operated]) if in_basis else operated},
        )
    )

    assert without.max() > 0.1
    np.testing.assert_allclose(
        dataset - without, operated.image_2d_from(grid=grid).native.array, atol=1.0e-12
    )


@pytest.mark.parametrize("shape_native", [(10, 10), (21, 21)])
@pytest.mark.parametrize("use_padded_deflections", [False, True])
def test__via_deflections_and_galaxies_from__small_datasets_env__output_unchanged(
    shape_native, use_padded_deflections, monkeypatch
):
    """
    Small-dataset mode gives every grid an over sampler of size 2 and shrinks uniform grids above 16x16, neither of
    which must reach the grid paired with the input deflection angle map.
    """
    simulator, tracer, source_galaxy, _ = _simulator_tracer_and_grid()
    grid = al.Grid2D.uniform(
        shape_native=shape_native, pixel_scales=0.1, over_sample_size=1
    )

    kwargs = dict(
        deflections=tracer.deflections_yx_2d_from(grid=grid), galaxies=[source_galaxy]
    )

    if use_padded_deflections:
        kwargs["padded_deflections"] = tracer.deflections_yx_2d_from(
            grid=grid.padded_grid_from(
                kernel_shape_native=simulator.psf.kernel.shape_native
            )
        )

    dataset = simulator.via_deflections_and_galaxies_from(**kwargs)

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    dataset_small = simulator.via_deflections_and_galaxies_from(**kwargs)

    assert dataset_small.shape_native == shape_native
    np.testing.assert_array_equal(dataset_small.data.array, dataset.data.array)


@pytest.mark.parametrize("use_real_space_convolution", [True, False])
def test__via_tracer_from__operated_light_profile_only__not_convolved_with_psf(
    use_real_space_convolution,
):
    grid = al.Grid2D.uniform(shape_native=(41, 41), pixel_scales=0.1, over_sample_size=1)
    psf = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(11, 11),
        sigma=0.2,
        pixel_scales=grid.pixel_scales,
        normalize=True,
    )
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0),
        point_image=al.lp_operated.Gaussian(centre=(0.5, 0.3), intensity=1.0, sigma=0.2),
    )
    tracer = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)])

    simulator = al.SimulatorImaging(
        exposure_time=1.0,
        psf=psf,
        background_sky_level=0.0,
        use_real_space_convolution=use_real_space_convolution,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)
    expected = np.asarray(tracer.image_2d_from(grid=grid).native)

    np.testing.assert_allclose(np.asarray(dataset.data.native), expected, atol=1.0e-12)
    # Non-vacuous check: double-convolving the operated profile would alter peak flux substantially
    double_convolved = np.asarray(
        simulator._convolve_image_from(image=tracer.image_2d_from(grid=grid)).native
    )
    assert np.abs(np.asarray(dataset.data.native) - double_convolved).max() > 0.3


@pytest.mark.parametrize("use_real_space_convolution", [True, False])
@pytest.mark.parametrize("over_sample_size", [1, 2])
def test__via_tracer_from__mixed_normal_and_operated__matches_fit_imaging(
    use_real_space_convolution, over_sample_size
):
    grid = al.Grid2D.uniform(
        shape_native=(31, 31), pixel_scales=0.1, over_sample_size=over_sample_size
    )
    psf = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(9, 9),
        sigma=0.2,
        pixel_scales=grid.pixel_scales,
        normalize=True,
    )
    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(
            centre=(0.0, 0.0), intensity=0.4, effective_radius=0.5, sersic_index=2.0
        ),
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=0.8),
        point_image=al.lp_operated.Gaussian(centre=(0.4, -0.3), intensity=1.0, sigma=0.2),
    )
    source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.1, 0.1), intensity=0.3, effective_radius=0.3, sersic_index=1.0
        ),
    )
    tracer = al.Tracer(galaxies=[lens, source])

    simulator = al.SimulatorImaging(
        exposure_time=10.0,
        psf=psf,
        background_sky_level=0.0,
        use_real_space_convolution=use_real_space_convolution,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    # Compare directly against separate normal-convolved + operated-unconvolved sum
    normal_only_tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, bulge=lens.bulge, mass=lens.mass),
            source,
        ]
    )
    normal_data = np.asarray(
        simulator.via_tracer_from(tracer=normal_only_tracer, grid=grid).data.native
    )
    operated_image = np.asarray(
        tracer.image_2d_from(grid=grid, operated_only=True).native
    )
    np.testing.assert_allclose(
        np.asarray(dataset.data.native), normal_data + operated_image, atol=1.0e-12
    )

    # Round-trip parity with FitImaging on a circular mask across both real-space/FFT
    # convolution and over_sample_size=1 and 2. For over_sample_size=2, apply_mask uses
    # over_sample_size=1 on the blurring grid while simulation uses 2 in the full frame,
    # so the residual matches the normal-only FitImaging residual to machine precision
    # (and is identically 0 for over_sample_size=1).
    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=1.0,
    )
    fit = al.FitImaging(dataset=dataset.apply_mask(mask=mask), tracer=tracer)
    if over_sample_size == 1:
        np.testing.assert_allclose(
            np.asarray(fit.residual_map.array), 0.0, atol=1.0e-12
        )
    else:
        normal_dataset = simulator.via_tracer_from(
            tracer=normal_only_tracer, grid=grid
        )
        fit_normal = al.FitImaging(
            dataset=normal_dataset.apply_mask(mask=mask), tracer=normal_only_tracer
        )
        np.testing.assert_allclose(
            np.asarray(fit.residual_map.array),
            np.asarray(fit_normal.residual_map.array),
            atol=1.0e-12,
        )


@pytest.mark.parametrize("include_normal_light", [False, True])
def test__via_tracer_from__oversampled_psf_and_standard_psf__agree_on_operated_profile(
    include_normal_light,
):
    grid = al.Grid2D.uniform(shape_native=(25, 25), pixel_scales=0.1, over_sample_size=2)
    psf_std = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(7, 7),
        sigma=0.2,
        pixel_scales=0.1,
        normalize=True,
    )
    psf_os = al.Convolver.from_gaussian(
        convolve_over_sample_size=2,
        shape_native=(13, 13),
        sigma=0.2,
        pixel_scales=0.05,
        normalize=True,
    )
    bulge = (
        al.lp.Sersic(
            centre=(0.0, 0.0), intensity=0.4, effective_radius=0.5, sersic_index=2.0
        )
        if include_normal_light
        else None
    )
    lens = al.Galaxy(
        redshift=0.5,
        bulge=bulge,
        mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=0.8),
        point_image=al.lp_operated.Gaussian(centre=(0.3, -0.2), intensity=1.0, sigma=0.2),
    )
    tracer = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)])
    normal_tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, bulge=bulge, mass=lens.mass), al.Galaxy(redshift=1.0)]
    )

    sim_std = al.SimulatorImaging(
        exposure_time=1.0,
        psf=psf_std,
        background_sky_level=0.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )
    sim_os = al.SimulatorImaging(
        exposure_time=1.0,
        psf=psf_os,
        background_sky_level=0.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )

    ds_std = sim_std.via_tracer_from(tracer=tracer, grid=grid)
    ds_os = sim_os.via_tracer_from(tracer=tracer, grid=grid)
    operated = np.asarray(tracer.image_2d_from(grid=grid, operated_only=True).native)

    expected_std = (
        np.asarray(sim_std.via_tracer_from(tracer=normal_tracer, grid=grid).data.native)
        + operated
    )
    expected_os = (
        np.asarray(sim_os.via_tracer_from(tracer=normal_tracer, grid=grid).data.native)
        + operated
    )

    np.testing.assert_allclose(np.asarray(ds_std.data.native), expected_std, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(ds_os.data.native), expected_os, atol=1.0e-12)


@pytest.mark.parametrize("include_normal_light", [False, True])
def test__via_tracer_from__operated_profile__includes_flux_in_poisson_noise_and_handles_no_psf(
    include_normal_light,
):
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.1, over_sample_size=1)
    psf = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(7, 7),
        sigma=0.2,
        pixel_scales=grid.pixel_scales,
        normalize=True,
    )
    bulge = (
        al.lp.Sersic(
            centre=(0.0, 0.0), intensity=0.3, effective_radius=0.4, sersic_index=1.0
        )
        if include_normal_light
        else None
    )
    lens = al.Galaxy(
        redshift=0.5,
        bulge=bulge,
        point_image=al.lp_operated.Gaussian(centre=(0.0, 0.0), intensity=5.0, sigma=0.2),
    )
    tracer = al.Tracer(galaxies=[lens])

    sim_noisy = al.SimulatorImaging(
        exposure_time=100.0,
        psf=psf,
        background_sky_level=0.5,
        add_poisson_noise_to_data=True,
        include_poisson_noise_in_noise_map=True,
        noise_seed=1,
    )
    dataset_noisy = sim_noisy.via_tracer_from(tracer=tracer, grid=grid)

    # Exact reference: Poisson noise & noise_map drawn from convolved(normal) + operated
    padded_grid = grid.padded_grid_from(kernel_shape_native=psf.kernel.shape_native)
    normal_only_tracer = al.Tracer(galaxies=[al.Galaxy(redshift=0.5, bulge=bulge)])
    normal_dataset = sim_noisy.via_tracer_from(tracer=normal_only_tracer, grid=grid)
    normal_conv = sim_noisy._convolve_image_from(
        image=tracer.image_2d_from(grid=padded_grid, operated_only=False)
    )
    operated_padded = tracer.image_2d_from(grid=padded_grid, operated_only=True)
    expected_padded = normal_conv + operated_padded
    expected_noisy = sim_noisy.via_image_from(
        image=expected_padded, image_is_convolved=True
    ).trimmed_after_convolution_from(kernel_shape=psf.kernel.shape_native)

    operated_native = np.asarray(tracer.image_2d_from(grid=grid, operated_only=True).native)
    peak_idx = np.unravel_index(np.argmax(operated_native), operated_native.shape)
    # Operated flux strictly increases the Poisson noise map at the peak above normal-only
    assert dataset_noisy.noise_map.native[peak_idx] > normal_dataset.noise_map.native[peak_idx]
    np.testing.assert_allclose(
        np.asarray(dataset_noisy.data.native),
        np.asarray(expected_noisy.data.native),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(dataset_noisy.noise_map.native),
        np.asarray(expected_noisy.noise_map.native),
        atol=1.0e-12,
    )

    # Same exact fixed-seed noisy parity for via_galaxies_from
    galaxies_noisy = sim_noisy.via_galaxies_from(galaxies=[lens], grid=grid)
    np.testing.assert_allclose(
        np.asarray(galaxies_noisy.data.native),
        np.asarray(dataset_noisy.data.native),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(galaxies_noisy.noise_map.native),
        np.asarray(dataset_noisy.noise_map.native),
        atol=1.0e-12,
    )

    # Also verify psf=None (Convolver.no_blur) works cleanly with operated profiles
    sim_no_psf = al.SimulatorImaging(
        exposure_time=1.0,
        psf=None,
        background_sky_level=0.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )
    dataset_no_psf = sim_no_psf.via_tracer_from(tracer=tracer, grid=grid)
    np.testing.assert_allclose(
        np.asarray(dataset_no_psf.data.native),
        np.asarray(tracer.image_2d_from(grid=grid).native),
        atol=1.0e-12,
    )


def test__via_galaxies_from__operated_light_profile__not_convolved_with_psf():
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.1, over_sample_size=1)
    psf = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(7, 7),
        sigma=0.2,
        pixel_scales=grid.pixel_scales,
        normalize=True,
    )
    galaxy = al.Galaxy(
        redshift=0.5,
        point_image=al.lp_operated.Gaussian(centre=(0.2, -0.2), intensity=1.0, sigma=0.2),
    )
    simulator = al.SimulatorImaging(
        exposure_time=1.0,
        psf=psf,
        background_sky_level=0.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )
    dataset = simulator.via_galaxies_from(galaxies=[galaxy], grid=grid)
    np.testing.assert_allclose(
        np.asarray(dataset.data.native),
        np.asarray(galaxy.image_2d_from(grid=grid).native),
        atol=1.0e-12,
    )


@pytest.mark.parametrize("use_padded_deflections", [False, True])
def test__via_deflections_and_galaxies_from__operated_light_profile__not_convolved(
    use_padded_deflections,
):
    simulator, tracer, source_galaxy, grid = _simulator_tracer_and_grid()
    operated_only_galaxy = al.Galaxy(
        redshift=1.0,
        point_image=al.lp_operated.Gaussian(centre=(0.1, -0.1), intensity=1.0, sigma=0.2),
    )

    deflections = tracer.deflections_yx_2d_from(grid=grid)
    # Pass a mixed galaxy list: one normal-only galaxy + one operated-only galaxy
    kwargs = dict(
        deflections=deflections, galaxies=[source_galaxy, operated_only_galaxy]
    )
    if use_padded_deflections:
        padded_grid = grid.padded_grid_from(
            kernel_shape_native=simulator.psf.kernel.shape_native
        )
        kwargs["padded_deflections"] = tracer.deflections_yx_2d_from(grid=padded_grid)

    dataset = simulator.via_deflections_and_galaxies_from(**kwargs)

    normal_dataset = simulator.via_deflections_and_galaxies_from(
        deflections=deflections,
        galaxies=[source_galaxy],
        **(
            {"padded_deflections": kwargs["padded_deflections"]}
            if use_padded_deflections
            else {}
        ),
    )
    deflected_grid = al.Grid2D(
        values=grid - deflections, mask=grid.mask, over_sample_size=1
    )
    operated_image = np.asarray(
        operated_only_galaxy.image_2d_from(grid=deflected_grid, operated_only=True).native
    )

    np.testing.assert_allclose(
        np.asarray(dataset.data.native),
        np.asarray(normal_dataset.data.native) + operated_image,
        atol=1.0e-12,
    )

    if not use_padded_deflections:
        sim_no_psf = al.SimulatorImaging(
            exposure_time=1.0,
            psf=None,
            background_sky_level=0.0,
            add_poisson_noise_to_data=False,
            include_poisson_noise_in_noise_map=False,
            noise_if_add_noise_false=1.0,
        )
        ds_no_psf = sim_no_psf.via_deflections_and_galaxies_from(
            deflections=deflections, galaxies=[operated_only_galaxy]
        )
        np.testing.assert_allclose(
            np.asarray(ds_no_psf.data.native), operated_image, atol=1.0e-12
        )

        # Fixed-seed Poisson noise on via_deflections_and_galaxies_from matches total flux
        sim_noisy = al.SimulatorImaging(
            exposure_time=100.0,
            psf=simulator.psf,
            background_sky_level=0.5,
            add_poisson_noise_to_data=True,
            include_poisson_noise_in_noise_map=True,
            noise_seed=1,
        )
        noisy_ds = sim_noisy.via_deflections_and_galaxies_from(
            deflections=deflections, galaxies=[source_galaxy, operated_only_galaxy]
        )
        expected_pre_noise = (
            sim_noisy._convolve_image_from(
                image=source_galaxy.image_2d_from(grid=deflected_grid)
            )
            + operated_only_galaxy.image_2d_from(grid=deflected_grid, operated_only=True)
        )
        expected_noisy = sim_noisy.via_image_from(
            image=expected_pre_noise, image_is_convolved=True
        )
        np.testing.assert_allclose(
            np.asarray(noisy_ds.data.native),
            np.asarray(expected_noisy.data.native),
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            np.asarray(noisy_ds.noise_map.native),
            np.asarray(expected_noisy.noise_map.native),
            atol=1.0e-12,
        )


def test__via_tracer_and_deflections__basis_with_operated_profile__not_convolved():
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.1, over_sample_size=1)
    psf = al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(7, 7),
        sigma=0.2,
        pixel_scales=grid.pixel_scales,
        normalize=True,
    )
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp.Sersic(centre=(0.0, 0.0), intensity=1.0, effective_radius=0.5, sersic_index=2.0),
            al.lp_operated.Gaussian(centre=(0.0, 0.0), intensity=2.0, sigma=0.05),
        ]
    )
    lens = al.Galaxy(redshift=0.5, bulge=basis)
    tracer = al.Tracer(galaxies=[lens])
    simulator = al.SimulatorImaging(
        exposure_time=1.0,
        psf=psf,
        background_sky_level=0.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    padded_grid = grid.padded_grid_from(kernel_shape_native=psf.kernel.shape_native)
    expected_padded = (
        simulator._convolve_image_from(
            image=tracer.image_2d_from(grid=padded_grid, operated_only=False)
        )
        + tracer.image_2d_from(grid=padded_grid, operated_only=True)
    )
    expected = simulator.via_image_from(
        image=expected_padded, image_is_convolved=True
    ).trimmed_after_convolution_from(kernel_shape=psf.kernel.shape_native)

    np.testing.assert_allclose(
        np.asarray(dataset.data.native),
        np.asarray(expected.data.native),
        atol=1.0e-12,
    )

    # Confirm the Basis operated profile was NOT blurred by the PSF.
    blurred_all = simulator.via_image_from(
        image=tracer.padded_image_2d_from(grid=grid, psf_shape_2d=psf.kernel.shape_native)
    ).trimmed_after_convolution_from(kernel_shape=psf.kernel.shape_native)
    assert np.max(np.abs(np.asarray(dataset.data.native) - np.asarray(blurred_all.data.native))) > 0.5

    # Deflections path (with padded_deflections) matches via_tracer_from identically.
    deflections = tracer.deflections_yx_2d_from(grid=grid)
    padded_deflections = tracer.deflections_yx_2d_from(grid=padded_grid)
    deflections_ds = simulator.via_deflections_and_galaxies_from(
        deflections=deflections,
        galaxies=[lens],
        padded_deflections=padded_deflections,
    )
    np.testing.assert_allclose(
        np.asarray(deflections_ds.data.native),
        np.asarray(dataset.data.native),
        atol=1.0e-12,
    )
