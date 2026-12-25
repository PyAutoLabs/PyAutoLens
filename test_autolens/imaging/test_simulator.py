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
