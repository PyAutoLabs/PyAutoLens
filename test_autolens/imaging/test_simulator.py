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
