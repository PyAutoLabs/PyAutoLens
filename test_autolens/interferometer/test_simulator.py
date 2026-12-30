import autolens as al
import numpy as np
import pytest


def test__from_tracer__same_as_tracer_input():
    grid = al.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    lens_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(intensity=1.0),
        mass=al.mp.Isothermal(einstein_radius=1.6),
    )

    source_galaxy = al.Galaxy(redshift=1.0, light=al.lp.Sersic(intensity=0.3))

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.ones(shape=(7, 2)),
        exposure_time=10000.0,
        noise_sigma=0.1,
        noise_seed=1,
    )

    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    interferometer_via_image = simulator.via_image_from(
        image=tracer.image_2d_from(grid=grid)
    )

    assert (dataset.data == interferometer_via_image.data.array).all()
    assert (dataset.uv_wavelengths == interferometer_via_image.uv_wavelengths).all()
    assert (dataset.noise_map == interferometer_via_image.noise_map).all()


def test__via_deflections_and_galaxies_from__same_as_calculation_using_tracer():
    grid = al.Grid2D.uniform(
        shape_native=(20, 20), pixel_scales=0.05, over_sample_size=1
    )

    lens_galaxy = al.Galaxy(redshift=0.5, mass=al.mp.Isothermal(einstein_radius=1.6))

    source_galaxy = al.Galaxy(redshift=1.0, light=al.lp.Sersic(intensity=0.3))

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.ones(shape=(7, 2)),
        exposure_time=10000.0,
        noise_sigma=0.1,
        noise_seed=1,
    )

    dataset = simulator.via_deflections_and_galaxies_from(
        deflections=tracer.deflections_yx_2d_from(grid=grid),
        galaxies=[source_galaxy],
    )

    interferometer_via_image = simulator.via_image_from(
        image=tracer.image_2d_from(grid=grid)
    )

    assert (dataset.data == interferometer_via_image.data.array).all()
    assert (interferometer_via_image.uv_wavelengths == dataset.uv_wavelengths).all()
    assert (dataset.noise_map == interferometer_via_image.noise_map).all()


def test__simulate_interferometer_from_lens__source_galaxy__compare_to_interferometer():
    lens_galaxy = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.17647, 0.0)
        ),
    )

    source_galaxy = al.Galaxy(
        redshift=0.5,
        light=al.lp.Sersic(
            centre=(0.1, 0.1),
            ell_comps=(0.096225, -0.055555),
            intensity=0.3,
            effective_radius=1.0,
            sersic_index=2.5,
        ),
    )

    grid = al.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.05)

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.ones(shape=(7, 2)),
        exposure_time=10000.0,
        noise_sigma=0.1,
        noise_seed=1,
    )

    dataset = simulator.via_galaxies_from(
        galaxies=[lens_galaxy, source_galaxy], grid=grid
    )

    tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy])

    interferometer_via_image = simulator.via_image_from(
        image=tracer.image_2d_from(grid=grid)
    )

    assert dataset.data == pytest.approx(interferometer_via_image.data.array, 1.0e-4)
    assert (dataset.uv_wavelengths == interferometer_via_image.uv_wavelengths).all()
    assert (interferometer_via_image.noise_map == dataset.noise_map).all()


@pytest.mark.parametrize("shape_native", [(10, 10), (20, 20)])
def test__via_deflections_and_galaxies_from__small_datasets_env__output_unchanged(
    shape_native, monkeypatch
):
    """
    Small-dataset mode gives every grid an over sampler of size 2 and shrinks uniform grids above 16x16, neither of
    which must reach the grid paired with the input deflection angle map.
    """
    grid = al.Grid2D.uniform(
        shape_native=shape_native, pixel_scales=0.1, over_sample_size=1
    )

    source_galaxy = al.Galaxy(redshift=1.0, light=al.lp.Sersic(intensity=0.3))

    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, mass=al.mp.Isothermal(einstein_radius=0.6)),
            source_galaxy,
        ]
    )

    simulator = al.SimulatorInterferometer(
        uv_wavelengths=np.array([[1.0e4, 2.0e4], [-3.0e4, 5.0e3]]),
        exposure_time=10000.0,
        noise_sigma=0.1,
        noise_seed=1,
    )

    kwargs = dict(
        deflections=tracer.deflections_yx_2d_from(grid=grid), galaxies=[source_galaxy]
    )

    dataset = simulator.via_deflections_and_galaxies_from(**kwargs)

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    dataset_small = simulator.via_deflections_and_galaxies_from(**kwargs)

    np.testing.assert_array_equal(dataset_small.data.array, dataset.data.array)


def test__via_source_image_from__operated_lens_light_is_included(
    uv_wavelengths_7x2,
):
    grid = al.Grid2D.uniform(shape_native=(21, 21), pixel_scales=0.1)
    simulator = al.SimulatorInterferometer(
        uv_wavelengths=uv_wavelengths_7x2, exposure_time=1.0, noise_sigma=None
    )
    source_image = al.Array2D.zeros(shape_native=(5, 5), pixel_scales=0.1)
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.5, point=al.lp_operated.Gaussian(intensity=1.0)),
            al.Galaxy(redshift=1.0),
        ]
    )

    dataset = simulator.via_source_image_from(
        tracer=tracer, grid=grid, source_image=source_image
    )
    reference = simulator.via_tracer_from(tracer=tracer, grid=grid)

    assert np.abs(reference.data.array).max() > 0.0
    assert dataset.data.array == pytest.approx(reference.data.array, abs=1.0e-8)
