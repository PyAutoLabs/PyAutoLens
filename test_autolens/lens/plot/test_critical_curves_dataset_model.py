"""
A fit with a `dataset_model` maps its dataset to the reference frame, in which the lens and its
critical curves are, with an offset, rotation or linear map. The images of the fit are in the
frame of the dataset, so the curves drawn over them must be too.
"""

import numpy as np
import pytest

import autolens as al
from autolens.imaging.plot import fit_imaging_plots
from autolens.interferometer.plot import fit_interferometer_plots

PIXEL_SCALE = 0.1

dataset_models = [
    pytest.param(None, id="none"),
    pytest.param(al.DatasetModel(grid_offset=(0.6, -0.4)), id="offset"),
    pytest.param(
        al.DatasetModel(grid_offset=(0.6, -0.4), grid_rotation_angle=40.0),
        id="offset_and_rotation",
    ),
    pytest.param(
        al.DatasetModel(
            grid_offset=(-0.4, 0.3), grid_linear_map=((-1.0, 0.2), (0.1, 0.9))
        ),
        id="linear_map",
    ),
]


@pytest.fixture(name="tracer")
def make_tracer():
    # The light has the shape of the mass, so the critical curve is an isophote of it.
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                bulge=al.lp.Exponential(ell_comps=(0.2, 0.1), effective_radius=2.0),
                mass=al.mp.Isothermal(ell_comps=(0.2, 0.1), einstein_radius=1.0),
            ),
            al.Galaxy(
                redshift=1.0,
                bulge=al.lp.ExponentialSph(intensity=1.0e-6, effective_radius=0.1),
            ),
        ]
    )


@pytest.fixture(name="mask")
def make_mask():
    return al.Mask2D.circular(
        shape_native=(60, 60), pixel_scales=PIXEL_SCALE, radius=2.9
    )


@pytest.fixture(name="panels")
def make_panels(monkeypatch):
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "0")
    panels = {}

    def plot_array(array, title, lines=None, **kwargs):
        panels[title] = (array, lines)

    for module in (fit_imaging_plots, fit_interferometer_plots):
        monkeypatch.setattr(module, "plot_array", plot_array)

    return panels


def _values_on_curve(array, line):
    x_min, _, _, y_max = array.geometry.extent
    rows = ((y_max - line[:, 0]) / PIXEL_SCALE).astype("int")
    columns = ((line[:, 1] - x_min) / PIXEL_SCALE).astype("int")
    return np.array(array.native.array)[rows, columns]


def _assert_curve_is_in_frame_of_dataset(panel, dataset_model, reference_line):
    array, lines = panel
    dataset_model = dataset_model or al.DatasetModel()

    # The dataset has an origin of (0.0, 0.0), so that of the image is a shift of its axes.
    line = al.Grid2DIrregular(lines[0] - np.array(array.mask.origin))

    assert np.array(
        dataset_model.transformed_grid_from(grid=line).array
    ) == pytest.approx(reference_line, abs=1.0e-8)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__fit_imaging(tracer, mask, panels, dataset_model, tmp_path):
    dataset = al.Imaging(
        data=al.Array2D.ones(shape_native=(60, 60), pixel_scales=PIXEL_SCALE),
        noise_map=al.Array2D.ones(shape_native=(60, 60), pixel_scales=PIXEL_SCALE),
        psf=al.Convolver(
            kernel=al.Array2D.no_mask(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                pixel_scales=PIXEL_SCALE,
            )
        ),
        over_sample_size_lp=1,
    ).apply_mask(mask=mask)

    fit = al.FitImaging(dataset=dataset, tracer=tracer, dataset_model=dataset_model)

    reference_line = fit_imaging_plots._compute_critical_curves_from_fit(fit)[0][0]

    for subplot in (
        fit_imaging_plots.subplot_fit,
        fit_imaging_plots.subplot_fit_log10,
        fit_imaging_plots.subplot_tracer_from_fit,
    ):
        panels.clear()
        subplot(fit, output_path=tmp_path, output_format="png")

        for title in ("Model Image", "Source Model Image"):
            _assert_curve_is_in_frame_of_dataset(
                panels[title], dataset_model, reference_line
            )

        array, lines = panels["Model Image"]
        values = _values_on_curve(array, lines[0])
        assert values == pytest.approx(np.mean(values), rel=0.1)

    # The panels of the tracer itself are in the reference frame.
    array, lines = panels["Lens Image"]
    assert np.array_equal(lines[0], reference_line)
    values = _values_on_curve(array, lines[0])
    assert values == pytest.approx(np.mean(values), rel=0.1)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__fit_interferometer(tracer, mask, panels, dataset_model, tmp_path):
    dataset = al.Interferometer(
        data=al.Visibilities(visibilities=np.ones(20) + 0j),
        noise_map=al.VisibilitiesNoiseMap(np.ones(20) + 1j),
        uv_wavelengths=np.random.default_rng(1).normal(scale=1.0e5, size=(20, 2)),
        real_space_mask=mask,
        transformer_class=al.TransformerDFT,
    )

    fit = al.FitInterferometer(
        dataset=dataset, tracer=tracer, dataset_model=dataset_model
    )

    reference_line = fit_interferometer_plots._compute_critical_curve_lines(
        tracer, mask.derive_grid.all_false
    )[0][0]

    for subplot, titles in (
        (fit_interferometer_plots.subplot_fit, ["Dirty Model Image"]),
        (fit_interferometer_plots.subplot_fit_dirty_images, ["Dirty Model Image"]),
        (
            fit_interferometer_plots.subplot_tracer_from_fit,
            ["Dirty Model Image", "Source Model Image"],
        ),
    ):
        panels.clear()
        subplot(fit, output_path=tmp_path, output_format="png")

        for title in titles:
            _assert_curve_is_in_frame_of_dataset(
                panels[title], dataset_model, reference_line
            )
