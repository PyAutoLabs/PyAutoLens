"""
A fit with a `dataset_model` evaluates its tracer on a grid which is offset and rotated from the dataset. Its images
have the pixels of the dataset, so they are plotted on the axes of the dataset, and its model image shows how far the
model is shifted and turned.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import autolens as al
from autoarray.plot.utils import GRID_TRANSFORM_GID
from autolens.imaging.plot import fit_imaging_plots
from autolens.interferometer.plot import fit_interferometer_plots

PIXEL_SCALE = 0.1
SHAPE = (60, 60)

dataset_models = [
    pytest.param(al.DatasetModel(grid_offset=(0.6, -0.4)), id="offset"),
    pytest.param(al.DatasetModel(grid_rotation_angle=35.0), id="rotation"),
    pytest.param(
        al.DatasetModel(grid_offset=(0.6, -0.4), grid_rotation_angle=35.0),
        id="offset_and_rotation",
    ),
    pytest.param(
        al.DatasetModel(grid_offset=(-0.3, 0.5), grid_rotation_angle=-35.0),
        id="offset_and_negative_rotation",
    ),
]


@pytest.fixture(autouse=True)
def plots(monkeypatch):
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "0")
    yield
    plt.close("all")


def _imaging(shape=SHAPE, pixel_scale=PIXEL_SCALE):
    return al.Imaging(
        data=al.Array2D.ones(shape_native=shape, pixel_scales=pixel_scale),
        noise_map=al.Array2D.ones(shape_native=shape, pixel_scales=pixel_scale),
        psf=al.Convolver(
            kernel=al.Array2D.no_mask(
                [[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]],
                pixel_scales=pixel_scale,
            )
        ),
        over_sample_size_lp=1,
    ).apply_mask(al.Mask2D.circular(shape_native=shape, pixel_scales=pixel_scale, radius=2.9))


def _interferometer(shape=SHAPE, pixel_scale=PIXEL_SCALE):
    return al.Interferometer(
        data=al.Visibilities(np.ones(20) + 0j),
        noise_map=al.VisibilitiesNoiseMap(np.ones(20) + 1j),
        uv_wavelengths=np.random.default_rng(1).normal(scale=1.0e5, size=(20, 2)),
        real_space_mask=al.Mask2D.circular(
            shape_native=shape, pixel_scales=pixel_scale, radius=2.9
        ),
        transformer_class=al.TransformerDFT,
    )


def _tracer(light=al.lp.Exponential):
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                bulge=light(effective_radius=0.3),
                mass=al.mp.IsothermalSph(einstein_radius=0.8),
            ),
            al.Galaxy(
                redshift=1.0,
                bulge=al.lp.ExponentialSph(centre=(0.05, 0.0), effective_radius=0.1),
            ),
        ]
    )


def _peak_from(image):
    return np.array(image.mask.derive_grid.unmasked.array)[np.argmax(image.array)]


def _marked_panels_from(figure):
    return [
        ax.get_title()
        for ax in figure.axes
        if any(artist.get_gid() == GRID_TRANSFORM_GID for artist in ax.get_children())
    ]


@pytest.mark.parametrize("dataset_model", dataset_models)
@pytest.mark.parametrize("light", [al.lp.Exponential, al.lp_linear.Exponential])
def test__fit_imaging__images_on_axes_of_dataset(dataset_model, light):
    fit = al.FitImaging(
        dataset=_imaging(), tracer=_tracer(light), dataset_model=dataset_model
    )

    images = [fit.model_data, fit.blurred_image, *fit.model_images_of_planes_list]
    images += list(fit.galaxy_image_dict.values())
    images += list(fit.galaxy_model_image_dict.values())
    if light is al.lp.Exponential:
        images += [fit.unmasked_blurred_image]
        images += fit.unmasked_blurred_image_of_planes_list

    for image in images:
        assert image.mask.origin == fit.data.mask.origin
        assert image.geometry.extent == fit.data.geometry.extent

    # The lens has a centre of (0.0, 0.0), so on the axes of the dataset it is at the offset.
    peak = _peak_from(list(fit.galaxy_image_dict.values())[0])
    assert peak == pytest.approx(np.array(dataset_model.grid_offset), abs=0.08)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__fit_interferometer__images_on_axes_of_dataset(dataset_model):
    fit = al.FitInterferometer(
        dataset=_interferometer(), tracer=_tracer(), dataset_model=dataset_model
    )

    for image in [fit.profile_image, *fit.galaxy_image_dict.values()]:
        assert image.mask.origin == fit.dirty_image.mask.origin

    peak = _peak_from(list(fit.galaxy_image_dict.values())[0])
    assert peak == pytest.approx(np.array(dataset_model.grid_offset), abs=0.08)

    for visibilities in fit.galaxy_model_visibilities_dict.values():
        assert isinstance(visibilities, al.Visibilities)


@pytest.mark.parametrize("dataset_model", [None, al.DatasetModel(), *dataset_models[:3]])
def test__subplots__only_model_image_is_marked(dataset_model, monkeypatch, tmp_path):
    figures = []
    for module in (fit_imaging_plots, fit_interferometer_plots):
        monkeypatch.setattr(
            module, "save_figure", lambda fig, *args, **kwargs: figures.append(fig)
        )

    fit = al.FitImaging(dataset=_imaging(), tracer=_tracer(), dataset_model=dataset_model)
    for subplot in (
        fit_imaging_plots.subplot_fit,
        fit_imaging_plots.subplot_fit_log10,
        fit_imaging_plots.subplot_tracer_from_fit,
    ):
        subplot(fit, output_path=tmp_path, output_format="png")

    fit = al.FitInterferometer(
        dataset=_interferometer(), tracer=_tracer(), dataset_model=dataset_model
    )
    for subplot in (
        fit_interferometer_plots.subplot_fit,
        fit_interferometer_plots.subplot_fit_dirty_images,
        fit_interferometer_plots.subplot_tracer_from_fit,
    ):
        subplot(fit, output_path=tmp_path, output_format="png")

    assert len(figures) == 6

    is_marked = dataset_model is not None and (
        any(dataset_model.grid_offset) or dataset_model.grid_rotation_angle != 0.0
    )
    for i, figure in enumerate(figures):
        title = "Model Image" if i < 3 else "Dirty Model Image"
        assert _marked_panels_from(figure) == ([title] if is_marked else [])


def _labels_from(ax):
    """The text of the marks of a panel, e.g. `["(+0.6, -0.4)", "35 clockwise"]`."""
    return [
        artist.get_text().split("\n")[1].translate(LABEL_CHARACTERS)
        for artist in ax.texts
        if artist.get_gid() == GRID_TRANSFORM_GID and artist.get_text()
    ]


LABEL_CHARACTERS = {ord("\u2212"): "-", ord("\u2033"): None, ord("\u00b0"): None}


@pytest.mark.parametrize(
    "name", ["combined", "combined_log10", "joint", "interferometer"]
)
def test__datasets_with_different_pixel_scales__each_row_shows_its_own_marks(
    name, monkeypatch, tmp_path
):
    """Each dataset of a multi-wavelength or multi-exposure fit has its own offset and rotation."""
    from autogalaxy.imaging.model.joint import visualizer as joint_visualizer
    from autolens.imaging.model.joint.visualizer import _panels_from

    # The pixel scale, shape and `dataset_model` of each dataset, and the labels of its marks.
    rows = [
        (0.1, (60, 60), None, []),
        (0.05, (120, 120), al.DatasetModel(grid_offset=(0.6, -0.4)), ["(+0.6, -0.4)"]),
        (
            0.2,
            (31, 31),
            al.DatasetModel(grid_offset=(-0.02, 0.01), grid_rotation_angle=-0.5),
            ["(-0.02, +0.01)", "0.5 anticlockwise"],
        ),
    ]

    figures = []
    for module, function in (
        (fit_imaging_plots, "save_figure"),
        (fit_interferometer_plots, "save_figure"),
        (joint_visualizer, "_save_subplot"),
    ):
        monkeypatch.setattr(
            module, function, lambda fig, *args, **kwargs: figures.append(fig)
        )

    is_interferometer = name == "interferometer"
    dataset_from = _interferometer if is_interferometer else _imaging
    dataset_list = [dataset_from(shape, pixel_scale) for pixel_scale, shape, _, _ in rows]
    dataset_model_list = [dataset_model for _, _, dataset_model, _ in rows]

    if name == "joint":
        fit_joint = al.FitImagingJoint(
            dataset_list=dataset_list,
            tracer_list=[_tracer() for _ in rows],
            dataset_model_list=dataset_model_list,
            check_mask_footprint=False,
        )
        fit_list = fit_joint.fit_list
        joint_visualizer.subplot_fit_combined_joint(
            fit=fit_joint,
            output_path=tmp_path,
            panels_from=_panels_from,
            plot_source=lambda *args: False,
        )
    else:
        cls = al.FitInterferometer if is_interferometer else al.FitImaging
        fit_list = [
            cls(dataset=dataset, tracer=_tracer(), dataset_model=dataset_model)
            for dataset, dataset_model in zip(dataset_list, dataset_model_list)
        ]
        {
            "combined": fit_imaging_plots.subplot_fit_combined,
            "combined_log10": fit_imaging_plots.subplot_fit_combined_log10,
            "interferometer": fit_interferometer_plots.subplot_fit_interferometer_combined,
        }[name](fit_list, output_path=tmp_path, output_format="png")

    title = "Dirty Model Image" if is_interferometer else "Lens Model Image"
    (figure,) = figures
    axes = [ax for ax in figure.axes if ax.get_title() == title]
    assert [_labels_from(ax) for ax in axes] == [labels for *_, labels in rows]
    assert len(_marked_panels_from(figure)) == 2

    for fit, (pixel_scale, _, dataset_model, _) in zip(fit_list, rows):
        image = list(fit.galaxy_image_dict.values())[0]
        assert image.mask.origin == (0.0, 0.0)
        offset = np.array((dataset_model or al.DatasetModel()).grid_offset)
        assert _peak_from(image) == pytest.approx(offset, abs=0.75 * pixel_scale)
