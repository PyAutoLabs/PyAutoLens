"""
The mappings of a fit whose `dataset_model` offsets, rotates or flips its dataset are in the frame of the dataset.

Each is compared with a fit to the same dataset without a `dataset_model`, whose profiles were moved, turned and
flipped by hand to where they are on the image. Both fits have the same likelihood, so they have the same images.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import autolens as al
import autoarray.inversion.plot.inversion_plots as inversion_plots
from autolens.imaging.plot import fit_imaging_plots
from autolens.lens import mappings

# The pixel scale, shape and origin of a dataset, then how its image has the model: the (y, x) shift from its origin,
# the anticlockwise turn, and whether it is first flipped up-down (as a dataset loaded in native FITS row order is).
cases = [
    pytest.param(0.1, (60, 60), (0.0, 0.0), (0.5, -0.3), 0.0, False, id="offset"),
    pytest.param(0.06, (90, 90), (0.0, 0.0), (0.5, -0.3), -25.0, False, id="rotation"),
    pytest.param(0.16, (37, 37), (1.3, -2.1), (-0.2, 0.4), 65.0, False, id="origin"),
    pytest.param(0.1, (60, 60), (0.0, 0.0), (0.3, 0.2), 25.0, True, id="flip"),
]


@pytest.fixture(autouse=True)
def plots(monkeypatch):
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "0")
    yield
    plt.close("all")


def _dataset_model_from(offset, turn, flip):
    if not flip:
        return al.DatasetModel(grid_offset=offset, grid_rotation_angle=-turn)

    # Undoes the turn and then the flip, in (y, x) order. `DatasetModel.from_wcs` makes a map like this.
    cos, sin = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
    grid_linear_map = np.diag([-1.0, 1.0]) @ np.array([[cos, -sin], [sin, cos]])
    return al.DatasetModel(grid_offset=offset, grid_linear_map=grid_linear_map)


def _tracer(offset=(0.0, 0.0), turn=0.0, flip=False, mesh=None):
    def centre_from(y, x):
        cos, sin = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
        y = -y if flip else y
        return offset[0] + y * cos + x * sin, offset[1] + x * cos - y * sin

    def ell_comps_from(axis_ratio, angle):
        angle = turn + (-angle if flip else angle)
        return al.convert.ell_comps_from(axis_ratio=axis_ratio, angle=angle)

    if mesh is None:
        source = dict(
            bulge=al.lp.Exponential(
                centre=centre_from(0.1, 0.05),
                ell_comps=ell_comps_from(0.6, 80.0),
                intensity=3.0,
                effective_radius=0.1,
            )
        )
    else:
        source = dict(
            pixelization=al.Pixelization(
                mesh=mesh, regularization=al.reg.Constant(coefficient=1.0)
            )
        )
    mass = al.mp.Isothermal(
        centre=centre_from(0.0, 0.0),
        ell_comps=ell_comps_from(0.7, 30.0),
        einstein_radius=0.9,
    )
    return al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0, **source)]
    )


def _imaging(pixel_scale, shape, origin, tracer):
    kwargs = dict(pixel_scales=pixel_scale, origin=origin)
    grid = al.Grid2D.uniform(shape_native=shape, over_sample_size=1, **kwargs)
    noise = np.random.default_rng(1).normal(0.0, 0.05, shape)
    return al.Imaging(
        data=al.Array2D.no_mask(
            tracer.image_2d_from(grid=grid).native.array + noise, **kwargs
        ),
        noise_map=al.Array2D.no_mask(np.full(shape, 0.05), **kwargs),
        psf=al.Convolver(
            kernel=al.Array2D.no_mask(
                [[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]],
                pixel_scales=pixel_scale,
            )
        ),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    ).apply_mask(
        al.Mask2D.circular(shape_native=shape, radius=2.4, centre=origin, **kwargs)
    )


def _interferometer(pixel_scale, shape, origin, tracer):
    rng = np.random.default_rng(1)
    return al.Interferometer(
        data=al.Visibilities(rng.normal(size=60) + 1j * rng.normal(size=60)),
        noise_map=al.VisibilitiesNoiseMap(np.ones(60) + 1j),
        uv_wavelengths=rng.normal(scale=1.0e5, size=(60, 2)),
        real_space_mask=al.Mask2D.circular(
            shape_native=shape,
            pixel_scales=pixel_scale,
            radius=2.4,
            centre=origin,
            origin=origin,
        ),
        transformer_class=al.TransformerDFT,
    )


def _fits_from(case, is_pixelized=False, is_interferometer=False):
    """The fit with a `dataset_model`, and that whose profiles are moved by hand."""
    pixel_scale, shape, origin, shift, turn, flip = case
    offset = (origin[0] + shift[0], origin[1] + shift[1])
    moved = dict(offset=offset, turn=turn, flip=flip)
    dataset_model = _dataset_model_from(**moved)

    dataset_from = _interferometer if is_interferometer else _imaging
    dataset = dataset_from(pixel_scale, shape, origin, _tracer(**moved))
    cls = al.FitInterferometer if is_interferometer else al.FitImaging

    if not is_pixelized:
        fits = [
            cls(dataset=dataset, tracer=_tracer(), dataset_model=dataset_model),
            cls(dataset=dataset, tracer=_tracer(**moved)),
        ]
    else:
        pixels = dataset.mask.derive_grid.unmasked.array
        mesh_grid = al.Grid2DIrregular(pixels[:: len(pixels) // 150])
        mesh = al.mesh.Delaunay(pixels=len(mesh_grid))
        fits = []
        for tracer, grid, model in (
            (_tracer(mesh=mesh), dataset_model.transformed_grid_from(mesh_grid), dataset_model),
            (_tracer(mesh=mesh, **moved), mesh_grid, None),
        ):
            adapt_images = al.AdaptImages(
                galaxy_image_plane_mesh_grid_dict={tracer.galaxies[1]: grid}
            )
            fits.append(
                cls(dataset=dataset, tracer=tracer, dataset_model=model, adapt_images=adapt_images)
            )

    assert fits[0].figure_of_merit == pytest.approx(fits[1].figure_of_merit, rel=1.0e-7)
    return fits


def _inversion_from(fit):
    return getattr(fit, "inversion_with_data", fit.inversion)


@pytest.mark.parametrize("case", [case.values for case in cases], ids=[c.id for c in cases])
def test__multiple_images_of_light_profile__positions_and_pixels_in_dataset(case):
    fit, moved = _fits_from(case)
    pixel_scale = case[0]

    positions = mappings.multiple_image_positions_from(fit).array
    assert len(positions) >= 2
    assert positions == pytest.approx(
        mappings.multiple_image_positions_from(moved).array, abs=1.0e-6
    )
    assert np.array(mappings.multiple_image_pixel_coordinates_from(fit)) == pytest.approx(
        np.array(mappings.multiple_image_pixel_coordinates_from(moved)), abs=1.0e-6
    )

    # The triangles of the solver are placed differently on the image, so its regions can differ by a pixel.
    assert mappings.multiple_image_positions_from(fit, use_centroid=True).array == pytest.approx(
        mappings.multiple_image_positions_from(moved, use_centroid=True).array,
        abs=0.5 * pixel_scale,
    )
    assert mappings.magnifications_from(fit) == pytest.approx(
        mappings.magnifications_from(moved), rel=0.03
    )

    # A region is traced to the source, whose frame is that of the tracer.
    (mapping,) = mappings.mappings_from_fit(fit)
    region = mapping.image_regions[0]
    traced = mappings.traced_region_from(
        tracer=fit.tracer,
        region_grid=region.scaled_coordinates,
        dataset_model=fit.dataset_model,
    )
    assert np.mean(traced, axis=0) == pytest.approx((0.1, 0.05), abs=0.08)


@pytest.mark.parametrize("is_interferometer", [False, True])
@pytest.mark.parametrize("case", [case.values for case in cases], ids=[c.id for c in cases])
def test__pixelization__mappings_and_inversion_figure_in_dataset(
    case, is_interferometer, monkeypatch, tmp_path
):
    fits = _fits_from(case, is_pixelized=True, is_interferometer=is_interferometer)
    pix_indexes = [[30, 31], [60, 61]]

    contours, positions, panels = [], [], []
    monkeypatch.setattr(inversion_plots, "plot_mapper", lambda *args, **kwargs: None)

    for fit in fits:
        contours.append(
            [
                contour
                for mapping in mappings.mappings_from_fit(fit, pix_indexes=pix_indexes)
                for contour in mapping.image_contours
            ]
        )
        if not is_interferometer:
            positions.append(
                mappings.multiple_image_positions_from(fit, pix_indexes=pix_indexes).array
            )

        panels_of_fit = {}
        monkeypatch.setattr(
            inversion_plots,
            "plot_array",
            lambda array, title, grid=None, **kwargs: panels_of_fit.update(
                {title: (array, grid)}
            ),
        )
        inversion_plots.subplot_of_mapper(_inversion_from(fit), output_path=tmp_path)
        panels.append(panels_of_fit)

    assert len(contours[0]) >= 2
    for contour, expected in zip(*contours, strict=True):
        assert contour == pytest.approx(expected)

    if positions:
        assert positions[0] == pytest.approx(positions[1])

    assert len(panels[0]) == 6
    for title, (array, grid) in panels[0].items():
        expected, expected_grid = panels[1][title]
        assert array.geometry.extent == pytest.approx(expected.geometry.extent), title
        assert array.array == pytest.approx(expected.array, abs=1.0e-4), title
        if title == "Mesh Pixel Grid Overlaid":
            assert np.array(grid) == pytest.approx(np.array(expected_grid))


@pytest.mark.parametrize("is_pixelized", [False, True])
@pytest.mark.parametrize("case", [case.values for case in cases], ids=[c.id for c in cases])
def test__subplot_mappings__regions_drawn_over_the_images(
    case, is_pixelized, monkeypatch, tmp_path
):
    figures = []
    monkeypatch.setattr(fit_imaging_plots, "save_figure", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        fit_imaging_plots,
        "plot_regions",
        lambda ax, regions, **kwargs: figures[-1].update(
            {ax.get_title(): (ax.images[0].get_extent(), regions)}
        ),
    )
    for fit in _fits_from(case, is_pixelized=is_pixelized):
        figures.append({})
        fit_imaging_plots.subplot_mappings(
            fit,
            output_path=tmp_path,
            pix_indexes=[[30, 31], [60, 61]] if is_pixelized else None,
        )

    for title in ("Lens Light Subtracted", "Source Model Image"):
        extent, regions = figures[0][title]
        expected_extent, expected_regions = figures[1][title]
        assert extent == pytest.approx(expected_extent)

        # The furthest that an edge of the regions is from the regions of the other fit.
        points, expected = (
            np.vstack([contour for region in value for contour in region])
            for value in (regions, expected_regions)
        )
        distances = np.hypot(*(points[:, None] - expected[None]).T)
        furthest = max(distances.min(axis=0).max(), distances.min(axis=1).max())
        assert furthest < (1.0e-6 if is_pixelized else 1.5 * case[0])


def test__no_transform__mappings_unchanged():
    """A default `dataset_model` gives exactly the mappings which the solver gives on its own."""
    dataset = _imaging(0.1, (60, 60), (0.0, 0.0), _tracer())
    fit = al.FitImaging(dataset=dataset, tracer=_tracer())
    (mapping,) = mappings.mappings_from_fit(fit)
    expected = mappings.source_mapping_from(
        tracer=fit.tracer,
        grid=fit.mask.derive_grid.all_false,
        shape=mappings._light_profile_shape_from(tracer=fit.tracer, plane_index=-1),
    )

    for region, expected_region in zip(
        mapping.image_regions, expected.image_regions, strict=True
    ):
        assert region.centre == expected_region.centre
        assert np.array_equal(region.slim_indexes, expected_region.slim_indexes)
        for contour, expected_contour in zip(region.contours, expected_region.contours):
            assert np.array_equal(contour, expected_contour)
