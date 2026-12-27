"""
The north arrow on the point-source data plots and on the data panel of the point fit subplots.

The arrow is drawn only when the panel's frame is known to be north-up: the frame the ``PointDataset`` declares, or,
for positions drawn over an observed image, the frame of that image. Flux, residual and source-plane panels never get
one.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from autonerves import conf

import autolens as al
from autoarray.plot.utils import NORTH_ARROW_GID
from autolens import fixtures
from autolens.point.plot import (
    family_fit_plots,
    fit_point_plots,
    multi_source_plots,
    point_dataset_plots,
)


@pytest.fixture(name="figures")
def make_figures(monkeypatch):
    """Captures the figures the plot functions would save."""
    figures = []

    for module in (
        point_dataset_plots,
        fit_point_plots,
        multi_source_plots,
        family_fit_plots,
    ):
        monkeypatch.setattr(
            module, "save_figure", lambda fig, **kwargs: figures.append(fig)
        )
    yield figures
    plt.close("all")


def _dataset(sky_frame, name="point_0", fluxes=True):
    return al.PointDataset(
        name=name,
        positions=al.Grid2DIrregular([(1.0, 1.0), (-1.5, 0.5), (0.2, -1.2)]),
        positions_noise_map=0.05,
        fluxes=[1.0, 2.0, 3.0] if fluxes else None,
        fluxes_noise_map=[1.0, 1.0, 1.0] if fluxes else None,
        sky_frame=sky_frame,
    )


def _fit(sky_frame):
    dataset = fixtures.make_point_dataset()
    dataset.sky_frame = sky_frame
    return al.FitPointDataset(
        dataset=dataset,
        tracer=fixtures.make_tracer_x2_plane_point(),
        solver=fixtures.make_solver(),
        fit_positions_cls=al.FitPositionsImagePair,
    )


def _image(sky_frame):
    mask = al.Mask2D(
        mask=np.full((40, 40), False), pixel_scales=0.1, sky_frame=sky_frame
    )
    return al.Array2D(values=np.random.default_rng(0).random((40, 40)), mask=mask)


def _arrow_axes(fig):
    """The titles of the panels of ``fig`` that carry a north arrow."""
    return [
        ax.get_title() or ax.get_title(loc="left")
        for ax in fig.axes
        if any(artist.get_gid() == NORTH_ARROW_GID for artist in ax.get_children())
    ]


def test__subplot_dataset__arrow_on_positions_panel_only_when_north_up(figures):
    point_dataset_plots.subplot_dataset(dataset=_dataset("north_up"))
    point_dataset_plots.subplot_dataset(dataset=_dataset("north_up", fluxes=False))
    point_dataset_plots.subplot_dataset(dataset=_dataset("unknown"))
    point_dataset_plots.subplot_dataset(dataset=_dataset("unknown", fluxes=False))

    assert [_arrow_axes(fig) for fig in figures] == [
        ["Dataset Positions (point_0)"],
        ["Dataset Positions (point_0)"],
        [],
        [],
    ]


def test__subplot_dataset__north_is_up_and_east_is_left(figures):
    point_dataset_plots.subplot_dataset(dataset=_dataset("north_up"))

    ax = figures[0].axes[0]
    n, e = [
        next(t for t in ax.texts if t.get_text() == label).get_position()
        for label in ("N", "E")
    ]

    assert ax.get_xlim()[0] < ax.get_xlim()[1] and ax.get_ylim()[0] < ax.get_ylim()[1]
    assert n[1] > e[1]
    assert e[0] < n[0]


def _arrow_colors(fig):
    """The colours of the arrows and of their labels, and of the outlines around them."""
    texts = [
        text for ax in fig.axes for text in ax.texts if text.get_gid() == NORTH_ARROW_GID
    ]
    assert texts
    patches = [text.arrow_patch for text in texts if hasattr(text, "arrow_patch")]
    labels = [text for text in texts if text.get_text()]
    assert {to_hex(patch.get_edgecolor()) for patch in patches} == {
        to_hex(label.get_color()) for label in labels
    }
    outlines = {to_hex(label.get_path_effects()[0]._gc["foreground"]) for label in labels}
    return {to_hex(label.get_color()) for label in labels}, outlines


def test__arrow_is_dark_without_an_image_and_white_on_one(figures):
    white, black = {"#ffffff"}, {"#000000"}
    datasets = [_dataset("north_up"), _dataset("north_up", name="point_1")]

    point_dataset_plots.subplot_dataset(dataset=datasets[0])
    fit_point_plots.subplot_fit(fit=_fit("north_up"), curves={})
    multi_source_plots.plot_dataset_positions(datasets)
    family_fit_plots.plot_family_fits([_fit("north_up")])
    for fig in figures:
        assert _arrow_colors(fig) == (black, white)

    figures.clear()
    multi_source_plots.plot_image_with_points(
        image=_image("north_up"), datasets=datasets[:1]
    )
    multi_source_plots.plot_image_with_points(image=_image("north_up"), datasets=datasets)
    family_fit_plots.plot_family_fits([_fit("north_up")], image=_image("north_up"))
    assert len(figures) == 3
    for fig in figures:
        assert _arrow_colors(fig) == (white, black)


def test__subplot_dataset__no_arrow_when_config_switch_is_off(figures, monkeypatch):
    monkeypatch.setitem(
        conf.instance["visualize"]["general"]["general"], "north_arrow", False
    )
    point_dataset_plots.subplot_dataset(dataset=_dataset("north_up"))

    assert _arrow_axes(figures[0]) == []


def test__subplot_fit__arrow_on_positions_panel_only_when_north_up(figures):
    for sky_frame in ("north_up", "unknown"):
        fit_point_plots.subplot_fit(fit=_fit(sky_frame), curves={})

    assert [_arrow_axes(fig) for fig in figures] == [["Fit Positions (point_0)"], []]


def test__subplot_fit_per_image__no_arrow(figures):
    multi_source_plots.subplot_fit_per_image([_fit("north_up")], curves={})

    assert _arrow_axes(figures[0]) == []


def test__cluster_overview__arrow_only_when_every_dataset_is_north_up(figures):
    first, second = _dataset("north_up"), _dataset("north_up", name="point_1")
    unknown = _dataset("unknown", name="point_1")

    multi_source_plots.plot_dataset_positions([first, second])
    multi_source_plots.plot_dataset_positions([first, unknown])

    assert [_arrow_axes(fig) for fig in figures] == [["Cluster dataset overview"], []]


@pytest.mark.parametrize("total", (1, 2))
@pytest.mark.parametrize("dataset_frame", ("north_up", "unknown"))
def test__plot_image_with_points__the_image_frame_decides(figures, total, dataset_frame):
    datasets = [_dataset(dataset_frame, name=f"point_{i}") for i in range(total)]

    for sky_frame in ("north_up", "unknown"):
        multi_source_plots.plot_image_with_points(
            image=_image(sky_frame), datasets=datasets
        )

    assert [len(_arrow_axes(fig)) for fig in figures] == [1, 0]


def test__plot_family_fits__arrow_on_overview_panel_only_when_north_up(figures):
    for sky_frame in ("north_up", "unknown"):
        family_fit_plots.plot_family_fits([_fit(sky_frame)])

    assert [_arrow_axes(fig) for fig in figures] == [["Cluster fit overview"], []]
