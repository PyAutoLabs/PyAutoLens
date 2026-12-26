import os
from types import SimpleNamespace

import numpy as np
import pytest

from autonerves.dictable import output_to_json, from_json, from_dict
from autofit.tools.util import open_

import autofit as af
import autolens as al
from autolens import exc


def test__check_positions_on_instantiation():
    al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 2.0), (3.0, 4.0)]), threshold=0.1
    )

    # Positions input with threshold but positions are length 1.

    with pytest.raises(exc.PositionsException):
        al.PositionsLH(positions=al.Grid2DIrregular([(1.0, 2.0)]), threshold=0.1)


def _penalty(positions_lh, einstein_radius):
    """The penalty for an isothermal lens of the given Einstein radius."""
    lens = al.Galaxy(
        redshift=0.5, mass=al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=einstein_radius)
    )
    tracer = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)])

    class MockAnalysis:
        def tracer_via_instance_from(self, instance):
            return tracer

    return float(
        positions_lh.log_likelihood_penalty_from(instance=None, analysis=MockAnalysis())
    )


def test__non_finite_positions_are_dropped_and_the_penalty_still_fires():
    # `Result.positions_likelihood_from` pads the point solver's images with
    # (inf, inf). One such row used to make the max separation nan, so the
    # penalty was zero for every model.
    inf = np.inf
    positions = al.Grid2DIrregular([(0.0, 1.0), (inf, inf), (0.0, -1.0)] + [(inf, inf)] * 5)

    positions_lh = al.PositionsLH(positions=positions, threshold=0.1)

    assert len(positions_lh.positions) == 2
    # Images at +/-1" trace together only for theta_E = 1"; theta_E = 0.3" splits them.
    assert _penalty(positions_lh, einstein_radius=1.0) == 0.0
    assert _penalty(positions_lh, einstein_radius=0.3) > 0.0


def test__fewer_than_two_finite_positions_raises():
    inf = np.inf

    with pytest.raises(exc.PositionsException):
        al.PositionsLH(
            positions=al.Grid2DIrregular([(0.0, 1.0), (inf, inf), (inf, inf)]), threshold=0.1
        )


def test__output_positions_info(tmp_path):
    # not this folder's `files`, which `test_plotter.py` deletes and may do so from another pytest-xdist worker
    output_path = tmp_path / "files"

    positions_likelihood = al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 2.0), (3.0, 4.0)]), threshold=0.1
    )

    tracer = al.m.MockTracer(
        traced_grid_2d_list_from=al.Grid2DIrregular(values=[[(0.5, 1.5), (2.5, 3.5)]])
    )

    positions_likelihood.output_positions_info(output_path=output_path, tracer=tracer)

    positions_file = output_path / "positions.info"

    with open_(positions_file, "r") as f:
        output = f.readlines()

    assert "Plane Index: -1" in output[0]
    assert "Positions" in output[1]


def _lens_and_positions(centre, ell_comps, source_centre):
    """
    A simulated lens and the multiple images of its source.
    """
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.Isothermal(
                    centre=centre, ell_comps=ell_comps, einstein_radius=1.4
                ),
            ),
            al.Galaxy(redshift=1.0),
        ]
    )
    solver = al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(60, 60), pixel_scales=0.1),
        pixel_scale_precision=0.001,
        magnification_threshold=0.1,
    )
    positions = np.asarray(
        solver.solve(tracer=tracer, source_plane_coordinate=source_centre).array
    )
    return tracer, positions[np.isfinite(positions).all(axis=1)]


def test__output_positions_info__warns_if_positions_are_upside_down(tmp_path, caplog):
    """
    The flipped positions trace within the threshold, so the penalty term does not reveal the mistake.
    """
    tracer, positions = _lens_and_positions(
        centre=(0.02, 0.01), ell_comps=(0.04, 0.05), source_centre=(0.03, 0.05)
    )
    assert len(positions) >= 4

    def warnings_from(positions):
        caplog.clear()
        positions_likelihood = al.PositionsLH(
            positions=al.Grid2DIrregular(positions), threshold=0.5
        )
        positions_likelihood.output_positions_info(output_path=tmp_path, tracer=tracer)
        max_separation = al.SourceMaxSeparation(
            data=positions_likelihood.positions, noise_map=None, tracer=tracer
        ).max_separation_of_plane_positions
        assert max_separation < positions_likelihood.threshold
        return caplog.messages, (tmp_path / "positions.info").read_text()

    messages, info = warnings_from(positions)
    assert messages == []
    assert "WARNING" not in info

    messages, info = warnings_from(positions * np.array([-1.0, 1.0]))
    assert len(messages) == 1
    assert "upside down" in messages[0]
    assert messages[0] in info


def test__flipped_warning_from__lens_which_is_symmetric__no_warning():
    """
    Both sets of positions trace equally well, or equally badly.
    """
    tracer, positions = _lens_and_positions(
        centre=(0.0, 0.0), ell_comps=(0.0, 0.1), source_centre=(0.0, 0.1)
    )

    for values in (positions, positions * np.array([-1.0, 1.0]), 1.3 * positions):
        positions_likelihood = al.PositionsLH(
            positions=al.Grid2DIrregular(values), threshold=0.3
        )
        assert positions_likelihood.flipped_warning_from(tracer=tracer) is None


@pytest.fixture(name="settings_dict")
def make_settings_dict():
    return {
        "type": "instance",
        "class_path": "autolens.analysis.positions.PositionsLH",
        "arguments": {
            "positions": {
                "type": "ndarray",
                "array": [[1.0, 2.0], [3.0, 4.0]],
                "dtype": "float64",
            },
            "threshold": 0.1,
            "log_likelihood_penalty_factor": 100000000.0,
        },
    }


def test_settings_from_dict(settings_dict):
    assert isinstance(from_dict(settings_dict), al.PositionsLH)


def test_file():
    filename = "/tmp/temp.json"

    output_to_json(
        al.PositionsLH(
            positions=al.Grid2DIrregular([(1.0, 2.0), (3.0, 4.0)]), threshold=0.1
        ),
        filename,
    )

    try:
        assert isinstance(from_json(filename), al.PositionsLH)
    finally:
        os.remove(filename)


@pytest.mark.parametrize("dataset_type", ["imaging", "interferometer", "joint"])
def test__visualizers__positions_likelihood_list_with_none(
    dataset_type, masked_imaging_7x7, interferometer_7, tmp_path, plot_patch, monkeypatch
):
    """
    The visualizers skip `None` entries of `positions_likelihood_list`, as the likelihood penalty does, and draw the
    positions of the others, which may have different numbers of positions.
    """
    from autolens.analysis.plotter import Plotter

    positions_likelihood_0 = al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.1)]),
        threshold=1.0,
    )
    positions_likelihood_1 = al.PositionsLH(
        positions=al.Grid2DIrregular([(1.2, 0.0), (0.0, -1.3)]), threshold=1.0
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.0)),
            source=al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=0.1)),
        )
    )
    kwargs = dict(
        positions_likelihood_list=[
            None,
            positions_likelihood_0,
            None,
            positions_likelihood_1,
        ],
        use_jax=False,
    )

    if dataset_type == "imaging":
        analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, **kwargs)
    elif dataset_type == "interferometer":
        analysis = al.AnalysisInterferometer(dataset=interferometer_7, **kwargs)
    else:
        analysis = al.AnalysisImagingJoint(dataset_list=[masked_imaging_7x7], **kwargs)
        model = af.Collection(datasets=af.Collection(model))

    drawn = []
    monkeypatch.setattr(
        Plotter,
        "image_with_positions",
        lambda self, image, positions: drawn.append(positions),
    )
    paths = SimpleNamespace(image_path=tmp_path, output_path=tmp_path)

    analysis.Visualizer.visualize_before_fit(
        analysis=analysis, paths=paths, model=model
    )

    assert len(drawn) == 1
    assert np.array(drawn[0].array) == pytest.approx(
        np.array([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.1), (1.2, 0.0), (0.0, -1.3)])
    )

    # The info file is rewritten by every call, not appended to.
    for _ in range(2):
        analysis.Visualizer.visualize(
            analysis=analysis,
            paths=paths,
            instance=model.instance_from_prior_medians(),
            during_analysis=False,
        )

        assert (tmp_path / "positions.info").read_text().count("Threshold = ") == 2


def test__visualizer__positions_likelihood_list_only_none__no_positions(
    masked_imaging_7x7, tmp_path, plot_patch
):
    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7, positions_likelihood_list=[None], use_jax=False
    )
    paths = SimpleNamespace(image_path=tmp_path, output_path=tmp_path)

    analysis.Visualizer.visualize_before_fit(analysis=analysis, paths=paths, model=None)

    assert str(tmp_path / "dataset.png") in plot_patch.paths
    assert str(tmp_path / "image_with_positions.png") not in plot_patch.paths
