"""
The visualization warm-up of a JAX fit (`Fitness._warmup_visualization`) builds the fit the figures are made from and
reads its `model_data`. It must complete for every analysis: a fit without `model_data` only logs a warning, and its
first quick update is slow.
"""

import logging

import pytest

import autofit as af
import autolens as al

from autofit.non_linear.fitness import Fitness


def _lens_model(source):
    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.IsothermalSph),
            source=af.Model(al.Galaxy, redshift=1.0, **source),
        )
    )


def _analysis_and_model_from(name, imaging, interferometer):
    light_model = _lens_model({"bulge": al.lp.Sersic})

    if name == "imaging":
        return al.AnalysisImaging(dataset=imaging, use_jax=True), light_model
    if name == "interferometer":
        return (
            al.AnalysisInterferometer(dataset=interferometer, use_jax=True),
            light_model,
        )
    if name == "joint":
        return (
            al.AnalysisImagingJoint(dataset_list=[imaging, imaging], use_jax=True),
            af.Collection(datasets=af.Collection(light_model, light_model)),
        )
    if name == "weak":
        dataset = al.SimulatorShearYX(noise_sigma=0.1, seed=1).via_tracer_from(
            tracer=al.Tracer(
                galaxies=[
                    al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph()),
                    al.Galaxy(redshift=1.0),
                ]
            ),
            grid=al.Grid2DIrregular([(0.7, 0.5), (1.0, 1.0), (-1.1, -0.8)]),
        )
        return al.AnalysisWeak(dataset=dataset, use_jax=True), _lens_model({})

    return _point_analysis_and_model()


def _point_analysis_and_model(use_jax=True):
    dataset = al.PointDataset(
        name="point_0",
        positions=al.Grid2DIrregular([(1.3, 0.1), (-0.7, -0.1)]),
        positions_noise_map=[0.05, 0.05],
        fluxes=[2.0, 1.0],
        fluxes_noise_map=[0.1, 0.1],
    )
    solver = al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.1),
        pixel_scale_precision=0.05,
    )

    return (
        al.AnalysisPoint(
            dataset=dataset,
            solver=solver,
            fit_positions_cls=al.FitPositionsImagePairAll,
            use_jax=use_jax,
        ),
        _lens_model({"point_0": al.ps.PointFlux}),
    )


@pytest.mark.parametrize(
    "name", ["imaging", "interferometer", "joint", "point", "weak"]
)
def test__warmup_visualization__completes(
    name, masked_imaging_7x7, interferometer_7, caplog
):
    pytest.importorskip("jax")

    analysis, model = _analysis_and_model_from(
        name, imaging=masked_imaging_7x7, interferometer=interferometer_7
    )

    fitness = Fitness(model=model, analysis=analysis, paths=None)

    with caplog.at_level(logging.INFO, logger="autofit.non_linear.fitness"):
        fitness._warmup_visualization()

    assert "Visualization warm-up failed" not in caplog.text
    assert "Visualization warm-up complete." in caplog.text


def test__fit_point_dataset__model_data__fitted_components_only():
    analysis, model = _point_analysis_and_model(use_jax=False)

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    assert list(fit.model_data) == ["positions", "flux"]
    assert fit.model_data["positions"].array == pytest.approx(
        fit.positions.model_data.array
    )
    assert fit.model_data["flux"].array == pytest.approx(fit.flux.model_data.array)
