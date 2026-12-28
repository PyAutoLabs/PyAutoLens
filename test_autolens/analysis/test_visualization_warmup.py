"""
The visualization warm-up of a JAX fit (`Fitness._warmup_visualization`) builds the fit the figures are made from and
reads its `model_data`. It must complete for every analysis: a fit without `model_data` only logs a warning, and its
first quick update is slow.

The warm-ups run in a subprocess, deliberately. Building a JAX `Fitness` registers the classes of its model (`Galaxy`
included) as JAX pytrees, with the attributes of that model, and JAX cannot unregister them. A `Galaxy` with another
attribute then loses it, so in the pytest process the `PointSolver` tests which run later would fail (see
`test_analysis_point_gradient_mode.py`).
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import autofit as af
import autolens as al

from autofit.non_linear.fitness import Fitness

TEST_DIR = Path(__file__).resolve().parents[1]

ANALYSES = ("imaging", "interferometer", "joint", "point", "weak")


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


def _check_warmup_visualization(name):
    """
    Build the JAX `Fitness` of one analysis, warm its visualization up and check what it logged. Only call this in a
    process of its own (see the module docstring).
    """
    from autolens import fixtures

    analysis, model = _analysis_and_model_from(
        name,
        imaging=fixtures.make_masked_imaging_7x7(),
        interferometer=fixtures.make_interferometer_7(),
    )

    fitness = Fitness(model=model, analysis=analysis, paths=None)

    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())

    logger = logging.getLogger("autofit.non_linear.fitness")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        fitness._warmup_visualization()
    finally:
        logger.removeHandler(handler)

    log = "\n".join(messages)
    assert "Visualization warm-up failed" not in log, f"{name}: {log}"
    assert "Visualization warm-up complete." in log, f"{name}: {log}"


def test__warmup_visualization__completes(tmp_path):
    """One fresh interpreter runs every analysis, so JAX is imported and warmed up once."""
    pytest.importorskip("jax")

    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), *ANALYSES],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(TEST_DIR.parent), *filter(None, sys.path)]),
            "PYAUTO_SKIP_WORKSPACE_VERSION_CHECK": "1",
            "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu"),
        },
    )

    output = f"{process.stdout[-4000:]}\n{process.stderr[-4000:]}"
    assert process.returncode == 0, output
    assert [
        line.split()[-1]
        for line in process.stdout.splitlines()
        if line.startswith("WARMED UP")
    ] == list(ANALYSES), output


def test__fit_point_dataset__model_data__fitted_components_only():
    analysis, model = _point_analysis_and_model(use_jax=False)

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    assert list(fit.model_data) == ["positions", "flux"]
    assert fit.model_data["positions"].array == pytest.approx(
        fit.positions.model_data.array
    )
    assert fit.model_data["flux"].array == pytest.approx(fit.flux.model_data.array)


if __name__ == "__main__":
    from autonerves import conf

    # The suite's config, as `conftest.py` pushes it for the tests which run in the pytest process.
    conf.instance.push(new_path=TEST_DIR / "config", output_path=Path(sys.argv[1]))

    for analysis_name in sys.argv[2:]:
        _check_warmup_visualization(analysis_name)
        print("WARMED UP", analysis_name)
