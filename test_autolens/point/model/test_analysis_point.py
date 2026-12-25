from pathlib import Path
from types import SimpleNamespace
import importlib.util

import pytest

import autofit as af
import autolens as al

from autolens.point.model.result import ResultPoint

directory = Path(__file__).resolve().parent


def _jax_installed() -> bool:
    return importlib.util.find_spec("jax") is not None


def test__pyauto_disable_jax_env_downgrades_use_jax__point(
    monkeypatch, point_dataset
):
    # THE BUG TEST. Before the one-reader fix `AnalysisPoint` had no local
    # env read and `AnalysisLens.__init__` overwrote the base-resolved
    # `self._use_jax` with the raw `use_jax` parameter, so the disable-jax
    # env var was silently a no-op (base set False, AnalysisLens set True).
    # It must now downgrade to False.
    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")

    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)

    analysis = al.AnalysisPoint(
        dataset=point_dataset, solver=solver, use_jax=True
    )

    assert analysis._use_jax is False


@pytest.mark.skipif(not _jax_installed(), reason="jax not installed")
def test__use_jax_true_env_unset__not_downgraded__point(
    monkeypatch, point_dataset
):
    # No over-downgrade: with the env var unset and jax installed,
    # `use_jax=True` must survive as `self._use_jax is True`.
    monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)

    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)

    analysis = al.AnalysisPoint(
        dataset=point_dataset, solver=solver, use_jax=True
    )

    assert analysis._use_jax is True


def _test__make_result__result_imaging_is_returned(point_dataset):
    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(redshift=0.5, point_0=al.ps.Point(centre=(0.0, 0.0)))
        )
    )

    search = al.m.MockSearch(name="test_search")

    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)

    analysis = al.AnalysisPoint(dataset=point_dataset, solver=solver, use_jax=False)

    result = search.fit(model=model, analysis=analysis)

    assert isinstance(result, ResultPoint)


def test__default_fit_positions_cls_is_all_to_all_solved(point_dataset):
    # #678 phase B defaults decision: solved centres + all-to-all pairing.
    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)

    analysis = al.AnalysisPoint(dataset=point_dataset, solver=solver, use_jax=False)

    assert analysis.fit_positions_cls is al.FitPositionsImagePairAllSolved


def test__figure_of_merit__matches_correct_fit_given_galaxy_profiles(
    positions_x2, positions_x2_noise_map
):
    point_dataset = al.PointDataset(
        name="point_0",
        positions=positions_x2,
        positions_noise_map=positions_x2_noise_map,
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(redshift=0.5, point_0=al.ps.Point(centre=(0.0, 0.0)))
        )
    )

    solver = al.m.MockPointSolver(model_positions=positions_x2)

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=solver,
        fit_positions_cls=al.FitPositionsImagePairRepeat,
        use_jax=False,
    )

    instance = model.instance_from_unit_vector([])
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)

    fit_positions = al.FitPositionsImagePairRepeat(
        name="point_0",
        data=positions_x2,
        noise_map=positions_x2_noise_map,
        tracer=tracer,
        solver=solver,
    )

    assert fit_positions.chi_squared == 0.0
    assert fit_positions.log_likelihood == analysis_log_likelihood

    model_positions = al.Grid2DIrregular([(0.0, 1.0), (1.0, 2.0)])
    solver = al.m.MockPointSolver(model_positions=model_positions)

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=solver,
        fit_positions_cls=al.FitPositionsImagePairRepeat,
        use_jax=False,
    )

    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    fit_positions = al.FitPositionsImagePairRepeat(
        name="point_0",
        data=positions_x2,
        noise_map=positions_x2_noise_map,
        tracer=tracer,
        solver=solver,
    )

    assert fit_positions.residual_map.in_list == [1.0, 1.0]
    assert fit_positions.chi_squared == 2.0
    assert fit_positions.log_likelihood == analysis_log_likelihood


def test__figure_of_merit__includes_fit_fluxes(
    positions_x2, positions_x2_noise_map, fluxes_x2, fluxes_x2_noise_map
):
    point_dataset = al.PointDataset(
        name="point_0",
        positions=positions_x2,
        positions_noise_map=positions_x2_noise_map,
        fluxes=fluxes_x2,
        fluxes_noise_map=fluxes_x2_noise_map,
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                sis=al.mp.IsothermalSph(einstein_radius=1.0),
                point_0=al.ps.PointFlux(flux=1.0),
            )
        )
    )

    solver = al.m.MockPointSolver(model_positions=positions_x2)

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=solver,
        fit_positions_cls=al.FitPositionsImagePairRepeat,
        use_jax=False,
    )

    instance = model.instance_from_unit_vector([])

    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)

    fit_positions = al.FitPositionsImagePairRepeat(
        name="point_0",
        data=positions_x2,
        noise_map=positions_x2_noise_map,
        tracer=tracer,
        solver=solver,
    )

    fit_fluxes = al.FitFluxes(
        name="point_0",
        data=fluxes_x2,
        noise_map=fluxes_x2_noise_map,
        positions=positions_x2,
        tracer=tracer,
    )

    assert (
        fit_positions.log_likelihood + fit_fluxes.log_likelihood
        == analysis_log_likelihood
    )

    model_positions = al.Grid2DIrregular([(0.0, 1.0), (1.0, 2.0)])
    solver = al.m.MockPointSolver(model_positions=model_positions)

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=solver,
        fit_positions_cls=al.FitPositionsImagePairRepeat,
        use_jax=False,
    )

    instance = model.instance_from_unit_vector([])
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    fit_positions = al.FitPositionsImagePairRepeat(
        name="point_0",
        data=positions_x2,
        noise_map=positions_x2_noise_map,
        tracer=tracer,
        solver=solver,
    )

    fit_fluxes = al.FitFluxes(
        name="point_0",
        data=fluxes_x2,
        noise_map=fluxes_x2_noise_map,
        positions=positions_x2,
        tracer=tracer,
    )

    assert fit_positions.residual_map.in_list == [1.0, 1.0]
    assert fit_positions.chi_squared == 2.0
    assert (
        fit_positions.log_likelihood + fit_fluxes.log_likelihood
        == analysis_log_likelihood
    )


def test__fit_flux_cls_and_fit_time_delays_cls_hooks__forwarded_and_default_unchanged(
    point_dataset,
):
    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)

    default_analysis = al.AnalysisPoint(
        dataset=point_dataset, solver=solver, use_jax=False
    )

    # Defaults preserve current behaviour exactly.
    assert default_analysis.fit_flux_cls is al.FitFluxes
    assert default_analysis.fit_time_delays_cls is al.FitTimeDelays

    explicit_analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=solver,
        fit_flux_cls=al.FitFluxesSolved,
        fit_time_delays_cls=al.FitTimeDelaysSolved,
        use_jax=False,
    )

    assert explicit_analysis.fit_flux_cls is al.FitFluxesSolved
    assert explicit_analysis.fit_time_delays_cls is al.FitTimeDelaysSolved

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(redshift=0.5, point_0=al.ps.Point(centre=(0.0, 0.0)))
        )
    )
    instance = model.instance_from_unit_vector([])

    fit = explicit_analysis.fit_from(instance=instance)

    assert fit.fit_flux_cls is al.FitFluxesSolved
    assert fit.fit_time_delays_cls is al.FitTimeDelaysSolved


def test__image__stored_for_visualization(point_dataset):
    solver = al.m.MockPointSolver(model_positions=point_dataset.positions)
    image = al.Array2D.ones(shape_native=(5, 5), pixel_scales=1.0)

    analysis = al.AnalysisPoint(dataset=point_dataset, solver=solver, use_jax=False)

    assert analysis.image is None

    analysis = al.AnalysisPoint(
        dataset=point_dataset, solver=solver, image=image, use_jax=False
    )

    assert analysis.image is image


@pytest.mark.skipif(not _jax_installed(), reason="jax not installed")
def test__fit_for_visualization__numpy_path__matches_jax_fit(
    positions_x2, positions_x2_noise_map
):
    import numpy as np

    point_dataset = al.PointDataset(
        name="point_0",
        positions=positions_x2,
        positions_noise_map=positions_x2_noise_map,
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            ),
            source=al.Galaxy(redshift=1.0, point_0=al.ps.PointSolved()),
        )
    )

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=al.m.MockPointSolver(model_positions=positions_x2),
        fit_positions_cls=al.FitPositionsSourceSolved,
        use_jax=True,
    )

    instance = model.instance_from_unit_vector([])

    fit = analysis.fit_for_visualization(instance=instance)
    fit_jax = analysis.fit_from(instance=instance)

    # The visualization fit is on the NumPy path whatever the likelihood's backend; the search's fit is not.
    assert fit._xp is np
    assert fit.positions._xp is np
    assert fit_jax._xp is not np

    assert float(fit.log_likelihood) == pytest.approx(
        float(fit_jax.log_likelihood), rel=1.0e-8
    )
    assert np.allclose(
        np.asarray(fit.positions.chi_squared_map.array),
        np.asarray(fit_jax.positions.chi_squared_map),
        rtol=1.0e-8,
    )


@pytest.mark.parametrize(
    "dataset_model",
    [
        al.DatasetModel(grid_offset=(0.5, -0.3), grid_rotation_angle=30.0),
        af.Model(al.DatasetModel, grid_offset=af.UniformPrior(-1.0, 1.0)),
    ],
)
def test__dataset_model_in_model__raises(point_dataset, dataset_model, caplog):
    """
    The fit does not apply a `dataset_model`, so it must raise instead of silently ignoring it. The error is not a
    `FitException`, for which a search would resample the model on every likelihood call.
    """
    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(redshift=0.5, point_0=al.ps.Point(centre=(0.0, 0.0)))
        ),
        dataset_model=dataset_model,
    )
    instance = model.instance_from_prior_medians()

    analysis = al.AnalysisPoint(
        dataset=point_dataset,
        solver=al.m.MockPointSolver(model_positions=point_dataset.positions),
        use_jax=False,
    )

    for func in (
        lambda: analysis.modify_before_fit(paths=None, model=model),
        lambda: analysis.log_likelihood_function(instance=instance),
    ):
        with pytest.raises(al.exc.SetupException, match="AnalysisPoint does not"):
            func()

    # A fit completed before this error was added must still load, so reading its results only warns.
    paths = SimpleNamespace(is_complete=True)

    for func in (
        lambda: analysis.modify_before_fit(paths=paths, model=model),
        lambda: analysis.fit_from(instance=instance),
        lambda: analysis.fit_for_visualization(instance=instance),
    ):
        caplog.clear()
        func()
        assert "AnalysisPoint does not" in caplog.text
