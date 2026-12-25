import os
from types import SimpleNamespace

import numpy as np

import autoarray as aa
import autofit as af
import autolens as al

from autofit.non_linear.fitness import Fitness

from autolens.weak.fit import FitWeak
from autolens.weak.model.result import ResultWeak


def _lens_model(einstein_radius=1.6, ell_comps=(0.0, 0.05)):
    return af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                mass=al.mp.Isothermal(
                    centre=(0.0, 0.0),
                    ell_comps=ell_comps,
                    einstein_radius=einstein_radius,
                ),
            ),
            source=al.Galaxy(redshift=1.0),
        )
    )


def _make_dataset(noise_sigma=0.3, seed=1, einstein_radius=1.6):
    grid = aa.Grid2DIrregular(
        values=[(0.7, 0.5), (1.0, 1.0), (-0.3, 0.6), (-1.1, -0.8)]
    )
    instance = _lens_model(einstein_radius=einstein_radius).instance_from_unit_vector(
        []
    )
    tracer = al.Tracer(galaxies=[instance.galaxies.lens, instance.galaxies.source])
    simulator = al.SimulatorShearYX(noise_sigma=noise_sigma, seed=seed)
    return simulator.via_tracer_from(tracer=tracer, grid=grid, name="test")


def test__log_likelihood__matches_fit_weak():
    dataset = _make_dataset()

    model = _lens_model()
    instance = model.instance_from_unit_vector([])

    analysis = al.AnalysisWeak(dataset=dataset)

    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)

    fit = FitWeak(dataset=dataset, tracer=tracer)

    assert fit.log_likelihood == analysis_log_likelihood


def test__log_likelihood__noise_free_round_trip_gives_zero_chi_squared():
    """
    `FitWeak.model_shear` uses the same `LensCalc.shear_yx_2d_via_hessian_from` primitive as
    `SimulatorShearYX`, so fitting a noise-free dataset with its own truth tracer must give
    chi_squared == 0 through the analysis path too.
    """
    dataset = _make_dataset(noise_sigma=0.0)
    dataset.noise_map = aa.ArrayIrregular(values=[0.3, 0.3, 0.3, 0.3])

    analysis = al.AnalysisWeak(dataset=dataset)

    instance = _lens_model().instance_from_unit_vector([])

    fit = analysis.fit_from(instance=instance)

    assert fit.chi_squared == 0.0
    np.testing.assert_allclose(fit.residual_map, 0.0, atol=1e-12)


def test__log_likelihood__changes_when_model_wrong():
    dataset = _make_dataset(noise_sigma=0.0)
    dataset.noise_map = aa.ArrayIrregular(values=[0.3, 0.3, 0.3, 0.3])

    analysis = al.AnalysisWeak(dataset=dataset)

    truth = _lens_model(einstein_radius=1.6).instance_from_unit_vector([])
    wrong = _lens_model(einstein_radius=1.0).instance_from_unit_vector([])

    assert analysis.log_likelihood_function(
        instance=wrong
    ) < analysis.log_likelihood_function(instance=truth)


def test__result_class_is_result_weak():
    assert al.AnalysisWeak.Result is ResultWeak


def test__save_attributes__dataset_json_round_trips():
    dataset = _make_dataset()

    analysis = al.AnalysisWeak(dataset=dataset)

    paths = af.DirectoryPaths()

    analysis.save_attributes(paths=paths)

    loaded = al.from_json(file_path=paths._files_path / "dataset.json")

    assert isinstance(loaded, al.WeakDataset)
    assert loaded.name == "test"
    np.testing.assert_allclose(
        np.asarray(loaded.shear_yx), np.asarray(dataset.shear_yx)
    )

    os.remove(paths._files_path / "dataset.json")


# --- setup (likelihood lifecycle 5C-2) ---------------------------------------------------

import json
import logging

import pytest

from autonerves.environment import Environment

from autolens import exc


def _setup_environment(gpu=False, gpu_name=None, cores=64):
    return Environment(
        gpu=gpu,
        gpu_name=gpu_name,
        gpu_memory_gb=None,
        cores=cores,
        ram_gb=None,
        numba=True,
        nufftax=True,
        site="local",
    )


@pytest.fixture(name="detect_many_core")
def make_detect_many_core(monkeypatch):
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)
    monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)
    monkeypatch.setattr(
        Environment, "detect", classmethod(lambda cls: _setup_environment(cores=64))
    )


def test__setup_key_from__weak_isothermal():
    analysis = al.AnalysisWeak(dataset=_make_dataset())

    assert analysis.setup_key_from(model=_lens_model()) == ("weak", "isothermal")


def test__setup_auto__weak_isothermal__jax_dense__banner_and_setup_json(
    detect_many_core, caplog, tmp_path
):
    pytest.importorskip("jax")
    import jax.numpy as jnp

    analysis = al.AnalysisWeak(dataset=_make_dataset(), setup="auto")

    assert analysis._use_jax is False

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_lens_model())

    assert analysis.setup.setup_id == "jax_cpu_dense_fp64"
    assert analysis.setup.rule_id == "weak-isothermal-standard-cpu-many-core"
    assert analysis._use_jax is True
    assert analysis._xp is jnp

    banners = [r.message for r in caplog.records if r.message.startswith("Setup:")]
    assert banners == ["Setup:    JAX · CPU · dense · fp64   (rule weak/isothermal)"]

    paths = af.DirectoryPaths(name="weak_setup", path_prefix=str(tmp_path))
    analysis.save_attributes(paths=paths)

    with open(paths._files_path / "setup.json") as f:
        setup_dict = json.load(f)

    assert setup_dict["setup_id"] == "jax_cpu_dense_fp64"
    assert setup_dict["decision_id"] == "weak-isothermal-standard-cpu-many-core"
    assert setup_dict["chosen_by"] == "auto"


def test__setup_auto__pyauto_setup_env_wins__weak(detect_many_core, monkeypatch):
    monkeypatch.setenv("PYAUTO_SETUP", "numba_cpu_dense_fp64")

    analysis = al.AnalysisWeak(dataset=_make_dataset(), setup="auto", use_jax=True)
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_lens_model())

    assert analysis.setup.setup_id == "numba_cpu_dense_fp64"
    assert analysis.setup_chosen_by == "PYAUTO_SETUP"
    assert analysis._use_jax is False
    assert analysis._xp is np


@pytest.mark.parametrize("kwargs", [{"setup": None}, {"use_jax": False}])
def test__no_setup__weak_unchanged(detect_many_core, caplog, tmp_path, kwargs):
    dataset = _make_dataset()

    # `setup=None` or an explicit `use_jax` opts out of the default `setup="auto"`; the manual
    # backend keeps AnalysisWeak's old default, NumPy.
    analysis = al.AnalysisWeak(dataset=dataset, **kwargs)

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_lens_model())

    assert analysis.setup is None
    assert analysis._use_jax is False
    assert analysis.dataset is dataset

    lines = [r.message for r in caplog.records if "ompute setup" in r.message]
    assert lines == [
        'Compute setup: not set (auto would choose JAX · CPU · dense · fp64; pass setup="auto")'
    ]

    paths = af.DirectoryPaths(name="weak_no_setup", path_prefix=str(tmp_path))
    analysis.save_attributes(paths=paths)

    assert not (paths._files_path / "setup.json").exists()


def test__factor_graph__setup_raises_setup_exception__weak():
    factor_graph = af.FactorGraphModel(
        af.AnalysisFactor(
            prior_model=_lens_model(),
            analysis=al.AnalysisWeak(dataset=_make_dataset(), setup="auto"),
        )
    )
    instance = factor_graph.global_prior_model.instance_from_unit_vector([])

    with pytest.raises(exc.SetupException, match="evaluated before the setup"):
        factor_graph.log_likelihood_function(instance)


def _line_of_sight_model(cls, **shears):
    model = _lens_model()
    model.fields = af.Collection(line_of_sight=af.Model(cls, redshift=0.5, **shears))

    return model


@pytest.mark.parametrize(
    "shears",
    [
        {"shear_los": al.mp.ExternalShear},
        {"shear_los": al.mp.ExternalShear, "shear_od": al.mp.ExternalShear},
    ],
)
@pytest.mark.parametrize("use_jax", [False, True])
def test__transformed_source_plane__model_fit_stops(shears, use_jax):
    """
    The error follows from the model and not from its parameters, so the fitness function must raise it instead of
    asking the search to resample.
    """
    if use_jax:
        pytest.importorskip("jax")

    model = _line_of_sight_model(cls=al.LineOfSightMinimalField, **shears)
    analysis = al.AnalysisWeak(dataset=_make_dataset(), use_jax=use_jax)

    fitness = Fitness(model=model, analysis=analysis, resample_figure_of_merit=-np.inf)

    with pytest.raises(exc.LineOfSightException, match="field_from"):
        fitness(np.full(model.prior_count, 0.01))


def test__line_of_sight_field__model_fit_is_allowed():
    model = _line_of_sight_model(
        cls=al.LineOfSightField,
        shear_od=al.mp.ExternalShear,
        shear_os=al.mp.ExternalShear,
        shear_ds=al.mp.ExternalShear,
    )
    analysis = al.AnalysisWeak(dataset=_make_dataset(), use_jax=False)

    fitness = Fitness(model=model, analysis=analysis, resample_figure_of_merit=-np.inf)

    assert np.isfinite(fitness(np.full(model.prior_count, 0.01)))


@pytest.mark.parametrize(
    "dataset_model",
    [
        al.DatasetModel(grid_offset=(0.5, -0.3), grid_rotation_angle=30.0),
        af.Model(al.DatasetModel, grid_offset=af.UniformPrior(-1.0, 1.0)),
    ],
)
def test__dataset_model_in_model__raises(dataset_model, caplog):
    """
    The fit does not apply a `dataset_model`, so it must raise instead of silently ignoring it.
    """
    model = _lens_model()
    model.dataset_model = dataset_model
    instance = model.instance_from_prior_medians()

    analysis = al.AnalysisWeak(dataset=_make_dataset(), use_jax=False)

    for func in (
        lambda: analysis.modify_before_fit(paths=None, model=model),
        lambda: analysis.log_likelihood_function(instance=instance),
    ):
        with pytest.raises(al.exc.SetupException, match="AnalysisWeak does not"):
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
        assert "AnalysisWeak does not" in caplog.text


def test__dataset_model_of_none__is_the_model_without_one():
    analysis = al.AnalysisWeak(dataset=_make_dataset(), use_jax=False)

    model = _lens_model()
    expected = analysis.log_likelihood_function(model.instance_from_prior_medians())

    model.dataset_model = None
    analysis.modify_before_fit(paths=None, model=model)

    assert (
        analysis.log_likelihood_function(model.instance_from_prior_medians())
        == expected
    )
