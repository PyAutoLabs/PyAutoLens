"""
Every point fit computes each expensive step once per fit instance (PyAutoLens#911).

The solve (`model_data` of the image-plane pair fits), the analytically solved source-plane centre of the
`*Solved` fits, the magnifications / source-plane precision tensor at the observed positions, `PairRepeat`'s
distance matrix and unmatched-model mask and the time-delay `model_data` are memoised on the fit, so one
likelihood solves the lens equation once. Before, `FitPositionsImagePairRepeatSolved` solved it 6 times and
computed the Hessian 13 times per likelihood.

These tests pin:

- the call counts per likelihood through `AnalysisPoint` (one solve for every image-plane fit class, one
  solved-centre computation for every `*Solved` class);
- that the likelihoods are unchanged: the hard-coded values are what `origin/main` (0e405271) returned on
  this dataset and model before the caching, compared to a relative 1e-9 (on one machine the values are
  bit-identical; CI's numpy/BLAS differs from a laptop's by up to 1e-11 relative on the flux rows);
- that the visualiser's `_plot_model_data` override still wins, and that pickling and deep-copying a fit
  drop the memo;
- on JAX (in a subprocess, see `test_analysis_point_gradient_mode.py` for why): a batched `Fitness` gives
  the NumPy likelihoods, a fit returned from `jax.jit` or passed into it carries no memoised value, and a
  fit built outside a trace never keeps a traced value from a read inside one.
"""

import copy
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
import autolens as al
from autolens.point.fit.solved import SolvedCentre
from autolens.point.fit.positions.image.abstract import AbstractFitPositionsImagePair

TEST_DIR = Path(__file__).resolve().parents[2]

# The autolens_profiling "simple" point-source dataset (`review_probes/count_all_fits.py` of the
# certified phase 2 review), with fluxes and time delays so every fit component runs.
POSITIONS = [
    (-1.0285552366239088, -1.092385071774359),
    (0.3509304746580634, 1.6278794213275605),
    (1.5748094742113987, 0.4342241069464528),
    (1.2452712382900812, 1.2238422712179249),
]

LENS_VECTOR = [0.0, 0.0, 0.0526, 0.0, 1.6]
POINT_VECTOR = {"Point": [0.07, 0.07], "PointFlux": [0.07, 0.07, 1.0], "PointSolved": []}
POINT_CLS = {"Point": ag.ps.Point, "PointFlux": ag.ps.PointFlux, "PointSolved": ag.ps.PointSolved}

# (fit_positions_cls, fit_flux_cls, fit_time_delays_cls, point profile) -> log likelihood returned by
# origin/main 0e405271 (before the caching) with the triangle `PointSolver` below.
ORIGIN_MAIN_LOG_LIKELIHOODS = {
    ("FitPositionsImagePair", None, None, "Point"): -6144.083316459788,
    ("FitPositionsImagePairAll", None, None, "Point"): -6141.32131894287,
    ("FitPositionsImagePairRepeat", None, None, "Point"): -6144.083316459788,
    ("FitPositionsImagePairAllSolved", None, None, "PointSolved"): -6140.722777226764,
    ("FitPositionsImagePairRepeatSolved", None, None, "PointSolved"): -6143.484774743682,
    ("FitPositionsSourceSolved", None, None, "PointSolved"): -6147.8709072824795,
    ("FitPositionsSource", None, None, "Point"): -6135.742671953826,
    ("FitPositionsImagePairAll", "FitFluxes", None, "PointFlux"): -6866558.230772747,
    (
        "FitPositionsImagePairAll",
        "FitFluxes",
        "FitTimeDelays",
        "PointFlux",
    ): -6866558.230772747,
    ("FitPositionsSource", "FitFluxes", "FitTimeDelays", "PointFlux"): -6866552.652125758,
    (
        "FitPositionsImagePairRepeatSolved",
        "FitFluxesSolved",
        "FitTimeDelaysSolved",
        "PointSolved",
    ): -3064.672125304758,
}

IMAGE_PLANE_FITS = [
    ("FitPositionsImagePair", "Point"),
    ("FitPositionsImagePairAll", "Point"),
    ("FitPositionsImagePairAllSolved", "PointSolved"),
    ("FitPositionsImagePairRepeat", "Point"),
    ("FitPositionsImagePairRepeatSolved", "PointSolved"),
]

SOLVED_FITS = [
    ("FitPositionsImagePairAllSolved", None, None),
    ("FitPositionsImagePairRepeatSolved", None, None),
    ("FitPositionsSourceSolved", None, None),
    ("FitPositionsImagePairRepeatSolved", "FitFluxesSolved", "FitTimeDelaysSolved"),
]


def _dataset(positions_only=False):
    if positions_only:
        return al.PointDataset(
            name="point_0",
            positions=al.Grid2DIrregular(POSITIONS),
            positions_noise_map=al.ArrayIrregular([0.05] * 4),
        )
    return al.PointDataset(
        name="point_0",
        positions=al.Grid2DIrregular(POSITIONS),
        positions_noise_map=al.ArrayIrregular([0.05] * 4),
        fluxes=al.ArrayIrregular([1.0, 2.0, 1.5, 1.2]),
        fluxes_noise_map=al.ArrayIrregular([0.1] * 4),
        time_delays=al.ArrayIrregular([0.0, 1.0, 2.0, 3.0]),
        time_delays_noise_map=al.ArrayIrregular([0.5] * 4),
    )


def _solver():
    return al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.05),
        pixel_scale_precision=0.001,
    )


def _model(point):
    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=af.Model(al.mp.Isothermal)),
            source=af.Model(al.Galaxy, redshift=1.0, point_0=af.Model(POINT_CLS[point])),
        )
    )


def _analysis(fit_positions_cls, fit_flux_cls=None, fit_time_delays_cls=None, solver=None):
    kwargs = dict(fit_positions_cls=getattr(al, fit_positions_cls))
    if fit_flux_cls:
        kwargs["fit_flux_cls"] = getattr(al, fit_flux_cls)
    if fit_time_delays_cls:
        kwargs["fit_time_delays_cls"] = getattr(al, fit_time_delays_cls)
    # The time delays depend on the cosmology, whose default was `Planck15` when the likelihoods were recorded.
    return al.AnalysisPoint(
        dataset=_dataset(),
        solver=solver or _solver(),
        cosmology=al.cosmo.Planck15(),
        use_jax=False,
        **kwargs,
    )


def _instance(point):
    return _model(point).instance_from_vector(LENS_VECTOR + POINT_VECTOR[point])


def _counting(monkeypatch, cls, name, counter, key):
    original = getattr(cls, name)

    def counted(*args, **kwargs):
        counter[key] = counter.get(key, 0) + 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cls, name, counted)


@pytest.fixture(name="calls")
def make_calls(monkeypatch):
    calls = {}
    _counting(monkeypatch, al.PointSolver, "solve", calls, "solve")
    _counting(monkeypatch, ag.LensCalc, "hessian_from", calls, "hessian")
    _counting(monkeypatch, al.Tracer, "time_delays_from", calls, "time_delays")
    return calls


@pytest.mark.parametrize("fit_positions_cls, point", IMAGE_PLANE_FITS)
def test__one_solve_per_likelihood_for_every_image_plane_fit(
    fit_positions_cls, point, calls
):
    analysis = _analysis(fit_positions_cls)

    analysis.log_likelihood_function(_instance(point))

    assert calls["solve"] == 1


# The Hessian evaluations per likelihood after the caching (origin/main: 1, 2, 4, 7, 13, 3). The triangle
# solver evaluates one per solve (its magnification filter), `PairRepeat`'s magnification-filter policy one at
# the model positions, and a `*Solved` class one for its precision tensor at the observed positions.
@pytest.mark.parametrize(
    "fit_positions_cls, point, hessians",
    [
        ("FitPositionsImagePair", "Point", 1),
        ("FitPositionsImagePairAll", "Point", 1),
        ("FitPositionsImagePairAllSolved", "PointSolved", 2),
        ("FitPositionsImagePairRepeat", "Point", 2),
        ("FitPositionsImagePairRepeatSolved", "PointSolved", 3),
        ("FitPositionsSourceSolved", "PointSolved", 1),
    ],
)
def test__hessian_calls_per_likelihood(fit_positions_cls, point, hessians, calls):
    analysis = _analysis(fit_positions_cls)

    analysis.log_likelihood_function(_instance(point))

    assert calls.get("hessian", 0) == hessians


@pytest.mark.parametrize("fit_positions_cls, fit_flux_cls, fit_time_delays_cls", SOLVED_FITS)
def test__one_solved_centre_per_likelihood_for_every_solved_fit(
    fit_positions_cls, fit_flux_cls, fit_time_delays_cls, monkeypatch
):
    calls = {"centre": 0}
    original = SolvedCentre._solved_source_plane_coordinate.fget.__wrapped__

    def counted(self):
        calls["centre"] += 1
        return original(self)

    counted.__qualname__ = original.__qualname__
    monkeypatch.setattr(
        SolvedCentre,
        "_solved_source_plane_coordinate",
        al.point.fit.abstract._cached_property(counted),
    )

    analysis = _analysis(fit_positions_cls, fit_flux_cls, fit_time_delays_cls)
    fit = analysis.fit_from(_instance("PointSolved"))

    fit.log_likelihood
    fit.positions.source_plane_coordinate

    assert calls["centre"] == 1


def test__time_delays_computed_once_per_likelihood(calls):
    analysis = _analysis(
        "FitPositionsImagePairRepeatSolved", "FitFluxesSolved", "FitTimeDelaysSolved"
    )

    analysis.log_likelihood_function(_instance("PointSolved"))

    assert calls["time_delays"] == 1


@pytest.mark.parametrize("config", list(ORIGIN_MAIN_LOG_LIKELIHOODS))
def test__log_likelihood_identical_to_origin_main(config):
    fit_positions_cls, fit_flux_cls, fit_time_delays_cls, point = config
    analysis = _analysis(fit_positions_cls, fit_flux_cls, fit_time_delays_cls)

    log_likelihood = analysis.log_likelihood_function(_instance(point))

    assert float(log_likelihood) == pytest.approx(ORIGIN_MAIN_LOG_LIKELIHOODS[config], rel=1e-9)


def test__plot_model_data_override_wins_over_the_memoised_solve(calls):
    fit = _analysis("FitPositionsImagePairRepeat").fit_from(_instance("Point")).positions
    plotted = al.Grid2DIrregular([(0.0, 1.0), (1.0, 0.0)])

    fit._plot_model_data = plotted

    assert fit.model_data is plotted
    assert "solve" not in calls
    assert type(fit).model_data is AbstractFitPositionsImagePair.model_data


def test__repeated_reads_return_the_memoised_value(calls):
    fit = (
        _analysis("FitPositionsImagePairRepeatSolved")
        .fit_from(_instance("PointSolved"))
        .positions
    )

    assert fit.model_data is fit.model_data
    assert fit.source_plane_coordinate is fit.source_plane_coordinate
    assert fit.signed_magnifications_at_positions is fit.signed_magnifications_at_positions
    assert calls["solve"] == 1


@pytest.mark.parametrize("duplicate", [pickle.loads, copy.deepcopy])
def test__pickled_or_deep_copied_fit_drops_the_memo(duplicate):
    fit = _analysis("FitPositionsImagePairRepeat").fit_from(_instance("Point"))
    log_likelihood = fit.log_likelihood
    assert fit.positions._fit_cache.values

    if duplicate is pickle.loads:
        fit_copy = pickle.loads(pickle.dumps(fit))
    else:
        fit_copy = copy.deepcopy(fit)

    assert fit_copy.positions._fit_cache.values == {}
    assert fit_copy.log_likelihood == log_likelihood


# --------------------------------------------------------------------------
# JAX checks, in a subprocess (see test_analysis_point_gradient_mode.py)
# --------------------------------------------------------------------------

JAX_FITS = [
    ("FitPositionsImagePairAll", None, None, "Point"),
    ("FitPositionsImagePairAllSolved", None, None, "PointSolved"),
    ("FitPositionsImagePairRepeat", None, None, "Point"),
    ("FitPositionsImagePairRepeatSolved", "FitFluxesSolved", "FitTimeDelaysSolved", "PointSolved"),
    ("FitPositionsSourceSolved", None, None, "PointSolved"),
]

# The jit round-trip checks compile several functions each, so they run on the configuration that memoises
# every step (solve, solved centre, distance matrix, unmatched mask, magnifications, time delays) and on the
# plain all-pairs fit.
JAX_ROUND_TRIP_FITS = [JAX_FITS[0], JAX_FITS[3]]


def _jax_solver():
    # Coarser than `_solver` so the subprocess traces quickly: the triangle solver unrolls one step per halving
    # of the triangle size, so every trace grows with `n_steps`, and tracing (not XLA compile) is most of this
    # check on a warm compile cache. 0.025 on this grid is 2 steps (0.001 was 7), which still finds the dataset's
    # 4 true images at the true model (1 step adds 2 spurious ones); one perturbed batch row gains 2 extra images,
    # which exercises the unmatched-model mask. The checks compare JAX with NumPy on this same solver.
    return al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.1),
        pixel_scale_precision=0.025,
    )


def _jax_analysis(config, use_jax):
    fit_positions_cls, fit_flux_cls, fit_time_delays_cls, _ = config
    kwargs = dict(fit_positions_cls=getattr(al, fit_positions_cls))
    if fit_flux_cls:
        kwargs["fit_flux_cls"] = getattr(al, fit_flux_cls)
    if fit_time_delays_cls:
        kwargs["fit_time_delays_cls"] = getattr(al, fit_time_delays_cls)
    # Only the flux / time-delay fit classes `AnalysisPoint` registers as pytrees (the `*Solved` ones) can
    # leave `jax.jit` inside a fit, so the other configurations fit the positions alone.
    return al.AnalysisPoint(
        dataset=_dataset(positions_only=fit_flux_cls is None),
        solver=_jax_solver(),
        use_jax=use_jax,
        **kwargs,
    )


def _component_fits(fit):
    return [f for f in (fit.positions, fit.flux, fit.time_delays) if f is not None]


def _check_jax():
    import jax
    import jax.numpy as jnp
    from autofit.jax import register_model
    from autofit.non_linear.fitness import Fitness

    jax.config.update("jax_enable_x64", True)

    for config in JAX_FITS:
        point = config[3]
        model = _model(point)
        vector = np.array(LENS_VECTOR + POINT_VECTOR[point])
        batch = vector[None] + 0.01 * np.random.default_rng(1).standard_normal(
            (4, len(vector))
        )

        # Batched `Fitness` == NumPy likelihood, row by row. Held to 1e-7, not round-off: the NumPy and JAX
        # Hessian paths of `ag.LensCalc` agree to ~1e-9 relative on origin/main already (the JAX-vs-origin/main
        # parity of this refactor is measured to round-off by the PR's probes).
        numpy_analysis = _jax_analysis(config, use_jax=False)
        expected = [
            numpy_analysis.log_likelihood_function(model.instance_from_vector(list(row)))
            for row in batch
        ]
        analysis = _jax_analysis(config, use_jax=True)
        fitness = Fitness(model=model, analysis=analysis, fom_is_log_likelihood=True, batched=True)
        np.testing.assert_allclose(np.asarray(fitness(batch)), expected, rtol=1e-7)

        if config not in JAX_ROUND_TRIP_FITS:
            print(f"JAX_OK {config[0]}")
            continue

        register_model(model)

        # A fit returned from `jax.jit`, its memoised steps read inside the trace: no memoised value (it would
        # be a leaked tracer) rides out, and the fit recomputes eagerly to the NumPy likelihood.
        #
        # Only the memoised steps are read inside the trace: `autoarray.AbstractFit` keeps `log_likelihood`,
        # `chi_squared` etc. as `functools.cached_property`, which `register_instance_pytree` carries as aux
        # data, so reading those inside the trace leaks a tracer on origin/main already (out of scope here).
        @jax.jit
        def fit_and_memoised_steps(vector):
            fit = analysis.fit_from(model.instance_from_vector(vector))
            return fit, _memoised_steps(fit)

        fit, steps = fit_and_memoised_steps(jnp.asarray(vector))
        assert all(f._fit_cache.values == {} for f in _component_fits(fit)), config
        np.testing.assert_allclose(
            float(fit.log_likelihood), expected_vector(numpy_analysis, model, vector), rtol=1e-7
        )
        np.testing.assert_allclose(float(_memoised_steps(fit)), float(steps), rtol=1e-10)

        # A fit with a filled memo passed into `jax.jit`: the memo is not part of its pytree.
        fit = analysis.fit_from(model.instance_from_vector(list(vector)))
        eager_steps = _memoised_steps(fit)
        assert fit.positions._fit_cache.values
        leaves = jax.tree_util.tree_leaves(fit)
        assert not any(isinstance(leaf, al.point.fit.abstract._FitCache) for leaf in leaves)
        traced_steps = jax.jit(_memoised_steps)(fit)
        np.testing.assert_allclose(float(traced_steps), float(eager_steps), rtol=1e-10)

        # A fit built outside a trace and first read inside one keeps no traced value.
        eager_fit = analysis.fit_from(model.instance_from_vector(list(vector)))
        jax.eval_shape(lambda _: _memoised_steps(eager_fit), 0.0)
        for f in _component_fits(eager_fit):
            for value in f._fit_cache.values.values():
                assert not al.point.fit.abstract._contains_tracer(value), config
        np.testing.assert_allclose(float(_memoised_steps(eager_fit)), float(eager_steps), rtol=1e-10)

        print(f"JAX_OK {config[0]}")


def _memoised_steps(fit):
    """A finite scalar built from every memoised step of `fit` (positions, fluxes, time delays)."""
    import jax.numpy as jnp

    positions = fit.positions
    total = jnp.sum(jnp.abs(positions.signed_magnifications_at_positions.array))
    if hasattr(positions, "_solved_model_data"):
        model = positions.model_data.array
        total = total + jnp.sum(jnp.where(jnp.isfinite(model), model, 0.0))
    if hasattr(positions, "_solved_source_plane_coordinate"):
        total = total + jnp.sum(jnp.asarray(positions.source_plane_coordinate))
    if hasattr(positions, "_distance_matrix"):
        total = total + jnp.sum(positions._distance_matrix) + jnp.sum(positions.unmatched_model_mask)
    if fit.time_delays is not None:
        total = total + jnp.sum(fit.time_delays.model_data.array)
    return total


def expected_vector(numpy_analysis, model, vector):
    return numpy_analysis.log_likelihood_function(model.instance_from_vector(list(vector)))


def test__jax_batched_parity_and_no_memo_crosses_a_trace(tmp_path):
    pytest.importorskip("jax")

    result = subprocess.run(
        [sys.executable, __file__, "jax", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYAUTO_SKIP_WORKSPACE_VERSION_CHECK": "1"},
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    for config in JAX_FITS:
        assert f"JAX_OK {config[0]}" in result.stdout


if __name__ == "__main__":
    from autonerves import conf

    conf.instance.push(new_path=TEST_DIR / "config", output_path=Path(sys.argv[2]))

    if sys.argv[1] == "jax":
        _check_jax()
    else:
        raise ValueError(sys.argv[1])
