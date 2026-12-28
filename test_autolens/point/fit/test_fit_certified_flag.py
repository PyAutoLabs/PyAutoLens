"""
Point fits carry the `CertifiedPointSolver`'s flag (PyAutoLens#909, phase 2).

The memoised solve of an image-plane pair fit returns `(positions, flag, magnifications)`. A flagged solve is never
scored: the positions log likelihood is NaN, which `Fitness` maps to the search's resample value. On the concrete
path (NumPy, eager JAX) the solver re-solves a flagged model once with its cached `fallback()`; inside a JAX trace it
cannot, and PyAutoFit's fallback-analysis hook re-scores the row on the host through `AnalysisPoint.fallback_analysis`.

Flags are forced as in `test__traced_solve_fails_closed_when_flagged`: the primary slot rule `"R7"` is shrunk to two
slots (every solve overflows), and for "still flagged" the fallback's `"R7B"` too.

The JAX checks (eager and batched) run in a subprocess, see `test_analysis_point_gradient_mode.py` for why.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import autofit as af
import autolens as al
from autolens.point.solver.certified import search as SE
from autolens.point.solver.certified.solver import CertifiedPointSolver
from autofit.non_linear.fitness import Fitness

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

TEST_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = Path(__file__).resolve().parents[3]

# The galaxy-scale probe of the phase 2 campaign (`review_probes/count_solves.py`): an Isothermal lens with four
# images of a source at (0.07, 0.07).
POSITIONS = [
    (-1.0285552366239088, -1.092385071774359),
    (0.3509304746580634, 1.6278794213275605),
    (1.5748094742113987, 0.4342241069464528),
    (1.2452712382900812, 1.2238422712179249),
]
VECTOR = [0.0, 0.0, 0.0526, 0.0, 1.6, 0.07, 0.07]

TINY = dict(K=2, K_newton=2, cut_C=2, cut_Cr=2, faint_C=2)

FIT_CLASSES = ["FitPositionsImagePairAll", "FitPositionsImagePairRepeat"]


def _dataset(positions=POSITIONS):
    return al.PointDataset(
        name="point_0",
        positions=al.Grid2DIrregular(positions),
        positions_noise_map=al.ArrayIrregular([0.05] * len(positions)),
    )


_SOLVERS = {}
_FALLBACKS = {}


def _certified(use="eager"):
    """
    One solver per slot rules in force and `use`, shared by the checks: tracing and compiling the solve is nearly all
    of their cost, and a solver keeps its compiled solves, which depend on nothing else a check changes. The slot rules
    are read when a solve is compiled, so a solver is never shared between different rules. The fallback solver reads
    only its own rule, "R7B", so the solvers of one "R7B" rule share their fallback solver as well.

    The local refinement is off: it is nearly half of a solve's tracing, and a solve flagged because its slots
    overflowed, as every flag here is, is not refined (`test_refine.py` checks the refinement).
    """
    rules = {name: str(SE.SLOT_RULES[name](0.4, 0)) for name in ("R7", "R7B")}
    key = (use, *rules.values())
    if key not in _SOLVERS:
        solver = al.CertifiedPointSolver.for_grid(
            grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.05),
            refine_levels=0,
        )
        solver.fallback()
        solver._fallback = _FALLBACKS.setdefault(rules["R7B"], solver._fallback)
        _SOLVERS[key] = solver
    return _SOLVERS[key]


def _model():
    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=af.Model(al.mp.Isothermal)),
            source=af.Model(al.Galaxy, redshift=1.0, point_0=af.Model(al.ps.Point)),
        )
    )


def _analysis(fit_positions_cls, solver, use_jax=False, positions=POSITIONS):
    return al.AnalysisPoint(
        dataset=_dataset(positions),
        solver=solver,
        fit_positions_cls=getattr(al, fit_positions_cls),
        use_jax=use_jax,
    )


def _instance(vector=VECTOR):
    return _model().instance_from_vector(list(vector))


@pytest.fixture(name="solve_calls")
def make_solve_calls(monkeypatch):
    calls = {"solve_result": 0}
    original = CertifiedPointSolver.solve_result

    def counted(self, *args, **kwargs):
        calls["solve_result"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CertifiedPointSolver, "solve_result", counted)
    return calls


def _flag_primary(monkeypatch):
    monkeypatch.setitem(SE.SLOT_RULES, "R7", lambda scale, n_edpie: dict(TINY))


def _flag_fallback_too(monkeypatch):
    _flag_primary(monkeypatch)
    monkeypatch.setitem(SE.SLOT_RULES, "R7B", lambda scale, n_edpie: dict(TINY))


# ------------------------------------------------------------------ NumPy (concrete path)
@pytest.mark.parametrize("fit_positions_cls", FIT_CLASSES)
def test__one_certified_solve_per_likelihood(fit_positions_cls, solve_calls):
    fit = _analysis(fit_positions_cls, _certified()).fit_from(_instance())

    log_likelihood = fit.log_likelihood
    fit.positions.model_data
    fit.positions.chi_squared

    assert np.isfinite(log_likelihood)
    assert fit.positions.solve_flag is False
    assert solve_calls["solve_result"] == 1


@pytest.mark.parametrize("fit_positions_cls", FIT_CLASSES)
def test__flagged_concrete_solve_uses_the_fallback(
    fit_positions_cls, monkeypatch, solve_calls, caplog
):
    expected = _analysis(fit_positions_cls, _certified().fallback()).log_likelihood_function(
        _instance()
    )
    solve_calls["solve_result"] = 0
    _flag_primary(monkeypatch)
    solver = _certified()
    analysis = _analysis(fit_positions_cls, solver)

    with caplog.at_level(logging.DEBUG, logger="autolens.point.solver.certified.solver"):
        fit = analysis.fit_from(_instance())
        log_likelihood = fit.log_likelihood

    assert fit.positions.solve_flag is False
    assert float(log_likelihood) == pytest.approx(float(expected), rel=1e-12)
    assert solve_calls["solve_result"] == 2  # the primary, then the fallback
    assert any("certified it" in r.getMessage() for r in caplog.records)
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    # the fallback instance (and its compiled solves) is cached on the solver
    fallback = solver.fallback()
    assert fallback is solver.fallback()
    assert fallback._jitted
    analysis.log_likelihood_function(_instance())
    assert solver.fallback() is fallback


@pytest.mark.parametrize("fit_positions_cls", FIT_CLASSES)
def test__still_flagged_after_the_fallback_resamples(fit_positions_cls, monkeypatch):
    _flag_fallback_too(monkeypatch)
    analysis = _analysis(fit_positions_cls, _certified())

    fit = analysis.fit_from(_instance())

    assert fit.positions.solve_flag is True
    assert np.isnan(fit.log_likelihood)

    fitness = Fitness(
        model=_model(), analysis=analysis, resample_figure_of_merit=-1.0e99
    )
    assert fitness.call_wrap(VECTOR) == -1.0e99
    # the hook re-scored the row through the fallback analysis, which is still flagged
    assert fitness.fallback_counts["sent"] == 1
    assert fitness.fallback_counts["resampled"] == 1


def test__refused_model_resamples():
    analysis = _analysis("FitPositionsImagePairAll", _certified())
    refused = list(VECTOR)
    refused[4] = -1.6  # a negative Einstein radius is outside the solver's domain

    with pytest.raises(af.exc.FitException):
        analysis.log_likelihood_function(_instance(refused))

    fitness = Fitness(
        model=_model(), analysis=analysis, resample_figure_of_merit=-1.0e99
    )
    assert fitness.call_wrap(refused) == -1.0e99


def test__fallback_analysis():
    certified = _analysis("FitPositionsImagePairAll", _certified())
    fallback = certified.fallback_analysis()

    assert fallback is not certified
    assert fallback.solver is certified.solver.fallback()
    assert fallback.solver.slot_rule == "R7B" and fallback.solver.repair is False
    assert fallback.dataset is certified.dataset

    triangle = _analysis(
        "FitPositionsImagePairAll",
        al.PointSolver.for_grid(
            grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.05),
            pixel_scale_precision=0.001,
        ),
    )
    assert triangle.fallback_analysis() is None
    # a fallback solver does not fall back again
    assert fallback.fallback_analysis() is None


@pytest.mark.parametrize("fit_positions_cls", FIT_CLASSES)
def test__point_solver_likelihood_carries_no_flag(fit_positions_cls):
    solver = al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.05),
        pixel_scale_precision=0.001,
    )
    fit = _analysis(fit_positions_cls, solver).fit_from(_instance()).positions

    assert fit.solve_flag is False
    assert fit.solver_magnifications is None
    # the unchanged formula, to the bit
    assert fit.log_likelihood == -0.5 * (fit.chi_squared + fit.noise_normalization)


def test__pair_repeat_likelihood_unchanged_with_the_solver_magnifications(monkeypatch):
    """
    Three of the four images observed: the fourth model image is unmatched and bright, so the magnification filter
    decides its penalty. Reading the solver's magnifications gives the `LensCalc` likelihood.
    """
    analysis = _analysis(
        "FitPositionsImagePairRepeat", _certified(), positions=POSITIONS[:3]
    )
    fit = analysis.fit_from(_instance()).positions
    assert fit.solver_magnifications is not None
    with_solver = float(fit.log_likelihood)
    assert int(fit.n_unmatched_model_positions) == 1

    monkeypatch.setattr(
        al.FitPositionsImagePairRepeat, "solver_magnifications", property(lambda self: None)
    )
    with_lens_calc = float(analysis.fit_from(_instance()).positions.log_likelihood)

    assert with_solver == pytest.approx(with_lens_calc, rel=1e-9)


# ------------------------------------------------------------------ solver settings
def test__repair_is_off_by_default():
    assert _certified().repair is False
    assert al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0).repair is False
    assert al.CertifiedPointSolver.for_limits_and_scale().repair is False


def test__slot_table():
    rule, fallback = SE.SLOT_RULES["R7"], SE.SLOT_RULES["R7B"]

    assert rule(0.4, 100)["K"] == 128  # galaxy scale
    assert rule(2.0, 45)["K"] == 128
    assert rule(2.0, 46) == dict(K=256, K_newton=64, cut_C=256, cut_Cr=512, faint_C=256)
    # the fallback keeps the frozen counts (512 doubled), not twice the new 256
    assert fallback(0.4, 100)["K"] == 256
    assert fallback(2.0, 45)["K"] == 256
    assert fallback(2.0, 46) == dict(K=1024, K_newton=64, cut_C=512, cut_Cr=2048, faint_C=1024)


def test__solver_pickle_drops_the_caches():
    import pickle

    solver = _certified()
    solver.fallback()
    solver.solve_result(
        tracer=_analysis("FitPositionsImagePairAll", solver).tracer_via_instance_from(
            instance=_instance()
        ),
        source_plane_coordinate=(0.07, 0.07),
    )
    assert solver._jitted and solver._fallback is not None

    restored = pickle.loads(pickle.dumps(solver))

    assert restored._jitted == {} and restored._plans == {} and restored._fallback is None
    assert restored.tree_flatten() == solver.tree_flatten()


# ------------------------------------------------------------------ extent check
def test__extent_check_margin_is_three_sigma_for_the_certified_solver(caplog):
    solver = al.CertifiedPointSolver(-2.0, 2.0, -2.0, 2.0)  # start scale 0.4"
    near = [(1.7, 0.0), (0.0, 1.0)]  # 0.3" from the edge: inside 2 * 0.4 + 3 * 0.05, outside 3 * 0.05

    with caplog.at_level(logging.WARNING):
        _analysis("FitPositionsImagePairAll", solver, positions=near)
    assert not any("too close" in r.getMessage() for r in caplog.records)

    caplog.clear()
    closer = [(1.9, 0.0), (0.0, 1.0)]  # 0.1" from the edge: inside 3 * 0.05
    with caplog.at_level(logging.WARNING):
        _analysis("FitPositionsImagePairAll", solver, positions=closer)
    assert any(
        "too close" in r.getMessage() and "3 * position sigma" in r.getMessage()
        for r in caplog.records
    )


# ------------------------------------------------------------------ JAX (subprocess)
def _check_jax():
    from autofit.non_linear.fitness import Fitness

    jax.config.update("jax_enable_x64", True)

    for fit_positions_cls in FIT_CLASSES:
        expected = float(
            _analysis(fit_positions_cls, _certified().fallback()).log_likelihood_function(
                _instance()
            )
        )

        SE.SLOT_RULES["R7"] = lambda scale, n_edpie: dict(TINY)
        try:
            # eager JAX: the flag is concrete, so the solver falls back on its own
            eager = _analysis(fit_positions_cls, _certified(), use_jax=True)
            value = float(eager.log_likelihood_function(_instance()))
            assert value == pytest.approx(expected, rel=1e-7), (value, expected)

            # batched (traced): NaN inside the trace, rescued on the host by the PyAutoFit hook. Its solver is not the
            # eager one, so that its first solve is traced
            analysis = _analysis(fit_positions_cls, _certified(use="batched"), use_jax=True)
            fitness = Fitness(
                model=_model(),
                analysis=analysis,
                resample_figure_of_merit=-1.0e99,
                batched=True,
            )
            batch = np.array([VECTOR, VECTOR, VECTOR])
            primary = np.asarray(fitness._call(batch))
            assert np.all(primary == -1.0e99), primary  # every row flagged inside the trace
            values = np.asarray(fitness.call_wrap(batch))
            np.testing.assert_allclose(values, expected, rtol=1e-7)
            assert fitness.fallback_counts == {
                "evaluated": 3, "sent": 3, "rescued": 3, "resampled": 0
            }, fitness.fallback_counts
        finally:
            SE.SLOT_RULES["R7"] = SE.slot_rule_p7

        print(f"JAX_OK {fit_positions_cls}")


def test__jax_eager_fallback_and_batched_rescue(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_DIR)] + sys.path)
    env["PYAUTO_SKIP_WORKSPACE_VERSION_CHECK"] = "1"
    env.setdefault("JAX_PLATFORMS", "cpu")

    result = subprocess.run(
        [sys.executable, __file__, "jax", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    for fit_positions_cls in FIT_CLASSES:
        assert f"JAX_OK {fit_positions_cls}" in result.stdout


if __name__ == "__main__":
    from autonerves import conf

    conf.instance.push(new_path=TEST_DIR / "config", output_path=Path(sys.argv[2]))

    if sys.argv[1] == "jax":
        _check_jax()
    else:
        raise ValueError(sys.argv[1])
