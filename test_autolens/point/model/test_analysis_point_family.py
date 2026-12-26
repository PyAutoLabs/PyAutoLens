"""
`AnalysisPoint.list_from` traces every point-source family of a cluster fit through the lens model once
(`autolens.point.model.family`, PyAutoLens#921).

A `FactorGraphModel` of the analyses `list_from` builds asks its lead factor's `shared_state_from` once per
likelihood evaluation: on the JAX path it evaluates the lens plane's deflections and Hessian at every family's
positions together (and, for an image-plane fit with the `CertifiedPointSolver`, solves every family in one batched
call), and each factor reads its slice. These tests pin that:

- analyses built one by one, and the NumPy path, are unchanged;
- the shared and per-family log likelihoods agree to 1e-10 relative, for the source-plane and image-plane fits,
  with two families at different redshifts (multi-plane) and with one family (two planes);
- their forward-mode gradients agree;
- the same holds for a cluster's lens plane, whose dPIEs of each class are evaluated in one batched call
  (`profile_stack`), beside an Isothermal, a galaxy with no mass and a galaxy class with its own deflections;
- the per-family path is used, and logged once, when sharing does not apply (mass in two planes, factors fitted
  with different models, a NumPy likelihood);
- the fallback-settings graph (`FactorGraphModel.fallback_analysis`) shares too, with the fallback solver.

The JAX checks run in subprocesses, as in `test_analysis_point_gradient_mode.py` (JAX cannot unregister the pytree
nodes a JAX `Fitness` registers).
"""

import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import autofit as af
import autolens as al

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

TEST_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = Path(__file__).resolve().parents[3]

# An Isothermal lens at z = 0.5 with four images of a source near (0.07, 0.07) at z = 1.0
# (`test_analysis_point_gradient_mode.py`), and a second family at z = 2.0 whose images lie further out.
POSITIONS_0 = [
    (-1.0285552366239088, -1.092385071774359),
    (0.3509304746580634, 1.6278794213275605),
    (1.5748094742113987, 0.4342241069464528),
    (1.2452712382900812, 1.2238422712179249),
]
POSITIONS_1 = [(-1.31, -1.28), (0.52, 1.93), (1.86, 0.61)]


def _dataset_list(n=2):
    return [
        al.PointDataset(
            name=f"point_{i}",
            positions=al.Grid2DIrregular(positions),
            positions_noise_map=al.ArrayIrregular([0.05] * len(positions)),
        )
        for i, positions in enumerate([POSITIONS_0, POSITIONS_1][:n])
    ]


def _model(n=2, solved=True, second_lens_plane=False):
    mass = af.Model(al.mp.Isothermal)
    mass.centre.centre_0 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.centre.centre_1 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.einstein_radius = af.GaussianPrior(mean=1.6, sigma=0.05)
    mass.ell_comps.ell_comps_0 = af.GaussianPrior(mean=0.05263158, sigma=0.01)
    mass.ell_comps.ell_comps_1 = af.GaussianPrior(mean=0.0, sigma=0.01)
    galaxies = {"lens": af.Model(al.Galaxy, redshift=0.5, mass=mass)}
    if second_lens_plane:
        galaxies["perturber"] = af.Model(
            al.Galaxy,
            redshift=1.0,
            mass=al.mp.IsothermalSph(centre=(0.5, 0.5), einstein_radius=0.1),
        )
    for i, redshift in enumerate([1.0, 2.0][:n]):
        if solved:
            point = af.Model(al.ps.PointSolved)
        else:
            point = af.Model(al.ps.Point)
            point.centre.centre_0 = af.GaussianPrior(mean=0.07, sigma=0.005)
            point.centre.centre_1 = af.GaussianPrior(mean=0.07, sigma=0.005)
        galaxies[f"source_{i}"] = af.Model(
            al.Galaxy, redshift=redshift, **{f"point_{i}": point}
        )
    return af.Collection(galaxies=af.Collection(**galaxies))


class ScaledGalaxy(al.Galaxy):
    """A galaxy whose deflections are not the sum of its mass profiles', so they cannot join the batched sum."""

    def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
        return 1.5 * super().deflections_yx_2d_from(grid=grid, xp=xp, **kwargs)


def _cluster_model(n=2):
    """`_model` with a weaker Isothermal, and members of every dPIE class sharing two free scaling parameters."""
    model = _model(n=n)
    model.galaxies.lens.mass.einstein_radius = af.GaussianPrior(mean=1.2, sigma=0.05)

    sigma = af.GaussianPrior(mean=90.0, sigma=5.0)
    b0 = af.GaussianPrior(mean=0.08, sigma=0.01)

    centres = [(2.5, -1.0), (-1.9, 2.2), (0.4, -2.7)]
    members = {}
    for i, centre in enumerate(centres):
        members[f"b0_{i}"] = af.Model(
            al.mp.dPIEMassB0,
            centre=centre,
            ell_comps=(0.02 * i, -0.05),
            ra=0.0 if i == 1 else 0.05,
            rs=2.0 + i,
            b0=b0,
        )
    for i, (y, x) in enumerate(centres[:2]):
        members[f"b0_sph_{i}"] = af.Model(
            al.mp.dPIEMassB0Sph, centre=(-y, x), ra=0.05, rs=3.0, b0=b0
        )
        members[f"lenstool_{i}"] = af.Model(
            al.mp.dPIEMass,
            centre=(x, y),
            ellipticity=0.1 * (i + 1),
            angle_pos=40.0 * i,
            sigma=sigma,
            r_core=0.05,
            r_cut=4.0,
        )
        members[f"lenstool_sph_{i}"] = af.Model(
            al.mp.dPIEMassSph, centre=(-x, y), sigma=sigma, r_core=0.05, r_cut=4.0
        )
    for name, mass in members.items():
        setattr(model.galaxies, name, af.Model(al.Galaxy, redshift=0.5, mass=mass))

    model.galaxies.no_mass = af.Model(al.Galaxy, redshift=0.5)
    model.galaxies.scaled = af.Model(
        ScaledGalaxy,
        redshift=0.5,
        mass=al.mp.dPIEMassB0(centre=(1.0, -3.0), ra=0.1, rs=3.0, b0=0.05),
    )
    return model


def _certified():
    return al.CertifiedPointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.06)
    )


def _graph(analysis_list, model):
    graph = af.FactorGraphModel(
        *[af.AnalysisFactor(prior_model=model, analysis=a) for a in analysis_list],
        use_jax=analysis_list[0]._use_jax,
    )
    if graph._use_jax:
        from autofit.jax import register_model

        # As a JAX `Fitness` does. Without it a fit cannot tell that its tracer is traced, so it keeps none of its
        # expensive steps and every read of one (4 or more solves per likelihood) is traced again.
        register_model(graph.global_prior_model)
    return graph


# ------------------------------------------------------------------ construction and the NumPy path
def test__list_from__one_context_and_old_construction_unchanged():
    dataset_list = _dataset_list()
    analysis_list = al.AnalysisPoint.list_from(
        dataset_list=dataset_list,
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
        use_jax=False,
    )

    assert [a.dataset for a in analysis_list] == dataset_list
    context = analysis_list[0].family_context
    assert context is not None
    assert all(a.family_context is context for a in analysis_list)
    assert all(a.fit_positions_cls is al.FitPositionsSourceSolved for a in analysis_list)

    alone = al.AnalysisPoint(
        dataset=dataset_list[0], solver=None, fit_positions_cls=al.FitPositionsSourceSolved
    )
    assert alone.family_context is None
    assert alone.shared_state_from(_model().instance_from_prior_medians()) is None


def test__list_from__duplicate_names_raise():
    dataset_list = _dataset_list()
    dataset_list[1].name = "point_0"
    with pytest.raises(ValueError, match="unique names"):
        al.AnalysisPoint.list_from(dataset_list=dataset_list, solver=None)


def test__numpy_path__no_shared_state_and_graph_unchanged():
    model = _model()
    instance = model.instance_from_prior_medians()

    shared_list = al.AnalysisPoint.list_from(
        dataset_list=_dataset_list(),
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
        use_jax=False,
    )
    alone_list = [
        al.AnalysisPoint(
            dataset=d, solver=None, fit_positions_cls=al.FitPositionsSourceSolved, use_jax=False
        )
        for d in _dataset_list()
    ]

    assert shared_list[0].shared_state_from(instance) is None

    global_instance = _graph(alone_list, model).global_prior_model.instance_from_prior_medians()
    shared = _graph(shared_list, model).log_likelihood_function(global_instance)
    alone = _graph(alone_list, model).log_likelihood_function(global_instance)

    assert shared == alone


def test__shared_argument_of_another_analysis_is_ignored():
    instance = _model().instance_from_prior_medians()
    analysis = al.AnalysisPoint.list_from(
        dataset_list=_dataset_list(),
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
        use_jax=False,
    )[0]

    assert analysis.log_likelihood_function(
        instance, shared=object()
    ) == analysis.log_likelihood_function(instance)


def test__models_disagree__per_family():
    context = al.AnalysisPoint.list_from(dataset_list=_dataset_list(), solver=None)[
        0
    ].family_context

    model = _model()
    context.register_model(name="point_0", model=model)
    context.register_model(name="point_1", model=model)
    assert context.models_disagree_reason() is None

    context.register_model(name="point_1", model=_model())
    assert context.models_disagree_reason() is not None


def test__fallback_analysis_keeps_the_context():
    analysis_list = al.AnalysisPoint.list_from(
        dataset_list=_dataset_list(),
        solver=_certified(),
        fit_positions_cls=al.FitPositionsImagePairRepeatSolved,
        use_jax=False,
    )
    fallback_list = [a.fallback_analysis() for a in analysis_list]

    assert all(f.family_context is analysis_list[0].family_context for f in fallback_list)
    assert all(f.solver is analysis_list[0].solver.fallback() for f in fallback_list)


# ------------------------------------------------------------------ JAX (subprocess)
def _log_likelihoods(graph, model_vector, jnp):
    """Per-factor log likelihoods of a graph, through its shared-state hook, and whether the hook shared."""
    global_model = graph.global_prior_model
    instance = global_model.instance_from_vector(vector=model_vector, xp=jnp)
    shared = graph._shared_state_from(instance)
    values = [
        factor.log_likelihood_function(instance_)
        if shared is None
        else factor.log_likelihood_function(instance_, shared=shared)
        for factor, instance_ in zip(graph.model_factors, instance)
    ]
    return jnp.stack(values), shared is not None


def _compare(fit_positions_cls, solver, n=2, solved=True, gradient=False, expect_shared=True, fallback=False, model=None):
    import jax
    import jax.numpy as jnp

    model = _model(n=n, solved=solved) if model is None else model
    kwargs = dict(solver=solver, fit_positions_cls=fit_positions_cls, use_jax=True)

    alone = _graph([al.AnalysisPoint(dataset=d, **kwargs) for d in _dataset_list(n)], model)
    shared = _graph(al.AnalysisPoint.list_from(dataset_list=_dataset_list(n), **kwargs), model)
    if fallback:
        alone, shared = alone.fallback_analysis(), shared.fallback_analysis()

    vector = jnp.asarray(alone.global_prior_model.physical_values_from_prior_medians)

    used = {}

    def per_factor(graph, key):
        def f(v):
            values, used[key] = _log_likelihoods(graph, v, jnp)
            return values

        return np.asarray(jax.jit(f)(vector))

    a = per_factor(alone, "alone")
    b = per_factor(shared, "shared")

    assert used == {"alone": False, "shared": expect_shared}, used
    assert np.all(np.isfinite(a)), a
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=0)

    if gradient:

        def total(graph):
            return lambda v: graph.log_likelihood_function(
                graph.global_prior_model.instance_from_vector(vector=v, xp=jnp)
            )

        grad_a = np.asarray(jax.jit(jax.jacfwd(total(alone)))(vector))
        grad_b = np.asarray(jax.jit(jax.jacfwd(total(shared)))(vector))
        assert np.all(np.isfinite(grad_a)), grad_a
        np.testing.assert_allclose(
            grad_b, grad_a, rtol=1e-8, atol=1e-8 * np.max(np.abs(grad_a))
        )


def _check_source_plane():
    # source plane: two families (multi-plane), solved and free centre; one family (two planes)
    _compare(al.FitPositionsSourceSolved, None, gradient=True)
    _compare(al.FitPositionsSource, None, solved=False)
    _compare(al.FitPositionsSourceSolved, None, n=1)
    print("JAX_OK source_plane")


def _check_cluster():
    # a cluster's lens plane, multi-plane and two-plane: every dPIE class is batched, in the deflections and Hessian
    from autogalaxy.profiles.mass.abstract import profile_stack

    stacked = []
    original = profile_stack._stacked_deflections_yx_2d_from

    def recorded(profile_list, circular, grid):
        stacked.append((type(profile_list[0]), len(profile_list)))
        return original(profile_list=profile_list, circular=circular, grid=grid)

    profile_stack._stacked_deflections_yx_2d_from = recorded
    try:
        _compare(al.FitPositionsSourceSolved, None, gradient=True, model=_cluster_model())
        _compare(al.FitPositionsSourceSolved, None, n=1, model=_cluster_model(n=1))
    finally:
        profile_stack._stacked_deflections_yx_2d_from = original
    assert set(stacked) == {
        (al.mp.dPIEMassB0, 3),
        (al.mp.dPIEMassB0Sph, 2),
        (al.mp.dPIEMass, 2),
        (al.mp.dPIEMassSph, 2),
    }, stacked
    print("JAX_OK cluster")


def _check_image_plane_gradient():
    # image plane, certified solver: one batched solve
    _compare(al.FitPositionsImagePairRepeatSolved, _certified(), gradient=True)
    print("JAX_OK image_plane_gradient")


def _check_image_plane():
    # the fallback-settings graph shares too
    _compare(al.FitPositionsImagePairAll, _certified(), solved=False)
    _compare(al.FitPositionsImagePairRepeatSolved, _certified(), fallback=True)
    print("JAX_OK image_plane")


def _check_seeded():
    import jax
    import jax.numpy as jnp

    # the shared state seeds the fits: no fit evaluates its own precision tensor or back-trace
    from autolens.point.fit import solved as solved_module

    calls = {"n": 0}
    original = solved_module._precision_tensor_components_from

    def counted(fit, weighting):
        calls["n"] += 1
        return original(fit, weighting)

    solved_module._precision_tensor_components_from = counted
    try:
        model = _model()
        graph = _graph(
            al.AnalysisPoint.list_from(
                dataset_list=_dataset_list(),
                solver=None,
                fit_positions_cls=al.FitPositionsSourceSolved,
                use_jax=True,
            ),
            model,
        )
        vector = jnp.asarray(graph.global_prior_model.physical_values_from_prior_medians)
        jax.jit(lambda v: _log_likelihoods(graph, v, jnp)[0])(vector)
    finally:
        solved_module._precision_tensor_components_from = original
    assert calls["n"] == 0, calls
    print("JAX_OK seeded")


def _check_fallback():
    import jax
    import jax.numpy as jnp

    # mass in two planes: every family on its own, logged once, same values
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("autolens.point.model.family").addHandler(handler)
    logging.getLogger("autolens.point.model.family").setLevel(logging.INFO)

    model = _model(second_lens_plane=True)
    kwargs = dict(solver=None, fit_positions_cls=al.FitPositionsSourceSolved, use_jax=True)
    alone = _graph([al.AnalysisPoint(dataset=d, **kwargs) for d in _dataset_list()], model)
    shared = _graph(al.AnalysisPoint.list_from(dataset_list=_dataset_list(), **kwargs), model)
    vector = jnp.asarray(alone.global_prior_model.physical_values_from_prior_medians)
    used = {}

    def f(graph, key):
        def g(v):
            values, used[key] = _log_likelihoods(graph, v, jnp)
            return values

        return np.asarray(jax.jit(g)(vector))

    a = f(alone, "alone")
    b = f(shared, "shared")
    f(shared, "again")
    assert used == {"alone": False, "shared": False, "again": False}, used
    np.testing.assert_array_equal(a, b)
    messages = [r.getMessage() for r in records]
    assert len(messages) == 1 and "fitted one by one" in messages[0], messages
    print("JAX_OK fallback")


# Nearly all of a check's time is JAX tracing in Python, which no compile cache saves, and the checks are independent,
# so they are spread over three subprocesses that run at the same time.
JAX_CHECKS = {
    "source_plane": _check_source_plane,
    "cluster": _check_cluster,
    "image_plane_gradient": _check_image_plane_gradient,
    "image_plane": _check_image_plane,
    "seeded": _check_seeded,
    "fallback": _check_fallback,
}
JAX_PROCESSES = [
    ("image_plane_gradient",),
    ("cluster",),
    ("image_plane", "source_plane", "seeded", "fallback"),
]


def test__jax_shared_matches_per_family(tmp_path):
    pytest.importorskip("jax")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_DIR)] + sys.path)
    env["PYAUTO_SKIP_WORKSPACE_VERSION_CHECK"] = "1"
    env.setdefault("JAX_PLATFORMS", "cpu")

    def run(checks):
        output_path = tmp_path / checks[0]
        output_path.mkdir()
        return subprocess.run(
            [sys.executable, __file__, str(output_path), *checks],
            capture_output=True,
            text=True,
            cwd=output_path,
            env=env,
        )

    assert sorted(sum(JAX_PROCESSES, ())) == sorted(JAX_CHECKS)
    with ThreadPoolExecutor(len(JAX_PROCESSES)) as pool:
        results = list(pool.map(run, JAX_PROCESSES))

    for checks, result in zip(JAX_PROCESSES, results):
        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
        for check in checks:
            assert f"JAX_OK {check}\n" in result.stdout, result.stdout[-4000:]


if __name__ == "__main__":
    import jax

    from autonerves import conf

    conf.instance.push(new_path=TEST_DIR / "config", output_path=Path(sys.argv[1]))
    jax.config.update("jax_enable_x64", True)

    for check in sys.argv[2:]:
        JAX_CHECKS[check]()
