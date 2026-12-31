"""
The search evaluates only its live cells: ``pooled`` gives every masked cell the value a direct evaluation gives it, and
the lattice's group bounds drop no triangle its own bound would keep.

``search.CHUNK`` cells are evaluated together. It sets the speed only: every setting must give the same answer.

The solvers of this file have no local refinement (``refine_levels=0``): no solve here has a cell for it, and it is nearly
half of what is traced and compiled (``test_refine.py`` checks it).
"""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autolens as al
from autolens.point.solver.certified import adapters as AD
from autolens.point.solver.certified import search as SE

from test_autolens.point.solver.certified.helpers import (
    load_problem,
    tracer_from_record,
)

N_SOURCES, N_CELLS = 3, 11


def _square(cells, sources):
    return {
        "value": cells["x"] ** 2 + sources[:, None],
        "large": cells["x"][:, 0] > 5.0,
    }


@pytest.mark.parametrize("chunk", [1, 4, 100])
@pytest.mark.parametrize("n_masked", [0, 1, 4, 20, N_SOURCES * N_CELLS])
def test__pooled_evaluates_the_masked_cells_and_leaves_zeros_elsewhere(chunk, n_masked):
    rng = np.random.default_rng(n_masked)
    mask = rng.permutation(np.arange(N_SOURCES * N_CELLS) < n_masked)
    mask = mask.reshape(N_SOURCES, N_CELLS)
    x = rng.uniform(1.0, 9.0, (N_SOURCES, N_CELLS, 2))
    offset = np.array([10.0, 20.0, 30.0])

    out = jax.jit(
        lambda m, x: SE.pooled(_square, m, {"x": x}, jnp.asarray(offset), chunk)
    )(mask, x)

    expected = np.where(mask[..., None], x**2 + offset[:, None, None], 0.0)
    np.testing.assert_allclose(out["value"], expected, rtol=1e-15)
    np.testing.assert_array_equal(out["large"], mask & (x[..., 0] > 5.0))


def test__pooled_under_vmap_runs_every_model_to_its_end():
    mask = np.arange(8)[None, None] < np.array([0, 3, 8])[:, None, None]
    x = np.arange(48.0).reshape(3, 1, 8, 2)

    out = jax.vmap(lambda m, x: SE.pooled(_square, m, {"x": x}, jnp.zeros(1), 2))(
        jnp.asarray(mask), jnp.asarray(x)
    )

    np.testing.assert_array_equal(out["value"], np.where(mask[..., None], x**2, 0.0))


def test__the_group_bounds_change_nothing_the_search_returns(monkeypatch, in_one_chunk):
    """An infinite margin makes every triangle a candidate, so each is judged by its own bound alone."""
    grouped = in_one_chunk("viz_cluster_dpie_nfw")
    monkeypatch.setattr(SE, "GROUP_MARGIN", jnp.inf)
    direct = _solve(monkeypatch, 64, "viz_cluster_dpie_nfw")

    assert grouped["image_valid"].sum() > len(grouped["image_valid"])
    for name in ("n_pass_levels", "n_cut_levels", "n_core_cut_levels", "image_valid"):
        np.testing.assert_array_equal(grouped[name], direct[name])
    valid = grouped["image_valid"]
    np.testing.assert_allclose(
        grouped["images"][valid], direct["images"][valid], rtol=0, atol=1e-12
    )


# Rows that hold no cell or no image may differ: nothing reads them.
FOR_VALID_ROWS = {
    "final_V": "final_valid",
    "newton_V": "newton_valid",
    "newton_x": "newton_valid",
    "mu_all": "newton_valid",
}


def _set_chunk(monkeypatch, chunk):
    monkeypatch.setattr(
        SE, "CHUNK", {"cpu": (chunk, 0, chunk), "gpu": (chunk, 0, chunk)}
    )


def _solve(monkeypatch, chunk, name):
    """The full output of the batched solve of every source of a regression problem."""
    record = load_problem(name)
    tracer = tracer_from_record(record)
    redshifts = [src["redshift"] for src in record["sources"]]
    analysis = AD.analyse(tracer=tracer, plane_redshift=redshifts[0])
    ratios = [
        float(AD.distance_ratio(tracer, analysis.redshift_lens, z)) for z in redshifts
    ]
    _set_chunk(monkeypatch, chunk)
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        scale=record["scale"], refine_levels=0, **record["field"]
    )
    out = solver._solve_batch(
        AD.params_from(analysis.profiles, analysis.structure),
        analysis.structure,
        jnp.asarray([src["beta"] for src in record["sources"]]),
        jnp.asarray(ratios),
    )
    return {key: np.asarray(value) for key, value in out.items()}


@pytest.fixture(name="in_one_chunk", scope="module")
def make_in_one_chunk():
    """The solve of a regression problem in chunks of 64, once per problem: most of its cost is its compilation."""

    @functools.lru_cache(maxsize=None)
    def solve(name):
        with pytest.MonkeyPatch.context() as monkeypatch:
            return _solve(monkeypatch, 64, name)

    return solve


@pytest.mark.parametrize("name", ["galaxy_sie_shear", "viz_cluster_dpie_nfw"])
def test__the_chunk_size_changes_nothing_the_solve_returns(
    monkeypatch, in_one_chunk, name
):
    every = in_one_chunk(name)
    # In chunks of 5 a level needs several, the last one part full.
    assert every["n_pass_levels"][:, :-1].sum(axis=0).max() > 5

    out = _solve(monkeypatch, 5, name)
    assert out.keys() == every.keys()
    for key, expected in every.items():
        if key in FOR_VALID_ROWS:
            rows = every[FOR_VALID_ROWS[key]]
            out[key], expected = out[key][rows], expected[rows]
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                out[key], expected, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(out[key], expected, err_msg=key)


def test__batch_with_one_busy_source_gives_the_solve_of_each_source(monkeypatch):
    """Under ``vmap`` the chunks run until the fullest model is done, and leave the finished ones as they are."""
    _set_chunk(monkeypatch, 8)
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )
    mass = al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6
    )
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0)]
    )
    analysis = AD.analyse(tracer)
    params = AD.params_from(analysis.profiles, analysis.structure)
    betas = jnp.asarray([[[0.02, 0.01]], [[1.2, 0.9]], [[0.1, -0.05]]])
    ratio = jnp.ones(1)
    impl = solver._batch_impl_for(analysis.structure)

    def images(beta):
        out = impl(params, beta, ratio)
        return out["images"], out["image_valid"], out["n_pass_levels"]

    together = jax.jit(jax.vmap(images))(betas)
    several = np.asarray(together[2])[:, 0, :-1].max(axis=-1) > 8
    assert several.any() and not several.all()

    for i, beta in enumerate(betas):
        alone = jax.jit(images)(beta)
        np.testing.assert_array_equal(together[1][i], alone[1])
        np.testing.assert_array_equal(together[2][i], alone[2])
        np.testing.assert_allclose(together[0][i], alone[0], rtol=1e-12, atol=1e-12)


def test__gradient_does_not_depend_on_the_chunk_size(monkeypatch):
    """The search carries no derivative, so reverse mode never meets its loop. The finish carries all of it."""
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )
    mass = al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6
    )
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0)]
    )
    analysis = AD.analyse(tracer)
    params = AD.params_from(analysis.profiles, analysis.structure)

    def gradient(chunk):
        _set_chunk(monkeypatch, chunk)
        impl = solver._batch_impl_for(analysis.structure)

        def total(beta):
            out = impl(params, beta[None], jnp.ones(1))
            return jnp.where(out["image_valid"][..., None], out["images"], 0.0).sum()

        return np.asarray(jax.jit(jax.grad(total))(jnp.asarray([0.02, 0.01])))

    expected = gradient(64)
    assert np.isfinite(expected).all() and np.abs(expected).max() > 0.1
    np.testing.assert_allclose(gradient(5), expected, rtol=1e-10)


@pytest.mark.parametrize(
    "backend, sizes", [("cpu", (16, 32, 64)), ("gpu", (64, 256, 1408))]
)
def test__chunk_size_grows_with_the_sources(monkeypatch, backend, sizes):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    assert tuple(SE.chunk_size(n) for n in (1, 16, 88)) == sizes
