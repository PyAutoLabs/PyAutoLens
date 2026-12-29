"""
The search evaluates only its live cells: ``pooled`` gives every masked cell the value a direct evaluation gives it, and
the lattice's group bounds drop no triangle its own bound would keep.
"""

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


def test__the_group_bounds_change_nothing_the_search_returns(monkeypatch):
    """An infinite margin makes every triangle a candidate, so each is judged by its own bound alone."""
    record = load_problem("viz_cluster_dpie_nfw")
    analysis = AD.analyse(
        tracer_from_record(record), plane_redshift=record["sources"][0]["redshift"]
    )
    params = AD.params_from(analysis.profiles, analysis.structure)
    betas = jnp.array([s["beta"] for s in record["sources"]])

    def solve():
        solver = al.CertifiedPointSolver.for_limits_and_scale(
            scale=record["scale"], refine_levels=0, **record["field"]
        )
        out = solver._solve_batch(
            params, analysis.structure, betas, jnp.ones(len(betas))
        )
        return {k: np.asarray(v) for k, v in out.items()}

    grouped = solve()
    monkeypatch.setattr(SE, "GROUP_MARGIN", jnp.inf)
    direct = solve()

    assert grouped["image_valid"].sum() > len(betas)
    for name in ("n_pass_levels", "n_cut_levels", "n_core_cut_levels", "image_valid"):
        np.testing.assert_array_equal(grouped[name], direct[name])
    valid = grouped["image_valid"]
    np.testing.assert_allclose(
        grouped["images"][valid], direct["images"][valid], rtol=0, atol=1e-12
    )
