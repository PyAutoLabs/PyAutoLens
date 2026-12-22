"""
The local refinement of the certified solver's unresolved cells (``refine``).

One lens for the whole module: a cored dPIE, a shear and a compact perturber (core 1.9 mas, below the 10 mas stop scale),
with four sources: one far from the perturber (no unresolved cell) and three whose images near it the search leaves in 2,
12 and 13 unresolved cells. The search runs once without the refinement (``raw``) and once with it (``full``); the
overflow and level limits are tested on ``refine`` alone, applied to ``raw``.
"""

import copy

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autolens as al
from autolens.point.solver.certified import adapters as AD
from autolens.point.solver.certified import refine as RF
from autolens.point.solver.certified import solver as S

from test_autolens.point.solver.certified.helpers import tracer_of

UNFLAGGED, SHALLOW, NEW_IMAGE, DEEP = range(4)
BETAS = jnp.array(
    [
        [0.05, 0.03],
        [-0.275855, 0.072136],
        [-0.267215, 0.071273],
        [-0.269071, 0.070766],
    ]
)
RATIOS = jnp.ones(4)
N_CELLS = [0, 2, 12, 13]
LEVELS = [0, 1, 4, 3]


def _tracer():
    return tracer_of(
        al.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=0.05, rs=10.0, b0=1.6),
        al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03),
        al.mp.dPIEMassB0Sph(centre=(-1.37778, 1.01086), ra=0.00192, rs=1.0, b0=0.01162),
    )


def _solver(**kwargs):
    return al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, **kwargs
    )


def _numpy(out):
    return {k: np.asarray(v) for k, v in out.items()}


@pytest.fixture(name="model", scope="module")
def make_model():
    analysis = AD.analyse(_tracer())
    return analysis.structure, AD.params_from(analysis.profiles, analysis.structure)


@pytest.fixture(name="raw", scope="module")
def make_raw(model):
    structure, params = model
    return _solver(refine_levels=0)._solve_batch(params, structure, BETAS, RATIOS)


@pytest.fixture(name="full_solver", scope="module")
def make_full_solver():
    return _solver()


@pytest.fixture(name="full", scope="module")
def make_full(full_solver, model):
    structure, params = model
    return _numpy(full_solver._solve_batch(params, structure, BETAS, RATIOS))


def _refine(model, raw, refine_levels=16):
    """``refine`` on the raw output, with its slot counts as they are now."""
    structure, params = model
    plan = copy.copy(_solver()._plan(structure))
    plan.refine_levels = refine_levels
    bounds, lammin = S._bound_objects()

    def run(params, out):
        return RF.refine(
            plan, params, params, bounds, lammin, BETAS, RATIOS, out, jnp.asarray(False)
        )

    return _numpy(jax.jit(run)(params, raw))


def _images(out, k):
    return out["images"][k][out["image_valid"][k]]


def test__unflagged_source_is_unchanged_and_gains_only_empty_rows(raw, full):
    raw = _numpy(raw)
    k, n_rows = UNFLAGGED, raw["image_valid"].shape[1]

    assert full["image_valid"].shape[1] == n_rows + RF.IMAGE_ROWS
    assert (
        raw["n_unresolved"][k] == full["n_unresolved"][k] == full["n_refined"][k] == 0
    )
    for name in ("images", "mu", "image_valid", "image_certified"):
        np.testing.assert_array_equal(full[name][k][:n_rows], raw[name][k])
    assert not full["image_valid"][k][n_rows:].any()
    assert np.isnan(full["images"][k][n_rows:]).all()


def test__flagged_sources_are_certified(raw, full):
    raw = _numpy(raw)
    n_rows = raw["image_valid"].shape[1]

    assert raw["n_unresolved"].tolist() == full["n_refined"].tolist() == N_CELLS
    assert full["n_unresolved"].tolist() == [0, 0, 0, 0]
    assert full["refine_levels"].tolist() == LEVELS
    assert not full["refine_overflow"].any()
    np.testing.assert_array_equal(full["image_valid"], full["image_certified"])
    # the search alone missed one image of this source: the refinement adds it, once
    assert full["image_valid"][:, n_rows:].sum(axis=1).tolist() == [0, 0, 1, 0]


def test__images_match_a_finer_search_and_solve_the_lens_equation(model, full):
    structure, params = model
    fine = _solver(stop_scale=2e-4, slot_rule="R7B", refine_levels=0)
    truth = _numpy(fine._solve_batch(params, structure, BETAS, RATIOS))

    assert not truth["overflow"].any() and not truth["n_unresolved"].any()
    for k in range(4):
        expected, found = _images(truth, k), _images(full, k)
        assert len(expected) == len(found)
        distance = np.hypot(*(expected[:, None] - found[None]).transpose(2, 0, 1))
        assert np.all(distance.min(axis=0) < 1e-6) and np.all(
            distance.min(axis=1) < 1e-6
        )
        traced = _tracer().traced_grid_2d_list_from(grid=al.Grid2DIrregular(found))[-1]
        np.testing.assert_allclose(
            np.asarray(traced), np.tile(BETAS[k], (len(found), 1)), rtol=0, atol=1e-10
        )


def test__reverse_mode_gradient_of_a_refined_image_under_jit_and_vmap(
    full_solver, model, full
):
    """d position / d (dPIE amplitudes, source centre, distance ratio), all traced, against central differences."""
    structure, params = model
    k, row = NEW_IMAGE, full["image_valid"].shape[1] - RF.IMAGE_ROWS

    def solve(theta, batch=full_solver._solve_batch):
        b0, beta, ratio = theta[:2], theta[2:4], theta[4]
        out = batch(
            params | {"dpie": params["dpie"] | {"b0": b0}},
            structure,
            BETAS.at[k].set(beta),
            RATIOS.at[k].set(ratio),
        )
        return out["images"][k, row] @ jnp.array([1.0, 2.0])

    theta = jnp.concatenate([params["dpie"]["b0"], BETAS[k], RATIOS[k:]])[:5]
    # the second row is another model, whose refinement runs beside the first's
    thetas = jnp.stack([theta, theta.at[1].multiply(1.001)])

    values, grads = jax.jit(jax.vmap(jax.value_and_grad(solve)))(thetas)

    h = 1e-7
    for theta, value, grad in zip(thetas, values, grads):
        np.testing.assert_allclose(value, solve(theta), rtol=0, atol=1e-10)
        differences = [
            (solve(theta.at[i].add(h)) - solve(theta.at[i].add(-h))) / (2 * h)
            for i in range(len(theta))
        ]
        assert np.all(np.isfinite(grad)) and np.all(np.abs(grad) > 1e-3)
        np.testing.assert_allclose(grad, differences, rtol=1e-3)


def test__pool_overflow_flags_only_the_source_that_does_not_fit(
    monkeypatch, model, raw, full
):
    # room for the 2 + 12 cells of two sources, not for the 13 of the third
    monkeypatch.setattr(RF, "CELLS_MIN", 26)
    monkeypatch.setattr(RF, "CELLS_PER_SOURCE", 1)

    out = _refine(model, raw)

    assert out["n_unresolved"].tolist() == [0, 0, 0, N_CELLS[DEEP]]
    assert out["refine_overflow"].tolist() == [False, False, False, True]
    for k in (UNFLAGGED, SHALLOW, NEW_IMAGE):
        np.testing.assert_allclose(
            _images(out, k), _images(full, k), rtol=0, atol=1e-10
        )


def test__pool_places_whole_sources_smallest_first():
    src = jnp.array([0, 0, 0, 1, 2, 2, 3])
    cells = jnp.array([True, True, True, True, True, True, False])
    failed = jnp.zeros(4, bool)

    ind, valid, failed = RF._pool(cells, src, failed, n_sources=4, C=4)

    # source 0 has one slot of the three it needs: it fails and the slot is released
    assert failed.tolist() == [True, False, False, False]
    assert sorted(np.asarray(ind)[np.asarray(valid)].tolist()) == [3, 4, 5]


def test__image_row_overflow_flags_only_its_source(monkeypatch, model, raw):
    monkeypatch.setattr(RF, "IMAGE_ROWS", 0)

    out = _refine(model, raw)

    assert out["n_unresolved"].tolist() == [0, 0, N_CELLS[NEW_IMAGE], 0]
    assert out["refine_overflow"].tolist() == [False, False, True, False]


def test__exhausted_levels_keep_the_flag_of_the_sources_still_live(model, raw):
    out = _refine(model, raw, refine_levels=1)

    assert (out["n_unresolved"] > 0).tolist() == [False, False, True, True]
    assert not out["refine_overflow"].any()
    assert out["refine_levels"].tolist() == [0, 1, 1, 1]


def test__uncertified_row_no_certified_root_confirms_is_emptied(model, raw, full):
    """
    A spurious uncertified Newton point is planted in an empty row of a flagged and of an unflagged source. Once every
    cell of the flagged source is settled it is not an image; the unflagged source is never touched.
    """
    row = int(np.nonzero(~np.asarray(raw["image_valid"]).any(axis=0))[0][0])
    sources = jnp.array([UNFLAGGED, DEEP])
    planted = raw | {
        "images": raw["images"].at[sources, row].set(jnp.array([-1.3, 1.0])),
        "image_valid": raw["image_valid"].at[sources, row].set(True),
    }

    out = _refine(model, planted)

    assert out["n_unresolved"].tolist() == [0, 0, 0, 0]
    assert out["image_valid"][:, row].tolist() == [True, False, False, False]
    np.testing.assert_allclose(
        _images(out, DEEP), _images(full, DEEP), rtol=0, atol=1e-10
    )


def test__overflowed_or_refused_solve_is_not_refined(model, raw):
    """The search overflow and the refusal keep their own flags, and their outputs, whatever the unresolved cells do."""
    overflow = raw | {"overflow": raw["overflow"].at[DEEP].set(True)}

    out = _refine(model, overflow)

    assert out["n_unresolved"].tolist() == [0, 0, 0, N_CELLS[DEEP]]
    assert out["n_refined"].tolist() == N_CELLS[:DEEP] + [0]
    np.testing.assert_array_equal(
        out["image_certified"][DEEP][: raw["image_valid"].shape[1]],
        np.asarray(raw["image_certified"][DEEP]),
    )
