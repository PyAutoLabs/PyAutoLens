"""
The public API of ``CertifiedPointSolver``: construction, the start-scale rule, ``fallback()``, pytrees, agreement
with ``PointSolver``, the traced path (jit and vmap over sources), the image-position gradient and the flagged-solve
warning.

A test which needs a solver of its own, with nothing traced yet, turns the local refinement off (``refine_levels=0``):
it is nearly half of what is traced and compiled, no solve of this file has a cell for it, and the module's solver has
it on.
"""

import logging
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autolens as al
from autolens.point.solver.certified import search as SE
from autolens.point.solver.certified import solver as S
from autolens.point.solver.certified.solver import CertifiedSolveResult

from test_autolens.point.solver.certified.helpers import (
    isothermal_shear_tracer,
    match_one_to_one,
)

SOURCES = [(0.05, 0.03), (0.2, -0.1), (-0.12, 0.08)]


@pytest.fixture(name="solver", scope="module")
def make_solver():
    return al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0
    )


@pytest.fixture(name="concrete", scope="module")
def make_concrete(solver):
    tracer = isothermal_shear_tracer()
    return [
        solver.solve_result(tracer=tracer, source_plane_coordinate=s) for s in SOURCES
    ]


def _images(result):
    return np.asarray(result.positions)[np.asarray(result.image_mask)]


# ------------------------------------------------------------------ construction
def test__for_grid_box_is_pixel_centres_plus_half_a_pixel():
    grid = al.Grid2D.uniform(
        shape_native=(20, 30), pixel_scales=(0.1, 0.2), origin=(0.5, -1.0)
    )

    solver = al.CertifiedPointSolver.for_grid(grid=grid)

    values = np.asarray(grid.array)
    assert solver.y_min == pytest.approx(values[:, 0].min() - 0.05, abs=1e-12)
    assert solver.y_max == pytest.approx(values[:, 0].max() + 0.05, abs=1e-12)
    assert solver.x_min == pytest.approx(values[:, 1].min() - 0.1, abs=1e-12)
    assert solver.x_max == pytest.approx(values[:, 1].max() + 0.1, abs=1e-12)
    assert solver.box_centre == pytest.approx((0.5, -1.0), abs=1e-12)
    assert solver.box_half == pytest.approx((1.0, 3.0), abs=1e-12)


def test__for_limits_and_scale():
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-2.0,
        y_max=4.0,
        x_min=-1.0,
        x_max=1.0,
        scale=0.5,
        stop_scale=0.02,
        magnification_threshold=0.3,
        slot_rule="R7B",
        repair=False,
        refine_levels=5,
    )

    assert solver.refine_levels == 5
    assert (solver.y_min, solver.y_max, solver.x_min, solver.x_max) == (
        -2.0,
        4.0,
        -1.0,
        1.0,
    )
    assert solver.box_centre == (1.0, 0.0) and solver.box_half == (3.0, 1.0)
    assert solver.start_scale == 0.5
    assert (
        solver.stop_scale,
        solver.magnification_threshold,
        solver.slot_rule,
        solver.repair,
    ) == (
        0.02,
        0.3,
        "R7B",
        False,
    )


def test__small_datasets_env_does_not_shrink_the_lattice(monkeypatch, concrete):
    from autolens.point.solver.certified import lattice as L

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    L.lattice.cache_clear()
    try:
        # a 12" box at the 0.4" galaxy scale needs a 32 x 32 step-0 grid; the env var would cap it at 16 x 16 of
        # 0.6" (9.6"), leaving the box uncovered. `lattice` raises unless its triangles cover the box.
        L.lattice((0.0, 0.0), (6.0, 6.0), 0.4)

        solver = al.CertifiedPointSolver.for_limits_and_scale(
            y_min=-6.0, y_max=6.0, x_min=-6.0, x_max=6.0, refine_levels=0
        )
        result = solver.solve_result(
            tracer=isothermal_shear_tracer(), source_plane_coordinate=SOURCES[0]
        )
    finally:
        L.lattice.cache_clear()

    assert not bool(result.flag)
    expected = _images(concrete[0])
    pairs, unmatched_expected, unmatched_returned = match_one_to_one(
        expected, _images(result), tol=1e-8
    )
    assert len(pairs) == len(expected) > 0
    assert unmatched_expected == [] and unmatched_returned == []


def test__invalid_construction_raises():
    with pytest.raises(ValueError):
        al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0, slot_rule="R8")
    with pytest.raises(ValueError):
        al.CertifiedPointSolver(1.0, -1.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0, refine_levels=-1)


@pytest.mark.parametrize(
    "longest, expected", [(7.0, 0.4), (20.0, 0.4), (20.000001, 2.0), (100.0, 2.0)]
)
def test__scale_none_rule_switches_above_20_arcsec(longest, expected):
    solver = al.CertifiedPointSolver(-0.5 * longest, 0.5 * longest, -1.0, 1.0)

    assert solver.scale is None
    assert solver.start_scale == expected


def test__fallback_settings():
    solver = al.CertifiedPointSolver(
        -3.0, 4.0, -2.0, 5.0, scale=0.3, stop_scale=0.008, magnification_threshold=0.2
    )

    fb = solver.fallback()

    assert (fb.y_min, fb.y_max, fb.x_min, fb.x_max) == (-3.0, 4.0, -2.0, 5.0)
    assert fb.scale == 0.3 and fb.magnification_threshold == 0.2
    assert fb.stop_scale == pytest.approx(0.002)
    assert fb.slot_rule == "R7B" and fb.repair is False
    assert al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0).fallback().scale is None


@pytest.mark.parametrize("refine_levels", [0, 7, 16])
def test__refine_levels_reaches_every_copy_of_the_solver(refine_levels):
    solver = al.CertifiedPointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(10, 10), pixel_scales=0.1),
        refine_levels=refine_levels,
    )
    children, aux = solver.tree_flatten()

    assert solver.refine_levels == refine_levels
    assert solver.fallback().refine_levels == refine_levels
    unflattened = al.CertifiedPointSolver.tree_unflatten(aux, children)
    assert unflattened.refine_levels == refine_levels
    assert pickle.loads(pickle.dumps(solver)).refine_levels == refine_levels


def test__refine_levels_is_on_by_default_and_part_of_the_cache_key():
    solver = al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0)
    key, fallback = solver._cache_key(None), solver.fallback()

    assert solver.refine_levels == 16
    solver.refine_levels = 0

    assert solver._cache_key(None) != key
    assert solver.fallback() is not fallback and solver.fallback().refine_levels == 0


def test__a_pickle_from_before_the_refinement_loads_without_it():
    state = al.CertifiedPointSolver(-1.0, 1.0, -1.0, 1.0).__getstate__()
    del state["refine_levels"]
    solver = al.CertifiedPointSolver.__new__(al.CertifiedPointSolver)

    solver.__setstate__(state)

    assert solver.refine_levels == 0 and solver.fallback().refine_levels == 0


# ------------------------------------------------------------------ pytrees
def test__solver_tree_flatten_unflatten_round_trip():
    """The flatten / unflatten methods (settings as aux data). The solver is not registered with jax.tree_util here,
    as PointSolver is not: a fit carries the solver as aux data."""
    solver = al.CertifiedPointSolver(-3.0, 4.0, -2.0, 5.0, scale=0.3, slot_rule="R7B")

    children, aux = solver.tree_flatten()
    again = al.CertifiedPointSolver.tree_unflatten(aux, children)

    assert children == ()
    assert again.tree_flatten() == (children, aux)


def test__result_pytree_round_trip(concrete):
    result = concrete[0]

    leaves, treedef = jax.tree_util.tree_flatten(result)
    again = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(again, CertifiedSolveResult)
    assert again.refusal_reasons == result.refusal_reasons
    for name in (
        "positions",
        "magnifications",
        "image_mask",
        "certified",
        "flag",
        "slots",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(again, name)), np.asarray(getattr(result, name))
        )
    assert all(not isinstance(leaf, tuple) for leaf in leaves)


# ------------------------------------------------------------------ solving
def test__solve_matches_point_solver(solver):
    tracer = isothermal_shear_tracer()
    grid = al.Grid2D.uniform(shape_native=(60, 60), pixel_scales=0.1)
    point_solver = al.PointSolver.for_grid(
        grid=grid, pixel_scale_precision=1e-7, magnification_threshold=0.1
    )

    for source in SOURCES:
        certified = np.asarray(
            solver.solve(tracer=tracer, source_plane_coordinate=source)
        )
        reference = np.asarray(
            point_solver.solve(tracer=tracer, source_plane_coordinate=source)
        )
        reference = reference[np.all(np.isfinite(reference), 1)]

        pairs, missing, extra = match_one_to_one(reference, certified, 1e-6)
        assert missing == [] and extra == [], (source, reference, certified)
        assert len(pairs) >= 2


def test__concrete_results_are_unflagged_and_certified(concrete):
    for result in concrete:
        mask = np.asarray(result.image_mask)
        assert not bool(result.flag) and result.causes() == ()
        assert np.all(np.asarray(result.certified)[mask])
        assert np.all(np.isinf(np.asarray(result.positions)[~mask]))
        assert np.all(np.isnan(np.asarray(result.magnifications)[~mask]))


def test__solve_xp_jnp_returns_the_padded_static_shape(solver, concrete):
    padded = solver.solve(
        tracer=isothermal_shear_tracer(), source_plane_coordinate=SOURCES[0], xp=jnp
    )

    np.testing.assert_array_equal(np.asarray(padded), np.asarray(concrete[0].positions))


@pytest.fixture(name="traced", scope="module")
def make_traced(solver):
    """jit over the Einstein radius and vmap over the sources (the tracer is built inside the trace)."""

    def one(einstein_radius, beta):
        result = solver.solve_result(
            tracer=isothermal_shear_tracer(einstein_radius),
            source_plane_coordinate=(beta[0], beta[1]),
        )
        return result.positions, result.flag, result.image_mask

    return jax.jit(jax.vmap(one, in_axes=(None, 0)))


def test__jit_and_vmap_over_sources_match_the_concrete_results(traced, concrete):
    positions, flags, masks = traced(1.6, jnp.asarray(SOURCES))

    assert positions.shape == (len(SOURCES),) + concrete[0].positions.shape
    for k, result in enumerate(concrete):
        assert not bool(flags[k])
        np.testing.assert_array_equal(
            np.asarray(masks[k]), np.asarray(result.image_mask)
        )
        P = np.asarray(positions[k])
        assert np.all(np.isinf(P[~np.asarray(masks[k])]))
        np.testing.assert_allclose(
            P[np.asarray(masks[k])], _images(result), rtol=0, atol=1e-10
        )


def test__first_use_inside_a_trace_does_not_leak_tracers(solver):
    """Regression: the bound tables built lazily inside an outer jit used to cache tracers for later solves."""
    S._TABLE_OBJECTS.clear()
    fresh = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )

    flag = jax.jit(
        lambda b: fresh.solve_result(
            tracer=isothermal_shear_tracer(b), source_plane_coordinate=SOURCES[0]
        ).flag
    )(1.6)
    result = fresh.solve_result(
        tracer=isothermal_shear_tracer(), source_plane_coordinate=SOURCES[0]
    )

    assert not bool(flag) and not bool(result.flag)


def test__image_position_gradient_matches_central_finite_difference(solver, concrete):
    source = SOURCES[0]
    k_image = 0
    x0 = _images(concrete[0])[k_image]

    def position(einstein_radius):
        result = solver.solve_result(
            tracer=isothermal_shear_tracer(einstein_radius),
            source_plane_coordinate=source,
        )
        d = jnp.sum((jax.lax.stop_gradient(result.positions) - x0) ** 2, axis=1)
        d = jnp.where(result.image_mask, d, jnp.inf)
        return result.positions[jnp.argmin(d)]

    grad = np.asarray(jax.jit(jax.jacfwd(position))(1.6))

    h = 1e-5

    def nearest(einstein_radius):
        r = solver.solve_result(
            tracer=isothermal_shear_tracer(einstein_radius),
            source_plane_coordinate=source,
        )
        P = _images(r)
        return P[np.argmin(np.hypot(*(P - x0).T))]

    fd = (nearest(1.6 + h) - nearest(1.6 - h)) / (2 * h)

    assert np.all(np.isfinite(grad))
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-7)


def test__flagged_concrete_solve_logs_its_causes(monkeypatch, caplog):
    tiny = dict(K=2, K_newton=2, cut_C=2, cut_Cr=2, faint_C=2)
    monkeypatch.setitem(SE.SLOT_RULES, "R7", lambda scale, n_edpie: tiny)
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )

    with caplog.at_level(logging.WARNING, logger=S.__name__):
        solver.solve(
            tracer=isothermal_shear_tracer(), source_plane_coordinate=SOURCES[0]
        )

    result = solver.solve_result(
        tracer=isothermal_shear_tracer(), source_plane_coordinate=SOURCES[0]
    )
    assert bool(result.flag) and bool(result.search_overflow)
    assert any("search overflow" in c for c in result.causes())
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "flagged" in m and "search overflow" in m and "fallback" in m for m in messages
    )


def test__traced_solve_fails_closed_when_flagged(monkeypatch):
    """The unflagged traced solve is checked in test_refusal.py (a valid model under the same compiled call)."""
    tiny = dict(K=2, K_newton=2, cut_C=2, cut_Cr=2, faint_C=2)
    monkeypatch.setitem(SE.SLOT_RULES, "R7", lambda scale, n_edpie: tiny)
    small = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0, refine_levels=0
    )

    def both(b):
        tracer = isothermal_shear_tracer(b)
        result = small.solve_result(tracer=tracer, source_plane_coordinate=SOURCES[0])
        positions = small.solve(tracer=tracer, source_plane_coordinate=SOURCES[0]).array
        return result.flag, result.image_mask, positions

    flag, mask, positions = jax.jit(both)(1.6)

    assert bool(flag) and np.asarray(mask).any()  # the flagged solve has images...
    assert positions.size and np.all(
        np.isnan(np.asarray(positions))
    )  # ...the traced solve does not hand out


def test__changing_a_setting_after_a_solve_is_used_by_the_next_solve(solver, concrete):
    tracer = isothermal_shear_tracer()
    first = concrete[0]  # solved by this (module) solver at the default threshold
    mu = np.abs(np.asarray(first.magnifications)[np.asarray(first.image_mask)])
    threshold = float(np.mean(np.sort(mu)[:2]))  # between the two faintest images
    n_plans = len(solver._plans)

    original = solver.magnification_threshold
    solver.magnification_threshold = threshold
    try:
        second = solver.solve_result(tracer=tracer, source_plane_coordinate=SOURCES[0])
        assert len(solver._plans) == n_plans + 1
    finally:
        solver.magnification_threshold = original
    mu2 = np.abs(np.asarray(second.magnifications)[np.asarray(second.image_mask)])

    assert len(mu2) == len(mu) - 1 and np.all(mu2 > threshold)
