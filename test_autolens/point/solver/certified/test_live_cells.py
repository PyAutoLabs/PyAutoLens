"""
A level of the certified search runs on a few slots first, and on all of them only if a source has more live cells.

``search.FEW`` divides the slots. With 1 the first run already uses all of them, as before the change. With 64 it uses
2 of 128, so that most levels need the second run. Every setting must give the same answer.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autolens as al
from autolens.point.solver.certified import adapters
from autolens.point.solver.certified import search

from test_autolens.point.solver.certified.helpers import (
    load_problem,
    tracer_from_record,
)

DEFAULT = search.FEW

# Rows that hold no cell or no image may differ: nothing reads them.
FOR_VALID_ROWS = {
    "final_V": "final_valid",
    "newton_V": "newton_valid",
    "newton_x": "newton_valid",
    "mu_all": "newton_valid",
}


def _solve(monkeypatch, few, name):
    """The full output of the batched solve of every source of a regression problem."""
    record = load_problem(name)
    tracer = tracer_from_record(record)
    redshifts = [src["redshift"] for src in record["sources"]]
    analysis = adapters.analyse(tracer=tracer, plane_redshift=redshifts[0])
    ratios = [
        float(adapters.distance_ratio(tracer, analysis.redshift_lens, z))
        for z in redshifts
    ]
    monkeypatch.setattr(search, "FEW", few)
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        scale=record["scale"], **record["field"]
    )
    out = solver._solve_batch(
        adapters.params_from(analysis.profiles, analysis.structure),
        analysis.structure,
        jnp.asarray([src["beta"] for src in record["sources"]]),
        jnp.asarray(ratios),
    )
    return {key: np.asarray(value) for key, value in out.items()}


@pytest.mark.parametrize("name", ["galaxy_sie_shear", "viz_cluster_dpie_nfw"])
def test__few_slots_first_gives_the_solve_of_all_slots(monkeypatch, name):
    every = _solve(monkeypatch, 1, name)
    # The first run of 2 slots is too small on some level, that of 32 is not, so both routes are tested.
    assert 2 < every["n_pass_levels"][:, :-1].max() <= 32

    for few in (DEFAULT, 64):
        out = _solve(monkeypatch, few, name)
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
    """Under ``vmap`` a level is run again for the whole batch, and only the sources that need it take the result."""
    monkeypatch.setattr(search, "FEW", 16)
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0
    )
    mass = al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6
    )
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0)]
    )
    analysis = adapters.analyse(tracer)
    params = adapters.params_from(analysis.profiles, analysis.structure)
    betas = jnp.asarray([[[0.02, 0.01]], [[1.2, 0.9]], [[0.1, -0.05]]])
    ratio = jnp.ones(1)
    impl = solver._batch_impl_for(analysis.structure)

    def images(beta):
        out = impl(params, beta, ratio)
        return out["images"], out["image_valid"], out["n_pass_levels"]

    together = jax.jit(jax.vmap(images))(betas)
    needs_all = np.asarray(together[2])[:, 0, :-1].max(axis=-1) > 128 // 16
    assert needs_all.any() and not needs_all.all()

    for i, beta in enumerate(betas):
        alone = jax.jit(images)(beta)
        np.testing.assert_array_equal(together[1][i], alone[1])
        np.testing.assert_array_equal(together[2][i], alone[2])
        np.testing.assert_allclose(together[0][i], alone[0], rtol=1e-12, atol=1e-12)


def test__gradient_is_that_of_all_slots(monkeypatch):
    """The search carries no derivative, so reverse mode never meets its loop. The finish carries all of it."""
    solver = al.CertifiedPointSolver.for_limits_and_scale(
        y_min=-3.0, y_max=3.0, x_min=-3.0, x_max=3.0
    )
    mass = al.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6
    )
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0)]
    )
    analysis = adapters.analyse(tracer)
    params = adapters.params_from(analysis.profiles, analysis.structure)

    def gradient(few):
        monkeypatch.setattr(search, "FEW", few)
        impl = solver._batch_impl_for(analysis.structure)

        def total(beta):
            out = impl(params, beta[None], jnp.ones(1))
            return jnp.where(out["image_valid"][..., None], out["images"], 0.0).sum()

        return np.asarray(jax.jit(jax.grad(total))(jnp.asarray([0.02, 0.01])))

    expected = gradient(1)
    assert np.isfinite(expected).all() and np.abs(expected).max() > 0.1
    for few in (DEFAULT, 64):
        np.testing.assert_allclose(gradient(few), expected, rtol=1e-10)
