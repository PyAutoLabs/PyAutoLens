"""
The JAX `PointSolver` keeps a fixed number of triangles per step and drops the others. The limit is larger at the
first steps, where a source nearly behind the centre of its lens needs it, so that no image is lost there.
"""

import importlib.util

import numpy as np
import pytest

import autolens as al
from autoarray.structures.triangles.array import MAX_CONTAINING_SIZE
from autoarray.structures.triangles.shape import Point
from autolens.point.solver.shape_solver import (
    JAX_KEPT_FIRST_STEPS,
    jax_kept_limit_from,
)

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="requires jax"
)

SOURCE = (0.179, -0.123)


@pytest.fixture(name="tracer")
def make_tracer():
    """A lens of two galaxies which keeps 19, 25, 15 and 13 triangles at its first steps, and has four images."""
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.Isothermal(
                    centre=(-0.006, -0.004),
                    ell_comps=(0.034, -0.012),
                    einstein_radius=1.57,
                ),
                second=al.mp.IsothermalSph(
                    centre=(1.259, -0.394), einstein_radius=0.289
                ),
            ),
            al.Galaxy(redshift=1.0),
        ]
    )


@pytest.fixture(name="solver")
def make_solver():
    return al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.2),
        pixel_scale_precision=0.001,
    )


def test__limit_is_larger_at_the_first_steps_but_never_at_the_last():
    first = list(JAX_KEPT_FIRST_STEPS)
    size = MAX_CONTAINING_SIZE

    assert min(first) > size
    assert [jax_kept_limit_from(i, n_steps=6) for i in range(6)] == first + [size, size]
    # The last step sets the size of the returned positions.
    assert [jax_kept_limit_from(i, n_steps=2) for i in range(2)] == [first[0], size]
    assert jax_kept_limit_from(0, n_steps=1) == size


def test__a_step_of_the_example_keeps_more_than_the_later_limit(solver, tracer):
    kept = [
        len(step.filtered_triangles)
        for step in solver.steps(tracer=tracer, shape=Point(*SOURCE), xp=np)
    ]

    assert max(kept) > MAX_CONTAINING_SIZE
    assert all(
        n <= jax_kept_limit_from(i, n_steps=len(kept)) for i, n in enumerate(kept)
    )


@requires_jax
def test__jax_finds_every_image_numpy_finds(solver, tracer):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    expected = solver.solve(tracer=tracer, source_plane_coordinate=SOURCE).array
    # Compiled in one program, as in a likelihood: outside `jax.jit` every operation is a program of its own.
    padded = jax.jit(
        lambda source: solver.solve(
            tracer=tracer,
            source_plane_coordinate=(source[0], source[1]),
            xp=jnp,
            remove_infinities=False,
        ).array
    )(jnp.array(SOURCE))
    images = np.asarray(padded)[np.isfinite(padded).all(axis=1)]

    assert padded.shape == (MAX_CONTAINING_SIZE, 2)
    assert len(expected) == 4
    np.testing.assert_allclose(
        images[np.argsort(images[:, 0])],
        np.asarray(expected)[np.argsort(np.asarray(expected)[:, 0])],
        atol=1e-9,
    )
