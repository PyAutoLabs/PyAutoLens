"""
The step-0 lattice's coverage check: `in_any_triangle` tests each point only against the triangles whose y range
contains it, and must report what testing it against every triangle (`_in_any_triangle_all`) reports.
"""

import numpy as np
import pytest

from autolens.point.solver.certified import lattice as L


def _in_any_triangle_all(V, P, n_block=250):
    """
    The reference: every point against every triangle, with the same orientation tests. The blocks of triangles and
    points are small enough to stay in the processor's cache, and a point is left out once a triangle holds it.
    """
    V = np.asarray(V, float)
    out = np.zeros(len(P), bool)

    def cr(u, v, p):
        return (v[None, :, 0] - u[None, :, 0]) * (p[:, None, 1] - u[None, :, 1]) - (
            v[None, :, 1] - u[None, :, 1]
        ) * (p[:, None, 0] - u[None, :, 0])

    for j in range(0, len(V), n_block):
        a, b, c = np.moveaxis(V[j : j + n_block], 1, 0)
        remaining = np.flatnonzero(~out)
        for i in range(0, len(remaining), n_block):
            index = remaining[i : i + n_block]
            p = P[index]
            s1, s2, s3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
            out[index] = (
                ((s1 >= 0) & (s2 >= 0) & (s3 >= 0))
                | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
            ).any(1)
    return out


# centre, half sides (y, x), start scale
BOXES = [
    ((0.0, 0.0), (6.0, 6.0), 0.4),
    ((0.0, 0.0), (10.0, 10.0), 1.0),
    ((0.0, 0.0), (4.0, 9.0), 0.4),
    ((0.0, 0.0), (9.5, 3.2), 1.0),
    ((1.37, -2.91), (5.0, 5.0), 0.4),
    ((-13.3, 7.77), (6.0, 11.0), 1.0),
    ((0.1, 0.2), (2.0, 1.5), 0.17),
]

# The solver fields of the Pandora and MACS J0416 cluster likelihoods, at the solver's cluster start scale.
CLUSTER_BOXES = [
    ((0.0, 0.0), (60.0, 60.0), 2.0),
    ((-19.5, 5.5), (68.0, 68.0), 2.0),
]


@pytest.fixture(autouse=True)
def clear_lattice_cache():
    L.lattice.cache_clear()
    yield
    L.lattice.cache_clear()


@pytest.mark.parametrize("centre, half, scale", BOXES)
def test__in_any_triangle__identical_to_testing_every_triangle(centre, half, scale):
    verts, _, V, _, _ = L.lattice(centre, half, scale)

    # Points in and beyond the lattice, its vertices and its edge midpoints (on the closed boundaries).
    rng = np.random.default_rng(0)
    extent = np.array(half) + 3.0 * scale
    P = np.concatenate(
        [
            np.array(centre) + rng.uniform(-1.0, 1.0, (3000, 2)) * extent,
            verts,
            0.5 * (V[:, 0] + V[:, 1]),
        ]
    )

    pruned = L.in_any_triangle(V, P)

    assert pruned.any() and not pruned.all()
    np.testing.assert_array_equal(pruned, _in_any_triangle_all(V, P))


def test__in_any_triangle__irregular_triangles_and_empty_inputs():
    rng = np.random.default_rng(1)
    V = rng.uniform(-3.0, 3.0, (40, 1, 2)) + rng.uniform(-0.8, 0.8, (40, 3, 2))
    P = rng.uniform(-4.0, 4.0, (2500, 2))

    pruned = L.in_any_triangle(V, P)

    assert pruned.any() and not pruned.all()
    np.testing.assert_array_equal(pruned, _in_any_triangle_all(V, P))
    assert not L.in_any_triangle(np.zeros((0, 3, 2)), P).any()
    assert L.in_any_triangle(V, np.zeros((0, 2))).shape == (0,)


@pytest.mark.parametrize("centre, half, scale", BOXES + CLUSTER_BOXES)
def test__lattice__identical_arrays(centre, half, scale, monkeypatch):
    pruned = L.lattice(centre, half, scale)

    # The sample points `assert_covers` uses, on this lattice, through both tests.
    compared = []

    def reference(V, P):
        covered = _in_any_triangle_all(V, P)
        compared.append(np.array_equal(covered, in_any_triangle(V, P)))
        return covered

    in_any_triangle = L.in_any_triangle
    monkeypatch.setattr(L, "in_any_triangle", reference)
    L.lattice.cache_clear()
    full = L.lattice(centre, half, scale)

    assert compared and all(compared)
    for array_pruned, array_full in zip(pruned[:3], full[:3]):
        np.testing.assert_array_equal(array_pruned, array_full)
    assert pruned[3:] == full[3:]


@pytest.mark.parametrize("centre, half, scale", BOXES)
def test__assert_covers__removed_triangle_is_uncovered(centre, half, scale):
    _, _, V, _, n_points = L.lattice(centre, half, scale)

    assert L.assert_covers(V, centre, half) == n_points

    # The triangle around the box's centre, and one on its upper edge.
    for point in (np.array(centre), np.array(centre) + [half[0], 0.123 * half[1]]):
        nearest = np.argmin(np.sum((V.mean(axis=1) - point) ** 2, axis=1))
        with pytest.raises(AssertionError, match="does not cover the field box"):
            L.assert_covers(np.delete(V, nearest, axis=0), centre, half)


def test__groups_hold_every_triangle_within_their_spread():
    V, side = L.lattice((-19.5, 5.5), (30.0, 40.0), 2.0)[2:4]

    centres, group_of, spread = L.groups(V, 2.0 * side)

    assert group_of.shape == (len(V),)
    assert np.array_equal(np.unique(group_of), np.arange(len(centres)))
    assert len(centres) < len(V) / 5
    distance = np.hypot(*(V.mean(1) - centres[group_of]).T)
    assert distance.max() <= spread < 2.0 * side
