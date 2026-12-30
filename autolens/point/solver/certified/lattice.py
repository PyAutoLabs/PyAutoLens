"""
The step-0 triangle lattice of the certified point solver (NumPy).

The lattice is the library's own step-0 container (``CoordinateArrayTrianglesNp``, as ``PointSolver`` builds it),
laid over the field box grown by one start scale on every side: the container zig-zags along its y edges
(triangles reach them only at their apexes), and one scale (at least one triangle height) of padding makes the
union of its triangles cover the whole box. ``assert_covers`` checks that on every lattice before it is used.

The padded box is tiled exactly as ``PointSolver.for_grid`` tiles a uniform grid of ``n_y x n_x`` pixels of side
``scale`` centred on the box, ``n = round((size + 2 scale) / scale)`` per axis. Lattices are cached per
(box, scale) for the process, so constructing a solver (and unflattening its pytree) builds nothing.
"""

from functools import lru_cache
from typing import Tuple

import numpy as np


def in_any_triangle(V, P):
    """
    (len(P),) bool: point in some closed triangle of V (N,3,2) (exact orientation tests, no tolerance).

    Each point is tested only against the triangles whose closed y range ``[min y, max y]`` contains it, because a
    closed triangle holds no point outside that range. The orientation tests are those of a test against every
    triangle, so skipping triangles can only ever report "not covered" where the full test reports "covered"
    (when its rounding accepts a point just above or below a triangle), never the reverse. ``assert_covers`` can
    therefore become stricter, but cannot miss a gap the full test finds.
    """
    V = np.asarray(V, float)
    P = np.asarray(P, float)
    out = np.zeros(len(P), bool)

    def cr(u, v, p):
        return (v[None, :, 0] - u[None, :, 0]) * (p[:, None, 1] - u[None, :, 1]) - (
            v[None, :, 1] - u[None, :, 1]
        ) * (p[:, None, 0] - u[None, :, 0])

    # Sorted by y, the points in a triangle's y range are the slice start:stop. The triangles of one lattice row
    # share a slice, so they are tested together.
    order = np.argsort(P[:, 0], kind="stable")
    y_sorted = P[order, 0]
    start = np.searchsorted(y_sorted, V[:, :, 0].min(axis=1), side="left")
    stop = np.searchsorted(y_sorted, V[:, :, 0].max(axis=1), side="right")

    by_slice = np.lexsort((stop, start))
    changes = np.flatnonzero(
        (np.diff(start[by_slice]) != 0) | (np.diff(stop[by_slice]) != 0)
    )

    for row in np.split(by_slice, changes + 1):
        if len(row) == 0:
            continue
        a, b, c = V[row, 0], V[row, 1], V[row, 2]
        for i in range(start[row[0]], stop[row[0]], 1000):
            index = order[i : min(i + 1000, stop[row[0]])]
            p = P[index]
            s1, s2, s3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
            out[index] |= (
                ((s1 >= 0) & (s2 >= 0) & (s3 >= 0))
                | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
            ).any(1)
    return out


def assert_covers(V, centre, half, n_edge=4001, n_inner=4000, seed=0):
    """
    Raise unless the triangles V cover the box ``centre +- half`` (per axis, (y, x)): its corners, ``n_edge`` points
    along each edge, the edges moved inwards by 1e-9 of the half side, and ``n_inner`` random interior points.
    Returns the number of sample points.
    """
    o = np.asarray(centre, float)
    hy, hx = float(half[0]), float(half[1])
    ty = np.linspace(-hy, hy, n_edge)
    tx = np.linspace(-hx, hx, n_edge)
    pts = []
    for f in (1.0, 1 - 1e-9):
        ey, ex = hy * f, hx * f
        for s in (-1.0, 1.0):
            pts.append(np.stack([np.full_like(tx, s * ey), tx], 1))
            pts.append(np.stack([ty, np.full_like(ty, s * ex)], 1))
    rng = np.random.default_rng(seed)
    if hy == hx:
        pts.append(rng.uniform(-hy, hy, (n_inner, 2)))
    else:
        pts.append(rng.uniform([-hy, -hx], [hy, hx], (n_inner, 2)))
    P = o + np.concatenate(pts)
    ok = in_any_triangle(V, P)
    if not ok.all():
        bad = P[~ok]
        raise AssertionError(
            f"step-0 lattice does not cover the field box: {int((~ok).sum())} of {len(P)} sample points "
            f"uncovered, e.g. {bad[:3].tolist()}"
        )
    return int(len(P))


def _library_lattice(n_y: int, n_x: int, scale: float, centre: Tuple[float, float]):
    """The step-0 container ``PointSolver.for_grid`` builds for a uniform ``n_y x n_x`` grid of pixel side
    ``scale`` centred on ``centre``."""
    import autoarray as aa
    from autoarray.structures.triangles.coordinate_array_np import (
        CoordinateArrayTrianglesNp,
    )

    # the lattice's extent is load-bearing: PYAUTO_SMALL_DATASETS must not shrink it (the field box would be uncovered)
    grid = aa.Grid2D.uniform(
        shape_native=(n_y, n_x),
        pixel_scales=scale,
        origin=tuple(centre),
        respect_small_datasets=False,
    )
    values = np.asarray(grid.array)
    return CoordinateArrayTrianglesNp.for_limits_and_scale(
        y_min=values[:, 0].min(),
        y_max=values[:, 0].max(),
        x_min=values[:, 1].min(),
        x_max=values[:, 1].max(),
        scale=grid.pixel_scale,
    )


@lru_cache(maxsize=16)
def lattice(centre: Tuple[float, float], half: Tuple[float, float], scale: float):
    """
    The step-0 lattice for the field box ``centre +- half`` at start scale ``scale``: (vertices (Nv, 2),
    indices (N, 3), triangles (N, 3, 2), side, number of coverage sample points). Grows the lattice by one pixel
    per axis (at most twice) if it does not cover the box, then raises.
    """
    scale = float(scale)
    n_y = int(round((2.0 * float(half[0]) + 2.0 * scale) / scale))
    n_x = int(round((2.0 * float(half[1]) + 2.0 * scale) / scale))
    err = None
    for _ in range(3):
        tris = _library_lattice(n_y, n_x, scale, centre)
        verts = np.asarray(tris.vertices, float)
        idx = np.asarray(tris.indices, np.int64)
        V = np.asarray(tris.triangles, float)
        assert np.allclose(verts[idx], V)
        try:
            n_pts = assert_covers(V, centre, half)
        except AssertionError as exc:
            err = exc
            n_y, n_x = n_y + 1, n_x + 1
            continue
        for arr in (verts, idx, V):
            arr.setflags(write=False)
        return verts, idx, V, float(tris.side_length), n_pts
    raise err


def groups(V, width):
    """
    The lattice triangles V (N,3,2) grouped by the square of side ``width`` that holds their centroid: the centres
    (G,2) of the groups, the group (N,) of each triangle, and the largest distance of a centroid from its group's
    centre (with a rounding allowance).
    """
    g = V.mean(1)
    _, group_of = np.unique(np.floor(g / width), axis=0, return_inverse=True)
    group_of = group_of.reshape(-1)
    centre = np.stack([np.bincount(group_of, g[:, i]) for i in (0, 1)], 1)
    centre /= np.bincount(group_of)[:, None]
    spread = np.hypot(*(g - centre[group_of]).T).max()
    return centre, group_of, float(spread) * (1 + 1e-9) + 1e-12
