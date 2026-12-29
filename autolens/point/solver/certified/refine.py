"""
The local refinement of the certified point solver (JAX, static shapes).

This module imports ``jax`` at module level. It is only ever imported from inside ``CertifiedPointSolver``
methods, never at ``import autolens``.

The finish leaves a final cell unresolved when it is too large for the ball test, typically next to a compact
zero-core or small-core profile or to a critical curve. Only those cells are split further; the rest of the field is
not searched again.

Pool     The unresolved cells of every source of the batch share C static slots (``pool_size``).
Level    Every live cell is split into the 4 children of a search level. A child is settled by the solver's own
         proofs at its own side: the keep rule excludes it (``search.keep_cells``), or the finish passes the ball
         test (it holds one certified root or none), proves it faint, or finds it outside the field box. Children
         not settled are the live cells of the next level. ``lax.while_loop`` stops when no cell is live or after
         ``refine_levels`` levels.
Images   A certified root with |mu| > mu_threshold inside the field box is an image, unless one of the source's rows
         already holds it (within 1e-6", the finish's de-duplication): that row is then marked certified.
Flag     The children of a cell cover it, so once no cell of a source is live, every one of its unresolved cells is
         proven to hold only the certified roots returned, and the source's n_unresolved becomes 0. A source keeps
         n_unresolved > 0 if any of ITS cells found no slot, if its images overflow its rows, or if a cell is still
         live after the last level. Another source's overflow does not change it.
Rows     In a source the refinement clears, the certified rows are all the images of the exact model above the
         threshold. An uncertified Newton point of the finish that no certified root confirms is therefore not one of
         them (it lies in a cell proven to hold no root, another root, or only faint points) and its row is emptied.
Implicit The loop runs on stop-gradiented quantities only, so it can be differentiated in reverse mode. The images then
         take the finish's implicit-function step on the live parameters, source position and distance ratio.

A source that is not flagged, or is flagged for another reason (refused, search or Newton overflow), is not refined:
its outputs are unchanged, with ``IMAGE_ROWS`` empty rows appended.
"""

import jax
import jax.numpy as jnp
from jax import lax

from .finish import DEDUP, finish
from .kernels import deflections
from .search import (
    children_of,
    chunk_size,
    core_setup,
    keep_cells,
    pooled,
    select_top,
    singular_setup,
)

CELLS_MIN = 64  # pool slots of a batch of up to 8 sources
CELLS_PER_SOURCE = 8  # pool slots per source above that
IMAGE_ROWS = 8  # extra image rows per source


def pool_size(n_sources):
    """
    The number C of cells the sources of a batch share. Over wide draws of three cluster models no certified solve
    needed more than 60 slots, and the 88 sources of a MACS J0416 model needed at most 573 together (median 145). A
    pool that is too small raises a flag; it cannot lose an image silently.
    """
    return max(CELLS_MIN, CELLS_PER_SOURCE * n_sources)


def _count(mask, src, n_sources):
    """(S,) the number of entries of mask (N,) that belong to each source."""
    return jnp.zeros(n_sources, jnp.int32).at[src].add(mask.astype(jnp.int32))


def _pool(cells, src, failed, n_sources, C):
    """
    Compact the masked cells (N,) into C slots: (indices, valid, failed). Whole sources are placed, those with the
    fewest cells first; a source with a cell left out is failed, and its other cells are released.
    """
    n = _count(cells, src, n_sources)
    ind, valid, _, _ = select_top(cells, (n[src] * n_sources + src).astype(float), C)
    failed = failed | (_count(valid, src[ind], n_sources) < n)
    return ind, valid & ~failed[src[ind]], failed


def _close(a, b):
    """Whether points a (..., 2) and b (..., 2) are one root (the finish's de-duplication distance)."""
    return jnp.sqrt(((a - b) ** 2).sum(-1)) < DEDUP


def refine(plan, params_live, params, bounds, lammin, betas, ratios, out, refused):
    """
    Refine the unresolved cells of one model's solved batch. params: stop-gradiented; params_live, betas (S, 2) and
    ratios (S,): live; out: the output dict of ``search`` (leading axis S); refused: scalar bool. Returns the output
    dict with the images, ``n_unresolved`` and the refinement's diagnostics updated.
    """
    S, M = out["image_valid"].shape
    C, R = pool_size(S), IMAGE_ROWS
    out0 = lax.stop_gradient(out)
    beta0, ratio0 = lax.stop_gradient(betas), lax.stop_gradient(ratios)
    dfp0 = jax.vmap(lambda r: bounds.delta_fp(params, plan.half, r, plan.n_profiles))(
        ratio0
    )
    sing, core = singular_setup(params, bounds), core_setup(params)
    o5 = jnp.asarray(plan.box_centre, dtype=jnp.float64)
    h5 = jnp.asarray(plan.box_half, dtype=jnp.float64)

    def keep_one(V, k, side):
        return keep_cells(
            plan,
            params,
            bounds,
            sing,
            core,
            V[None],
            side,
            beta0[k],
            ratio0[k],
            dfp0[k],
        )[0]

    def finish_one(V, valid, k, side):
        f = finish(
            plan,
            params,
            params,
            bounds,
            lammin,
            beta0[k],
            ratio0[k],
            V[None],
            valid[None],
            dfp0[k],
            side=side,
        )
        certified = f["image_certified"][0]
        return f["unresolved_mask"][0], certified, f["newton_x"][0], f["mu_all"][0]

    def live_only(fn, mask, V, k):
        """fn(cell, source) on the cells where mask is set; zeros (False) elsewhere."""
        res = pooled(
            lambda c, _: jax.vmap(fn)(*c),
            mask[None],
            (V[None], k[None]),
            beta0[:1],
            chunk_size(S),
        )
        return jax.tree_util.tree_map(lambda a: a[0], res)

    todo = (out0["n_unresolved"] > 0) & ~out0["overflow"] & ~refused
    rows = jnp.where(
        out0["image_valid"][..., None], out0["images"], jnp.inf
    )  # (S, M, 2)
    # a row whose point another final cell of the search certified is the same root
    ball = (out0["ball_ok_mask"] & out0["near_mask"])[:, None]
    same_root = _close(rows[:, :, None], out0["newton_x"][:, None])
    confirmed = out0["image_certified"] | jnp.any(ball & same_root, axis=-1)

    cells = (out0["unresolved_mask"] & todo[:, None]).reshape(-1)
    src = jnp.repeat(jnp.arange(S), out0["unresolved_mask"].shape[1])
    ind, live, failed = _pool(cells, src, ~todo, S, C)
    carry = {
        "level": jnp.int32(0),
        "V": out0["newton_V"].reshape(-1, 3, 2)[ind],
        "src": src[ind],
        "live": live,
        "failed": failed,
        "confirmed": confirmed,
        "x": jnp.full((S, R, 2), jnp.inf),
        "mu": jnp.full((S, R), jnp.nan),
        "n": jnp.zeros(S, jnp.int32),
        "levels": jnp.zeros(S, jnp.int32),
    }

    def level(c):
        side = plan.sides[-1] / 2.0 ** (c["level"] + 1).astype(jnp.float64)
        levels = jnp.where(
            _count(c["live"], c["src"], S) > 0, c["level"] + 1, c["levels"]
        )
        V, k = children_of(c["V"]), jnp.tile(c["src"], 4)
        kept = live_only(
            lambda V, k: keep_one(V, k, side), jnp.tile(c["live"], 4), V, k
        )
        ind, valid, failed = _pool(kept, k, c["failed"], S, C)
        V, k = V[ind], k[ind]
        unresolved, certified, x, mu = live_only(
            lambda V, k: finish_one(V, jnp.asarray(True), k, side), valid, V, k
        )
        # the certified images: those on an existing row confirm it, the others take the source's next free rows
        on_row = certified[:, None] & _close(x[:, None], rows[k])
        earlier = jnp.tril(jnp.ones((C, C), bool), -1) & (k[:, None] == k[None])
        new = (
            certified
            & ~jnp.any(on_row, axis=1)
            & ~jnp.any(_close(x[:, None], c["x"][k]), axis=1)
        )
        new = new & ~jnp.any(new[None] & earlier & _close(x[:, None], x[None]), axis=1)
        row = c["n"][k] + (new[None] & earlier).sum(1)
        failed = failed | (_count(new & (row >= R), k, S) > 0)
        row = jnp.where(new, row, R)  # R: dropped
        return {
            "level": c["level"] + 1,
            "V": V,
            "src": k,
            "live": valid & unresolved & ~failed[k],
            "failed": failed,
            "confirmed": c["confirmed"].at[k].max(on_row),
            "x": c["x"].at[k, row].set(x, mode="drop"),
            "mu": c["mu"].at[k, row].set(mu, mode="drop"),
            "n": jnp.minimum(c["n"] + _count(new, k, S), R),
            "levels": levels,
        }

    end = lax.while_loop(
        lambda c: (c["level"] < plan.refine_levels) & jnp.any(c["live"]), level, carry
    )

    failed = end["failed"] & todo
    n_left = _count(end["live"], end["src"], S)
    n_unresolved = jnp.where(todo & ~failed, n_left, out0["n_unresolved"])
    cleared = todo & (n_unresolved == 0)
    row_valid = jnp.where(
        cleared[:, None], out["image_valid"] & end["confirmed"], out["image_valid"]
    )
    new_valid = jnp.arange(R)[None] < end["n"][:, None]

    # implicit-function step (as the finish): value = one more Newton step, derivative = -J^-1 dF/dp
    xs = jnp.where(new_valid[..., None], end["x"], o5 + h5)

    def step(x, beta, ratio, valid):
        F = lambda z, p, b, r: z - r * deflections(p, z[None])[0] - b
        J = jax.jacfwd(F)(x, params, lax.stop_gradient(beta), lax.stop_gradient(ratio))
        J = jnp.where(valid, J, jnp.eye(2))
        x = x - jnp.linalg.solve(J, F(x, params_live, beta, ratio))
        return jnp.where(valid, x, jnp.nan)

    x_new = jax.vmap(jax.vmap(step, (0, None, None, 0)))(xs, betas, ratios, new_valid)

    return out | {
        "images": jnp.concatenate([out["images"], x_new], axis=1),
        "image_valid": jnp.concatenate([row_valid, new_valid], axis=1),
        "image_certified": jnp.concatenate(
            [
                jnp.where(
                    todo[:, None], row_valid & end["confirmed"], out["image_certified"]
                ),
                new_valid,
            ],
            axis=1,
        ),
        "mu": jnp.concatenate([out["mu"], end["mu"]], axis=1),
        "n_unresolved": n_unresolved.astype(out["n_unresolved"].dtype),
        "n_refined": jnp.where(todo, out0["n_unresolved"], 0),
        "refine_levels": end["levels"],
        "refine_overflow": failed,
    }
