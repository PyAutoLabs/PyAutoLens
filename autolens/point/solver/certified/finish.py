"""
The finish of the certified point solver (JAX, static shapes).

This module imports ``jax`` at module level. It is only ever imported from inside ``CertifiedPointSolver``
methods, never at ``import autolens``.

Newton   A fixed-iteration damped Newton (``lax.fori_loop``, Jacobian by ``jax.jacfwd``, step length clipped to
         2 max(stop_scale, 1e-4)) from each selected final cell's centroid, on stop-gradiented parameters.
         Converged when |F| < 1e-8" and the Newton correction at the final point is < 1e-7".
Ball     Krawczyk / Newton-Kantorovich test on the ball B(x, rho) holding the cell: kappa = ||J^-1|| K_B rho < 1
         and ||J^-1|| (|F(x)| + noise) + kappa rho <= rho  =>  exactly one root of the exact model in the ball, so
         the cell holds that root or none ("certified"). A selected cell that fails it is unresolved unless it is
         proven faint (every point |mu| < mu_faint, zero-core and cored classes).
Screen   An uncertified converged Newton point on a zero-core or NFW centre (within 1e-12 relative) is never
         returned and its cell counts as unresolved: the implemented map has a root there (alpha_p(c_p) = 0, or
         the NFW cusp), the exact map does not, or its magnification there is not reliable.
Box      Images are returned only inside the field box; unresolved cells entirely outside it do not count.
Dedup    Converged roots closer than 1e-6" are one root (the first kept); |mu| > mu_threshold last.
Implicit The returned position is x* - J(x*)^-1 F(x*; params) with x* and J stop-gradiented: one more Newton step
         in value, the implicit-function derivative -J^-1 dF/dp in gradient.
Repair   (optional) In up to U uncertified, non-faint final cells within 2 sides of a zero-core centre, extra
         Newton searches in (log rho, phi) about the centre; converged points not on a zero-core or NFW centre
         and not duplicates are returned as extra, UNCERTIFIED images. Nothing else changes.
"""

import math

import jax
import jax.numpy as jnp
from jax import lax

from . import bounds as B
from .kernels import deflections
from .search import (
    core_setup,
    faint_cells,
    faint_core_cells,
    pooled,
    select_top,
    singular_setup,
)

NOISE_CAP = B.NOISE_CAP
DEDUP = B.DEDUP
RES_TOL = B.RES_TOL
STEP_TOL = B.STEP_TOL


def _nfw_centres(params):
    """(n, 2) centres of the spherical and elliptical NFWs (empty if none)."""
    cs = [params["nfw"]["c"]]
    if params.get("nfwe") is not None:
        cs.append(params["nfwe"]["c"])
    return jnp.concatenate(cs)


def _zero_core_centres(params):
    """Centres of the SIS, SIE and dPIE entries, cored dPIEs with an infinite placeholder."""
    zc = [params["sis"]["c"], params["sie"]["c"]]
    if params["dpie"]["b0"].shape[0]:
        zc.append(
            jnp.where(
                (params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf
            )
        )
    return jnp.concatenate(zc)


def cell_tests(plan, params, bounds, V, beta, ratio, dfp, side):
    """
    Newton and the ball test on the cells V (K,3,2) of side ``side``, each with its own source beta (K,2), distance
    ratio (K,) and rounding term dfp (K,). params: stop-gradiented. Returns per cell the Newton point x, the Jacobian J
    there and its determinant, the residual and the step, and whether it converged, stayed near the cell and passed
    the ball test.
    """
    max_step = 2.0 * jnp.maximum(side, 1e-4)
    cent = V.mean(1)

    def newton(x0, beta, ratio):
        def F(x):
            return x - ratio * deflections(params, x[None])[0] - beta

        def jac_and_val(x):
            return jax.jacfwd(lambda z: (lambda v: (v, v))(F(z)), has_aux=True)(x)

        def body(_, x):
            J, r = jac_and_val(x)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            det = jnp.where(det == 0, 1e-300, det)
            dx = -jnp.stack(
                [
                    (J[1, 1] * r[0] - J[0, 1] * r[1]) / det,
                    (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det,
                ]
            )
            L = jnp.sqrt((dx * dx).sum())
            dx = dx * jnp.minimum(1.0, max_step / jnp.maximum(L, 1e-300))
            xn = x + dx
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

        x = lax.fori_loop(0, plan.n_newton, body, x0)
        J, r = jac_and_val(x)
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dets = jnp.where(det == 0, 1e-300, det)
        dx = jnp.stack(
            [
                (J[1, 1] * r[0] - J[0, 1] * r[1]) / dets,
                (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets,
            ]
        )
        res = jnp.sqrt((r * r).sum())
        step = jnp.sqrt((dx * dx).sum())
        return x, J, det, res, step

    x, J, det, res, step = jax.vmap(newton)(cent, beta, ratio)
    conv = (
        jnp.isfinite(res)
        & (res < RES_TOL)
        & (step < STEP_TOL)
        & jnp.isfinite(det)
        & (det != 0)
    )
    near = jnp.sqrt(((x - cent) ** 2).sum(1)) <= 2.0 * side
    # ball test: rho the largest distance from x to the cell's vertices (the cell lies in the ball), A = J(x)^-1,
    # K_B = r sum_p M_up_p(|x - c_p| - rho), kappa = ||A|| K_B rho
    rho = jnp.maximum(jnp.sqrt(((V - x[:, None, :]) ** 2).sum(-1)).max(1), 1e-12)
    a11, a12, a21, a22 = J[:, 1, 1], -J[:, 0, 1], -J[:, 1, 0], J[:, 0, 0]
    dets = jnp.where(det == 0, 1e-300, det)
    A = (
        jnp.stack([jnp.stack([a11, a12], -1), jnp.stack([a21, a22], -1)], -2)
        / dets[:, None, None]
    )
    AtA = jnp.einsum("nki,nkj->nij", A, A)
    tr_, dt_ = (
        AtA[:, 0, 0] + AtA[:, 1, 1],
        AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] * AtA[:, 1, 0],
    )
    normA = jnp.sqrt(0.5 * (tr_ + jnp.sqrt(jnp.maximum(tr_ * tr_ - 4 * dt_, 0.0))))
    KB = ratio * bounds.M_ball(params, x, rho)
    # point noise: delta_fp + r x (number of profiles) x NOISE_CAP, plus the input-coordinate rounding amplified by
    # the Lipschitz constant
    n_pt = dfp + ratio * plan.n_profiles * NOISE_CAP
    n_pt = n_pt + ratio * bounds.input_noise_ball(params, x, rho)
    kappa = normA * KB * rho
    ball_ok = (
        conv
        & jnp.isfinite(kappa)
        & (kappa < 1)
        & (normA * (res + n_pt) + kappa * rho <= rho)
    )
    return dict(
        x=x, J=J, det=det, res=res, step=step, conv=conv, near=near, ball_ok=ball_ok
    )


def faint_test(plan, params, bounds, lammin, V, ratio):
    """(K,) bool: the cells V (K,3,2), each with its own distance ratio (K,), PROVEN faint (|mu| < mu_faint at every
    point) by the zero-core or the cored class."""
    faint = jnp.zeros(V.shape[0], bool)
    if plan.mu_faint > 0:
        sing, core = singular_setup(params, bounds), core_setup(params)
        one = lambda test: jax.vmap(lambda V, r: test(V[None], r)[0])(V, ratio)
        if sing is not None:
            faint = one(
                lambda V, r: faint_cells(params, bounds, sing, V, r, plan.mu_faint)
            )
        if core is not None:

            def cored(V, r):
                g = V.mean(1)
                rho = jnp.sqrt(((V - g[:, None]) ** 2).sum(-1)).max(1)
                return faint_core_cells(
                    params, bounds, core, lammin, g, rho, r, plan.mu_faint
                )

            faint = faint | one(cored)
    return faint


def finish_batch(
    plan, params_live, params, bounds, lammin, betas, ratios, V, valid, dfps
):
    """
    ``finish`` on the K_newton final cells V (S,K,3,2), valid (S,K), of each of the S sources of a search. Newton, the
    ball test and the faint proofs run only on the cells that need them, all sources together (``pooled``).
    """
    beta0, ratio0 = lax.stop_gradient(betas), lax.stop_gradient(ratios)
    sources = dict(beta=beta0, ratio=ratio0, dfp=dfps)
    side = float(plan.sides[-1])
    cells = pooled(
        lambda c, q: cell_tests(
            plan, params, bounds, c, q["beta"], q["ratio"], q["dfp"], side
        ),
        valid,
        V,
        sources,
    )
    faint = pooled(
        lambda c, q: faint_test(plan, params, bounds, lammin, c, q["ratio"]),
        valid & ~cells["ball_ok"],
        V,
        sources,
    )
    return jax.vmap(
        lambda beta, ratio, V, valid, dfp, cells, faint: finish(
            plan,
            params_live,
            params,
            bounds,
            lammin,
            beta,
            ratio,
            V,
            valid,
            dfp,
            cells=cells | dict(faint=faint),
        )
    )(betas, ratios, V, valid, dfps, cells, faint)


def finish(
    plan,
    params_live,
    params,
    bounds,
    lammin,
    beta,
    ratio,
    V,
    valid,
    dfp,
    side=None,
    cells=None,
):
    """
    The finish for one source on the K_newton cells V (K,3,2) with mask valid (K,). params: stop-gradiented;
    params_live: the live parameters (implicit-function step only). side: the side of the cells, which may be traced
    (the local refinement of ``refine``, without the repair); None for the search's final cells. cells: the outputs of
    ``cell_tests`` and, as "faint", of ``faint_test`` where they are already known (``finish_batch``); None to run
    them here on every cell.
    """
    K = V.shape[0]
    s_stop = float(plan.sides[-1]) if side is None else side
    cent = V.mean(1)

    def F(x, p):
        return x - ratio * deflections(p, x[None])[0] - beta

    if cells is None:
        ratio_k = jnp.broadcast_to(lax.stop_gradient(ratio), (K,))
        cells = cell_tests(
            plan,
            params,
            bounds,
            V,
            jnp.broadcast_to(lax.stop_gradient(beta), (K, 2)),
            ratio_k,
            jnp.broadcast_to(dfp, (K,)),
            s_stop,
        )
        cells["faint"] = faint_test(plan, params, bounds, lammin, V, ratio_k)
    x, J, det, res, step, conv, near, ball_ok = (
        cells[k] for k in ("x", "J", "det", "res", "step", "conv", "near", "ball_ok")
    )
    good = valid & conv & near
    unres_raw = valid & ~ball_ok
    # proven-faint cells (every point has |mu| < mu_faint) do not raise the flag
    faint = cells["faint"] & valid
    unres = unres_raw & ~faint
    # x = c_p solves the IMPLEMENTED map (alpha_p(c_p) = 0) but is not a point of the exact map; an NFW centre is
    # the cusp, where the magnification is not reliable: an uncertified Newton point there is never returned and
    # its cell always counts as unresolved (flag)
    zc5 = jnp.concatenate([_zero_core_centres(params), _nfw_centres(params)])
    if zc5.shape[0]:
        fz5 = jnp.all(
            jnp.isfinite(zc5), -1
        )  # cored dPIEs carry an infinite placeholder centre
        zcf5 = jnp.where(fz5[:, None], zc5, 0.0)
        dz5 = jnp.where(
            fz5[None], jnp.sqrt(((x[:, None] - zcf5[None]) ** 2).sum(-1)), jnp.inf
        )
        tol5 = 1e-12 * (1.0 + jnp.abs(zcf5).max(-1))
        at_c = valid & conv & ~ball_ok & jnp.any(dz5 <= tol5[None], axis=1)
    else:
        at_c = jnp.zeros_like(valid)
    good = good & ~at_c
    # the contract is the field box: unresolved cells entirely outside it do not count
    o5 = jnp.asarray(plan.box_centre, dtype=jnp.float64)
    h5 = jnp.asarray(plan.box_half, dtype=jnp.float64)
    lo5, hi5 = V.min(1), V.max(1)
    meets = jnp.all((lo5 <= o5 + h5) & (hi5 >= o5 - h5), axis=1)
    unres = (unres & meets) | at_c
    n_unres = unres.sum()
    # diagnostics only: unresolved cells within max(2 s_stop, 0.1 b) of a zero-core centre
    zc = [params["sis"]["c"], params["sie"]["c"]]
    zb = [params["sis"]["b"], params["sie"]["b"]]
    if params["dpie"]["b0"].shape[0]:
        zc.append(
            jnp.where(
                (params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf
            )
        )
        zb.append(params["dpie"]["b0"])
    zc, zb = jnp.concatenate(zc), jnp.concatenate(zb)
    if zc.shape[0]:
        dz = jnp.sqrt(((cent[:, None] - zc[None]) ** 2).sum(-1))
        sing = jnp.any(dz <= jnp.maximum(2.0 * s_stop, 0.1 * zb)[None], axis=1)
    else:
        sing = jnp.zeros((K,), bool)
    n_unres_sing = (unres & sing).sum()
    # de-duplicate (K x K): keep the first of each cluster
    dxy = jnp.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    earlier = jnp.tril(jnp.ones((K, K), bool), -1)
    dup = jnp.any(good[None, :] & earlier & (dxy < DEDUP), axis=1)
    root = good & ~dup
    mu = 1.0 / jnp.where(det == 0, jnp.inf, det)
    img = root & (jnp.abs(mu) > plan.mu_threshold)
    img = img & jnp.all(jnp.abs(x - o5[None]) <= h5[None], axis=1)
    # implicit-function step: value = one more Newton step, derivative = -J^-1 dF/dp
    xs = lax.stop_gradient(x)
    Js = lax.stop_gradient(J)
    Fx = jax.vmap(lambda z: F(z, params_live))(xs)
    Jsafe = jnp.where(root[:, None, None], Js, jnp.eye(2)[None])
    x_out = xs - jnp.linalg.solve(Jsafe, Fx[..., None])[..., 0]
    x_out = jnp.where(img[:, None], x_out, jnp.nan)
    cert = img & ball_ok
    xdiag = {}
    if plan.repair and side is None:
        ex = repair_polar(
            plan, params_live, params, V, valid, ball_ok, faint, x, root, F, o5, h5
        )
        if ex is not None:
            x_out = jnp.concatenate([x_out, ex["images"]])
            img = jnp.concatenate([img, ex["image_valid"]])
            mu = jnp.concatenate([mu, ex["mu"]])
            root = jnp.concatenate([root, ex["root_valid"]])
            cert = jnp.concatenate([cert, jnp.zeros_like(ex["image_valid"])])
            xdiag = {
                "n_repair_cand": ex["n_cand"],
                "n_repair_images": ex["image_valid"].sum(),
            }
        else:
            xdiag = {"n_repair_cand": jnp.int32(0), "n_repair_images": jnp.int32(0)}
    Kd = det.shape[0]
    return xdiag | {
        "images": x_out,
        "image_valid": img,
        "image_certified": cert,
        "mu": jnp.where(root, mu, jnp.nan),
        "root_valid": root,
        "n_roots": root[:Kd].sum(),
        "parity_sum": jnp.sum(jnp.where(root[:Kd], jnp.sign(det), 0)).astype(jnp.int32),
        "n_unresolved": n_unres,
        "n_unresolved_singular": n_unres_sing,
        "unresolved_mask": unres,
        "n_unresolved_raw": unres_raw.sum(),
        "n_faint": (unres_raw & faint).sum(),
        "faint_mask": unres_raw & faint,
        "newton_residual": jnp.where(valid, res, jnp.nan),
        "newton_V": V,
        "n_ball_ok": (valid & ball_ok).sum(),
        "n_conv_near_not_unique": (valid & conv & near & ~ball_ok).sum(),
        "newton_x": x,
        "newton_valid": valid,
        "conv_mask": valid & conv,
        "near_mask": valid & near,
        "ball_ok_mask": valid & ball_ok,
        "dup_mask": good & dup,
        "newton_step": jnp.where(valid, step, jnp.nan),
        "atc_mask": at_c,
        "mu_all": mu[:Kd],
    }


def repair_slots(plan, has_zero_core_entry):
    """Number of extra image slots the repair adds (static)."""
    if not plan.repair or not has_zero_core_entry:
        return 0
    U, nr, nphi, _ = plan.repair
    return U * nr * nphi


def repair_polar(
    plan, params_live, params, V, valid, ball_ok, faint, x, root, F, o5, h5
):
    """
    Polar Newton repair. Returns the extra outputs (static size U n_rho n_phi) or None when the model has no
    zero-core entry.
    """
    U, nr, nphi, nit = plan.repair
    zc = _zero_core_centres(params)
    if zc.shape[0] == 0:
        return None
    fz = jnp.all(jnp.isfinite(zc), -1)
    zcf = jnp.where(fz[:, None], zc, 1e30)
    nfc = _nfw_centres(params)
    s_stop = float(plan.sides[-1])
    cent = V.mean(1)
    side = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
    dz = jnp.sqrt(((cent[:, None] - zcf[None]) ** 2).sum(-1))  # (K, Z)
    jz = jnp.argmin(dz, axis=1)
    dmin = jnp.min(dz, axis=1)
    cand = valid & ~ball_ok & ~faint & (dmin <= 2.0 * side)
    indu, vu, ncand, _ = select_top(cand, dmin, U)
    cu, su, gu = zcf[jz[indu]], side[indu], cent[indu]  # (U,2), (U,), (U,2)
    lr = jnp.linspace(math.log(1e-4), math.log(2.0), nr)
    ph = jnp.linspace(0.0, 2 * math.pi, nphi, endpoint=False)
    Z0 = jnp.stack(jnp.meshgrid(lr, ph, indexing="ij"), -1).reshape(
        -1, 2
    )  # (M, 2): log(rho / side), phi
    M = Z0.shape[0]
    Zs = jnp.concatenate(
        [
            Z0[None, :, :1] + jnp.log(su)[:, None, None],
            jnp.broadcast_to(Z0[None, :, 1:], (U, M, 1)),
        ],
        -1,
    )

    def Xof(z, c):
        return c + jnp.exp(z[0]) * jnp.stack([jnp.sin(z[1]), jnp.cos(z[1])])

    def one(z0, c):
        G = lambda z: F(Xof(z, c), params)

        def body(_, z):
            J = jax.jacfwd(G)(z)
            r = G(z)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            det = jnp.where(det == 0, 1e-300, det)
            dz_ = -jnp.stack(
                [
                    (J[1, 1] * r[0] - J[0, 1] * r[1]) / det,
                    (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det,
                ]
            )
            L = jnp.sqrt((dz_ * dz_).sum())
            zn = z + dz_ * jnp.minimum(1.0, 1.0 / jnp.maximum(L, 1e-300))
            return jnp.where(jnp.all(jnp.isfinite(zn)), zn, z)

        z = lax.fori_loop(0, nit, body, z0)
        xx = Xof(z, c)
        J = jax.jacfwd(lambda q: F(q, params))(xx)
        r = F(xx, params)
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dets = jnp.where(det == 0, 1e-300, det)
        dx = jnp.stack(
            [
                (J[1, 1] * r[0] - J[0, 1] * r[1]) / dets,
                (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets,
            ]
        )
        res, step = jnp.sqrt((r * r).sum()), jnp.sqrt((dx * dx).sum())
        conv = (
            jnp.isfinite(res)
            & (res < RES_TOL)
            & (step < STEP_TOL)
            & jnp.isfinite(det)
            & (det != 0)
        )
        return xx, J, det, conv

    xe, Je, de, ce = jax.vmap(jax.vmap(one, in_axes=(0, None)))(Zs, cu)  # (U, M, ...)
    xe, Je, de, ce = (
        xe.reshape(-1, 2),
        Je.reshape(-1, 2, 2),
        de.reshape(-1),
        ce.reshape(-1),
    )
    vrep = jnp.repeat(vu, M)
    near = jnp.sqrt(((xe - jnp.repeat(gu, M, axis=0)) ** 2).sum(-1)) <= 2.0 * s_stop
    atz = jnp.any(jnp.sqrt(((xe[:, None] - zcf[None]) ** 2).sum(-1)) <= 1e-8, axis=1)
    if nfc.shape[0]:
        # NFW centres: the finish's relative tolerance
        tol_n = 1e-12 * (1.0 + jnp.abs(nfc).max(-1))
        atz = atz | jnp.any(
            jnp.sqrt(((xe[:, None] - nfc[None]) ** 2).sum(-1)) <= tol_n[None], axis=1
        )
    good = vrep & ce & near & ~atz & jnp.isfinite(de) & (de != 0)
    d_old = jnp.any(
        root[None, :] & (jnp.sqrt(((xe[:, None] - x[None]) ** 2).sum(-1)) < DEDUP),
        axis=1,
    )
    N = xe.shape[0]
    dxy = jnp.sqrt(((xe[:, None] - xe[None]) ** 2).sum(-1))
    d_new = jnp.any(
        good[None, :] & jnp.tril(jnp.ones((N, N), bool), -1) & (dxy < DEDUP), axis=1
    )
    rootE = good & ~d_old & ~d_new
    muE = 1.0 / jnp.where(de == 0, jnp.inf, de)
    imgE = rootE & (jnp.abs(muE) > plan.mu_threshold)
    imgE = imgE & jnp.all(jnp.abs(xe - o5[None]) <= h5[None], axis=1)
    xs, Js = lax.stop_gradient(xe), lax.stop_gradient(Je)
    Fx = jax.vmap(lambda z: F(z, params_live))(xs)
    Jsafe = jnp.where(rootE[:, None, None], Js, jnp.eye(2)[None])
    xo = xs - jnp.linalg.solve(Jsafe, Fx[..., None])[..., 0]
    return {
        "images": jnp.where(imgE[:, None], xo, jnp.nan),
        "image_valid": imgE,
        "mu": muE,
        "root_valid": rootE,
        "n_cand": ncand,
    }
