"""
The hierarchical search of the certified point solver (JAX, static shapes).

This module imports ``jax`` at module level. It is only ever imported from inside ``CertifiedPointSolver``
methods, never at ``import autolens``.

Level 0  The step-0 lattice over the field (``lattice``). Its vertices are deflected once per model and the
         unscaled bound ``E0 = sum_p (eps_p + noise_p)`` is computed for every lattice triangle once per model; per
         source ``eps_T = r E0 + delta_fp``.
Keep     A triangle is kept if its traced image is non-finite or lies within ``eps_T`` of the source. Two tests
         then discard kept triangles PROVEN to hold no root of the exact model: the singular-centre cut test
         (``cut_exclude``, by the zero-core profile nearest the triangle: SIS, SIE, zero-core dPIE) and the cored
         radial test (``core_cut_exclude``, by the nearest cored dPIE or small-core elliptical dPIE piece). Both run
         on compacted static slots; a cell they do not reach stays kept (sound).
Compact  The kept triangles are compacted into K static slots (``select_top``, smallest dist / eps first). More
         than K kept raises ``search_overflow``: never a silent truncation.
Levels   ``lax.scan`` over identical shapes: every slot is split into 4 children, the 3 edge midpoints per parent
         are deflected, and keep / cut / compact repeat. The scan stops when the side is at most ``stop_scale``.
         Most slots are empty, so a level first runs on K // FEW of them, and on all K only if those are too few.

The proven-faint classes (``faint_cells``, ``faint_core_cells``) prove that every point of a cell has
``|mu| < mu_faint``; the finish uses them so that such a cell does not raise the flag.
"""
import math

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import bounds as B
from .kernels import deflections, deflections_parts, pie_frame, sie_frame

EPS = B.EPS
SQRT3 = B.SQRT3
N_CUT_PHI = 720
CUT_BLOCK = 30  # SIE curve blocks of 30 consecutive samples (24 blocks)

# ============================================================================ slot rules
_SLOTS_128 = dict(K=128, K_newton=32, cut_C=128, cut_Cr=256, faint_C=128)
_SLOTS_256 = dict(K=256, K_newton=64, cut_C=256, cut_Cr=512, faint_C=256)
_SLOTS_512 = dict(K=512, K_newton=64, cut_C=512, cut_Cr=1024, faint_C=512)
E_SMALL = 45  # elliptical dPIEs (halos + members) up to which a cluster gets 128 slots


def slot_rule_p7(scale, n_edpie):
    """
    Default slots: galaxy scale (start scale < 1") -> 128 slots; cluster scale with at most E_SMALL elliptical
    dPIEs -> 128; more -> 256 (Newton 32 / 64, cut slots K / 2K, faint slots K). A wrong slot count raises a flag;
    it cannot lose an image silently.

    Frozen 2026-11-30 on the project's tuning sets with 512 slots above E_SMALL; lowered to 256 on 2026-12-06 by
    the phase 2 campaign (``point_solver_robust`` results/phase2, rule ``R7c256``): on the 40 frozen validation
    sets (6,514 problems) 0 images lost and 0 silent with the fallback, flags 25 -> 41 of the 760 problems where
    the rule gives 256, all absorbed by the fallback; realistic catalogues (SMACS-like, A2744) solve in 0.53-0.68 x
    the CPU wall time (0.75-0.92 x on an A100). The fallback keeps the frozen counts (``slot_rule_p7_fallback``).
    """
    E = int(n_edpie or 0)
    if scale < 1.0 or E <= E_SMALL:
        return dict(_SLOTS_128)
    return dict(_SLOTS_256)


def _slot_rule_p7_frozen(scale, n_edpie):
    """The 2026-11-30 frozen default (512 slots above E_SMALL), the base the fallback doubles."""
    E = int(n_edpie or 0)
    if scale < 1.0 or E <= E_SMALL:
        return dict(_SLOTS_128)
    return dict(_SLOTS_512)


def slot_rule_p7_fallback(scale, n_edpie):
    """
    Fallback of slot_rule_p7 (used with stop_scale / 4): the frozen 2026-11-30 counts doubled (128 -> 256 search
    slots, 512 -> 1024 above E_SMALL elliptical dPIEs), unchanged by the 256-slot default.
    """
    d = _slot_rule_p7_frozen(scale, n_edpie)
    return {k: (2 * v if k != "K_newton" else 64) for k, v in d.items()} | (
        {"cut_C": 512} if d["K"] == 512 else {}
    )


# A level first runs on K // FEW slots, and on all K only if those are too few for a source. Ordinary models have 3 to
# 30 live cells of 128.
FEW = 4

SLOT_RULES = {"R7": slot_rule_p7, "R7B": slot_rule_p7_fallback}


# ============================================================================ geometry
def tri_distance(T, p):
    """Distance from p (2,) to each triangle T (N,3,2); 0 inside (closed)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]

    def seg(u, v):
        uv = v - u
        t = jnp.clip(
            ((p[None] - u) * uv).sum(1) / jnp.maximum((uv * uv).sum(1), 1e-300), 0, 1
        )
        w = p[None] - (u + t[:, None] * uv)
        return jnp.sqrt((w * w).sum(1))

    d = jnp.minimum(jnp.minimum(seg(a, b), seg(b, c)), seg(c, a))
    v0, v1, v2 = c - a, b - a, p[None] - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d02 = (v0 * v2).sum(1)
    d11 = (v1 * v1).sum(1)
    d12 = (v1 * v2).sum(1)
    den = d00 * d11 - d01 * d01
    den = jnp.where(den == 0, 1e-300, den)
    u = (d11 * d02 - d01 * d12) / den
    v = (d00 * d12 - d01 * d02) / den
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    return jnp.where(inside, 0.0, d)


def select_top(keep, score, K):
    """Compact: indices of the K kept entries with the smallest score; valid mask; n_pass; overflow."""
    M = keep.shape[0]
    sc = jnp.where(keep, score, jnp.inf)
    if M < K:
        sc = jnp.concatenate([sc, jnp.full((K - M,), jnp.inf)])
    vals, ind = lax.top_k(-sc, K)
    valid = jnp.isfinite(vals)
    ind = jnp.minimum(ind, M - 1)
    n_pass = keep.sum()
    return ind, valid, n_pass, n_pass > K


def _pts_tri_dist(P, F):
    """P (N,M,2) points, F (N,3,2) triangles -> (N,M) distance (0 inside)."""
    a, b, c = F[:, None, 0], F[:, None, 1], F[:, None, 2]

    def seg(u, v):
        uv = v - u
        t = jnp.clip(
            ((P - u) * uv).sum(-1) / jnp.maximum((uv * uv).sum(-1), 1e-300), 0, 1
        )
        w = P - (u + t[..., None] * uv)
        return jnp.sqrt((w * w).sum(-1))

    d = jnp.minimum(jnp.minimum(seg(a, b), seg(b, c)), seg(c, a))
    cr = lambda u, v: (v[..., 0] - u[..., 0]) * (P[..., 1] - u[..., 1]) - (
        v[..., 1] - u[..., 1]
    ) * (P[..., 0] - u[..., 0])
    s1, s2, s3 = cr(a, b), cr(b, c), cr(c, a)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return jnp.where(inside, 0.0, d)


# ============================================================================ singular-centre cut test
def singular_setup(params, bounds):
    """
    Zero-core (singular) profiles of a model: SIS (code 0), SIE (1), dPIE with ra = 0 (2). None if there are none.

    Per candidate: centre C (cored dPIEs get an infinite centre so they are never selected), family code and index
    within the family, the rest deflection R_p = sum_{q != p} alpha_q(c_p), and for SIEs the unit deflection curve
    alpha_p(phi) at N_CUT_PHI angles (degree-0 homogeneous) with C_L for its sampling error.
    """
    cs_, codes, lis = [], [], []
    n = {
        f: params[f][{"sis": "b", "sie": "b", "dpie": "b0"}[f]].shape[0]
        for f in ("sis", "sie", "dpie")
    }
    if n["sis"]:
        cs_.append(params["sis"]["c"])
        codes += [0] * n["sis"]
        lis += list(range(n["sis"]))
    if n["sie"]:
        cs_.append(params["sie"]["c"])
        codes += [1] * n["sie"]
        lis += list(range(n["sie"]))
    if n["dpie"]:
        cs_.append(
            jnp.where(
                (params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf
            )
        )
        codes += [2] * n["dpie"]
        lis += list(range(n["dpie"]))
    if not codes:
        return None
    C = jnp.concatenate(cs_)
    codes_np, lis_np = np.array(codes), np.array(lis)
    Cf = jnp.where(jnp.isfinite(C), C, 0.0)
    parts = deflections_parts(params, Cf)
    R = jnp.zeros_like(Cf)
    code_of = {"sis": 0, "sie": 1, "dpie": 2}
    for fam, v in parts.items():
        if fam in code_of:
            selfm = (codes_np[None, :] == code_of[fam]) & (
                lis_np[None, :] == np.arange(v.shape[0])[:, None]
            )
            v = jnp.where(jnp.asarray(selfm)[..., None], 0.0, v)
        R = R + v.sum(0)
    out = {
        "C": C,
        "code": jnp.asarray(codes_np),
        "li": jnp.asarray(lis_np),
        "R": R,
        "n": n,
    }
    if n["sie"]:
        p = params["sie"]
        phis = jnp.linspace(0.0, 2 * np.pi, N_CUT_PHI, endpoint=False)
        dy = p["b"][:, None] * jnp.sin(phis)[None]
        dx = p["b"][:, None] * jnp.cos(phis)[None]
        ph = jnp.deg2rad(p["phi"])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = sie_frame(
            -sn * dx + cs * dy, cs * dx + sn * dy, p["q"][:, None], p["b"][:, None]
        )
        out["curve"] = jnp.stack(
            [sn * ax + cs * ay, cs * ax - sn * ay], -1
        )  # (n_sie, NPHI, 2)
        CM, CL, CA = bounds.sie_C(p)
        out["sie_err"] = CL * np.pi / N_CUT_PHI + 16 * EPS * CA
        out["sie_CL"] = CL
        am = jnp.sqrt((out["curve"] ** 2).sum(-1))
        out["sie_amin"], out["sie_amax"] = am.min(1), am.max(1)
    return out


def sing_select(sing, g):
    """Nearest singular candidate per triangle centroid g (N,2): code, index, centre, exclusion dict."""
    d = jnp.sqrt(((g[:, None, :] - sing["C"][None]) ** 2).sum(-1))
    d = jnp.where(jnp.isfinite(d), d, jnp.inf)
    j = jnp.argmin(d, axis=1)
    code, li = sing["code"][j], sing["li"][j]
    excl = {
        "sis": jnp.where(code == 0, li, -1),
        "sie": jnp.where(code == 1, li, -1),
        "dpie": jnp.where(code == 2, li, -1),
    }
    return {
        "j": j,
        "code": code,
        "li": li,
        "c": sing["C"][j],
        "ok": jnp.isfinite(jnp.min(d, axis=1)),
        "excl": excl,
    }


def cut_exclude(
    params, sing, sel, V, T, g, s, beta, ratio, dfp, tot_rest, nz_rest, sie_refine=None, skip_sie=False
):
    """
    (N,) bool: triangle PROVEN to hold no root of the exact model (certified-empty), by the zero-core profile p
    nearest to it.

    A root x satisfies beta = f_rest(x) - r alpha_p(x), f_rest = x - r sum_{q != p} alpha_q. Over the cell, f_rest
    lies within eps_rest = r (sum_{q != p} eps_q + noise_q) + delta_fp + rounding of the linear interpolant of its
    vertex values F_i = T_i + r alpha_p(v_i). So |f_rest(x) - beta| = r |alpha_p(x)| needs
      SIS:            |alpha_p| = b                      (radial test, lo = hi = b)
      dPIE ra = 0:    |alpha_p| in [a(D), a(d)]           (a decreasing; a(0) = b0)
      SIE:            alpha_p(x) on the curve alpha_p(phi) (directional: f_rest(x) on beta + r curve)
    and the cell is excluded if [dist(beta, F) - eps_rest, max_i |F_i - beta| + eps_rest] misses r [lo, hi]
    (radial), or the sampled curve beta + r alpha_p(phi_k) stays further than eps_rest + r (C_L dphi/2 + noise) from
    the triangle F (directional). Proves "no root in this cell", any |mu|.

    sie_refine = m: the SIE directional test evaluated hierarchically, the same predicate on the same 720 samples
    (24 blocks of 30; a block whose centre has h_c - r C_L pi / 24 > thr is safe; the m unsafe blocks with the
    smallest h_c are evaluated sample by sample; excluded iff every block is safe or evaluated with all samples
    above thr, and at most m blocks are unsafe).

    skip_sie: SIE-coded cells get only the RADIAL pre-test with |alpha_p| in [a_min - err, a_max + err] (implied by
    the directional test); the compacted path then runs the directional test on the SIE-coded cells this pre-test
    did not exclude.
    """
    R = s / SQRT3
    n = sing["n"]
    code, li, c = sel["code"], sel["li"], sel["c"]
    cf = jnp.where(jnp.isfinite(c), c, 0.0)
    dv = V - cf[:, None, :]
    r = jnp.sqrt((dv**2).sum(-1))  # (N,3)
    alpha = jnp.full(V.shape, jnp.nan)
    lo = jnp.zeros(g.shape[0])
    hi = jnp.zeros(g.shape[0])
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d, D = jnp.maximum(dist - R, 0.0), dist + R
    if n["sis"]:
        b = params["sis"]["b"][jnp.clip(li, 0, n["sis"] - 1)]
        # alpha_p = 0 at its centre, as the kernel and the library
        a_s = jnp.where(
            (r == 0)[..., None],
            0.0,
            b[:, None, None] * dv / jnp.where(r == 0, 1.0, r)[..., None],
        )
        alpha = jnp.where((code == 0)[:, None, None], a_s, alpha)
        lo = jnp.where(code == 0, b * (1 - 1e-12), lo)
        hi = jnp.where(code == 0, b * (1 + 1e-12), hi)
    if n["sie"]:
        p = params["sie"]
        k = jnp.clip(li, 0, n["sie"] - 1)
        if skip_sie:
            err = sing["sie_err"][k]
            lo = jnp.where(code == 1, sing["sie_amin"][k] * (1 - 1e-12) - err, lo)
            hi = jnp.where(code == 1, sing["sie_amax"][k] * (1 + 1e-12) + err, hi)
        ph = jnp.deg2rad(p["phi"][k])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = sie_frame(
            -sn * dv[..., 1] + cs * dv[..., 0],
            cs * dv[..., 1] + sn * dv[..., 0],
            p["q"][k][:, None],
            p["b"][k][:, None],
        )
        a_e = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
        alpha = jnp.where((code == 1)[:, None, None], a_e, alpha)
    if n["dpie"]:
        p = params["dpie"]
        k = jnp.clip(li, 0, n["dpie"] - 1)
        rs, b0 = p["rs"][k], p["b0"][k]

        def a_of(rr):
            Ss = jnp.sqrt(rr * rr + rs * rs)
            return (
                b0 * (rs * rs / (Ss + rr) + rs) / (Ss + rs)
            )  # zero-core dPIE |alpha|(r), decreasing, a(0) = b0

        rz = jnp.where(r == 0, 1.0, r)
        Ssz = jnp.sqrt(rz * rz + rs[:, None] ** 2)
        f = jnp.where(
            r == 0,
            0.0,
            b0[:, None]
            * (rs[:, None] ** 2 / (Ssz + rz) + rs[:, None])
            / ((Ssz + rs[:, None]) * rz),
        )
        alpha = jnp.where((code == 2)[:, None, None], f[..., None] * dv, alpha)
        lo = jnp.where(code == 2, a_of(D) * (1 - 1e-9), lo)
        hi = jnp.where(code == 2, a_of(d) * (1 + 1e-9), hi)
    F = T + ratio * alpha
    # alpha_p(c_p) = 0 in the kernel and here, so at a vertex on c_p F = T = c_p - r R_p = f_rest(c_p) exactly
    mag = lambda u: jnp.sqrt((u**2).sum(-1))
    finv = lambda u: jnp.all(jnp.isfinite(u), -1)
    rnd = (
        4
        * EPS
        * jnp.nanmax(
            mag(V)
            + jnp.where(finv(T), mag(T), mag(F))
            + ratio * jnp.where(finv(alpha), mag(alpha), 0.0),
            axis=1,
        )
    )
    eps_r = ratio * (tot_rest + nz_rest) + dfp + rnd
    fin = (
        jnp.all(jnp.isfinite(F.reshape(F.shape[0], -1)), 1)
        & jnp.isfinite(eps_r)
        & sel["ok"]
    )
    Fs = jnp.where(jnp.isfinite(F), F, 0.0)
    dmin = tri_distance(Fs, beta)
    dmax = mag(Fs - beta[None, None]).max(1)
    ex = (dmin - eps_r > ratio * hi) | (dmax + eps_r < ratio * lo)
    if n["sie"] and not skip_sie:
        k = jnp.clip(li, 0, n["sie"] - 1)
        thr = eps_r + ratio * sing["sie_err"][k]
        if sie_refine is None:
            P = beta[None, None] + ratio * sing["curve"][k]  # (N, NPHI, 2)
            dm = _pts_tri_dist(P, Fs).min(1)
            ex_sie = dm > thr
        else:
            m = int(sie_refine)
            NB, BL = N_CUT_PHI // CUT_BLOCK, CUT_BLOCK
            cb = sing["curve"].reshape(sing["curve"].shape[0], NB, BL, 2)[
                k
            ]  # (N, NB, BL, 2)
            hc = _pts_tri_dist(
                beta[None, None] + ratio * cb[:, :, BL // 2], Fs
            )  # (N, NB) block centres
            half_w = np.pi * BL / N_CUT_PHI  # max angle from a block centre
            safe = hc - ratio * sing["sie_CL"][k][:, None] * half_w > thr[:, None]
            n_unsafe = (~safe).sum(1)
            score = jnp.where(safe, -jnp.inf, -hc)  # unsafe first, smallest h_c first
            _, bi = lax.top_k(score, m)  # (N, m)
            sel_unsafe = ~jnp.take_along_axis(safe, bi, axis=1)
            fine = jnp.take_along_axis(cb, bi[:, :, None, None], axis=1)  # (N, m, BL, 2)
            P = (beta[None, None, None] + ratio * fine).reshape(fine.shape[0], m * BL, 2)
            df = _pts_tri_dist(P, Fs).reshape(fine.shape[0], m, BL).min(-1)
            ok = jnp.where(sel_unsafe, df > thr[:, None], True)
            ex_sie = (n_unsafe <= m) & jnp.all(ok, axis=1)
        ex = jnp.where(code == 1, ex_sie, ex)
    return fin & ex


def compacted_cut(
    plan, params, sing, sel, V, T, g, s, beta, ratio, dfp, tr, nr, keep, slots=None
):
    """
    (cut (M,) bool, cut_overflow bool, n_candidates int) for cells V/T (M,3,2) with keep mask (M,).

    Two compactions: (1) the kept cells (at most cut_Cr) are gathered into static slots and get the radial tests
    (SIS, zero-core dPIE, and for SIE-coded cells the radial pre-test); (2) of those, the SIE-coded cells not yet
    excluded (at most cut_C, nearest to their centre first) get the directional SIE test. Results are scattered
    back. More than cut_Cr kept cells or more than cut_C SIE candidates sets cut_overflow (the untested cells stay
    kept, which is sound; reported, not part of the flag). ``slots`` replaces cut_Cr.
    """
    M = keep.shape[0]
    Cr = min(slots or plan.cut_Cr or plan.K, M)
    vr, ir = lax.top_k(jnp.where(keep, 0.0, -jnp.inf), Cr)
    vR = jnp.isfinite(vr)
    gat = lambda d_, ix: {k_: v_[ix] for k_, v_ in d_.items() if k_ != "excl"}
    selR = gat(sel, ir)
    VR, TR, gR, trR, nrR = V[ir], T[ir], g[ir], tr[ir], nr[ir]
    cutR = (
        cut_exclude(params, sing, selR, VR, TR, gR, s, beta, ratio, dfp, trR, nrR, skip_sie=True)
        & vR
    )
    ovf = keep.sum() > Cr
    n_cand = keep.sum()
    if sing["n"]["sie"]:
        C = min(plan.cut_C, Cr)
        cf = jnp.where(jnp.isfinite(selR["c"]), selR["c"], 0.0)
        dist = jnp.sqrt(((gR - cf) ** 2).sum(-1))
        cand = vR & selR["ok"] & ((selR["code"] == 1) | (selR["code"] == 3)) & ~cutR
        vals, ic = lax.top_k(-jnp.where(cand, dist, jnp.inf), C)
        vC = jnp.isfinite(vals)
        cutC = (
            cut_exclude(
                params,
                sing,
                gat(selR, ic),
                VR[ic],
                TR[ic],
                gR[ic],
                s,
                beta,
                ratio,
                dfp,
                trR[ic],
                nrR[ic],
                sie_refine=plan.sie_refine,
            )
            & vC
        )
        cutR = cutR | jnp.zeros((Cr,), bool).at[ic].max(cutC)
        ovf = ovf | (cand.sum() > C)
        n_cand = cand.sum()
    cut = jnp.zeros((M,), bool).at[ir].max(cutR)
    return cut & keep, ovf, n_cand


# ============================================================================ proven-faint cells, zero-core class
def _params_without(params, code, li, shift=1.0e3):
    """params with zero-core profile (family code, index li) removed: amplitude 0 and centre moved by `shift`
    arcsec (so its term is exactly 0 and finite everywhere)."""
    out = {f: dict(v) for f, v in params.items()}
    for fam, amp, cc in (("sis", "b", 0), ("sie", "b", 1), ("dpie", "b0", 2)):
        n = params[fam][amp].shape[0]
        if not n:
            continue
        m = (code == cc) & (jnp.arange(n) == li)
        out[fam][amp] = jnp.where(m, 0.0, params[fam][amp])
        out[fam]["c"] = jnp.where(m[:, None], params[fam]["c"] + shift, params[fam]["c"])
    return out


def faint_cells(params, bounds, sing, V, ratio, mu_min):
    """
    (N,) bool: cell V (N,3,2) PROVEN to hold no point x of the exact model with |mu(x)| >= mu_min, i.e.
    |det A(x)| > 1 / mu_min on the whole cell, by the zero-core profile p nearest the centroid (rank-one argument:
    D alpha_p = lam t t^T + mu_p n n^T, |det A| >= r lam_min |n^T B n| - |det B|, B = I - r D alpha_rest - r mu_p n n^T,
    B within delta of B0 = I - r D alpha_rest(g) on the cell). mu_min = 0 gives all False. The centre itself (x = c,
    where alpha_p is undefined) is not a point of the exact lens map.
    """
    N = V.shape[0]
    g = V.mean(1)
    rho = jnp.sqrt(((V - g[:, None]) ** 2).sum(-1)).max(1)
    sel = sing_select(sing, g)
    code, li, c = sel["code"], sel["li"], sel["c"]
    cf = jnp.where(jnp.isfinite(c), c, 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d = jnp.maximum(dist - rho, 0.0)
    Dm = dist + rho
    n = sing["n"]
    lam = jnp.zeros(N)
    mup = jnp.zeros(N)
    if n["sis"]:
        b = params["sis"]["b"][jnp.clip(li, 0, n["sis"] - 1)]
        lam = jnp.where(code == 0, b / Dm, lam)
    if n["sie"]:
        k = jnp.clip(li, 0, n["sie"] - 1)
        b, q = params["sie"]["b"][k], params["sie"]["q"][k]
        lam = jnp.where(code == 1, 2 * b * q / ((1 + q) * Dm), lam)
    if n["dpie"]:
        k = jnp.clip(li, 0, n["dpie"] - 1)
        rs, b0 = params["dpie"]["rs"][k], params["dpie"]["b0"][k]
        SD = jnp.sqrt(Dm * Dm + rs * rs)
        aD = b0 * (1 - Dm / (SD + rs))
        Sd = jnp.sqrt(d * d + rs * rs)
        lam = jnp.where(code == 2, aD / Dm, lam)
        mup = jnp.where(code == 2, b0 * rs / (Sd * (Sd + rs)), mup)
    lam = lam * (1 - 1e-12)

    def jac_rest(x, cd, l):
        pr = _params_without(params, cd, l)
        return jax.jacfwd(lambda z: deflections(pr, z[None])[0])(x)

    Jr = jax.vmap(jac_rest)(g, code, li)  # (N,2,2) d alpha_rest / d x
    B0 = jnp.eye(2)[None] - ratio * Jr
    asym = jnp.abs(B0[:, 0, 1] - B0[:, 1, 0])
    b11, b22, b12 = B0[:, 0, 0], B0[:, 1, 1], 0.5 * (B0[:, 0, 1] + B0[:, 1, 0])
    Mr = bounds.M_ball(params, g, rho, excl=sel["excl"])
    delta = ratio * (Mr * rho + mup) + asym + 1e-8
    a_ = 0.5 * (b11 + b22)
    h = jnp.sqrt((0.5 * (b11 - b22)) ** 2 + b12**2)
    e1, e2 = a_ - h, a_ + h
    distz = jnp.where(dist > 0, dist, 1.0)
    n0 = (g - cf) / distz[:, None]
    q0 = b11 * n0[:, 0] ** 2 + 2 * b12 * n0[:, 0] * n0[:, 1] + b22 * n0[:, 1] ** 2
    w = jnp.where(rho < dist, jnp.arcsin(jnp.clip(rho / distz, 0.0, 1.0)), 0.5 * np.pi)
    dir_lo = jnp.where(dist > 0, jnp.abs(q0) - 2 * h * w, -jnp.inf)
    eig_lo = jnp.where(e1 * e2 > 0, jnp.minimum(jnp.abs(e1), jnp.abs(e2)), 0.0)
    Nlo = jnp.maximum(dir_lo, eig_lo) - delta
    normB0 = jnp.maximum(jnp.abs(e1), jnp.abs(e2))
    detB_hi = jnp.abs(b11 * b22 - b12 * b12) + 2 * normB0 * delta + delta * delta
    Dlo = ratio * lam * Nlo - detB_hi
    return sel["ok"] & jnp.isfinite(Dlo) & (Nlo > 0) & (mu_min * Dlo > 1.0)


# ============================================================================ cored candidates
def core_setup(params):
    """
    Cored candidates: elliptical-dPIE pieces with amp > 0 (the small-core piece +|K| PIE(min core) of a cored
    elliptical dPIE; code 0, index within "pie") and cored spherical dPIEs (ra > 0; code 1, index within "dpie").
    Other entries get an infinite placeholder centre (never selected). None if the model has none.
    """
    cs_, codes, lis = [], [], []
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        cs_.append(jnp.where((p["amp"] > 0)[:, None], p["c"], jnp.inf))
        codes += [0] * p["amp"].shape[0]
        lis += list(range(p["amp"].shape[0]))
    p = params["dpie"]
    if p["b0"].shape[0]:
        cs_.append(jnp.where((p["ra"] > 0)[:, None], p["c"], jnp.inf))
        codes += [1] * p["b0"].shape[0]
        lis += list(range(p["b0"].shape[0]))
    if not codes:
        return None
    return {
        "C": jnp.concatenate(cs_),
        "code": jnp.asarray(np.array(codes)),
        "li": jnp.asarray(np.array(lis)),
        "n_pie": 0 if params.get("pie") is None else params["pie"]["amp"].shape[0],
        "n_dpie": params["dpie"]["b0"].shape[0],
    }


def core_select(core, g):
    d = jnp.sqrt(((g[:, None, :] - core["C"][None]) ** 2).sum(-1))
    d = jnp.where(jnp.isfinite(d), d, jnp.inf)
    j = jnp.argmin(d, axis=1)
    code, li = core["code"][j], core["li"][j]
    excl = {"pie": jnp.where(code == 0, li, -1), "dpie": jnp.where(code == 1, li, -1)}
    return {
        "j": j,
        "code": code,
        "li": li,
        "c": core["C"][j],
        "ok": jnp.isfinite(jnp.min(d, axis=1)),
        "excl": excl,
        "dist": jnp.min(d, axis=1),
    }


def _params_without_core(params, code, li):
    """params with the cored candidate (code 0: pie index li; 1: dpie index li) given amplitude 0."""
    out = {f: dict(v) for f, v in params.items()}
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        m = (code == 0) & (jnp.arange(p["amp"].shape[0]) == li)
        out["pie"]["amp"] = jnp.where(m, 0.0, p["amp"])
    p = params["dpie"]
    if p["b0"].shape[0]:
        m = (code == 1) & (jnp.arange(p["b0"].shape[0]) == li)
        out["dpie"]["b0"] = jnp.where(m, 0.0, p["b0"])
    return out


def _core_piece(params, sel):
    """Per cell: core c, amplitude |amp| (>= 0), axis ratio q, angle, and for dPIE the larger core c2 (pie: inf)."""
    code, li = sel["code"], sel["li"]
    N = code.shape[0]
    c1, amp, q, phi, c2 = (
        jnp.ones(N),
        jnp.zeros(N),
        jnp.ones(N),
        jnp.zeros(N),
        jnp.full(N, jnp.inf),
    )
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        m = code == 0
        c1 = jnp.where(m, p["core"][k], c1)
        amp = jnp.where(m, jnp.abs(p["amp"][k]), amp)
        q = jnp.where(m, p["q"][k], q)
        phi = jnp.where(m, p["phi"][k], phi)
    p = params["dpie"]
    if p["b0"].shape[0]:
        k = jnp.clip(li, 0, p["b0"].shape[0] - 1)
        m = code == 1
        ra, rs, b0 = p["ra"][k], p["rs"][k], p["b0"][k]
        Kabs = jnp.abs(b0 * rs / jnp.where(rs == ra, 1.0, rs - ra))
        c1 = jnp.where(m, jnp.minimum(ra, rs), c1)
        c2 = jnp.where(m, jnp.maximum(ra, rs), c2)
        amp = jnp.where(m, Kabs, amp)
    return c1, amp, q, phi, c2


def faint_core_cells(params, bounds, core, lammin, g, rho, ratio, mu_min):
    """
    (N,) bool: the disc B(g, rho) (it contains the cell) is PROVEN to hold no point x of the exact model with
    |mu(x)| >= mu_min, using the cored candidate p nearest to g: lambda_min(D alpha_p) >= lam_lo on the disc (the
    tabulated g(q, t) for a pie piece, a closed form for a cored spherical dPIE); Weyl: sigma_min(A) >= r lam_lo -
    ||B0|| - delta with B0 = I - r D alpha_rest(g), delta = r M_rest rho + 1e-8; faint iff sig > 0 and
    mu_min sig^2 > 1. mu_min = 0 gives all False.
    """
    sel = core_select(core, g)
    cf = jnp.where(jnp.isfinite(sel["c"]), sel["c"], 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    D = dist + rho
    c1, amp, q, phi, c2 = _core_piece(params, sel)
    lam_pie = amp * lammin(q, D / c1) / c1
    S1 = jnp.sqrt(D * D + c1 * c1)
    lam_dp = amp * (
        c1 / (S1 * (S1 + c1)) - 1.0 / (2.0 * jnp.where(jnp.isfinite(c2), c2, 1.0))
    )
    lam = jnp.where(sel["code"] == 0, lam_pie, lam_dp) * (1 - 1e-12)

    def jac_rest(x, cd, l):
        pr = _params_without_core(params, cd, l)
        return jax.jacfwd(lambda z: deflections(pr, z[None])[0])(x)

    Jr = jax.vmap(jac_rest)(g, sel["code"], sel["li"])
    B0 = jnp.eye(2)[None] - ratio * Jr
    BtB = jnp.einsum("nki,nkj->nij", B0, B0)
    tr_, dt_ = (
        BtB[:, 0, 0] + BtB[:, 1, 1],
        BtB[:, 0, 0] * BtB[:, 1, 1] - BtB[:, 0, 1] * BtB[:, 1, 0],
    )
    normB0 = jnp.sqrt(0.5 * (tr_ + jnp.sqrt(jnp.maximum(tr_ * tr_ - 4 * dt_, 0.0)))) * (
        1 + 1e-12
    )
    Mr = bounds.M_ball(params, g, rho, excl=sel["excl"])
    delta = ratio * Mr * rho + 1e-8
    sig = ratio * lam - normB0 - delta
    return (
        sel["ok"]
        & jnp.isfinite(sig)
        & (lam > 0)
        & (sig > 0)
        & (mu_min * sig * sig > 1.0)
    )


def core_cut_exclude(params, bounds, core, V, T, s, beta, ratio, dfp):
    """
    (N,) bool: cell PROVEN to hold no root of the exact model, by the cored candidate p nearest to it.

    As in cut_exclude, r |alpha_p(x)| = |f_rest(x) - beta| in [dist(beta, F) - eps_rest, max_i |F_i - beta| +
    eps_rest], and the cell is excluded if that interval misses r [lo, hi], with |alpha_p| in [lo, hi] on the cell:
      pie piece        lo = 0, hi = |amp| min(C_A(q), l(q, 0) D / c);
      spherical dPIE   lo = |K| [d / (S1(d) + c1) - D / (S2(D) + c2)], hi = |K| [D / (S1(D) + c1) - d / (S2(d) + c2)].
    """
    g = V.mean(1)
    R = s / SQRT3
    sel = core_select(core, g)
    cf = jnp.where(jnp.isfinite(sel["c"]), sel["c"], 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d, D = jnp.maximum(dist - R, 0.0), dist + R
    c1, amp, q, phi, c2 = _core_piece(params, sel)
    code, li = sel["code"], sel["li"]
    # implemented alpha_p at the vertices (single entry)
    N = g.shape[0]
    alpha = jnp.zeros((N, 3, 2))
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        dy, dx = V[..., 0] - p["c"][k][:, None, 0], V[..., 1] - p["c"][k][:, None, 1]
        ph = jnp.deg2rad(p["phi"][k])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = pie_frame(
            -sn * dx + cs * dy,
            cs * dx + sn * dy,
            p["q"][k][:, None],
            p["core"][k][:, None],
            p["amp"][k][:, None],
        )
        a_p = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
        alpha = jnp.where((code == 0)[:, None, None], a_p, alpha)
    pd = params["dpie"]
    if pd["b0"].shape[0]:
        k = jnp.clip(li, 0, pd["b0"].shape[0] - 1)
        sub = {"c": pd["c"][k], "ra": pd["ra"][k], "rs": pd["rs"][k], "b0": pd["b0"][k]}
        dy, dx = V[..., 0] - sub["c"][:, None, 0], V[..., 1] - sub["c"][:, None, 1]
        ra, rs, b0 = sub["ra"][:, None], sub["rs"][:, None], sub["b0"][:, None]
        r2 = dy * dy + dx * dx
        Sa, Ss = jnp.sqrt(r2 + ra * ra), jnp.sqrt(r2 + rs * rs)
        dS = (rs * rs - ra * ra) / (Ss + Sa)
        Kd = b0 * rs / jnp.where(rs == ra, 1.0, rs - ra)
        f = Kd * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))
        a_d = jnp.stack([f * dy, f * dx], -1)
        alpha = jnp.where((code == 1)[:, None, None], a_d, alpha)
    # |alpha_p| range on the cell
    hi = jnp.zeros(N)
    lo = jnp.zeros(N)
    if p is not None and p["amp"].shape[0]:
        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        ca = bounds.pie.sie_CA_fn(p["q"][k]) * jnp.abs(p["amp"][k])
        iq = bounds.pie._iq(p["q"][k])
        l0u = jnp.asarray(bounds.pie.l_np)[iq, 0] * jnp.abs(p["amp"][k]) / p["core"][k]
        hi_p = jnp.minimum(ca, l0u * D)
        hi_p = jnp.where(bounds.pie._bad(p["q"][k]), jnp.inf, hi_p)
        hi = jnp.where(code == 0, hi_p, hi)
    if pd["b0"].shape[0]:
        S1d, S1D = jnp.sqrt(d * d + c1 * c1), jnp.sqrt(D * D + c1 * c1)
        c2f = jnp.where(jnp.isfinite(c2), c2, 1.0)
        S2d, S2D = jnp.sqrt(d * d + c2f * c2f), jnp.sqrt(D * D + c2f * c2f)
        lo_d = jnp.maximum(amp * (d / (S1d + c1) - D / (S2D + c2f)), 0.0) * (1 - 1e-9)
        hi_d = amp * (D / (S1D + c1) - d / (S2d + c2f)) * (1 + 1e-9)
        hi = jnp.where(code == 1, hi_d, hi)
        lo = jnp.where(code == 1, lo_d, lo)
    tot_r, nz_r = bounds.eps_parts(params, g, V, s, excl=sel["excl"])[2:]
    F = T + ratio * alpha
    mag = lambda u: jnp.sqrt((u**2).sum(-1))
    rnd = 4 * EPS * jnp.max(mag(V) + mag(T) + ratio * mag(alpha), axis=1)
    eps_r = ratio * (tot_r + nz_r) + dfp + rnd
    fin = (
        jnp.all(jnp.isfinite(F.reshape(N, -1)), 1)
        & jnp.isfinite(eps_r)
        & sel["ok"]
        & jnp.isfinite(hi)
    )
    Fs = jnp.where(jnp.isfinite(F), F, 0.0)
    dmin = tri_distance(Fs, beta)
    dmax = mag(Fs - beta[None, None]).max(1)
    ex = (dmin - eps_r > ratio * hi) | (dmax + eps_r < ratio * lo)
    return fin & ex


def keep_rule_core_cut(
    plan, params, bounds, sing, core, V, T, s, beta, ratio, dfp, keep, slots=None
):
    """
    The keep rule's cored test: at most faint_C kept cells nearest a candidate centre (zero-core or cored) are
    gathered and the cored radial test (core_cut_exclude) runs on them. Returns (discard (M,) bool, n_core_cut).
    Untested cells are not discarded. ``slots`` replaces faint_C.
    """
    M = keep.shape[0]
    Cf = min(slots or plan.faint_C or 4 * plan.K, M)
    g = V.mean(1)
    R = s / SQRT3
    cand_d = jnp.full((M,), jnp.inf)
    if core is not None:
        cand_d = jnp.minimum(cand_d, core_select(core, g)["dist"])
    if sing is not None:
        ds = jnp.sqrt(((g[:, None, :] - sing["C"][None]) ** 2).sum(-1))
        cand_d = jnp.minimum(cand_d, jnp.where(jnp.isfinite(ds), ds, jnp.inf).min(1))
    pr = jnp.where(keep & jnp.isfinite(cand_d), -(cand_d - R), -jnp.inf)
    vals, ix = lax.top_k(pr, Cf)
    vF = jnp.isfinite(vals)
    Vg, Tg = V[ix], T[ix]
    disc = jnp.zeros((Cf,), bool)
    ncut = jnp.int32(0)
    if core is not None:
        cc = core_cut_exclude(params, bounds, core, Vg, Tg, s, beta, ratio, dfp) & vF
        disc = disc | cc
        ncut = cc.sum()
    out = jnp.zeros((M,), bool).at[ix].max(disc & vF)
    return out & keep, ncut


def keep_cells(plan, params, bounds, sing, core, V, s, beta, ratio, dfp):
    """
    (N,) bool: the keep rule of a search level on any cells V (N,3,2) of side s, for one source. A cell is discarded
    only if it is PROVEN to hold no root of the exact model: its traced image lies further than eps_T from the source,
    or the singular-centre cut test or the cored radial test excludes it. Every cell gets every test (no compaction);
    s may be traced. sing, core: ``singular_setup`` and ``core_setup`` of the model.
    """
    N = V.shape[0]
    X = V.reshape(-1, 2)
    T = (X - ratio * deflections(params, X)).reshape(N, 3, 2)
    g = V.mean(1)
    if sing is not None:
        sel = sing_select(sing, g)
        tot, nz, tr, nr = bounds.eps_parts(params, g, V, s, excl=sel["excl"])
    else:
        tot, nz = bounds.eps_parts(params, g, V, s)
    fin = jnp.all(jnp.isfinite(T.reshape(N, -1)), 1)
    keep = (~fin) | ~(tri_distance(T, beta) > ratio * (tot + nz) + dfp)
    if sing is not None:
        keep = keep & ~cut_exclude(
            params, sing, sel, V, T, g, s, beta, ratio, dfp, tr, nr, sie_refine=plan.sie_refine
        )
    if core is not None:
        keep = keep & ~core_cut_exclude(params, bounds, core, V, T, s, beta, ratio, dfp)
    return keep


def children_of(V):
    """(4N,3,2): the 4 children of each cell V (N,3,2), in the order of a search level."""
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    mab, mbc, mca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return jnp.concatenate(
        [
            jnp.stack(q, 1)
            for q in ([a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca])
        ]
    )


# ============================================================================ the search, one model, many sources
def search(plan, params, bounds, betas, ratios, finish_fn):
    """
    The level scan for one model (params already stop-gradiented) and the sources betas (S,2), ratios (S,), vmapped
    over the sources. ``finish_fn(beta, ratio, V, valid, dfp)`` runs the finish on the K_newton cells selected per
    source and returns its output dict. Returns the per-source output dict (leading axis S).
    """
    K = plan.K
    verts = jnp.asarray(plan.verts_np)
    idx = jnp.asarray(plan.idx_np)
    V0 = jnp.asarray(plan.V0_np)
    g0 = V0.mean(1)
    side0 = plan.side0
    # ---- once per model
    A0 = deflections(params, verts)  # (Nv, 2)
    sing = singular_setup(params, bounds)
    if sing is not None:
        sel0 = sing_select(sing, g0)
        tot0, nz0, tr0, nr0 = bounds.eps_parts(params, g0, V0, side0, excl=sel0["excl"])
    else:
        tot0, nz0 = bounds.eps_parts(params, g0, V0, side0)
    E0 = tot0 + nz0
    sides = jnp.asarray(plan.sides[1:])
    n_prof = plan.n_profiles
    core = core_setup(params)
    p6 = core is not None

    K_few = max(K // FEW, 1)

    def per_source(beta_live, ratio_live):
        # the search only chooses cells, so it carries no derivative; the finish takes the live beta and ratio
        beta, ratio = lax.stop_gradient(beta_live), lax.stop_gradient(ratio_live)
        dfp = bounds.delta_fp(params, plan.half, ratio, n_prof)
        T0 = (verts - ratio * A0)[idx]  # (N0,3,2)
        eps0 = ratio * E0 + dfp
        dist0 = tri_distance(T0, beta)
        fin0 = jnp.all(jnp.isfinite(T0.reshape(T0.shape[0], -1)), 1)
        keep0 = (~fin0) | ~(dist0 > eps0)  # a NaN eps keeps the triangle
        score0 = jnp.where(fin0 & jnp.isfinite(eps0), dist0 / eps0, -1.0)
        if sing is not None:
            cut0, covf0, ncand0 = compacted_cut(
                plan, params, sing, sel0, V0, T0, g0, side0, beta, ratio, dfp, tr0, nr0, keep0
            )
        else:
            cut0, covf0, ncand0 = jnp.zeros_like(keep0), jnp.zeros((), bool), jnp.int32(0)
        ncut0 = cut0.sum()
        keep0 = keep0 & ~cut0
        if p6:
            dsc0, ncc0 = keep_rule_core_cut(
                plan, params, bounds, sing, core, V0, T0, side0, beta, ratio, dfp, keep0
            )
            keep0 = keep0 & ~dsc0
        else:
            ncc0 = jnp.int32(0)
        nfk0 = jnp.int32(0)
        ind, valid, npass, ovf = select_top(keep0, score0, K)
        carry = (
            V0[ind],
            T0[ind],
            valid,
            ovf,
            npass,
            jnp.int32(0),
            score0[ind],
            cut0[ind],
            covf0,
            ncand0,
        )

        def level_of(carry, s, n):
            """
            One level on n slots: ``(the next carry, the level's counts), short``. The live cells come first, so
            with n < K the result is that of all K slots unless ``short``: more than n cells were live, or more
            than n of their children reached the tests beside a galaxy centre.
            """
            slots = None if n == K else n
            V, T, valid, ovf, npass_max, n_ovf_levels, _, _, covf, ncand_max = carry
            short = valid.sum() > n
            V, T, valid = V[:n], T[:n], valid[:n]
            a, b, c = V[:, 0], V[:, 1], V[:, 2]
            mids = jnp.concatenate([(a + b) / 2, (b + c) / 2, (c + a) / 2])  # (3n, 2)
            Tm = mids - ratio * deflections(params, mids)
            tab, tbc, tca = Tm[:n], Tm[n : 2 * n], Tm[2 * n :]
            ta, tb, tc = T[:, 0], T[:, 1], T[:, 2]
            mab, mbc, mca = mids[:n], mids[n : 2 * n], mids[2 * n :]
            CV = jnp.concatenate(
                [
                    jnp.stack(q, 1)
                    for q in ([a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca])
                ]
            )
            CT = jnp.concatenate(
                [
                    jnp.stack(q, 1)
                    for q in ([ta, tab, tca], [tab, tb, tbc], [tca, tbc, tc], [tab, tbc, tca])
                ]
            )
            cvalid = jnp.tile(valid, 4)
            gC = CV.mean(1)
            if sing is not None:
                sel = sing_select(sing, gC)
                tot, nz, tr, nr = bounds.eps_parts(params, gC, CV, s, excl=sel["excl"])
            else:
                tot, nz = bounds.eps_parts(params, gC, CV, s)
            eps = ratio * (tot + nz) + dfp
            dist = tri_distance(CT, beta)
            fin = jnp.all(jnp.isfinite(CT.reshape(CT.shape[0], -1)), 1)
            keep = cvalid & ((~fin) | ~(dist > eps))
            short = short | (keep.sum() > n)
            score = jnp.where(fin & jnp.isfinite(eps), dist / eps, -1.0)
            if sing is not None:
                cut, co, nc = compacted_cut(
                    plan, params, sing, sel, CV, CT, gC, s, beta, ratio, dfp, tr, nr, keep, slots
                )
            else:
                cut, co, nc = jnp.zeros_like(keep), jnp.zeros((), bool), jnp.int32(0)
            keep = keep & ~cut
            if p6:
                dsc, ncc = keep_rule_core_cut(
                    plan, params, bounds, sing, core, CV, CT, s, beta, ratio, dfp, keep, slots
                )
                keep = keep & ~dsc
            else:
                ncc = jnp.int32(0)
            nfk = jnp.int32(0)
            ind, v2, npass, o2 = select_top(keep, score, K)
            out = (
                CV[ind],
                CT[ind],
                v2,
                ovf | o2,
                jnp.maximum(npass_max, npass),
                n_ovf_levels + o2.astype(jnp.int32),
                score[ind],
                cut[ind],
                covf | co,
                jnp.maximum(ncand_max, nc),
            )
            return (out, (npass, cut.sum(), ncc, nfk)), short

        def level(carry, s):
            # A loop of at most one pass, not a ``lax.cond``: under ``vmap`` a cond runs both branches for every
            # model, but this loop runs only if K_few slots are short for some model of the batch. The pass
            # replaces the cells it read, or XLA would see that it never changes and move it in front of the loop.
            def all_slots(state):
                _, cells, _ = state
                out, _ = level_of(cells, s, K)
                return jnp.zeros((), bool), out[0], out

            out, short = level_of(carry, s, K_few)
            state = (short & (K_few < K), carry, out)
            return lax.while_loop(lambda state: state[0], all_slots, state)[2]

        carry, ys = lax.scan(level, carry, sides)
        V, T, valid, ovf, npass_max, n_ovf_levels, fscore, fcut, cut_ovf, ncand_max = carry
        npass_levels, ncut_levels, ncc_l, nfk_l = ys
        extra = {
            "n_core_cut_levels": jnp.concatenate(
                [jnp.asarray(ncc0, jnp.int32)[None], ncc_l.astype(jnp.int32)]
            ),
            "n_faint_keep_levels": jnp.concatenate(
                [jnp.asarray(nfk0, jnp.int32)[None], nfk_l.astype(jnp.int32)]
            ),
        }
        npass_levels = jnp.concatenate([npass[None], npass_levels])
        ncut_levels = jnp.concatenate([ncut0[None], ncut_levels])
        # cells the finish must resolve: valid and not proven empty
        need = valid & ~fcut
        n_need = need.sum()
        indn, vn, _, novf = select_top(need, fscore, plan.K_newton)
        fin_out = finish_fn(beta_live, ratio_live, V[indn], vn, dfp)
        return (
            fin_out
            | extra
            | {
                "overflow": ovf | novf,
                "newton_overflow": novf,
                "search_overflow": ovf,
                "cut_overflow": cut_ovf,
                "n_cut_cand_max": ncand_max,
                "n_kept_final": valid.sum(),
                "n_need_newton": n_need,
                "n_cut_final": (valid & fcut).sum(),
                "n_pass_levels": npass_levels,
                "n_cut_levels": ncut_levels,
                "n_pass_max": npass_max,
                "n_overflow_levels": n_ovf_levels,
                "final_V": V,
                "final_valid": valid,
                "final_cut": valid & fcut,
            }
        )

    return jax.vmap(per_source)(betas, ratios)
