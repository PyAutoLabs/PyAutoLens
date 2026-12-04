"""
The builders of the certified point solver's packaged tables (``data/*.npz``), kept so the tables can be rebuilt.

The solver never calls anything here: it reads the packaged tables (``tables.py``). The four builders are ports of
the research prototype's (``point_solver_robust/scripts``):

=============================  =====================================  ================================
builder                        prototype                              packaged file
=============================  =====================================  ================================
``build_tables``               ``solver_certified_jax.build_tables``  ``certified_jax_tables.npz``
``build_pie_tables``           ``pie_elliptical.build_pie_tables``    ``elliptical_tables.npz``
``build_nfwe_tables``          ``nfw_elliptical_bounds.build_tables`` ``nfw_tables.npz``
``build_lammin_table``         ``pie_lammin.build``                   ``pie_lammin_table.npz``
=============================  =====================================  ================================

Each returns the table dict and writes it with ``np.savez`` when ``path`` is given. ``mpmath`` (spherical NFW radial
parts, 30 digits) is imported inside the function that needs it. The elliptical builders take hours on a laptop
(hundreds of millions of autodiff evaluations); run them on a cluster. A rebuilt table should be compared with the
packaged one (``data/MANIFEST.json`` holds the per-array SHA-256 of the packaged arrays) before it replaces it.
"""

import math
import time

import numpy as np

import jax
import jax.numpy as jnp

from . import bounds as B
from . import kernels as KN


def _save(path, tab):
    if path is not None:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **tab)
    return tab


# ============================================================================ radial tables (spherical NFW, dPIE)
_N = B.N_X
X_GRID = B.X_LO * B.RHO ** np.arange(_N)


def _m_from_pq_np(P, Q):
    """sup_{|u|=1} |D^2 alpha[u,u]| for a spherical profile from P = T_rrr, Q = T_rtt (closed form)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    a = (P - Q) ** 2 - 4 * Q**2
    b = 2 * Q * (P - Q) + 4 * Q**2
    c = Q**2
    best = np.maximum(c, P**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = -b / (2 * a)
        vert = c - b**2 / (4 * a)
    ok = (a < 0) & (ts > 0) & (ts < 1)
    best = np.where(ok, np.maximum(best, vert), best)
    return np.sqrt(best)


def dpie_parts(r, ra, rs, b0):
    """dPIE (library dPIEMassB0Sph form) a, kappa, kappa', gamma: b0 rs/(rs-ra) [PIE(ra) - PIE(rs)],
    cancellation-free at large r."""
    r = np.asarray(r, float)
    K = b0 * rs / (rs - ra)
    Sa = np.sqrt(r * r + ra * ra)
    Ss = np.sqrt(r * r + rs * rs)
    dS = (rs * rs - ra * ra) / (Ss + Sa)
    a = K * r * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))
    kap = K * 0.5 * dS / (Sa * Ss)
    dkap = -K * 0.5 * r * dS * (Ss * Ss + Ss * Sa + Sa * Sa) / (Sa**3 * Ss**3)
    ga = 0.5 * r * r / (Sa * (Sa + ra) ** 2)
    gs = 0.5 * r * r / (Ss * (Ss + rs) ** 2)
    gam = K * (ga - gs)
    return a, kap, dkap, gam


def nfw_unit_parts(x):
    """Unit NFW (kappa_s = 1, rs = 1): a = 4 h(x)/x, kappa = 2 g(x), kappa' = 2 g'(x), gamma = 4h/x^2 - 2g, with
    mpmath at 30 digits."""
    import mpmath as mp

    mp.mp.dps = 30
    out = np.empty((4, len(x)))
    for k, xv in enumerate(np.asarray(x, float)):
        X = mp.mpf(xv)
        if abs(X - 1) < mp.mpf("1e-12"):
            X = X + mp.mpf("1e-12")
        if X < 1:
            f = mp.acosh(1 / X) / mp.sqrt(1 - X * X)
        else:
            f = mp.acos(1 / X) / mp.sqrt(X * X - 1)
        g = (1 - f) / (X * X - 1)
        h = mp.log(X / 2) + f
        dg = (-(1 - X * X * f) / X - 2 * X * (1 - f)) / (X * X - 1) ** 2
        a = 4 * h / X
        kap = 2 * g
        out[:, k] = [float(a), float(kap), float(2 * dg), float(a / X - kap)]
    return out


class RadialTable:
    """M, L, A on the unit log grid X_GRID, their monotone envelopes and the between-node safety factor."""

    def __init__(self, a, kap, dkap, gam, x_sing=B.X_LO):
        x = X_GRID
        P = 2 * dkap + 2 * gam / x
        Q = -2 * gam / x
        self.M = _m_from_pq_np(P, Q)
        self.L = np.maximum(np.abs(kap + gam), np.abs(kap - gam))
        self.A = np.abs(a)
        for name in ("M", "L", "A"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"non-finite {name} in radial table")
        self.M_up = np.maximum.accumulate(self.M[::-1])[::-1]
        self.L_up = np.maximum.accumulate(self.L[::-1])[::-1]
        self.A_up = np.maximum.accumulate(self.A[::-1])[::-1]
        self.A_dn = np.maximum.accumulate(self.A)
        lr = 0.0
        for v in (self.M, self.L, self.A):
            pos = v > 0
            w = np.log(np.where(pos, v, 1.0))
            dl = np.abs(np.diff(w))[(pos[1:] & pos[:-1])]
            lr = max(lr, float(dl.max()) if dl.size else 0.0)
        self.max_adjacent_log_ratio = lr
        self.safety = math.exp(2 * lr) * (1 + 1e-9)
        self.x_sing = float(x_sing)


def dpie_unit_table(ratio):
    a, kap, dkap, gam = dpie_parts(X_GRID, float(ratio), 1.0, 1.0)
    return RadialTable(a, kap, dkap, gam, x_sing=B.X_LO)


def nfw_unit_table():
    a, kap, dkap, gam = nfw_unit_parts(X_GRID)
    return RadialTable(a, kap, dkap, gam, x_sing=1e-6)


def _sie_constants_q(qs, n_phi=1801, n_psi=720):
    """Exact (autodiff) angular sups C_M, C_L, C_A per unit Einstein radius at axis ratios qs."""
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    pts = np.stack([np.sin(phis), np.cos(phis)], 1)
    psis = np.linspace(0.0, np.pi, n_psi, endpoint=False)
    uy, ux = np.sin(psis), np.cos(psis)

    def alpha(pt, q):
        ay, ax = KN.sie_frame(pt[0], pt[1], q, 1.0)
        return jnp.stack([ay, ax])

    J = jax.jit(jax.vmap(jax.jacfwd(alpha), in_axes=(0, None)))
    H = jax.jit(jax.vmap(jax.hessian(alpha), in_axes=(0, None)))
    A = jax.jit(jax.vmap(alpha, in_axes=(0, None)))
    CM, CL, CA = [], [], []
    for q in qs:
        h = np.asarray(H(pts, float(q)))
        v = (
            h[:, :, 0, 0, None] * uy**2
            + 2 * h[:, :, 0, 1, None] * uy * ux
            + h[:, :, 1, 1, None] * ux**2
        )
        CM.append(float(np.sqrt((v**2).sum(1)).max()))
        j = np.asarray(J(pts, float(q)))
        CL.append(float(np.linalg.norm(j, ord=2, axis=(1, 2)).max()))
        a = np.asarray(A(pts, float(q)))
        CA.append(float(np.hypot(a[:, 0], a[:, 1]).max()))
    return np.array(CM), np.array(CL), np.array(CA)


def build_tables(path=None):
    """The radial (spherical NFW, zero-core dPIE), cored-isothermal and SIE angular tables
    (``certified_jax_tables.npz``)."""
    t = {}
    nfw = nfw_unit_table()
    d0 = dpie_unit_table(0.0)
    for name, tab in (("nfw", nfw), ("d0", d0)):
        t[name + "_M_up"] = tab.M_up
        t[name + "_L_up"] = tab.L_up
        t[name + "_A_up"] = tab.A_up
        t[name + "_A_dn"] = tab.A_dn
        t[name + "_A_max"] = np.array(tab.A.max())
        t[name + "_safety"] = np.array(tab.safety)
        t[name + "_x_sing"] = np.array(tab.x_sing)
    t["nfw_a_u_cut"] = np.array(float(nfw_unit_parts(np.array([1e-6]))[0, 0]))
    # cored isothermal: unimodal M_u(x), peak x*
    xs = 10 ** np.linspace(-6, 6, 240001)
    M = np.asarray(B._pie_unit_M(jnp.asarray(xs)))
    k = int(np.argmax(M))
    inc = np.diff(M[: k + 1])
    dec = np.diff(M[k:])
    t["pie_unimodal_ok"] = np.array(
        bool((inc >= -1e-14 * M[k]).all() and (dec <= 1e-14 * M[k]).all())
    )
    lr = float(np.max(np.abs(np.diff(np.log(M[max(k - 2, 0) : k + 3])))))
    t["pie_x_star"] = np.array(xs[max(k - 1, 0)])
    t["pie_x_star_hi"] = np.array(xs[min(k + 1, len(xs) - 1)])
    t["pie_M_max"] = np.array(M[k] * math.exp(2 * lr) * (1 + 1e-9))
    # SIE angular constants vs axis ratio
    qs = np.exp(np.linspace(math.log(B.SIE_Q_MIN), 0.0, 2001))
    CM, CL, CA = _sie_constants_q(qs)
    t["sie_q"] = qs
    for name, v in (("CM", CM), ("CL", CL), ("CA", CA)):
        lr = np.abs(np.diff(np.log(v)))
        t["sie_" + name + "_node"] = v
        t["sie_" + name] = np.maximum(v[:-1], v[1:]) * np.exp(lr) * B.SIE_TABLE_SAFETY
    return _save(path, t)


# ============================================================================ elliptical dPIE pieces
def pie_t_nodes():
    t = np.zeros(B.PIE_N_T)
    t[1:] = B.PIE_T_LO * B.PIE_T_RHO ** np.arange(B.PIE_N_T - 1)
    return t


def pie_q_nodes():
    return np.exp(np.linspace(math.log(B.Q_MIN_ELLIPTICAL), 0.0, B.PIE_N_Q))


def _pie_unit_alpha(pt, q):
    ay, ax = KN.pie_frame(pt[0], pt[1], q, 1.0, 1.0)
    return jnp.stack([ay, ax])


def _dir_sup(H):
    """sup_{|u|=1} |H[:, u, u]| for H (n, 2 comp, 2, 2) symmetric in the last two: sampled at N_DIR values of
    2 theta plus the proven Lipschitz margin ||B|| pi / N_DIR."""
    a = 0.5 * (H[:, :, 0, 0] + H[:, :, 1, 1])
    b = 0.5 * (H[:, :, 0, 0] - H[:, :, 1, 1])
    cc = H[:, :, 0, 1]
    ph = np.linspace(0.0, 2 * np.pi, B.PIE_N_DIR, endpoint=False)
    best = np.zeros(H.shape[0])
    for p in ph:
        v = a + b * math.cos(p) + cc * math.sin(p)
        best = np.maximum(best, np.hypot(v[:, 0], v[:, 1]))
    s11 = (b * b).sum(1)
    s22 = (cc * cc).sum(1)
    s12 = (b * cc).sum(1)
    tr, det = s11 + s22, s11 * s22 - s12 * s12
    nB = np.sqrt(0.5 * (tr + np.sqrt(np.maximum(tr * tr - 4 * det, 0.0))))
    return best + nB * np.pi / B.PIE_N_DIR


def _pie_row(q, t, H_fn, J_fn, n_phi=B.PIE_N_PHI, chunk=400_000):
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    pts = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    M = np.empty(len(pts))
    L = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        P = jnp.asarray(pts[i : i + chunk])
        H = np.asarray(H_fn(P, float(q)))
        M[i : i + chunk] = _dir_sup(H)
        J = np.asarray(J_fn(P, float(q)))
        Js = 0.5 * (J + np.swapaxes(J, 1, 2))
        a_ = 0.5 * (Js[:, 0, 0] + Js[:, 1, 1])
        h_ = np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1])
        L[i : i + chunk] = np.abs(a_) + h_
    M = M.reshape(tt.shape)
    L = L.reshape(tt.shape)
    out = []
    for V in (M, L):
        pos = (V[:, 1:] > 0) & (V[:, :-1] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(V > 0, V, 1.0)), axis=1))
        lr_phi = np.where(pos, dl, 0.0).max(1)
        out.append(V.max(1) * np.exp(lr_phi))
        out.append(float(lr_phi.max()))
    return out[0], out[2], out[1], out[3]


def build_pie_tables(path=None, log=print):
    """m, l of shape (N_Q - 1, N_T) per q interval for the unit cored isothermal ellipsoid
    (``elliptical_tables.npz``)."""
    H_fn = jax.jit(jax.vmap(jax.hessian(_pie_unit_alpha), in_axes=(0, None)))
    J_fn = jax.jit(jax.vmap(jax.jacfwd(_pie_unit_alpha), in_axes=(0, None)))
    t0 = time.time()
    t = pie_t_nodes()
    t_extra = np.array([1e-6, 1e-5, 3e-5])
    qs = pie_q_nodes()
    m_rows, l_rows, info = [], [], []
    for k, q in enumerate(qs):
        m_t, l_t, lrm_phi, lrl_phi = _pie_row(q, t, H_fn, J_fn)
        m_e, l_e, _, _ = _pie_row(q, t_extra, H_fn, J_fn)
        m_t[0] = max(m_t[0], m_e.max())
        l_t[0] = max(l_t[0], l_e.max())
        lr_t = max(
            float(np.abs(np.diff(np.log(m_t[1:]))).max()),
            float(np.abs(np.diff(np.log(l_t[1:]))).max()),
        )
        tail_dec = bool(
            np.all(np.diff(m_t[-50:]) < 0) and np.all(np.diff(l_t[-50:]) < 0)
        )
        m_up = np.maximum.accumulate(m_t[::-1])[::-1] * math.exp(2 * lr_t)
        l_up = np.maximum.accumulate(l_t[::-1])[::-1] * math.exp(2 * lr_t)
        m_rows.append(m_up)
        l_rows.append(l_up)
        info.append((q, lrm_phi, lrl_phi, lr_t, tail_dec))
        if k % 20 == 0:
            log(
                f"  q {q:.4f}: phi log-ratio M {lrm_phi:.4f} L {lrl_phi:.4f}, t log-ratio {lr_t:.4f}, "
                f"tail decreasing {tail_dec} ({time.time() - t0:.0f} s)"
            )
    m_rows, l_rows = np.array(m_rows), np.array(l_rows)
    tab = {}
    for name, R in (("m", m_rows), ("l", l_rows)):
        lr_q = np.abs(np.diff(np.log(R), axis=0))
        tab["pie_" + name] = (
            np.maximum(R[:-1], R[1:]) * np.exp(lr_q) * B.PIE_TABLE_SAFETY
        )
        tab["pie_" + name + "_node"] = R
    info = np.array(info, float)
    tab.update(
        pie_q=qs,
        pie_t=t,
        pie_info=info,
        pie_build_s=np.array(time.time() - t0),
        pie_tail_decreasing=np.array(bool(info[:, 4].all())),
    )
    return _save(path, tab)


# ============================================================================ elliptical NFW
def nfwe_t_nodes():
    return B.NFWE_T_LO * B.NFWE_T_RHO ** np.arange(B.NFWE_N_T)


def nfwe_q_nodes():
    return np.exp(np.linspace(math.log(B.Q_MIN_ELLIPTICAL), 0.0, B.NFWE_N_Q))


def _nfwe_unit_alpha(pt, q):
    ax, ay = KN.nfw_frame(pt[1], pt[0], q)  # pt = (y', x')
    return jnp.stack([ay, ax])


def _nfwe_fns():
    A = jax.jit(jax.vmap(_nfwe_unit_alpha, in_axes=(0, None)))
    H = jax.jit(jax.vmap(jax.hessian(_nfwe_unit_alpha), in_axes=(0, None)))
    J = jax.jit(jax.vmap(jax.jacfwd(_nfwe_unit_alpha), in_axes=(0, None)))
    return A, H, J


def _fd_derivs(A_fn, pts, q, h):
    """4th-order central differences of the kernel: J (n,2,2), H (n,2,2,2) at pts (n,2) (y', x')."""
    f = lambda P: np.asarray(A_fn(jnp.asarray(P), float(q)))
    n = len(pts)
    J = np.zeros((n, 2, 2))
    H = np.zeros((n, 2, 2, 2))
    E = np.eye(2)
    for i in range(2):
        ei = E[i] * h
        fp1, fm1, fp2, fm2 = f(pts + ei), f(pts - ei), f(pts + 2 * ei), f(pts - 2 * ei)
        J[:, :, i] = (8 * (fp1 - fm1) - (fp2 - fm2)) / (12 * h)
        H[:, :, i, i] = (-fp2 + 16 * fp1 - 30 * f(pts) + 16 * fm1 - fm2) / (12 * h * h)
    a = lambda s1, s2: f(pts + s1 * E[0] * h + s2 * E[1] * h)
    Hxy = (a(1, 1) - a(1, -1) - a(-1, 1) + a(-1, -1)) / (4 * h * h)
    H[:, :, 0, 1] = H[:, :, 1, 0] = Hxy
    return J, H


def _nfwe_point_values(fns, pts, q):
    """Exact (autodiff; FD next to a focus) M, L, A at pts."""
    A_fn, H_fn, J_fn = fns
    pts = np.asarray(pts, float)
    P = jnp.asarray(pts)
    H = np.array(H_fn(P, float(q)))
    J = np.array(J_fn(P, float(q)))
    al = np.array(A_fn(P, float(q)))
    e = math.sqrt((1 - q) * (1 + q))
    if e > 0:
        df = np.minimum(
            np.hypot(pts[:, 1] - e, pts[:, 0]), np.hypot(pts[:, 1] + e, pts[:, 0])
        )
        near = df < B.NFWE_FOCAL_FD
        if near.any():
            Jf, Hf = _fd_derivs(A_fn, pts[near], q, 1e-3 * B.NFWE_FOCAL_FD * 10)
            J[near], H[near] = Jf, Hf
    M = _dir_sup(H)
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    a_ = 0.5 * (Js[:, 0, 0] + Js[:, 1, 1])
    h_ = np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1])
    L = np.abs(a_) + h_
    A = np.hypot(al[:, 0], al[:, 1])
    return M, L, A


def _nfwe_row(fns, q, t, n_phi=B.NFWE_N_PHI, chunk=200_000):
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    pts = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    M = np.empty(len(pts))
    L = np.empty(len(pts))
    A = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        M[i : i + chunk], L[i : i + chunk], A[i : i + chunk] = _nfwe_point_values(
            fns, pts[i : i + chunk], q
        )
    out = []
    for V in (M.reshape(tt.shape), L.reshape(tt.shape), A.reshape(tt.shape)):
        if not np.all(np.isfinite(V)):
            raise ValueError(f"non-finite table value at q {q}")
        pos = (V[:, 1:] > 0) & (V[:, :-1] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(V > 0, V, 1.0)), axis=1))
        lr_phi = np.where(pos, dl, 0.0).max(1)
        out.append((V.max(1) * np.exp(lr_phi), float(lr_phi.max())))
    return out


def build_nfwe_tables(path=None, log=print):
    """m, l, a_up, a_dn of shape (N_Q - 1, N_T) per q interval for the unit elliptical NFW (``nfw_tables.npz``)."""
    fns = _nfwe_fns()
    N_T = B.NFWE_N_T
    t0 = time.time()
    t = nfwe_t_nodes()
    qs = nfwe_q_nodes()
    rows = {k: [] for k in ("m", "l", "a_up", "a_dn")}
    info = []
    for k, q in enumerate(qs):
        (m_t, lrm), (l_t, lrl), (a_t, lra) = _nfwe_row(fns, q, t)
        tail_dec = bool(
            np.all(np.diff(m_t[-30:]) < 0)
            and np.all(np.diff(l_t[-30:]) < 0)
            and np.all(np.diff(a_t[-30:]) < 0)
        )
        lr_t = 0.0
        loc = {}
        for name, v in (("m", m_t), ("l", l_t), ("a", a_t)):
            lr = np.abs(np.diff(np.log(v)))
            lr_t = max(lr_t, float(lr.max()))
            pad = np.concatenate([[lr[0]] * 2, lr, [lr[-1]] * 3])
            loc[name] = np.exp(
                2 * np.max(np.stack([pad[j : j + N_T] for j in range(5)]), 0)
            )
        rows["m"].append(np.maximum.accumulate((m_t * loc["m"])[::-1])[::-1])
        rows["l"].append(np.maximum.accumulate((l_t * loc["l"])[::-1])[::-1])
        rows["a_up"].append(np.maximum.accumulate((a_t * loc["a"])[::-1])[::-1])
        rows["a_dn"].append(np.maximum.accumulate(a_t * loc["a"]))
        info.append((q, lrm, lrl, lra, lr_t, tail_dec))
        if k % 10 == 0:
            log(
                f"  q {q:.4f}: phi log-ratio M {lrm:.4f} L {lrl:.4f} A {lra:.4f}, t log-ratio {lr_t:.4f}, "
                f"tail decreasing {tail_dec} ({time.time() - t0:.0f} s)"
            )
    tab = {}
    for name, R in rows.items():
        R = np.array(R)
        lr_q = np.abs(np.diff(np.log(R), axis=0))
        tab["nfwe_" + name] = (
            np.maximum(R[:-1], R[1:]) * np.exp(lr_q) * B.NFWE_TABLE_SAFETY
        )
        tab["nfwe_" + name + "_node"] = R
    info = np.array(info, float)
    tab.update(
        nfwe_q=qs,
        nfwe_t=t,
        nfwe_info=info,
        nfwe_build_s=np.array(time.time() - t0),
        nfwe_tail_decreasing=np.array(bool(info[:, 5].all())),
    )
    return _save(path, tab)


# ============================================================================ lambda_min of the cored isothermal ellipsoid
def lammin_t_nodes():
    t = np.zeros(B.LAMMIN_N_T)
    t[1:] = B.LAMMIN_T_LO * B.LAMMIN_T_RHO ** np.arange(B.LAMMIN_N_T - 1)
    return t


def _lammin_row(J_fn, q, t):
    phis = np.linspace(0.0, 0.5 * np.pi, B.LAMMIN_N_PHI)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    P = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    J = np.asarray(J_fn(jnp.asarray(P), float(q)))
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    a = 0.5 * (Js[:, 0, 0] + Js[:, 1, 1])
    h = np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1])
    lm, asym = a - h, np.abs(J[:, 0, 1] - J[:, 1, 0])
    lm = lm.reshape(tt.shape)
    pos = lm > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = np.abs(np.diff(np.log(np.where(pos, lm, 1.0)), axis=1))
    dl = np.where(pos[:, 1:] & pos[:, :-1], dl, 0.0)
    lr_phi = dl.max(1)
    v = np.where(pos.all(1), lm.min(1) / np.exp(lr_phi), 0.0)
    return v, float(lr_phi.max()), float(asym.max())


def build_lammin_table(path=None, log=print):
    """g(q, t), a lower bound on lambda_min(D alpha) of the unit cored isothermal ellipsoid over |y| <= t
    (``pie_lammin_table.npz``)."""
    J_fn = jax.jit(jax.vmap(jax.jacfwd(_pie_unit_alpha), in_axes=(0, None)))
    t0 = time.time()
    t = lammin_t_nodes()
    qs = pie_q_nodes()
    rows, info = [], []
    for k, q in enumerate(qs):
        v, lrp, asym = _lammin_row(J_fn, q, t)
        cm = np.minimum.accumulate(v)
        pos = cm > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(pos, cm, 1.0))))
        lr_t = float(np.where(pos[1:] & pos[:-1], dl, 0.0).max())
        rows.append(np.where(pos, cm / math.exp(2 * lr_t), 0.0))
        info.append((q, lrp, lr_t, asym, float(v[0]), float(v.min())))
        if k % 20 == 0:
            log(
                f"  q {q:.4f}: g(0) {v[0]:.4g}, min over t {v.min():.3g}, phi lr {lrp:.4f}, t lr {lr_t:.4f}, "
                f"asym {asym:.1e} ({time.time() - t0:.0f} s)"
            )
    R = np.array(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_q = np.abs(np.diff(np.log(np.where(R > 0, R, 1.0)), axis=0))
    lr_q = np.where((R[1:] > 0) & (R[:-1] > 0), lr_q, 0.0)
    tab = {
        "g": np.minimum(R[:-1], R[1:]) / np.exp(lr_q) / B.LAMMIN_TABLE_SAFETY,
        "g_node": R,
        "q": qs,
        "t": t,
        "info": np.array(info),
        "build_s": np.array(time.time() - t0),
    }
    log(
        f"lammin table built in {time.time() - t0:.0f} s; min g over the table {tab['g'].min():.3g}"
    )
    return _save(path, tab)
