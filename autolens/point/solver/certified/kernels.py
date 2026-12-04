"""
Stacked deflection kernels of the certified point solver (JAX).

This module imports ``jax`` at module level. It is only ever imported from inside ``CertifiedPointSolver``
methods, never at ``import autolens``. It does not change ``jax.config``; the solver requires fp64
(``jax_enable_x64``) and checks it at the start of a solve.

The parameters of every family are stacked (one array per parameter, one row per profile), so one kernel call
evaluates every profile of a family at every point. The kernels are the library's formulas written in
cancellation-free form where the library's form loses digits; each is checked against the library's own
``deflections_yx_2d_from`` away from centres and foci.

Families (``adapters`` maps the library classes onto them):

- ``sis``    singular isothermal sphere: ``c (n, 2), b (n,)``;
- ``sie``    singular isothermal ellipsoid (the library ``Isothermal``): ``c, b, q, phi`` (phi in degrees);
- ``dpie``   spherical dPIE: ``c, ra, rs, b0``;
- ``nfw``    spherical NFW: ``c, ks, rs``;
- ``pie``    cored isothermal ellipsoid with a signed amplitude, the pieces of an elliptical dPIE:
             ``c, q, phi, core, amp`` (and ``pair``, the index of a cored pair's partner, -1 for none);
- ``nfwe``   elliptical NFW: ``c, q, phi, ks, rs``;
- ``shear``  external shear: ``g1, g2``.

The elliptical NFW kernel (``nfw_frame``) is the stable closed form of Heyrovsky & Karamazov (2024) in complex
form: every term vanishes at both foci, so the quotient is accurate to round-off up to the foci, and the analytic
limit is used at the foci exactly. Its Jacobian under ``jax.jacfwd`` (``nfw_frame_j``, a ``jax.custom_jvp``) is
Keeton's (2001) one-dimensional integrals with a fixed tanh-sinh rule for xi < ``XI_Q`` (regular at the foci) and
autodiff of the closed form beyond; the value is the stable kernel's, bit for bit.
"""

import math

import numpy as np

import jax
import jax.numpy as jnp


# ============================================================================ spherical NFW
def _nfw_h(x):
    """NFW h(x) = ln(x/2) + f(x), stable for all x > 0 (x < 0.5: cancellation-free form)."""
    u = 1.0 - x * x
    # (a) small x: h = ln(2/x) x^2/((1+s)s) + log1p(-x^2/(2(1+s)))/s, s = sqrt(1-x^2)
    xa = jnp.clip(x, 1e-300, 0.5)
    s = jnp.sqrt(1.0 - xa * xa)
    h_small = (
        jnp.log(2.0 / xa) * xa * xa / ((1.0 + s) * s)
        + jnp.log1p(-xa * xa / (2.0 * (1.0 + s))) / s
    )
    # (b) near x = 1: f = 1 + u g(u), g = sum u^k / (2k + 3)
    un = jnp.clip(u, -0.1, 0.1)
    g = 1.0 / (2.0 * 24 + 3.0)
    for k in range(23, -1, -1):
        g = g * un + 1.0 / (2.0 * k + 3.0)
    xn = jnp.clip(x, 0.9, 1.1)
    h_near = jnp.log(xn / 2.0) + 1.0 + un * g
    # (c) x in [0.5, 1) outside the window: arccosh(1/x)/sqrt(1-x^2)
    xl = jnp.clip(x, 0.5, 0.999)
    h_lo = jnp.log(xl / 2.0) + jnp.arccosh(1.0 / xl) / jnp.sqrt(1.0 - xl * xl)
    # (d) x > 1 outside the window: arccos(1/x)/sqrt(x^2-1)
    xg = jnp.maximum(x, 1.001)
    h_hi = jnp.log(xg / 2.0) + jnp.arccos(1.0 / xg) / jnp.sqrt(xg * xg - 1.0)
    near = jnp.abs(u) < 0.1
    return jnp.where(
        x < 0.5, h_small, jnp.where(near, h_near, jnp.where(x < 1.0, h_lo, h_hi))
    )


# ============================================================================ isothermal ellipsoid
def sie_frame(dy, dx, q, b):
    """
    The library ``Isothermal`` deflection in the profile frame, (alpha_y', alpha_x'); b = einstein_radius.

    No softening; exactly 0 at the centre (double-where, finite gradient), as PyAutoGalaxy #769.
    """
    one_minus_q2 = 1.0 - q * q
    small = one_minus_q2 < 1.0e-4
    s = jnp.sqrt(jnp.where(small, 1.0, one_minus_q2))
    b_resc = b / (1.0 + q)  # einstein_radius_rescaled: (3-slope)/(1+q) * b
    factor = 2.0 * b_resc * q / s
    psi2 = q * q * dx * dx + dy * dy
    is_c = psi2 == 0.0
    psi = jnp.sqrt(jnp.where(is_c, 1.0, psi2))
    ay = factor * jnp.arctanh(
        jnp.where(small, 0.0, s * dy / psi)
    )  # double-where: no NaN derivative at q = 1
    ax = factor * jnp.arctan(jnp.where(small, 0.0, s * dx / psi))
    ty, tx = dy / psi, dx / psi
    uy, ux = one_minus_q2 * ty * ty, -one_minus_q2 * tx * tx
    sy = ty * (1.0 + uy * (1.0 / 3.0 + uy * (1.0 / 5.0 + uy / 7.0)))
    sx = tx * (1.0 + ux * (1.0 / 3.0 + ux * (1.0 / 5.0 + ux / 7.0)))
    f2 = 2.0 * b_resc * q
    return (
        jnp.where(is_c, 0.0, jnp.where(small, f2 * sy, ay)),
        jnp.where(is_c, 0.0, jnp.where(small, f2 * sx, ax)),
    )


# ============================================================================ cored isothermal ellipsoid (pie)
def pie_frame(dy, dx, q, c, amp):
    """
    Cored isothermal ellipsoid (Kassiola & Kovner PIE, b0 = amp, core c > 0) in the profile frame:
    (alpha_y', alpha_x'). Cancellation-free arctan / arctanh form (Keeton 2001's softened isothermal ellipsoid with
    core s = 2 c / (1 + q)); regular everywhere for c > 0.
    """
    s = 2.0 * c / (1.0 + q)
    e2 = 1.0 - q * q
    small = e2 < 1.0e-4
    e = jnp.sqrt(jnp.where(small, 1.0, e2))
    psi = jnp.sqrt(q * q * (s * s + dx * dx) + dy * dy)
    zy = dy / (psi + q * q * s)
    zx = dx / (psi + s)
    A = amp * 2.0 * q / (1.0 + q)
    ay = A * jnp.arctanh(jnp.where(small, 0.0, e * zy)) / e
    ax = A * jnp.arctan(jnp.where(small, 0.0, e * zx)) / e
    uy, ux = e2 * zy * zy, -e2 * zx * zx
    sy = zy * (1.0 + uy * (1.0 / 3.0 + uy * (1.0 / 5.0 + uy / 7.0)))
    sx = zx * (1.0 + ux * (1.0 / 3.0 + ux * (1.0 / 5.0 + ux / 7.0)))
    return jnp.where(small, A * sy, ay), jnp.where(small, A * sx, ax)


def pie_defl(c_yx, q, phi_deg, core, amp, X):
    """Stacked pie pieces: c_yx (n,2), q, phi_deg, core, amp (n,) at X (N,2) -> (n, N, 2) (y, x)."""
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - c_yx[:, None, 0], x - c_yx[:, None, 1]
    ph = jnp.deg2rad(phi_deg)[:, None]
    cs, sn = jnp.cos(ph), jnp.sin(ph)
    xr = cs * dx + sn * dy
    yr = -sn * dx + cs * dy
    ay, ax = pie_frame(yr, xr, q[:, None], core[:, None], amp[:, None])
    return jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


# ============================================================================ elliptical NFW: stable kernel
S_SW = 0.1  # stable form for s = sqrt(1 - xi^2) > S_SW, plain closed form otherwise
SIG_SER = 0.1  # F(xi) series for |1 - xi^2| < SIG_SER (plain branch)
N_SER = 26


def _F_plain(xi):
    """F(xi) for xi >= sqrt(1 - S_SW^2) (> 0.99): series near 1, arctanh / arctan otherwise."""
    sig = (1.0 - xi) * (1.0 + xi)
    sn = jnp.clip(sig, -SIG_SER, SIG_SER)
    f = 1.0 / (2.0 * N_SER + 1.0)
    for k in range(N_SER - 1, -1, -1):
        f = f * sn + 1.0 / (2.0 * k + 1.0)
    sl = jnp.sqrt(jnp.maximum(sig, SIG_SER))
    f_lo = jnp.arctanh(jnp.minimum(sl, 1.0 - 1e-16)) / sl
    tg = jnp.sqrt(jnp.maximum(-sig, SIG_SER))
    f_hi = jnp.arctan(tg) / tg
    return jnp.where(jnp.abs(sig) < SIG_SER, f, jnp.where(sig > 0, f_lo, f_hi))


def _norm(x1, x2):
    """|z|; the plain sqrt(x1^2 + x2^2) wherever x1^2 + x2^2 does not underflow, a scaled form below ~1e-145."""
    r2 = x1 * x1 + x2 * x2
    m = jnp.maximum(jnp.abs(x1), jnp.abs(x2))
    ms = jnp.where(m > 0, m, 1.0)
    scaled = ms * jnp.sqrt((x1 / ms) ** 2 + (x2 / ms) ** 2)
    return jnp.where(r2 > 1e-290, jnp.sqrt(jnp.where(r2 > 1e-290, r2, 1.0)), scaled)


def _geom(x1, x2, q, e2):
    r = _norm(x1, x2)
    u1, u2 = x1 / r, x2 / r
    lam = 0.5 * jnp.log1p(e2 * u2 * u2 / (q * q))  # ln(xi / r)
    xi = r * jnp.sqrt(1.0 + e2 * u2 * u2 / (q * q))
    f3 = jnp.arctan(u1 * u2 * (e2 / (1.0 + q)) / (q * u1 * u1 + u2 * u2))
    return r, lam, xi, f3


def _n_stable(x1, x2, q, e2, e):
    """(Re N, Im N), cancellation-free form, for s = sqrt(1 - xi^2) > S_SW."""
    r, lam, xi, f3 = _geom(x1, x2, q, e2)
    lnxi = jnp.log(r) + lam
    lq1 = jnp.log1p(q)
    s = jnp.sqrt((1.0 - xi) * (1.0 + xi))
    dxe = (x1 - e) * (x1 + e) + x2 * x2 / (
        q * q
    )  # xi^2 - e^2, accurate next to either focus
    ds = -dxe / (s + q)  # s - q
    dpsi = (q * jnp.log1p(ds / (1.0 + q)) - ds * lq1) / (q * s)
    k = lnxi * ds / (q * s) + dpsi
    nr = k * q * q * x1 - q * (x1 * lam - x2 * f3)
    ni = k * x2 - (e2 * x2 / q) * (lnxi - lq1) - q * (x2 * lam + x1 * f3)
    return nr, ni


def _n_plain(x1, x2, q, e2):
    """(Re N, Im N), the closed form N = F(xi) A + q z [ln|z| - ln(1+q) - i f3] (used for s <= S_SW)."""
    r, lam, xi, f3 = _geom(x1, x2, q, e2)
    F = _F_plain(xi)
    lr = jnp.log(r) - jnp.log1p(q)
    nr = q * q * x1 * F + q * (x1 * lr + x2 * f3)
    ni = x2 * F + q * (x2 * lr - x1 * f3)
    return nr, ni


def nfw_frame(x1, x2, q):
    """
    Unit elliptical NFW (kappa_s = 1, r_s = 1) in its frame: (alpha_x', alpha_y') at (x1, x2) = (x', y').
    q in (0, 1] (broadcastable). Exactly 0 at the centre; the analytic limit at the foci.
    """
    e2 = (1.0 - q) * (1.0 + q)
    e = jnp.where(
        e2 > 0, jnp.sqrt(jnp.where(e2 > 0, e2, 1.0)), 0.0
    )  # finite d/dq at q = 1
    is_c = (x1 == 0.0) & (x2 == 0.0)
    is_f = (x2 == 0.0) & (jnp.abs(x1) == e) & (e2 > 0)
    bad = is_c | is_f
    x1s = jnp.where(
        bad, 0.5, x1
    )  # double-where: finite values and gradients at the special points
    x2s = jnp.where(bad, 0.5, x2)
    r0 = _norm(x1s, x2s)
    xi0 = r0 * jnp.sqrt(1.0 + e2 * (x2s / r0) ** 2 / (q * q))
    stab = (1.0 - xi0) * (1.0 + xi0) > S_SW * S_SW
    # each branch on its own safe inputs (no NaN / inf in the unselected branch, so derivatives stay finite)
    nr_s, ni_s = _n_stable(
        jnp.where(stab, x1s, 0.05), jnp.where(stab, x2s, 0.01), q, e2, e
    )
    nr_p, ni_p = _n_plain(jnp.where(stab, 2.0, x1s), jnp.where(stab, 1.0, x2s), q, e2)
    nr = jnp.where(stab, nr_s, nr_p)
    ni = jnp.where(stab, ni_s, ni_p)
    # --- divide by (z - e)(z + e)
    ar, ai = x1s - e, x2s
    br, bi = x1s + e, x2s
    dr = ar * br - ai * bi
    di = ar * bi + ai * br
    # complex division (N)/(D) with scaling (Smith)
    big = jnp.abs(dr) >= jnp.abs(di)
    t = jnp.where(big, di / jnp.where(big, dr, 1.0), dr / jnp.where(big, 1.0, di))
    den = jnp.where(big, dr + di * t, di + dr * t)
    wr = jnp.where(big, nr + ni * t, nr * t + ni) / den
    wi = jnp.where(big, ni - nr * t, ni * t - nr) / den
    ax = 4.0 * wr
    ay = -4.0 * wi
    # foci: analytic limit
    qq = jnp.where(e2 > 0, q, 0.5)
    es = jnp.where(e2 > 0, e, 0.5)
    af = (2.0 * es / qq) * (jnp.log((1.0 + qq) / es) - qq / (1.0 + qq))
    ax = jnp.where(is_c, 0.0, jnp.where(is_f, jnp.sign(x1) * af, ax))
    ay = jnp.where(bad, 0.0, ay)
    return ax, ay


# ============================================================================ elliptical NFW: accurate Jacobian
R_TINY = 1e-80  # within R_TINY of the centre the Jacobian at (R_TINY, 0) is returned (convention)
XI_Q = 2.0  # quadrature Jacobian for xi < XI_Q; autodiff of the closed form beyond
H_QUAD, T_QUAD = 1.0 / 20.0, 4.2  # 169 nodes (symmetric integer grid)
SIG_G = 0.3  # series for g, g' when |1 - xi^2| < SIG_G
N_GSER = 48


def _ts_nodes():
    K = int(round(T_QUAD / H_QUAD))
    t = np.arange(-K, K + 1) * H_QUAD
    s = 0.5 * np.pi * np.sinh(t)
    u = 1.0 / (1.0 + np.exp(-2.0 * s))  # (1 + tanh s) / 2, accurate near 0
    w = H_QUAD * 0.5 * np.pi * np.cosh(t) / (2.0 * np.cosh(s) ** 2)
    keep = (u > 0) & (w > 0)
    return u[keep], w[keep]


U_Q, W_Q = _ts_nodes()
N_QUAD = len(U_Q)


def g_and_dg(xi):
    """NFW g(x) = (1 - F(x)) / (x^2 - 1) and g'(x); series in sigma = 1 - x^2 for |sigma| < SIG_G."""
    sig = (1.0 - xi) * (1.0 + xi)
    sn = jnp.clip(sig, -SIG_G, SIG_G)
    g = 0.0 * sn
    dgs = 0.0 * sn  # dg / d sigma
    for k in range(N_GSER, 0, -1):  # g = sum_{k>=1} sigma^(k-1)/(2k+1)
        g = g * sn + 1.0 / (2.0 * k + 1.0)
    for k in range(N_GSER, 1, -1):  # dg/dsigma = sum_{k>=2} (k-1) sigma^(k-2)/(2k+1)
        dgs = dgs * sn + (k - 1.0) / (2.0 * k + 1.0)
    xs = jnp.where(
        jnp.abs(sig) < SIG_G, 1.0, xi
    )  # double-where: the closed form never sees xi ~ 1
    xs = jnp.where(
        xs < 1.0,
        jnp.minimum(xs, math.sqrt(1 - SIG_G)),
        jnp.maximum(xs, math.sqrt(1 + SIG_G)),
    )
    sgc = (1.0 - xs) * (1.0 + xs)
    sl = jnp.sqrt(jnp.abs(sgc))
    F_lo = jnp.log((1.0 + sl) / xs) / sl  # arccosh(1/x)/sqrt(1-x^2), x < 1
    F_hi = jnp.arctan(sl) / sl  # arccos(1/x)/sqrt(x^2-1)
    F = jnp.where(sgc > 0, F_lo, F_hi)
    gc = (1.0 - F) / (xs * xs - 1.0)
    dgc = (-(1.0 - xs * xs * F) / xs - 2.0 * xs * (1.0 - F)) / (xs * xs - 1.0) ** 2
    ser = jnp.abs(sig) < SIG_G
    return jnp.where(ser, g, gc), jnp.where(ser, -2.0 * xi * dgs, dgc)


def jac_quad(x1, x2, q):
    """
    (J11, J12, J21, J22) = d(alpha_x', alpha_y')/d(x1, x2) of the unit profile by Keeton's integrals (fixed
    tanh-sinh). Regular at the foci; used for xi < XI_Q.
    """
    e2 = (1.0 - q) * (1.0 + q)
    u = jnp.asarray(U_Q)
    wq = jnp.asarray(W_Q)
    X1, X2, Q, E2 = (v[..., None] for v in (x1, x2, q + 0.0 * x1, e2 + 0.0 * x1))
    w = 1.0 - E2 * u
    xi2 = u * (X1 * X1 + X2 * X2 / w)
    xi = jnp.sqrt(xi2)
    g, dg = g_and_dg(xi)
    kap = 2.0 * g
    dkap = dg / xi  # d kappa / d(xi^2) = 2 g'(xi) / (2 xi)
    sw = jnp.sqrt(w)
    J0 = (wq * kap / sw).sum(-1)
    J1 = (wq * kap / (w * sw)).sum(-1)
    uk = wq * u * dkap
    K0 = (uk / sw).sum(-1)
    K1 = (uk / (w * sw)).sum(-1)
    K2 = (uk / (w * w * sw)).sum(-1)
    q_ = q + 0.0 * x1
    j11 = 2.0 * q_ * x1 * x1 * K0 + q_ * J0
    j22 = 2.0 * q_ * x2 * x2 * K2 + q_ * J1
    j12 = 2.0 * q_ * x1 * x2 * K1
    return j11, j12, j12, j22


def _raw(x1, x2, q):
    return nfw_frame(x1, x2, q)


@jax.custom_jvp
def nfw_frame_j(x1, x2, q):
    """Same values as ``nfw_frame`` (bit for bit); derivatives: Keeton's integrals for xi < XI_Q."""
    return _raw(x1, x2, q)


@nfw_frame_j.defjvp
def _nfw_frame_j_jvp(primals, tangents):
    x1, x2, q = primals
    t1, t2, tq = tangents
    x1, x2, q = jnp.broadcast_arrays(
        *(jnp.asarray(v, jnp.float64) for v in (x1, x2, q))
    )
    t1, t2, tq = (
        jnp.broadcast_to(jnp.asarray(t, jnp.float64), x1.shape) for t in (t1, t2, tq)
    )
    out = _raw(x1, x2, q)
    centre = jnp.maximum(jnp.abs(x1), jnp.abs(x2)) < R_TINY  # incl. the exact centre
    r = _norm(x1, x2)
    ur = jnp.where(r > 0, x2 / jnp.where(r > 0, r, 1.0), 0.0)
    xi = r * jnp.sqrt(1.0 + ur * ur * (1.0 - q * q) / (q * q))
    near = (xi < XI_Q) & ~centre
    # far branch: autodiff of the closed form (on safe inputs inside the near region and at the centre)
    f1 = jnp.where(near, 3.0, jnp.where(centre, R_TINY, x1))
    f2 = jnp.where(near, 0.0, jnp.where(centre, 0.0, x2))
    _, (fx_t, fy_t) = jax.jvp(_raw, (f1, f2, q), (t1, t2, tq))
    # near branch: quadrature Jacobian in x, autodiff of the closed form in q (q-derivatives are not certified)
    n1 = jnp.where(near, x1, 0.5)
    n2 = jnp.where(near, x2, 0.3)
    j11, j12, j21, j22 = jac_quad(n1, n2, q)
    _, (qx_t, qy_t) = jax.jvp(
        _raw, (n1, n2, q), (jnp.zeros_like(t1), jnp.zeros_like(t2), tq)
    )
    nx_t = j11 * t1 + j12 * t2 + qx_t
    ny_t = j21 * t1 + j22 * t2 + qy_t
    return out, (jnp.where(near, nx_t, fx_t), jnp.where(near, ny_t, fy_t))


def nfw_defl_j(c_yx, q, phi_deg, ks, rs, X):
    """Stacked elliptical NFWs: c_yx (n,2), q, phi_deg, ks, rs (n,) at X (N,2) -> (n, N, 2) (y, x), with the
    accurate Jacobian under JAX autodiff."""
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - c_yx[:, None, 0], x - c_yx[:, None, 1]
    ph = jnp.deg2rad(phi_deg)[:, None]
    cs, sn = jnp.cos(ph), jnp.sin(ph)
    rsb = rs[:, None]
    xr = (cs * dx + sn * dy) / rsb
    yr = (-sn * dx + cs * dy) / rsb
    ax, ay = nfw_frame_j(xr, yr, jnp.broadcast_to(q[:, None], xr.shape))
    amp = (ks * rs)[:, None]
    ax, ay = amp * ax, amp * ay
    return jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


# ============================================================================ stacked deflections
def deflections_parts(params, X):
    """Per-family contributions: dict family -> (n_f, N, 2) (shear: (1, N, 2)), profile units."""
    X = jnp.asarray(X)
    out = {}
    y, x = X[None, :, 0], X[None, :, 1]
    p = params.get("sis")
    if p is not None and p["b"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        r2 = dy * dy + dx * dx  # 0 at the centre
        is_c = r2 == 0.0
        f = jnp.where(is_c, 0.0, p["b"][:, None] / jnp.sqrt(jnp.where(is_c, 1.0, r2)))
        out["sis"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("sie")
    if p is not None and p["b"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        ph = jnp.deg2rad(p["phi"])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        xr = cs * dx + sn * dy
        yr = -sn * dx + cs * dy
        ay, ax = sie_frame(yr, xr, p["q"][:, None], p["b"][:, None])
        out["sie"] = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
    p = params.get("dpie")
    if p is not None and p["b0"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
        r2 = dy * dy + dx * dx
        is_c = (r2 + ra * ra) == 0.0
        r2s = jnp.where(is_c, 1.0, r2)  # double-where, 0 at a zero-core centre
        Sa, Ss = jnp.sqrt(r2s + ra * ra), jnp.sqrt(r2s + rs * rs)
        dS = (rs * rs - ra * ra) / (Ss + Sa)
        K = b0 * rs / (rs - ra)
        f = K * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))  # a / r
        f = jnp.where(is_c, 0.0, f)
        out["dpie"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("nfw")
    if p is not None and p["ks"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        rs, ks = p["rs"][:, None], p["ks"][:, None]
        r = jnp.sqrt(dy * dy + dx * dx)
        xx = r / rs
        xs = jnp.maximum(xx, 1e-150)
        f = jnp.where(
            xx > 0, 4.0 * ks * _nfw_h(xs) / (xs * xs), 0.0
        )  # a / r = 4 ks h / x^2 (regular at 0)
        out["nfw"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        out["pie"] = pie_defl(p["c"], p["q"], p["phi"], p["core"], p["amp"], X)
    p = params.get("nfwe")
    if p is not None and p["ks"].shape[0]:
        out["nfwe"] = nfw_defl_j(p["c"], p["q"], p["phi"], p["ks"], p["rs"], X)
    p = params.get("shear")
    if p is not None and p["g1"].shape[0]:
        g1, g2 = jnp.sum(p["g1"]), jnp.sum(p["g2"])
        ay = g2 * X[:, 1] - g1 * X[:, 0]
        ax = g1 * X[:, 1] + g2 * X[:, 0]
        out["shear"] = jnp.stack([ay, ax], -1)[None]
    return out


def deflections(params, X):
    """sum_p alpha_p (profile units) at X (N,2), (y, x). Stacked kernels, one per family."""
    X = jnp.asarray(X)
    out = jnp.zeros_like(X)
    for fam, v in deflections_parts(params, X).items():
        out = out + v.sum(0)
    return out
