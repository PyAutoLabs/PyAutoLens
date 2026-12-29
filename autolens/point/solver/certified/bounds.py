"""
Interpolation-error bounds of the certified point solver (JAX, stacked parameters).

This module imports ``jax`` at module level. It is only ever imported from inside ``CertifiedPointSolver``
methods, never at ``import autolens``.

For a triangle T of the image-plane search with vertices v_i, circumradius R and side s, the linear interpolant of
the traced vertices differs from the lens map by ``e = -r sum_p e_p``, ``e_p = alpha_p - (linear interpolant of
alpha_p)``. Three bounds hold for each profile:

- C2  ``|e_p| <= M_p R^2 / 2``, M_p = sup over T of the second directional derivative of alpha_p;
- C1  ``|e_p| <= L_p s``,       L_p = sup over T of ||D alpha_p||;
- C0  ``|e_p| <= 2 A_p``,       A_p = sup over T of |alpha_p| (needs no continuity, so it holds at singular
      centres).

Every sup over T is replaced by a monotone envelope in the distance range ``[d, D]`` of T from the profile centre
(closed forms for the isothermal families, packaged tables for the others, see ``tables``). ``M_up`` is also the
Lipschitz constant of D alpha_p, which the finish's ball test uses. ``noise`` terms bound
``|alpha_implemented - alpha_exact|`` at every evaluated point; ``delta_fp`` bounds the floating-point error of
the summed trace.

The tables are sampled maxima with safety factors (1 to 2 % margins), not proofs.
"""

import math

import numpy as np

import jax.numpy as jnp

EPS = float(np.finfo(float).eps)
SQRT3 = math.sqrt(3.0)

# radial tables (spherical NFW, zero-core dPIE): x = r / length, log grid X_LO .. X_HI, ratio RHO
X_LO, X_HI, RHO = 1e-7, 1e4, 1.002
LOG_RHO = math.log(RHO)
N_X = int(int(math.ceil(math.log(X_HI / X_LO) / math.log(RHO))) + 1)
NOISE_CAP = 1e-9

DEDUP = 1e-6
RES_TOL = 1e-8
STEP_TOL = 1e-7
SIE_Q_MIN = 0.02
SIE_TABLE_SAFETY = 1.01
PIE_SAFETY = 1.0 + 1e-9

# one refusal rule for both elliptical families (elliptical dPIE pieces and elliptical NFW): q >= 0.2
Q_MIN_ELLIPTICAL = 0.2

# elliptical dPIE pieces (cored isothermal ellipsoid tables)
PIE_N_Q = 161
PIE_T_LO, PIE_T_HI, PIE_T_RHO = 1e-4, 1e8, 1.01
PIE_N_T = (
    int(math.ceil(math.log(PIE_T_HI / PIE_T_LO) / math.log(PIE_T_RHO))) + 2
)  # node 0 is t = 0
PIE_N_PHI = 721
PIE_N_DIR = 36
PIE_TABLE_SAFETY = 1.01
PIE_NOISE_FACTOR = 64.0

# elliptical NFW tables
NFWE_N_Q = 81
NFWE_T_LO, NFWE_T_HI, NFWE_T_RHO = 1e-14, 1e6, 1.02
NFWE_N_T = int(math.ceil(math.log(NFWE_T_HI / NFWE_T_LO) / math.log(NFWE_T_RHO))) + 1
NFWE_N_PHI = 721
NFWE_TABLE_SAFETY = 1.01
# Kernel-error allowance of the elliptical NFW, in units of eps C_A kappa_s r_s. MEASURED, not proved: the
# compiled kernel error reaches about 1.2 x 64 eps C_A in 0.97 < xi < 0.995, 1 - q < 1e-3, and depends on how XLA
# compiles the call. 512 must be re-measured on any new JAX version or compile path (see the unit test).
NFWE_NOISE_FACTOR = 512.0
NFWE_FOCAL_FD = 1e-3

# lambda_min table of the unit cored isothermal ellipsoid (core proven-faint class)
LAMMIN_T_LO, LAMMIN_T_HI, LAMMIN_T_RHO = 1e-3, 1e3, 1.01
LAMMIN_N_T = (
    int(math.ceil(math.log(LAMMIN_T_HI / LAMMIN_T_LO) / math.log(LAMMIN_T_RHO))) + 2
)  # node 0 is t = 0
LAMMIN_N_PHI = 361
LAMMIN_TABLE_SAFETY = 1.01


# ============================================================================ closed forms
def _pie_unit_M(x):
    """Unit cored isothermal (core 1, B = 1): sup_u |D^2 alpha[u,u]| at x = r / c (closed form)."""
    S = jnp.sqrt(x * x + 1.0)
    kap = 0.5 / S
    dkap = -0.5 * x / S**3
    gam = 0.5 * x * x / (S * (S + 1.0) ** 2)
    P = 2 * dkap + 2 * gam / x
    Q = -2 * gam / x
    return _m_from_pq(P, Q)


def _m_from_pq(P, Q):
    a = (P - Q) ** 2 - 4 * Q**2
    b = 2 * Q * (P - Q) + 4 * Q**2
    c = Q**2
    best = jnp.maximum(c, P**2)
    asafe = jnp.where(a == 0, -1.0, a)
    ts = -b / (2 * asafe)
    vert = c - b**2 / (4 * asafe)
    ok = (a < 0) & (ts > 0) & (ts < 1)
    return jnp.sqrt(jnp.where(ok, jnp.maximum(best, vert), best))


def _floor_idx(x):
    k = jnp.floor(jnp.log(jnp.maximum(x, 1e-300) / X_LO) / LOG_RHO)
    return jnp.clip(k, 0, N_X - 1).astype(jnp.int32)


def _ceil_idx(x):
    k = jnp.ceil(jnp.log(jnp.maximum(x, 1e-300) / X_LO) / LOG_RHO)
    return jnp.clip(k, 0, N_X - 1).astype(jnp.int32)


def _table_eps(tab, safety, x_sing, A_max_u, xd, xD, R_u, s_u):
    """eps (unit amplitude, unit length) from a radial table; xd, xD, R_u, s_u in units of the length.
    tab: dict M_up, L_up, A_up, A_dn of shape (N,)."""
    kd = _floor_idx(xd)
    kD = _ceil_idx(xD)
    Mu, Lu, Au, Ad = tab["M_up"][kd], tab["L_up"][kd], tab["A_up"][kd], tab["A_dn"][kD]
    Mv = jnp.where(xd < x_sing, jnp.inf, Mu * safety)
    Lv = jnp.where(xd < x_sing, jnp.inf, Lu * safety)
    dn = jnp.where(xD >= X_HI, A_max_u, Ad)
    Av = jnp.minimum(Au, dn) * safety
    return jnp.minimum(jnp.minimum(Mv * (R_u * R_u / 2), Lv * s_u), 2 * Av)


def _pie_eps(c, d, D, R, s, x_star, M_max):
    """Cored isothermal (core c > 0, B = 1) interpolation-error bound, closed form."""
    x = d / c
    M = jnp.where(
        x < x_star, M_max, _pie_unit_M(jnp.maximum(x, x_star)) * PIE_SAFETY
    ) / (c * c)
    L = PIE_SAFETY / (jnp.sqrt(d * d + c * c) + c)
    A = PIE_SAFETY * D / (jnp.sqrt(D * D + c * c) + c)
    return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)


def _dpie_noise_p4(ra, rs, b0, A_max):
    """|alpha_impl - alpha_exact| <= 32 eps |K| + 8 eps A_max, K = b0 rs / (rs - ra)."""
    K = jnp.abs(b0 * rs / (rs - ra))
    return 32 * EPS * K + 8 * EPS * A_max


def _nfw_noise_p4(r, rs, amp):
    """64 eps amp (|ln(x/2)| + 2), x = r / rs."""
    x = r / rs
    return amp * 64 * EPS * (jnp.abs(jnp.log(jnp.maximum(x, 1e-300) / 2)) + 2)


# ============================================================================ elliptical dPIE pieces
class PieBounds:
    """Bounds for stacked pie pieces p = {"c","q","phi","core","amp"} (amp signed; bounds use |amp|)."""

    def __init__(self, tab: dict, sie_CA_fn):
        """sie_CA_fn(q) -> C_A per unit Einstein radius (the SIE q-table, per-interval conservative)."""
        self.m_np = np.asarray(tab["pie_m"])  # numpy: converted inside each trace
        self.l_np = np.asarray(tab["pie_l"])
        self.lnq0 = float(np.log(tab["pie_q"][0]))
        self.dlnq = float(np.log(tab["pie_q"][1]) - np.log(tab["pie_q"][0]))
        self.nq = len(tab["pie_q"])
        self.sie_CA_fn = sie_CA_fn
        self.log_rho = math.log(PIE_T_RHO)

    def _iq(self, q):
        i = jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq)
        return jnp.clip(i, 0, self.nq - 2).astype(jnp.int32)

    def _it(self, t):
        k = jnp.floor(jnp.log(jnp.maximum(t, 1e-300) / PIE_T_LO) / self.log_rho) + 1
        k = jnp.where(t < PIE_T_LO, 0, k)
        return jnp.clip(k, 0, PIE_N_T - 1).astype(jnp.int32)

    def _bad(self, q):
        return q < Q_MIN_ELLIPTICAL * (1 - 1e-12)

    def CA(self, p):
        """sup |alpha_piece| = |amp| C_A(q)."""
        return jnp.abs(p["amp"]) * self.sie_CA_fn(p["q"])

    def M_up(self, p, d):
        """(n, N): sup over r >= d of |D^2 alpha_piece[u,u]| for pieces p (n,) at distances d (n, N)."""
        c, a = p["core"][:, None], jnp.abs(p["amp"])[:, None]
        iq = self._iq(p["q"])[:, None]
        v = jnp.asarray(self.m_np)[iq, self._it(d / c)]
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, a * v / (c * c))

    def L_up(self, p, d):
        c, a = p["core"][:, None], jnp.abs(p["amp"])[:, None]
        iq = self._iq(p["q"])[:, None]
        v = jnp.asarray(self.l_np)[iq, self._it(d / c)]
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, a * v / c)

    def eps(self, p, d, D, R, s):
        """min(C2, C1, C0) per piece and triangle: d, D (n, N) distance range, R circumradius, s side."""
        M = self.M_up(p, d)
        L = self.L_up(p, d)
        l0 = self.L_up(p, jnp.zeros_like(d))  # global sup ||D alpha|| (node 0)
        A = jnp.minimum(self.CA(p)[:, None], l0 * D)
        A = jnp.where(self._bad(p["q"])[:, None], jnp.inf, A)
        return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)

    def noise(self, p):
        """(n,) bound on |alpha_kernel - alpha_exact| per piece at any point, for an exactly represented offset."""
        return PIE_NOISE_FACTOR * EPS * self.CA(p)

    def noise_input(self, p, d, xabs):
        """(n, N) input-rounding term: x - c and the rotation are rounded (a displacement <= 8 eps (|x| + |c|));
        the error is <= L_up(d) times that. xabs >= |x| + |c|."""
        return self.L_up(p, d) * 8.0 * EPS * xabs


# ============================================================================ elliptical NFW
class NfweBounds:
    """Bounds for stacked elliptical NFWs p = {"c" (n,2), "q", "phi", "ks", "rs" (n,)}."""

    def __init__(self, tab: dict):
        self.m_np = np.asarray(tab["nfwe_m"])
        self.l_np = np.asarray(tab["nfwe_l"])
        self.aup_np = np.asarray(tab["nfwe_a_up"])
        self.adn_np = np.asarray(tab["nfwe_a_dn"])
        self.lnq0 = float(np.log(tab["nfwe_q"][0]))
        self.dlnq = float(np.log(tab["nfwe_q"][1]) - np.log(tab["nfwe_q"][0]))
        self.nq = len(tab["nfwe_q"])
        self.log_rho = math.log(NFWE_T_RHO)

    def _iq(self, q):
        i = jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq)
        return jnp.clip(i, 0, self.nq - 2).astype(jnp.int32)

    def _it_floor(self, t):
        k = jnp.floor(jnp.log(jnp.maximum(t, 1e-300) / NFWE_T_LO) / self.log_rho)
        return jnp.clip(k, 0, NFWE_N_T - 1).astype(jnp.int32)

    def _it_ceil(self, t):
        k = jnp.ceil(jnp.log(jnp.maximum(t, 1e-300) / NFWE_T_LO) / self.log_rho)
        return jnp.clip(k, 0, NFWE_N_T - 1).astype(jnp.int32)

    def _bad(self, q):
        return (q < Q_MIN_ELLIPTICAL * (1 - 1e-12)) | (q > 1.0)

    def _look(self, arr, p, idx):
        return jnp.asarray(arr)[self._iq(p["q"])[:, None], idx]

    def M_up(self, p, d):
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        t = d / rs
        v = self._look(self.m_np, p, self._it_floor(t)) * ks / rs
        return jnp.where(self._bad(p["q"])[:, None] | (t < NFWE_T_LO), jnp.inf, v)

    def L_up(self, p, d):
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        t = d / rs
        v = self._look(self.l_np, p, self._it_floor(t)) * ks
        return jnp.where(self._bad(p["q"])[:, None] | (t < NFWE_T_LO), jnp.inf, v)

    def A_bound(self, p, d, D):
        """sup |alpha| over the annulus d <= r <= D (n, N)."""
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        up = self._look(self.aup_np, p, self._it_floor(d / rs))
        tD = D / rs
        dn = jnp.where(
            tD >= NFWE_T_HI, jnp.inf, self._look(self.adn_np, p, self._it_ceil(tD))
        )
        v = jnp.minimum(up, dn) * ks * rs
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, v)

    def CA(self, p):
        """(n,) global sup |alpha| (also the amplitude of the kernel noise)."""
        v = jnp.asarray(self.aup_np)[self._iq(p["q"]), 0] * jnp.abs(p["ks"]) * p["rs"]
        return jnp.where(self._bad(p["q"]), jnp.inf, v)

    A_max = CA

    def eps(self, p, d, D, R, s):
        """min(C2, C1, C0) per profile and triangle."""
        M = self.M_up(p, d)
        L = self.L_up(p, d)
        A = self.A_bound(p, d, D)
        return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)

    def noise(self, p):
        """(n,) |alpha_kernel - alpha_exact| at any point, for an exactly represented offset x - c."""
        return NFWE_NOISE_FACTOR * EPS * self.CA(p)

    def noise_input(self, p, d, xabs):
        """(n, N) input-rounding term for points at distance >= d (xabs >= |x| + |c|): eta = 8 eps xabs;
        L_up(d - eta) eta beyond T_LO r_s + eta, otherwise max(l(T_LO) eta, 2 |kappa_s| r_s a_dn(T_LO + 2 eta / r_s)).
        """
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        eta = 8.0 * EPS * xabs
        tf = (d - eta) / rs
        far = tf >= NFWE_T_LO
        l_far = (
            self._look(self.l_np, p, self._it_floor(jnp.maximum(tf, NFWE_T_LO))) * ks
        )
        l_lo = self._look(self.l_np, p, jnp.zeros_like(self._it_floor(tf))) * ks
        a_lo = (
            self._look(self.adn_np, p, self._it_ceil(NFWE_T_LO + 2 * eta / rs))
            * ks
            * rs
        )
        v = jnp.where(far, l_far * eta, jnp.maximum(l_lo * eta, 2 * a_lo))
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, v)


# ============================================================================ lambda_min of a pie piece
class LamMin:
    """g(q, t) lookup: ceiling index in t (t <= node), q interval floor index; 0 beyond T_HI or q < Q_MIN."""

    def __init__(self, tab):
        self.g_np = np.asarray(tab["g"])
        self.lnq0 = float(np.log(tab["q"][0]))
        self.dlnq = float(np.log(tab["q"][1]) - np.log(tab["q"][0]))
        self.nq = len(tab["q"])

    def __call__(self, q, t):
        iq = jnp.clip(
            jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq),
            0,
            self.nq - 2,
        ).astype(jnp.int32)
        k = (
            jnp.ceil(
                jnp.log(jnp.maximum(t, 1e-300) / LAMMIN_T_LO) / math.log(LAMMIN_T_RHO)
            )
            + 1
        )
        k = jnp.where(t <= 0, 0, jnp.where(t <= LAMMIN_T_LO, 1, k))
        ok = (t <= LAMMIN_T_HI) & (q >= Q_MIN_ELLIPTICAL * (1 - 1e-12)) & (q <= 1.0)
        v = jnp.asarray(self.g_np)[iq, jnp.clip(k, 0, LAMMIN_N_T - 1).astype(jnp.int32)]
        return jnp.where(ok, v, 0.0)


# ============================================================================ the solver's bounds
class Bounds:
    """eps_T pieces for stacked parameters (all parameters may be traced)."""

    def __init__(self, tables: dict, pie_tables: dict, nfwe_tables: dict):
        T = {k: jnp.asarray(v) for k, v in tables.items()}
        self.nfw = {k: T["nfw_" + k] for k in ("M_up", "L_up", "A_up", "A_dn")}
        self.d0 = {k: T["d0_" + k] for k in ("M_up", "L_up", "A_up", "A_dn")}
        self.t = T
        self.sie_lnq0 = float(np.log(tables["sie_q"][0]))
        self.sie_dlnq = float(np.log(tables["sie_q"][1]) - np.log(tables["sie_q"][0]))
        self.n_sie = len(tables["sie_q"])
        # C0 of a cored elliptical dPIE taken over the pair, not piece by piece (frozen setting)
        self.pair_c0 = True
        ca = lambda q: self.sie_C({"q": q, "b": jnp.ones_like(q)})[2]
        self.pie = PieBounds(pie_tables, ca)
        self.nfwe = NfweBounds(nfwe_tables)

    # --- per-family amplitudes (also used by delta_fp) ---
    def sie_C(self, p):
        q = p["q"]
        i = jnp.clip(
            jnp.floor(
                (jnp.log(jnp.maximum(q, 1e-300)) - self.sie_lnq0) / self.sie_dlnq
            ),
            0,
            self.n_sie - 2,
        ).astype(jnp.int32)
        bad = q < SIE_Q_MIN * (1 - 1e-12)
        f = lambda name: jnp.where(
            bad, jnp.inf, self.t["sie_" + name][i] * jnp.abs(p["b"])
        )
        return f("CM"), f("CL"), f("CA")

    def A_max_sum(self, params, half):
        tot = 0.0
        p = params["sis"]
        tot = tot + jnp.sum(jnp.abs(p["b"]))
        p = params["sie"]
        if p["b"].shape[0]:
            tot = tot + jnp.sum(self.sie_C(p)[2])
        p = params["dpie"]
        if p["b0"].shape[0]:
            tot = tot + jnp.sum(self._dpie_A_max(p))
        p = params["nfw"]
        if p["ks"].shape[0]:
            tot = (
                tot
                + jnp.sum(jnp.abs(p["ks"]) * p["rs"])
                * self.t["nfw_A_max"]
                * self.t["nfw_safety"]
            )
        p = params.get("pie")
        if p is not None and p["amp"].shape[0]:
            tot = tot + jnp.sum(self.pie.CA(p))
        p = params.get("nfwe")
        if p is not None and p["ks"].shape[0]:
            tot = tot + jnp.sum(self.nfwe.CA(p))
        p = params["shear"]
        n_sh = p["g1"].shape[0]
        if n_sh:
            tot = (
                tot
                + jnp.sum(
                    jnp.maximum(jnp.hypot(p["g1"], p["g2"]), math.hypot(0.1, 0.1))
                )
                * 2
                * half
            )
        return tot

    def _dpie_A_max(self, p):
        zero = self.t["d0_A_max"] * self.t["d0_safety"] * jnp.abs(p["b0"])
        cored = jnp.abs(p["b0"] * p["rs"] / (p["rs"] - p["ra"])) * PIE_SAFETY
        return jnp.where(p["ra"] == 0, zero, cored)

    def delta_fp(self, params, half, ratio, n_profiles):
        amax = self.A_max_sum(params, half)
        return 4 * EPS * (n_profiles + 4) * (half * 2 + ratio * amax + 1.0)

    # --- input rounding over a ball (ball test) ---
    def input_noise_ball(self, params, x, rho):
        """sum_p L_up_p(|x - c_p| - rho) 8 eps (|x| + |c_p| + rho) for points x (N,2), radii rho (N,): the error from
        rounding x - c_p (and the rotation) before the deflection is evaluated."""
        N = x.shape[0]
        tot = jnp.zeros(N)
        xa = jnp.sqrt((x**2).sum(-1))

        def geo(c):
            d = jnp.maximum(
                jnp.sqrt(((x[None] - c[:, None]) ** 2).sum(-1)) - rho[None], 0.0
            )
            w = 8 * EPS * (xa[None] + jnp.sqrt((c**2).sum(-1))[:, None] + rho[None])
            return d, w

        p = params["sis"]
        if p["b"].shape[0]:
            d, w = geo(p["c"])
            b = jnp.abs(p["b"])[:, None]
            tot = tot + (
                jnp.where(d < 1e-6 * b, jnp.inf, b / jnp.maximum(d, 1e-300)) * w
            ).sum(0)
        p = params["sie"]
        if p["b"].shape[0]:
            d, w = geo(p["c"])
            b = jnp.abs(p["b"])[:, None]
            CL = self.sie_C(p)[1][:, None]
            tot = tot + (
                jnp.where(d < 1e-6 * b, jnp.inf, CL / jnp.maximum(d, 1e-300)) * w
            ).sum(0)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d, w = geo(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            xd = d / rs
            l0 = (
                jnp.where(
                    xd < X_LO,
                    jnp.inf,
                    self.d0["L_up"][_floor_idx(xd)] * self.t["d0_safety"],
                )
                * jnp.abs(b0)
                / rs
            )
            K = jnp.abs(b0 * rs / (rs - ra))
            ras = jnp.where(ra > 0, ra, 1.0)
            lc = (
                K
                * PIE_SAFETY
                * (
                    1.0 / (jnp.sqrt(d * d + ras * ras) + ras)
                    + 1.0 / (jnp.sqrt(d * d + rs * rs) + rs)
                )
            )
            tot = tot + (jnp.where(ra == 0, l0, lc) * w).sum(0)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d, w = geo(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            xd = d / rs
            l = jnp.where(
                xd < self.t["nfw_x_sing"],
                jnp.inf,
                self.nfw["L_up"][_floor_idx(xd)] * self.t["nfw_safety"],
            ) * jnp.abs(ks)
            tot = tot + (l * w).sum(0)
        p = params.get("pie")
        if p is not None and p["amp"].shape[0]:
            d, w = geo(p["c"])
            tot = tot + (self.pie.L_up(p, d) * w).sum(0)
        p = params.get("nfwe")
        if p is not None and p["ks"].shape[0]:
            d, w = geo(p["c"])
            tot = tot + self.nfwe.noise_input(p, d, w / (8 * EPS)).sum(0)
        return tot

    def M_ball(self, params, x, rho, excl=None):
        """sum_p M_up_p(max(|x - c_p| - rho, 0)) for points x (N,2), radii rho (N,) (inf if the ball reaches a
        singular centre or a table's singular range). excl: dict family -> (N,) index of one profile per point to
        leave out (-1: none)."""
        N = x.shape[0]
        tot = jnp.zeros(N)

        def keep_(fam, v):
            if excl is None:
                return v
            m = (
                jnp.arange(v.shape[0])[:, None]
                == excl.get(fam, jnp.full((N,), -1))[None, :]
            )
            return jnp.where(m, 0.0, v)

        def dist(c):
            return jnp.maximum(
                jnp.sqrt(((x[None] - c[:, None]) ** 2).sum(-1)) - rho[None], 0.0
            )

        p = params["sis"]
        if p["b"].shape[0]:
            d = dist(p["c"])
            b = jnp.abs(p["b"])[:, None]
            tot = tot + keep_(
                "sis",
                jnp.where(
                    d < 1e-6 * b, jnp.inf, (2 / SQRT3) * b / jnp.maximum(d, 1e-300) ** 2
                ),
            ).sum(0)
        p = params["sie"]
        if p["b"].shape[0]:
            d = dist(p["c"])
            b = jnp.abs(p["b"])[:, None]
            CM = self.sie_C(p)[0][:, None]
            tot = tot + keep_(
                "sie",
                jnp.where(d < 1e-6 * b, jnp.inf, CM / jnp.maximum(d, 1e-300) ** 2),
            ).sum(0)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d = dist(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            xd = d / rs
            m0 = (
                jnp.where(
                    xd < X_LO,
                    jnp.inf,
                    self.d0["M_up"][_floor_idx(xd)] * self.t["d0_safety"],
                )
                * jnp.abs(b0)
                / rs**2
            )
            K = jnp.abs(b0 * rs / (rs - ra))
            xs_, Mm = self.t["pie_x_star_hi"], self.t["pie_M_max"]

            def mpie(c):
                xx = d / c
                return jnp.where(
                    xx < xs_, Mm, _pie_unit_M(jnp.maximum(xx, xs_)) * PIE_SAFETY
                ) / (c * c)

            ras = jnp.where(ra > 0, ra, 1.0)
            mc = K * (mpie(ras) + mpie(rs))
            tot = tot + keep_("dpie", jnp.where(ra == 0, m0, mc)).sum(0)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d = dist(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            xd = d / rs
            m = (
                jnp.where(
                    xd < self.t["nfw_x_sing"],
                    jnp.inf,
                    self.nfw["M_up"][_floor_idx(xd)] * self.t["nfw_safety"],
                )
                * jnp.abs(ks)
                / rs
            )
            tot = tot + keep_("nfw", m).sum(0)
        p = params.get("pie")
        if p is not None and p["amp"].shape[0]:
            tot = tot + keep_("pie", self.pie.M_up(p, dist(p["c"]))).sum(0)
        p = params.get("nfwe")
        if p is not None and p["ks"].shape[0]:
            tot = tot + keep_("nfwe", self.nfwe.M_up(p, dist(p["c"]))).sum(0)
        return tot

    # --- eps over triangles ---
    def eps_parts(self, params, g, V, s, excl=None, spread=0.0):
        """Unscaled (tot, noise), each (N,), for equilateral triangles V (N,3,2) with centroids g, side s.

        spread: every distance range [d, D] is widened by it on both sides. Each term is a monotone envelope of its
        range, so the result bounds, up to rounding, that of every triangle of side s with its centroid within
        spread of g (V is then not used).

        excl: optional dict family -> (N,) int, the index (within that family) of one profile to leave out per
        triangle (-1: none). Then also returns (tot_rest, noise_rest), the sums without that profile (used by the
        singular-centre cut test)."""
        R = s / SQRT3
        N = g.shape[0]
        tot = jnp.zeros(N)
        noise = jnp.zeros(N)
        acc = {"tr": jnp.zeros(N), "nr": jnp.zeros(N)}

        def add_rest(fam, e, nz):
            if excl is None:
                return
            m = (
                jnp.arange(e.shape[0])[:, None]
                == excl.get(fam, jnp.full((N,), -1))[None, :]
            )
            acc["tr"] = acc["tr"] + jnp.where(m, 0.0, e).sum(0)
            acc["nr"] = acc["nr"] + jnp.where(
                m, 0.0, jnp.broadcast_to(nz, e.shape)
            ).sum(0)

        def geom(c):
            dist = jnp.sqrt(
                (g[None, :, 0] - c[:, None, 0]) ** 2
                + (g[None, :, 1] - c[:, None, 1]) ** 2
            )
            d = jnp.maximum(dist - (R + spread), 0.0)
            D = dist + (R + spread)
            rv = d if spread else jnp.abs(dist - R)
            return d, D, rv

        p = params["sis"]
        if p["b"].shape[0]:
            d, D, rv = geom(p["c"])
            b = jnp.abs(p["b"])[:, None]
            sing = d < 1e-6 * b
            dd = jnp.where(sing, 1.0, d)
            M = jnp.where(sing, jnp.inf, (2 / SQRT3) * b / dd**2)
            L = jnp.where(sing, jnp.inf, b / dd)
            e = jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * b)
            tot = tot + e.sum(0)
            nz = 8 * EPS * b + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("sis", e, nz)
        p = params["sie"]
        if p["b"].shape[0]:
            d, D, rv = geom(p["c"])
            CM, CL, CA = [v[:, None] for v in self.sie_C(p)]
            b = jnp.abs(p["b"])[:, None]
            sing = d < 1e-6 * b
            dd = jnp.where(sing, 1.0, d)
            M = jnp.where(sing, jnp.inf, CM / dd**2)
            L = jnp.where(sing, jnp.inf, CL / dd)
            e = jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * CA)
            tot = tot + e.sum(0)
            nz = 16 * EPS * CA + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("sie", e, nz)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d, D, rv = geom(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            e0 = jnp.abs(b0) * _table_eps(
                self.d0,
                self.t["d0_safety"],
                X_LO,
                self.t["d0_A_max"],
                d / rs,
                D / rs,
                R / rs,
                s / rs,
            )
            K = jnp.abs(b0 * rs / (rs - ra))  # ra > rs gives K < 0
            ras = jnp.where(ra > 0, ra, 1.0)
            xs_, Mm = self.t["pie_x_star_hi"], self.t["pie_M_max"]
            ec = K * (
                _pie_eps(ras, d, D, R, s, xs_, Mm) + _pie_eps(rs, d, D, R, s, xs_, Mm)
            )
            if self.pair_c0:
                # |alpha| = |K| [r/(S1+c1) - r/(S2+c2)] <= |K| D/(S1(D)+c1), c1 = min(ra, rs)
                c1 = jnp.minimum(ras, rs)
                ec = jnp.minimum(
                    ec, 2 * K * PIE_SAFETY * D / (jnp.sqrt(D * D + c1 * c1) + c1)
                )
            e = jnp.where(ra == 0, e0, ec)
            tot = tot + e.sum(0)
            nz = _dpie_noise_p4(ra, rs, b0, self._dpie_A_max(p)[:, None]) + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("dpie", e, nz)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d, D, rv = geom(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            amp = jnp.abs(ks) * rs
            e = amp * _table_eps(
                self.nfw,
                self.t["nfw_safety"],
                self.t["nfw_x_sing"],
                self.t["nfw_A_max"],
                d / rs,
                D / rs,
                R / rs,
                s / rs,
            )
            tot = tot + e.sum(0)
            nz = jnp.maximum(_nfw_noise_p4(rv, rs, amp), _nfw_noise_p4(D, rs, amp))
            noise = noise + nz.sum(0)
            add_rest("nfw", e, nz)
        p = params.get("pie")
        if p is not None and p["amp"].shape[0]:
            d, D, rv = geom(p["c"])
            e = self.pie.eps(p, d, D, R, s)
            e_orig = e
            paired = self.pair_c0 and ("pair" in p)
            if paired:
                # a cored elliptical dPIE = +K PIE(c_s) - K PIE(c_b), c_s < c_b: |alpha_pair| <= |K| |PIE(c_s)| <=
                # |K| min(C_A(q), l(q, 0) D / c_s) on the cell. The pair's bound sits on the small-core piece
                # (min(e_s + e_b, C0_pair)); the large-core piece then carries 0.
                pr = p["pair"]
                has = pr >= 0
                prc = jnp.clip(pr, 0, None)
                small = has & (p["core"] < p["core"][prc])
                l0 = self.pie.L_up(p, jnp.zeros_like(d))
                A_s = jnp.minimum(self.pie.CA(p)[:, None], l0 * D)
                A_s = jnp.where(self.pie._bad(p["q"])[:, None], jnp.inf, A_s)
                e_pair = jnp.minimum(e + e[prc], 2 * A_s)
                e = jnp.where(small[:, None], e_pair, jnp.where(has[:, None], 0.0, e))
            tot = tot + e.sum(0)
            xabs = (
                jnp.sqrt((p["c"] ** 2).sum(-1))[:, None] * 2.0 + D
            )  # >= |x| + |c| on the cell
            nz = self.pie.noise(p)[:, None] + self.pie.noise_input(p, d, xabs)
            noise = noise + nz.sum(0)
            if paired and excl is not None and "pie" in excl:
                # rest without piece k: if k is a pair's small piece, its partner's own bound comes back
                k = excl["pie"]
                m = jnp.arange(e.shape[0])[:, None] == k[None, :]
                kk = jnp.clip(k, 0, e.shape[0] - 1)
                back = jnp.where(
                    (k >= 0) & small[kk], e_orig[prc[kk], jnp.arange(N)], 0.0
                )
                acc["tr"] = acc["tr"] + jnp.where(m, 0.0, e).sum(0) + back
                acc["nr"] = acc["nr"] + jnp.where(
                    m, 0.0, jnp.broadcast_to(nz, e.shape)
                ).sum(0)
            else:
                add_rest("pie", e, nz)
        p = params.get("nfwe")
        if p is not None and p["ks"].shape[0]:
            d, D, rv = geom(p["c"])
            e = self.nfwe.eps(p, d, D, R, s)
            tot = tot + e.sum(0)
            xabs = (
                jnp.sqrt((p["c"] ** 2).sum(-1))[:, None] * 2.0 + D
            )  # >= |x| + |c| on the cell
            nz = self.nfwe.noise(p)[:, None] + self.nfwe.noise_input(p, d, xabs)
            noise = noise + nz.sum(0)
            add_rest("nfwe", e, nz)
        if excl is not None:
            return tot, noise, acc["tr"], acc["nr"]
        return tot, noise
