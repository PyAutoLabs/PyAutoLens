"""
Reduced, seeded property tests of the certified solver's bounds, ported from the research project's
``test_bounds_jax.py``, ``test_cut_jax.py`` and ``test_faint_jax.py`` (point_solver_robust). A regression guard, not
the project's full property run (which used thousands of triangles and hundreds of models per test):

- keep bound: the interpolation-error bound of every family holds on random triangles (the solver keeps every
  triangle whose traced image lies within the bound of the source, so no root-bearing triangle is discarded);
- cut test: a cell with a planted root next to a zero-core member is never excluded;
- faint class: a cell classed faint at mu_min holds no sampled point with |mu| >= mu_min, and mu_min = 0 classes
  nothing faint.
"""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autolens as al
from autolens.point.solver.certified import adapters as AD
from autolens.point.solver.certified import kernels as KN
from autolens.point.solver.certified import search as SE
from autolens.point.solver.certified import solver as S

from test_autolens.point.solver.certified.helpers import ell_comps_from_q, tracer_of


@pytest.fixture(name="bounds", scope="module")
def make_bounds():
    return S._bound_objects()[0]


def _params(profiles):
    analysis = AD.analyse(tracer_of(*profiles))
    assert analysis.refusal_reasons == ()
    return AD.params_from(analysis.profiles, analysis.structure), analysis.structure


def _equilateral(
    rng,
    c,
    scale,
    n,
    contain_frac=0.3,
    s_lo=-4,
    s_hi=math.log10(3),
    gap_hi=math.log10(30),
):
    """n equilateral triangles of random orientation, side scale x log-U, a fraction containing c, the rest at a
    gap scale x log-U(1e-4, 10^gap_hi) from c."""
    s = scale * 10 ** rng.uniform(s_lo, s_hi, n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    contain = rng.uniform(size=n) < contain_frac
    gap = scale * 10 ** rng.uniform(-4, gap_hi, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    dist = np.where(contain, 0.0, R + gap)
    g = c + dist[:, None] * np.stack([np.sin(phi), np.cos(phi)], 1)
    V = g[:, None, :] + R[:, None, None] * np.stack(
        [
            np.stack(
                [np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1
            )
            for k in range(3)
        ],
        1,
    )
    if contain.any():
        lam = rng.dirichlet([1, 1, 1], contain.sum())
        inside = np.einsum("nk,nkd->nd", lam, V[contain])
        V[contain] += (c - inside)[:, None, :]
    return V, s, contain


def _bary(n):
    return np.array(
        [
            (1 - i / n - j / n, i / n, j / n)
            for i in range(n + 1)
            for j in range(n + 1 - i)
        ]
    )


# ------------------------------------------------------------------ keep bound
def _profile_cases(rng):
    c = tuple(rng.uniform(-3, 3, 2))
    rs = float(10 ** rng.uniform(-1, 2))
    return [
        (
            "sis",
            al.mp.IsothermalSph(centre=c, einstein_radius=float(rng.uniform(0.05, 3))),
            None,
        ),
        (
            "sie",
            al.mp.Isothermal(
                centre=c,
                ell_comps=ell_comps_from_q(
                    float(rng.uniform(0.2, 0.999)), float(rng.uniform(0, 180))
                ),
                einstein_radius=float(rng.uniform(0.3, 3)),
            ),
            None,
        ),
        (
            "dpie0",
            al.mp.dPIEMassB0Sph(
                centre=c, ra=0.0, rs=rs, b0=float(rng.uniform(0.05, 3))
            ),
            None,
        ),
        (
            "dpiec",
            al.mp.dPIEMassB0Sph(
                centre=c,
                ra=rs * float(10 ** rng.uniform(-3, math.log10(0.6))),
                rs=rs,
                b0=float(rng.uniform(0.05, 3)),
            ),
            None,
        ),
        (
            "nfw",
            al.mp.NFWSph(
                centre=c,
                kappa_s=float(rng.uniform(0.05, 0.5)),
                scale_radius=float(10 ** rng.uniform(0, 2.3)),
            ),
            None,
        ),
        (
            "edpie",
            al.mp.dPIEMassB0(
                centre=c,
                ell_comps=ell_comps_from_q(
                    float(rng.uniform(0.25, 0.99)), float(rng.uniform(0, 180))
                ),
                ra=float(rng.uniform(0.05, 1.0)),
                rs=rs + 2.0,
                b0=float(rng.uniform(0.05, 3)),
            ),
            None,
        ),
        (
            "nfwe",
            al.mp.NFW(
                centre=c,
                ell_comps=ell_comps_from_q(
                    float(rng.uniform(0.25, 0.99)), float(rng.uniform(0, 180))
                ),
                kappa_s=float(rng.uniform(0.05, 0.5)),
                scale_radius=float(10 ** rng.uniform(0, 2)),
            ),
            None,
        ),
    ]


def _scale_of(tag, p):
    if tag in ("sis", "sie"):
        return float(p.einstein_radius)
    if tag == "dpie0":
        return 0.01 * float(p.rs)
    if tag in ("dpiec", "edpie"):
        return max(float(p.ra), 1e-3 * float(p.rs))
    return float(p.scale_radius)


def _amplitude(tag, p):
    if tag in ("sis", "sie"):
        return float(p.einstein_radius)
    if tag in ("dpie0", "dpiec", "edpie"):
        return float(p.b0)
    return float(p.kappa_s) * float(p.scale_radius)


@pytest.fixture(name="keep_bound_results", scope="module")
def make_keep_bound_results(bounds):
    rng = np.random.default_rng(20261128)
    lam = _bary(12)  # 91 barycentric points, edges and vertices included
    defl = jax.jit(KN.deflections)
    eps = jax.jit(lambda params, g, V, s: bounds.eps_parts(params, g, V, s)[0])
    out = {}
    for _ in range(2):
        for tag, profile, _unused in _profile_cases(rng):
            params, _structure = _params([profile])
            c = np.asarray(profile.centre, float)
            V, s, contain = _equilateral(rng, c, _scale_of(tag, profile), 120)
            pts = np.einsum("pk,nkd->npd", lam, V)
            A = np.asarray(defl(params, jnp.asarray(pts.reshape(-1, 2)))).reshape(
                pts.shape
            )
            Av = np.asarray(defl(params, jnp.asarray(V.reshape(-1, 2)))).reshape(
                V.shape
            )
            err = np.hypot(*(A - np.einsum("pk,nkd->npd", lam, Av)).transpose(2, 0, 1))
            true = np.nanmax(np.where(np.isfinite(err), err, np.nan), axis=1)
            bound = np.asarray(
                eps(params, jnp.asarray(V.mean(1)), jnp.asarray(V), jnp.asarray(s))
            )
            tol = 1e-13 * _amplitude(tag, profile)
            viol = true > bound * (1 + 1e-9) + tol
            # an infinite bound can never be violated, so the test counts the finite ones (it needs every one)
            finite = np.isfinite(bound)
            n, v, nf, nc = out.get(tag, (0, 0, 0, 0))
            out[tag] = (
                n + len(V),
                v + int(viol.sum()),
                nf + int(finite.sum()),
                nc + int(np.sum(finite & contain)),
            )
    return out


@pytest.mark.parametrize(
    "tag", ["sis", "sie", "dpie0", "dpiec", "nfw", "edpie", "nfwe"]
)
def test__keep_bound_holds_on_random_triangles(keep_bound_results, tag):
    n, violations, n_finite, n_finite_containing_the_centre = keep_bound_results[tag]

    assert n == 240
    assert (
        n_finite == n
    )  # every drawn triangle has a finite bound, those containing the centre included
    assert n_finite_containing_the_centre >= 40
    assert violations == 0


def test__bound_of_a_group_is_at_least_that_of_every_triangle_in_it(bounds):
    """
    ``spread``: the bound at a group's centre, its distance ranges widened by the group's radius, is at least the bound
    of each triangle of the group, for every family and for groups that hold the profile's centre. The search drops a
    group's triangles on the strength of it.
    """
    rng = np.random.default_rng(20261229)
    eps = jax.jit(
        lambda params, g, s, spread: bounds.eps_parts(
            params, g, None, s, spread=spread
        ),
        static_argnums=3,
    )
    n_groups, n_members, side = 300, 40, 2.0

    for _ in range(2):
        for tag, profile, _unused in _profile_cases(rng):
            params, _structure = _params([profile])
            c = np.asarray(profile.centre, float)
            for spread in (0.5, 5.0):
                r = 10 ** rng.uniform(-2, 2, n_groups)
                t = rng.uniform(0, 2 * np.pi, n_groups)
                centre = c + r[:, None] * np.stack([np.sin(t), np.cos(t)], 1)
                # members up to the group's radius, half of them on it
                r = spread * np.minimum(rng.uniform(0, 2, (n_groups, n_members)), 1.0)
                t = rng.uniform(0, 2 * np.pi, (n_groups, n_members))
                g = centre[:, None] + r[..., None] * np.stack([np.sin(t), np.cos(t)], 2)

                group = sum(np.asarray(e) for e in eps(params, centre, side, spread))
                own = sum(
                    np.asarray(e) for e in eps(params, g.reshape(-1, 2), side, 0.0)
                ).reshape(n_groups, n_members)

                assert np.all(np.isfinite(group)), tag
                assert np.all(own <= group[:, None] * (1 + SE.GROUP_MARGIN)), tag


# ------------------------------------------------------------------ cut test and faint class
def _cluster_profiles(rng):
    """The project's cut-test model: cored dPIE host + shear, 2 zero-core dPIEs, an SIS and an SIE member, and a
    cored dPIE member, members within 25" of the host centre."""

    def pos():
        t = rng.uniform(0, 2 * np.pi)
        return tuple(
            25 * math.sqrt(rng.uniform()) * np.array([math.sin(t), math.cos(t)])
        )

    profs = [
        al.mp.dPIEMassB0Sph(
            centre=tuple(rng.normal(0, 0.5, 2)),
            ra=float(rng.uniform(1, 5)),
            rs=150.0,
            b0=float(rng.uniform(8, 25)),
        ),
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.1, 0.1)), gamma_2=float(rng.uniform(-0.1, 0.1))
        ),
    ]
    zero_core = []
    for _ in range(2):
        b0 = float(rng.uniform(0.02, 1))
        profs.append(
            al.mp.dPIEMassB0Sph(centre=pos(), ra=0.0, rs=max(5.0, 10 * b0), b0=b0)
        )
        zero_core.append((np.asarray(profs[-1].centre), b0))
    b = float(rng.uniform(0.02, 1))
    profs.append(al.mp.IsothermalSph(centre=pos(), einstein_radius=b))
    zero_core.append((np.asarray(profs[-1].centre), b))
    b = float(rng.uniform(0.3, 2))
    profs.append(
        al.mp.Isothermal(
            centre=pos(),
            ell_comps=ell_comps_from_q(
                float(rng.uniform(0.3, 0.98)), float(rng.uniform(0, 180))
            ),
            einstein_radius=b,
        )
    )
    zero_core.append((np.asarray(profs[-1].centre), b))
    b0 = float(rng.uniform(0.05, 1))
    profs.append(
        al.mp.dPIEMassB0Sph(centre=pos(), ra=0.3 * b0, rs=max(5.0, 10 * b0), b0=b0)
    )
    return profs, zero_core


def _galaxy_profiles(rng):
    profs = [
        al.mp.Isothermal(
            centre=tuple(rng.uniform(-0.3, 0.3, 2)),
            einstein_radius=float(rng.uniform(0.5, 3)),
            ell_comps=ell_comps_from_q(
                float(rng.uniform(0.2, 0.98)), float(rng.uniform(0, 180))
            ),
        ),
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.2, 0.2)), gamma_2=float(rng.uniform(-0.2, 0.2))
        ),
    ]
    zero_core = [(np.asarray(profs[0].centre), float(profs[0].einstein_radius))]
    r, t = 2 * math.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    b = float(rng.uniform(0.005, 0.1))
    profs.append(
        al.mp.IsothermalSph(
            centre=(r * math.sin(t), r * math.cos(t)), einstein_radius=b
        )
    )
    zero_core.append((np.asarray(profs[-1].centre), b))
    return profs, zero_core


def _cells_about(rng, zero_core, n, side_hi):
    k = rng.integers(0, len(zero_core), n)
    Vs, ss = [], []
    for j, (c, b) in enumerate(zero_core):
        nj = int((k == j).sum())
        if nj:
            V, s, _ = _equilateral(
                rng, c, 1.0, nj, s_lo=-3, s_hi=math.log10(side_hi), gap_hi=0.0
            )
            Vs.append(V)
            ss.append(s)
    return np.concatenate(Vs), np.concatenate(ss)


@pytest.mark.parametrize("sie_refine", [None, 4])
def test__cut_test_never_excludes_a_cell_with_a_planted_root(bounds, sie_refine):
    rng = np.random.default_rng(20261129)

    def run_cut(params, n_profiles, V, beta, ratio):
        sing = SE.singular_setup(params, bounds)
        g = V.mean(1)
        sel = SE.sing_select(sing, g)
        s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        T = V - ratio * KN.deflections(params, V.reshape(-1, 2)).reshape(V.shape)
        _tot, _nz, tr, nr = bounds.eps_parts(params, g, V, s, excl=sel["excl"])
        dfp = bounds.delta_fp(params, 62.0, ratio, n_profiles)

        def one(Vi, Ti, gi, si, b, tri, nri, sl):
            return SE.cut_exclude(
                params,
                sing,
                jax.tree_util.tree_map(lambda q: q[None], sl),
                Vi[None],
                Ti[None],
                gi[None],
                si,
                b,
                ratio,
                dfp,
                tri[None],
                nri[None],
                sie_refine=sie_refine,
            )[0]

        return jax.vmap(one)(V, T, g, s, beta, tr, nr, sel)

    run_cut = jax.jit(run_cut, static_argnums=1)
    beta_of = jax.jit(lambda params, X, ratio: X - ratio * KN.deflections(params, X))
    n_cells, n_excluded_any = 0, 0
    for _ in range(3):
        profs, zero_core = _cluster_profiles(rng)
        params, structure = _params(profs)
        ratio = float(rng.uniform(0.5, 1.0))
        V, s = _cells_about(rng, zero_core, 150, 0.5)
        x = np.einsum("nk,nkd->nd", rng.dirichlet([1, 1, 1], len(V)), V)
        beta = np.asarray(beta_of(params, jnp.asarray(x), ratio))
        ok = np.all(np.isfinite(beta), 1)
        excluded = np.asarray(
            run_cut(
                params,
                structure.n_profiles,
                jnp.asarray(V[ok]),
                jnp.asarray(beta[ok]),
                ratio,
            )
        )
        n_cells += int(ok.sum())
        assert not excluded.any()
        # the same cells with the source moved 1" away: the test does exclude cells (it is not vacuous)
        far = beta[ok] + np.array([1.0, 0.0])
        n_excluded_any += int(
            np.asarray(
                run_cut(
                    params,
                    structure.n_profiles,
                    jnp.asarray(V[ok]),
                    jnp.asarray(far),
                    ratio,
                )
            ).sum()
        )

    assert n_cells > 400
    assert n_excluded_any > 0


def test__faint_cells_hold_no_point_above_the_threshold(bounds):
    rng = np.random.default_rng(20261130)
    lam = _bary(14)
    mu_min = 0.1

    classify = jax.jit(
        lambda params, V, ratio, mu: SE.faint_cells(
            params, bounds, SE.singular_setup(params, bounds), V, ratio, mu
        )
    )

    def absdet(params, X, ratio):
        def one(x):
            J = jax.jacfwd(lambda z: z - ratio * KN.deflections(params, z[None])[0])(x)
            return jnp.abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])

        return jax.vmap(one)(X)

    absdet = jax.jit(absdet)
    n_faint, n_points = 0, 0
    for m in range(4):
        profs, zero_core = (
            _cluster_profiles(rng) if m % 2 == 0 else _galaxy_profiles(rng)
        )
        params, _structure = _params(profs)
        ratio = float(rng.uniform(0.5, 1.0))
        V, _s = _cells_about(rng, zero_core, 200, 0.05)
        assert not np.asarray(classify(params, jnp.asarray(V), ratio, 0.0)).any()
        faint = np.asarray(classify(params, jnp.asarray(V), ratio, mu_min))
        if not faint.any():
            continue
        P = np.concatenate([lam @ V[i] for i in np.nonzero(faint)[0]])
        d = np.asarray(absdet(params, jnp.asarray(P), ratio))
        d = d[np.isfinite(d)]
        n_faint += int(faint.sum())
        n_points += len(d)
        assert np.all(d > 1.0 / mu_min)

    assert n_faint > 0
    assert n_points > 0
