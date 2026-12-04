"""
The elliptical NFW kernel's error on COMPILED paths against its noise allowance (``bounds.NFWE_NOISE_FACTOR`` eps CA).

The kernel's rounding error depends on how XLA compiles the call; the allowance is a measured factor, not a proof, so
this test re-measures it on every JAX version CI runs: 7,500 points (five regions, including the branch switch at
0.97 < xi < 0.995 with q near 1) against 50-digit references stored as double-double in
``files/nfwe_kernel_references.npz`` (made by ``make_kernel_references.py``, which records how). Four forms:
(a) ``jit(vmap(one point))``, (b) ``jit`` of ``nfw_defl_j`` on a 4-point batch per profile, (c) ``jit`` of the
stacked ``deflections`` with eight elliptical NFWs, an SIE and a shear, (d) ``jit`` of ``lax.scan`` over 64-point
chunks of the vmapped one-point call. Every error must be at most half the allowance.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from autolens.point.solver.certified import bounds as B
from autolens.point.solver.certified import kernels as KN
from autolens.point.solver.certified import tables as T

from test_autolens.point.solver.certified.helpers import FILES

N_STACK = 8
CHUNK = 64


@pytest.fixture(name="refs", scope="module")
def make_refs():
    with np.load(FILES / "nfwe_kernel_references.npz") as data:
        return {k: data[k] for k in data.files}


def _one(X, q, phi):
    return KN.nfw_defl_j(
        jnp.zeros((1, 2)), q[None], phi[None], jnp.ones(1), jnp.ones(1), X[None]
    )[0, 0]


def _form_a(X, q, phi):
    return jax.jit(jax.vmap(_one))(X, q, phi)


def _form_b(X, q, phi):
    batch = lambda Xi, qi, pi: KN.nfw_defl_j(
        jnp.zeros((1, 2)), qi[None], pi[None], jnp.ones(1), jnp.ones(1), Xi
    )[0]
    Xb = jnp.stack([X, 0.5 * X, 2.0 * X, (1.0 + 1e-3) * X], 1)
    return jax.jit(jax.vmap(batch))(Xb, q, phi)[:, 0]


def _form_c(X, q, phi):
    def stacked(Xg, qg, pg):
        params = {
            "sis": {"c": jnp.zeros((0, 2)), "b": jnp.zeros((0,))},
            "sie": {
                "c": jnp.array([[0.3, -0.2]]),
                "b": jnp.array([1.1]),
                "q": jnp.array([0.7]),
                "phi": jnp.array([20.0]),
            },
            "dpie": {
                "c": jnp.zeros((0, 2)),
                "ra": jnp.zeros((0,)),
                "rs": jnp.zeros((0,)),
                "b0": jnp.zeros((0,)),
            },
            "nfw": {
                "c": jnp.zeros((0, 2)),
                "ks": jnp.zeros((0,)),
                "rs": jnp.zeros((0,)),
            },
            "shear": {"g1": jnp.array([0.05]), "g2": jnp.array([-0.03])},
            "nfwe": {
                "c": jnp.zeros((N_STACK, 2)),
                "q": qg,
                "phi": pg,
                "ks": jnp.ones(N_STACK),
                "rs": jnp.ones(N_STACK),
            },
        }
        # profile k at the group's points; the full stacked sum is compiled in the same program
        return KN.deflections_parts(params, Xg)["nfwe"], KN.deflections(params, Xg)

    n = X.shape[0] // N_STACK * N_STACK
    parts = jax.jit(jax.vmap(lambda a, b, c: stacked(a, b, c)[0]))(
        X[:n].reshape(-1, N_STACK, 2),
        q[:n].reshape(-1, N_STACK),
        phi[:n].reshape(-1, N_STACK),
    )
    k = jnp.arange(N_STACK)
    out = jnp.full((X.shape[0], 2), jnp.nan)
    return out.at[:n].set(parts[:, k, k].reshape(n, 2))


def _form_d(X, q, phi):
    """jit of lax.scan over 64-point chunks of vmap(one point); the points are padded to a whole chunk."""
    from jax import lax

    n = X.shape[0]
    m = -(-n // CHUNK) * CHUNK
    pad = lambda a: jnp.concatenate([a, jnp.repeat(a[-1:], m - n, 0)])

    def scanned(Xp, qp, pp):
        chunks = (
            Xp.reshape(-1, CHUNK, 2),
            qp.reshape(-1, CHUNK),
            pp.reshape(-1, CHUNK),
        )
        _, ys = lax.scan(lambda c, z: (c, jax.vmap(_one)(*z)), 0, chunks)
        return ys.reshape(-1, 2)

    return jax.jit(scanned)(pad(X), pad(q), pad(phi))[:n]


@pytest.fixture(name="ca", scope="module")
def make_ca(refs):
    nb = B.NfweBounds(T.nfwe_tables())
    n = len(refs["q"])
    p = {
        "c": jnp.zeros((n, 2)),
        "q": jnp.asarray(refs["q"]),
        "phi": jnp.zeros(n),
        "ks": jnp.ones(n),
        "rs": jnp.ones(n),
    }
    return np.asarray(nb.CA(p))


@pytest.mark.parametrize(
    "form",
    [_form_a, _form_b, _form_c, _form_d],
    ids=["a_vmap_one", "b_batch", "c_stacked", "d_scan_of_vmap"],
)
def test__compiled_kernel_error_within_half_the_noise_allowance(refs, ca, form):
    X = jnp.asarray(np.stack([refs["dy"], refs["dx"]], -1))
    out = np.asarray(form(X, jnp.asarray(refs["q"]), jnp.asarray(refs["phi"])))
    ok = np.all(np.isfinite(out), 1)
    # (kernel - hi) is exact for close doubles; subtracting lo gives the error against the double-double reference
    ey = (out[:, 0] - refs["ref_y_hi"]) - refs["ref_y_lo"]
    ex = (out[:, 1] - refs["ref_x_hi"]) - refs["ref_x_lo"]
    err_over_eps_ca = np.hypot(ey, ex)[ok] / (B.EPS * ca[ok])
    limit = 0.5 * B.NFWE_NOISE_FACTOR

    assert ok.sum() >= len(ok) - N_STACK
    assert err_over_eps_ca.max() <= limit, (
        f"worst {err_over_eps_ca.max():.1f} eps CA at point {int(np.argmax(err_over_eps_ca))}; "
        f"NFWE_NOISE_FACTOR {B.NFWE_NOISE_FACTOR:g} must be re-measured for this JAX version / compile path"
    )


def test__references_cover_the_five_regions(refs):
    assert len(refs["q"]) == 7500
    assert np.bincount(refs["region"]).tolist() == [1500] * 5
    assert refs["q"].min() >= 0.2 and refs["q"].max() <= 1.0
