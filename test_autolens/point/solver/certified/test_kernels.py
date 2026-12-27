"""
The certified solver's stacked deflection (``kernels.deflections`` on ``adapters.params_from``) against the library's
``deflections_yx_2d_from`` for every adapted class, directly and under ``jax.jit``, and the distance ratio of a
tracer with two source redshifts against the library's traced grids.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import autoarray as aa
import autogalaxy as ag
import autolens as al
from autolens.point.solver.certified import adapters as AD
from autolens.point.solver.certified import kernels as KN

from test_autolens.point.solver.certified.helpers import tracer_of

TOL = 1e-10  # arcsec
N_MODELS = 2
N_POINTS = 400

ELLIPTICAL_NFW = ("NFW", "NFWMCRLudlow", "NFWMCRScatterLudlow", "NFWM200")


def _ell(rng, e=None):
    e = rng.uniform(0.0, 0.6) if e is None else e
    a = rng.uniform(0.0, np.pi)
    return (float(e * np.sin(a)), float(e * np.cos(a)))


def _centre(rng):
    return (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)))


MAKERS = {
    "IsothermalSph": lambda r: ag.mp.IsothermalSph(
        centre=_centre(r), einstein_radius=r.uniform(0.3, 2.0)
    ),
    "Isothermal": lambda r: ag.mp.Isothermal(
        centre=_centre(r), ell_comps=_ell(r), einstein_radius=r.uniform(0.3, 2.0)
    ),
    "ExternalShear": lambda r: ag.mp.ExternalShear(
        gamma_1=r.uniform(-0.1, 0.1), gamma_2=r.uniform(-0.1, 0.1)
    ),
    "dPIEMassB0Sph": lambda r: ag.mp.dPIEMassB0Sph(
        centre=_centre(r),
        ra=float(r.choice([0.0, r.uniform(0.01, 0.5)])),
        rs=r.uniform(1, 20),
        b0=r.uniform(0.1, 2),
    ),
    "dPIEMassSph": lambda r: ag.mp.dPIEMassSph(
        centre=_centre(r),
        sigma=r.uniform(100, 400),
        r_core=r.uniform(0.01, 0.5),
        r_cut=r.uniform(1, 30),
    ),
    "dPIEMassSigma0Sph": lambda r: ag.mp.dPIEMassSigma0Sph(
        centre=_centre(r),
        sigma_0=r.uniform(100, 400),
        r_core=r.uniform(0.01, 0.5),
        r_cut=r.uniform(1, 30),
    ),
    "dPIEMassB0": lambda r: ag.mp.dPIEMassB0(
        centre=_centre(r),
        ell_comps=_ell(r, 0.3 * r.uniform()),
        ra=float(r.choice([0.0, r.uniform(0.01, 0.5)])),
        rs=r.uniform(1, 20),
        b0=r.uniform(0.1, 2),
    ),
    "dPIEMass": lambda r: ag.mp.dPIEMass(
        centre=_centre(r),
        ellipticity=r.uniform(0, 0.3),
        angle_pos=r.uniform(0, 180),
        sigma=r.uniform(100, 400),
        r_core=r.uniform(0.01, 0.5),
        r_cut=r.uniform(1, 30),
    ),
    "dPIEMassSigma0": lambda r: ag.mp.dPIEMassSigma0(
        centre=_centre(r),
        ellipticity=r.uniform(0, 0.3),
        angle_pos=r.uniform(0, 180),
        sigma_0=r.uniform(100, 400),
        r_core=r.uniform(0.01, 0.5),
        r_cut=r.uniform(1, 30),
    ),
    "NFWSph": lambda r: ag.mp.NFWSph(
        centre=_centre(r), kappa_s=r.uniform(0.05, 0.5), scale_radius=r.uniform(0.5, 30)
    ),
    "NFWMCRLudlowSph": lambda r: ag.mp.NFWMCRLudlowSph(
        centre=_centre(r), mass_at_200=10 ** r.uniform(11, 15)
    ),
    "NFWMCRDuffySph": lambda r: ag.mp.NFWMCRDuffySph(
        centre=_centre(r), mass_at_200=10 ** r.uniform(11, 15)
    ),
    "NFWVirialMassConcSph": lambda r: ag.mp.NFWVirialMassConcSph(
        centre=_centre(r),
        virial_mass=10 ** r.uniform(11, 15),
        concentration=r.uniform(3, 15),
    ),
    "NFWMCRScatterLudlowSph": lambda r: ag.mp.NFWMCRScatterLudlowSph(
        centre=_centre(r),
        mass_at_200=10 ** r.uniform(11, 15),
        scatter_sigma=r.uniform(-1, 1),
    ),
    "NFW": lambda r: ag.mp.NFW(
        centre=_centre(r),
        ell_comps=_ell(r),
        kappa_s=r.uniform(0.05, 0.5),
        scale_radius=r.uniform(0.5, 30),
    ),
    "NFWMCRLudlow": lambda r: ag.mp.NFWMCRLudlow(
        centre=_centre(r), ell_comps=_ell(r), mass_at_200=10 ** r.uniform(11, 15)
    ),
    "NFWMCRScatterLudlow": lambda r: ag.mp.NFWMCRScatterLudlow(
        centre=_centre(r),
        ell_comps=_ell(r),
        mass_at_200=10 ** r.uniform(11, 15),
        scatter_sigma=r.uniform(-1, 1),
    ),
    "NFWM200Sph": lambda r: ag.mp.NFWM200Sph(
        centre=_centre(r), mass_at_200=10 ** r.uniform(11, 15), c200=r.uniform(3, 15)
    ),
    "NFWM200": lambda r: ag.mp.NFWM200(
        centre=_centre(r),
        ell_comps=_ell(r),
        mass_at_200=10 ** r.uniform(11, 15),
        c200=ag.mp.Ludlow16(scatter_sigma=r.uniform(-1, 1)),
    ),
}

for _e in (0.0, 1e-7, 1e-3, 0.3):
    MAKERS[f"dPIEMassB0 |ell|={_e:g}"] = lambda r, e=_e: ag.mp.dPIEMassB0(
        centre=_centre(r),
        ell_comps=_ell(r, e),
        ra=float(r.choice([0.0, 0.2])),
        rs=r.uniform(1, 20),
        b0=r.uniform(0.1, 2),
    )


def _away(profile, X):
    """Points further than 1e-3" (and 1e-3 r_s) from the centre and, for an elliptical NFW, from its foci."""
    c = np.asarray(getattr(profile, "centre", (1e9, 1e9)), float)
    d = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
    keep = d > 1e-3
    if hasattr(profile, "scale_radius"):
        rs = float(profile.scale_radius)
        keep &= d > 1e-3 * rs
        if type(profile).__name__ in ELLIPTICAL_NFW:
            q, phi = ag.convert.axis_ratio_and_angle_from(
                ell_comps=profile.ell_comps, xp=np
            )
            e = np.sqrt(max(1 - q * q, 0.0)) * rs
            ph = np.deg2rad(phi)
            for s in (1, -1):
                fy, fx = c[0] + s * e * np.sin(ph), c[1] + s * e * np.cos(ph)
                keep &= np.hypot(X[:, 0] - fy, X[:, 1] - fx) > 1e-3 * rs
    return X[keep]


_deflections_jit = jax.jit(KN.deflections)


@pytest.mark.parametrize("name", list(MAKERS))
def test__kernel_matches_library_deflection(name):
    rng = np.random.default_rng(sorted(MAKERS).index(name) + 11)

    for _ in range(N_MODELS):
        profile = MAKERS[name](rng)
        analysis = AD.analyse(tracer_of(profile))
        assert analysis.refusal_reasons == ()
        params = AD.params_from(analysis.profiles, analysis.structure)

        extent = max(
            3.0,
            3 * float(getattr(profile, "rs", getattr(profile, "scale_radius", 1.0))),
        )
        X = np.concatenate(
            [
                rng.uniform(-extent, extent, (N_POINTS // 2, 2)),
                rng.uniform(-3, 3, (N_POINTS // 2, 2)),
            ]
        )
        X = _away(profile, X)

        library = np.asarray(profile.deflections_yx_2d_from(grid=aa.Grid2DIrregular(X)))
        direct = np.asarray(KN.deflections(params, jnp.asarray(X)))
        jitted = np.asarray(_deflections_jit(params, jnp.asarray(X)))

        assert np.hypot(*(direct - library).T).max() <= TOL
        assert np.hypot(*(jitted - library).T).max() <= TOL


def test__distance_ratio_per_source_plane_matches_library_traced_grids():
    lens = al.mp.Isothermal(
        centre=(0.1, -0.05), ell_comps=(0.1, 0.05), einstein_radius=1.3
    )
    shear = al.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.03)
    tracer = tracer_of(lens, shear, lens_redshift=0.4, source_redshifts=(1.0, 2.5))
    X = np.random.default_rng(3).uniform(-3.0, 3.0, (300, 2))
    traced = tracer.traced_grid_2d_list_from(grid=aa.Grid2DIrregular(X))

    ratios = {}
    for plane_redshift in (1.0, 2.5, None):
        analysis = AD.analyse(tracer, plane_redshift=plane_redshift)
        params = AD.params_from(analysis.profiles, analysis.structure)
        ratio = float(
            AD.distance_ratio(tracer, analysis.redshift_lens, analysis.redshift_target)
        )
        beta = X - ratio * np.asarray(KN.deflections(params, jnp.asarray(X)))
        expected = np.asarray(traced[analysis.plane_index])
        assert np.abs(beta - expected).max() <= TOL
        ratios[plane_redshift] = ratio

    assert ratios[2.5] == 1.0
    assert ratios[None] == 1.0
    assert 0.0 < ratios[1.0] < 1.0
