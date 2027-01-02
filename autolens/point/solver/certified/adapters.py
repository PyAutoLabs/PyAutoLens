"""
Tracer -> mass profiles -> stacked parameters for the certified point solver.

Two halves:

- **Static (Python side)**: which plane is solved for, which galaxies and mass fields lens it, which profile classes
  they carry and what the static structure of the stacked parameters is (per-family counts, the number of elliptical
  dPIEs and, for each, whether it is zero-core). A model the solver can never solve (an unsupported profile class,
  mass in more than one plane in front of the target, no mass at all) gets a non-empty tuple of refusal reasons.
  Nothing here reads a parameter value except an elliptical dPIE's ``ra`` when it is a concrete value (not a JAX
  tracer).
- **Traced**: the stacked parameters themselves and the parameter-domain predicate ``domain_ok``. They accept JAX
  tracers (they run under ``jit`` and ``vmap``), so no parameter is ever converted to a Python float; ``jax`` is
  imported inside these functions only.

Profile classes are matched by EXACT type (a subclass may change the deflection):

==========================================================================================  ===========
``IsothermalSph``                                                                           ``sis``
``Isothermal``                                                                              ``sie``
``ExternalShear``                                                                           ``shear``
``dPIEMassB0Sph``, ``dPIEMassSph``, ``dPIEMassSigma0Sph``                                   ``dpie``
``dPIEMassB0``, ``dPIEMass``, ``dPIEMassSigma0``                                            ``edpie``
``NFWSph``, ``NFWMCRLudlowSph``, ``NFWMCRDuffySph``, ``NFWVirialMassConcSph``,
``NFWMCRScatterLudlowSph``, ``NFWM200Sph``                                                  ``nfw``
``NFW``, ``NFWMCRLudlow``, ``NFWMCRScatterLudlow``, ``NFWM200``                             ``nfwe``
==========================================================================================  ===========

An elliptical dPIE (family ``edpie``) is stacked as two pieces: zero-core (a concrete ``ra`` equal to 0) as
``sie(b = b0)`` + ``pie(core rs, amp -b0)``; otherwise as the cored pair ``pie(ra, +K)``, ``pie(rs, -K)``,
``K = b0 rs / (rs - ra)``. Its ellipticity follows the library's ``_ellip``: ``min(|ell_comps|, 0.99999)``, no
lower clamp.
"""

from typing import NamedTuple, Optional, Tuple

import numpy as np

FAMILIES = ("sis", "sie", "dpie", "nfw", "shear")

_CLASS_NAMES = {
    "IsothermalSph": "sis",
    "Isothermal": "sie",
    "ExternalShear": "shear",
    "dPIEMassB0Sph": "dpie",
    "dPIEMassSph": "dpie",
    "dPIEMassSigma0Sph": "dpie",
    "dPIEMassB0": "edpie",
    "dPIEMass": "edpie",
    "dPIEMassSigma0": "edpie",
    "NFWSph": "nfw",
    "NFWMCRLudlowSph": "nfw",
    "NFWMCRDuffySph": "nfw",
    "NFWVirialMassConcSph": "nfw",
    "NFWMCRScatterLudlowSph": "nfw",
    "NFWM200Sph": "nfw",
    "NFW": "nfwe",
    "NFWMCRLudlow": "nfwe",
    "NFWMCRScatterLudlow": "nfwe",
    "NFWM200": "nfwe",
}

# the elliptical dPIE's ellipticity clamp (the library's `_ellip`)
MAX_ELLIP = 0.99999
# the point-noise cap the finish assumes per profile (bounds.NOISE_CAP); amplitude tests in domain_ok
NOISE_CAP = 1e-9
EPS = float(np.finfo(float).eps)


def family_of_class() -> dict:
    """{library class: family}, exact types."""
    import autogalaxy as ag

    return {getattr(ag.mp, name): fam for name, fam in _CLASS_NAMES.items()}


class Structure(NamedTuple):
    """The static structure of a model's stacked parameters (hashable: one compiled solve per structure)."""

    n_sis: int
    n_sie: int
    n_dpie: int
    n_nfw: int
    n_shear: int
    n_nfwe: int
    edpie_zero_core: Tuple[bool, ...]

    @property
    def n_edpie(self) -> int:
        return len(self.edpie_zero_core)

    @property
    def n_mass(self) -> int:
        return (
            self.n_sis
            + self.n_sie
            + self.n_dpie
            + self.n_nfw
            + self.n_shear
            + self.n_nfwe
            + self.n_edpie
        )

    @property
    def n_profiles(self) -> int:
        """Stacked entries: every profile once, every elliptical dPIE twice."""
        return self.n_mass + self.n_edpie

    @property
    def has_zero_core_entry(self) -> bool:
        """Whether the stacked model has an sis, sie or dpie entry (the repair's static condition)."""
        return (
            self.n_sis
            + self.n_sie
            + self.n_dpie
            + sum(1 for z in self.edpie_zero_core if z)
        ) > 0


class Analysis(NamedTuple):
    plane_index: int
    redshift_target: float
    redshift_lens: Optional[float]
    profiles: tuple
    structure: Optional[Structure]
    refusal_reasons: Tuple[str, ...]


def _is_tracer(value) -> bool:
    try:
        import jax
    except ImportError:  # pragma: no cover
        return False
    return isinstance(value, jax.core.Tracer)


def plane_index_from(tracer, plane_redshift=None) -> int:
    """The index of the plane solved for: the last plane, or the plane at ``plane_redshift``."""
    if plane_redshift is None:
        return len(tracer.plane_redshifts) - 1
    plane_index = tracer.plane_index_via_redshift_from(redshift=plane_redshift)
    if plane_index is None:
        raise ValueError(
            f"No plane in the tracer has redshift {plane_redshift}, so the solver cannot "
            f"determine which plane to solve for. The tracer's plane redshifts are "
            f"{list(tracer.plane_redshifts)}. Pass `plane_redshift` as one of these, or omit "
            f"it to solve for the last plane."
        )
    return plane_index


def analyse(tracer, plane_redshift=None) -> Analysis:
    """
    The static analysis of a tracer: target plane, lens plane, the mass profiles in front of the target (the galaxies'
    then the fields', each in its ``cls_list_from(cls=MassProfile)`` order), their structure and the static refusal
    reasons (empty when the model is supported). A galaxy or field in front of the target whose class is not exactly
    ``Galaxy`` or ``MassField`` is refused: its deflections are not adapted.
    """
    import autogalaxy as ag

    plane_index = plane_index_from(tracer=tracer, plane_redshift=plane_redshift)
    z_target = float(tracer.plane_redshifts[plane_index])
    fam_of = family_of_class()
    profiles, zs, reasons = [], [], []
    # Every deflection the tracer applies comes from its plane members (tracer_util.traced_grid_2d_list_from):
    # its galaxies and its fields, each summing the MassProfile attributes of its __dict__. A subclass may deflect
    # differently (a LineOfSightField also moves where light crosses the lens plane), so it is refused.
    for member in tracer.members:
        if float(member.redshift) >= z_target:
            continue
        if type(member) not in (ag.Galaxy, ag.MassField):
            kind = "mass field" if isinstance(member, ag.MassField) else "galaxy"
            reasons.append(
                f"unsupported {kind} class {type(member).__module__}.{type(member).__qualname__} in front of "
                f"the target plane (exact type Galaxy or MassField required)"
            )
            continue
        mps = member.cls_list_from(cls=ag.mp.MassProfile)
        if mps:
            zs.append(float(member.redshift))
        profiles.extend(mps)
    planes = sorted(set(zs))
    if len(planes) > 1:
        reasons.append(
            f"mass in {len(planes)} planes in front of the target plane (redshifts {planes}); the solver "
            f"supports one lens plane"
        )
    if not profiles:
        reasons.append("no mass profile in front of the target plane")
    counts = {f: 0 for f in FAMILIES + ("nfwe",)}
    edpie_zero_core = []
    for p in profiles:
        fam = fam_of.get(type(p))
        if fam is None:
            reasons.append(
                f"unsupported mass profile class {type(p).__module__}.{type(p).__qualname__} (exact type)"
            )
            continue
        if fam in ("nfw", "nfwe"):
            slope = getattr(p, "inner_slope", 1.0)
            if not _is_tracer(slope) and abs(float(slope) - 1.0) > 1e-12:
                reasons.append(f"{type(p).__name__} with inner_slope != 1")
                continue
        if fam == "edpie":
            ra = p.ra
            edpie_zero_core.append(bool(not _is_tracer(ra) and float(ra) == 0.0))
        else:
            counts[fam] += 1
    structure = None
    if not reasons:
        structure = Structure(
            n_sis=counts["sis"],
            n_sie=counts["sie"],
            n_dpie=counts["dpie"],
            n_nfw=counts["nfw"],
            n_shear=counts["shear"],
            n_nfwe=counts["nfwe"],
            edpie_zero_core=tuple(edpie_zero_core),
        )
    return Analysis(
        plane_index=plane_index,
        redshift_target=z_target,
        redshift_lens=planes[0] if len(planes) == 1 else None,
        profiles=tuple(profiles),
        structure=structure,
        refusal_reasons=tuple(reasons),
    )


def n_edpie_of(profiles) -> int:
    """The number of elliptical dPIEs among profiles (exact types), for the slot rule of a refused model."""
    fam_of = family_of_class()
    return sum(1 for p in profiles if fam_of.get(type(p)) == "edpie")


def distance_ratio(tracer, redshift_lens, redshift_target):
    """
    r with beta = theta - r sum_p alpha_p(theta) on the target plane: the cosmology's scaling factor between the
    lens plane and the target, relative to the last plane (exactly 1 for the last plane).

    It uses NumPy for a fixed cosmology and ``jax.numpy`` when a cosmology parameter is traced (a free ``H0`` under
    ``jit`` / ``vmap``).
    """
    xp = np
    if any(_is_tracer(value) for value in vars(tracer.cosmology).values()):
        import jax.numpy as xp

    return tracer.cosmology.scaling_factor_between_redshifts_from(
        redshift_0=redshift_lens,
        redshift_1=redshift_target,
        redshift_final=tracer.plane_redshifts[-1],
        xp=xp,
    )


# ============================================================================ traced half
def _any_tracer(profiles) -> bool:
    import jax

    for p in profiles:
        for v in vars(p).values():
            for leaf in jax.tree_util.tree_leaves(v):
                if isinstance(leaf, jax.core.Tracer):
                    return True
    return False


def params_from(profiles, structure: Structure) -> dict:
    """
    Stacked per-family parameters from profile objects whose attributes may be JAX tracers.

    The conversion uses NumPy when every attribute is concrete (the values are then those of the library's NumPy
    path) and ``jax.numpy`` otherwise (under ``jit`` / ``vmap``; the library's ``convert`` then nudges ell_comps off
    (0, 0) so gradients stay finite there). The result's leaves are JAX arrays either way.
    """
    import jax
    import jax.numpy as jnp
    import autogalaxy.convert as conv

    xp = jnp if _any_tracer(profiles) else np
    fam_of = family_of_class()
    fam = {f: [] for f in FAMILIES + ("edpie", "nfwe")}
    for p in profiles:
        fam[fam_of[type(p)]].append(p)
    a = lambda v: xp.asarray(v, dtype=xp.float64)
    c = lambda ps: (
        xp.stack([xp.stack([a(q.centre[0]), a(q.centre[1])]) for q in ps])
        if ps
        else xp.zeros((0, 2))
    )
    st = lambda vals: xp.stack([a(v) for v in vals]) if vals else xp.zeros((0,))

    def q_phi(ell_comps):
        return conv.axis_ratio_and_angle_from(
            ell_comps=(a(ell_comps[0]), a(ell_comps[1])), xp=xp
        )

    def edpie_q_phi(p):
        # the library's `_ellip`: min(|ell_comps|, 0.99999), traced components nudged off the origin
        e0, e1 = a(p.ell_comps[0]), a(p.ell_comps[1])
        e1n = conv._nudge_off_origin(e0, e1, xp=xp)
        eps = xp.minimum(xp.sqrt(e0**2 + e1n**2), MAX_ELLIP)
        q = (1.0 - eps) / (1.0 + eps)
        _, ang = q_phi(p.ell_comps)
        return q, ang

    # elliptical dPIEs -> pieces
    sie_x, pie_x, pair = [], [], []
    for p, zero_core in zip(fam["edpie"], structure.edpie_zero_core):
        q, phi = edpie_q_phi(p)
        cc = (p.centre[0], p.centre[1])
        if zero_core:
            pair += [-1]
            sie_x.append({"c": cc, "b": a(p.b0), "q": q, "phi": phi})
            pie_x.append(
                {"c": cc, "q": q, "phi": phi, "core": a(p.rs), "amp": -a(p.b0)}
            )
        else:
            ra, rs, b0 = a(p.ra), a(p.rs), a(p.b0)
            K = b0 * rs / (rs - ra)
            k0 = len(pie_x)
            pair += [k0 + 1, k0]
            pie_x.append({"c": cc, "q": q, "phi": phi, "core": ra, "amp": K})
            pie_x.append({"c": cc, "q": q, "phi": phi, "core": rs, "amp": -K})
    out = {}
    out["sis"] = {"c": c(fam["sis"]), "b": st([q.einstein_radius for q in fam["sis"]])}
    qs, phis = [], []
    for q in fam["sie"]:
        qq, ang = q_phi(q.ell_comps)
        qs.append(qq)
        phis.append(ang)
    cc = [xp.stack([a(q.centre[0]), a(q.centre[1])]) for q in fam["sie"]] + [
        xp.stack([a(pc["c"][0]), a(pc["c"][1])]) for pc in sie_x
    ]
    out["sie"] = {
        "c": xp.stack(cc) if cc else xp.zeros((0, 2)),
        "b": st([q.einstein_radius for q in fam["sie"]] + [pc["b"] for pc in sie_x]),
        "q": st(qs + [pc["q"] for pc in sie_x]),
        "phi": st(phis + [pc["phi"] for pc in sie_x]),
    }
    if pie_x:
        out["pie"] = {
            "c": xp.stack([xp.stack([a(pc["c"][0]), a(pc["c"][1])]) for pc in pie_x]),
            "q": st([pc["q"] for pc in pie_x]),
            "phi": st([pc["phi"] for pc in pie_x]),
            "core": st([pc["core"] for pc in pie_x]),
            "amp": st([pc["amp"] for pc in pie_x]),
            "pair": np.array(pair, dtype=np.int32),
        }
        # the raw parameters, for the domain predicate only
        out["edpie"] = {
            "ra": st([p.ra for p in fam["edpie"]]),
            "rs": st([p.rs for p in fam["edpie"]]),
            "b0": st([p.b0 for p in fam["edpie"]]),
        }
    out["dpie"] = {
        "c": c(fam["dpie"]),
        "ra": st([q.ra for q in fam["dpie"]]),
        "rs": st([q.rs for q in fam["dpie"]]),
        "b0": st([q.b0 for q in fam["dpie"]]),
    }
    out["nfw"] = {
        "c": c(fam["nfw"]),
        "ks": st([q.kappa_s for q in fam["nfw"]]),
        "rs": st([q.scale_radius for q in fam["nfw"]]),
    }
    out["shear"] = {
        "g1": st([q.gamma_1 for q in fam["shear"]]),
        "g2": st([q.gamma_2 for q in fam["shear"]]),
    }
    if fam["nfwe"]:
        qp = [q_phi(getattr(q, "ell_comps", (0.0, 0.0))) for q in fam["nfwe"]]
        out["nfwe"] = {
            "c": c(fam["nfwe"]),
            "q": st([v[0] for v in qp]),
            "phi": st([v[1] for v in qp]),
            "ks": st([q.kappa_s for q in fam["nfwe"]]),
            "rs": st([q.scale_radius for q in fam["nfwe"]]),
        }
    return jax.tree_util.tree_map(jnp.asarray, out)


def domain_ok(params, q_min_elliptical, pie_noise_factor, nfwe_noise_factor):
    """
    TRACED parameter-domain predicate (a scalar bool; under jit the parameters are tracers, so no Python-side check
    could run). False -> the solve reports refused = True (part of the flag).

    sis b > 0; sie b > 0, 0 < q <= 1; dpie b0 > 0, ra >= 0, rs > 0, ra != rs; nfw kappa_s > 0, rs > 0; elliptical
    dPIE ra >= 0, rs > 0, ra != rs, b0 > 0 (finite) and its pieces core > 0, amp != 0, q_min <= q <= 1, and the
    amplitude within the point-noise cap; elliptical NFW q_min <= q <= 1, kappa_s > 0, r_s > 0 and the amplitude
    within the point-noise cap; shear finite; every centre finite.
    """
    import jax.numpy as jnp

    ok = jnp.array(True)
    fin = lambda v: jnp.all(jnp.isfinite(v))
    p = params.get("sis")
    if p is not None and p["b"].shape[0]:
        ok = ok & fin(p["c"]) & fin(p["b"]) & jnp.all(p["b"] > 0)
    p = params.get("sie")
    if p is not None and p["b"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["b"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["b"] > 0)
            & jnp.all(p["q"] > 0)
            & jnp.all(p["q"] <= 1)
        )
    p = params.get("dpie")
    if p is not None and p["b0"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["b0"])
            & fin(p["ra"])
            & fin(p["rs"])
            & jnp.all(p["b0"] > 0)
            & jnp.all(p["ra"] >= 0)
            & jnp.all(p["rs"] > 0)
            & jnp.all(p["ra"] != p["rs"])
        )
    p = params.get("nfw")
    if p is not None and p["ks"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["ks"])
            & fin(p["rs"])
            & jnp.all(p["ks"] > 0)
            & jnp.all(p["rs"] > 0)
        )
    p = params.get("edpie")
    if p is not None and p["b0"].shape[0]:
        ok = (
            ok
            & fin(p["ra"])
            & fin(p["rs"])
            & jnp.all(p["ra"] >= 0.0)
            & jnp.all(p["rs"] > 0.0)
            & jnp.all(p["ra"] != p["rs"])
            & jnp.all(p["b0"] > 0)
        )
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["amp"])
            & fin(p["core"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["amp"] != 0)
            & jnp.all(p["core"] > 0)
            & jnp.all(p["q"] > 0)
            & jnp.all(p["q"] <= 1)
            & jnp.all(p["q"] >= q_min_elliptical * (1 - 1e-12))
            & ~jnp.any(pie_noise_factor * EPS * jnp.abs(p["amp"]) * 3.0 > NOISE_CAP)
        )
    p = params.get("nfwe")
    if p is not None and p["ks"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["ks"])
            & fin(p["rs"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["ks"] > 0)
            & jnp.all(p["rs"] > 0)
            & jnp.all(p["q"] >= q_min_elliptical * (1 - 1e-12))
            & jnp.all(p["q"] <= 1)
            & ~jnp.any(
                nfwe_noise_factor * EPS * jnp.abs(p["ks"]) * jnp.abs(p["rs"]) * 2.0
                > NOISE_CAP
            )
        )
    p = params.get("shear")
    if p is not None and p["g1"].shape[0]:
        ok = ok & fin(p["g1"]) & fin(p["g2"])
    return ok
