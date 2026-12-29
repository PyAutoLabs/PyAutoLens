"""
The certified point solver: an opt-in JAX image finder that returns every image above a magnification threshold
inside its field box, or raises a flag.

``CertifiedPointSolver`` sits beside ``PointSolver`` (which it does not change). Where ``PointSolver`` keeps the
triangles whose traced image contains the source, this solver keeps every triangle whose traced image lies within
a proven bound of the source (interpolation error of each mass profile plus floating-point noise), discards only
triangles proven to hold no root, and finishes each final cell with a Newton step and a ball test that certifies a
unique root. The final cells it cannot resolve are split further on their own (the local refinement, ``refine``) until
each is settled by the same proofs. Anything still unresolved raises the flag; nothing is dropped silently.

This module imports neither ``jax`` nor the solver's JAX modules at module level (NumPy is the library default);
they are imported inside the methods.

Contract (what a solve guarantees): one massive lens plane, fp64, the profile classes listed in ``adapters``.
Every image with ``|mu| > magnification_threshold`` inside ``[y_min, y_max] x [x_min, x_max]`` of the exact model
is returned, or the flag is raised. The bound tables are sampled maxima with 1 to 2 % margins, not proofs.
"""

import logging
import math
from typing import Optional, Tuple

import numpy as np

import autoarray as aa

from autolens import exc

logger = logging.getLogger(__name__)

# the frozen setting (K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20) and its fallback (slR7B, no repair)
_SIE_REFINE = 4
_N_NEWTON = 12
_REPAIR = (4, 4, 6, 20)
_SCALE_GALAXY, _SCALE_CLUSTER, _SCALE_SWITCH = 0.4, 2.0, 20.0


class _Plan:
    """The static plan of one compiled solve: settings, slots, lattice, field box (never a pytree leaf)."""

    def __init__(self, solver: "CertifiedPointSolver", structure):
        from . import lattice as L
        from .search import SLOT_RULES

        scale = solver.start_scale
        self.scale = scale
        self.s_stop = float(solver.stop_scale)
        sl = SLOT_RULES[solver.slot_rule](scale, structure.n_edpie)
        self.K = int(sl["K"])
        self.K_newton = int(min(sl["K_newton"] or sl["K"], sl["K"]))
        self.cut_C, self.cut_Cr, self.faint_C = sl["cut_C"], sl["cut_Cr"], sl["faint_C"]
        self.sie_refine = _SIE_REFINE
        self.mu_threshold = float(solver.magnification_threshold)
        self.mu_faint = float(solver.magnification_threshold)
        self.n_newton = _N_NEWTON
        self.repair = _REPAIR if solver.repair else None
        self.refine_levels = int(solver.refine_levels)
        self.n_profiles = structure.n_profiles
        self.box_centre = solver.box_centre
        self.box_half = solver.box_half
        self.n_levels = int(math.ceil(math.log2(scale / self.s_stop))) + 1
        verts, idx, V0, side0, n_pts = L.lattice(self.box_centre, self.box_half, scale)
        self.verts_np, self.idx_np, self.V0_np, self.side0 = verts, idx, V0, side0
        self.group_g, self.group_of, self.group_spread = L.groups(V0, 2.0 * side0)
        self.coverage_points = n_pts
        self.sides = side0 / 2.0 ** np.arange(self.n_levels)
        self.half = (
            max(self.box_half[0], self.box_half[1])
            + abs(self.box_centre[0])
            + abs(self.box_centre[1])
            + 2 * scale
        )


def _slots_of(solver, structure_or_none, profiles) -> Tuple[int, int, int]:
    """(K, K_newton, number of image slots M) the slot rule, repair and refinement give, for a refused model
    too."""
    from .search import SLOT_RULES
    from . import adapters

    if structure_or_none is not None:
        n_edpie = structure_or_none.n_edpie
        has_zc = structure_or_none.has_zero_core_entry
    else:
        n_edpie = adapters.n_edpie_of(profiles)
        fam_of = adapters.family_of_class()
        has_zc = any(
            fam_of.get(type(p)) in ("sis", "sie", "dpie")
            or (
                fam_of.get(type(p)) == "edpie"
                and not adapters._is_tracer(p.ra)
                and float(p.ra) == 0.0
            )
            for p in profiles
        )
    sl = SLOT_RULES[solver.slot_rule](solver.start_scale, n_edpie)
    K = int(sl["K"])
    Kn = int(min(sl["K_newton"] or K, K))
    extra = 0
    if solver.repair and has_zc:
        U, nr, nphi, _ = _REPAIR
        extra = U * nr * nphi
    if solver.refine_levels > 0:
        from .refine import IMAGE_ROWS

        extra += IMAGE_ROWS
    return K, Kn, Kn + extra


_TABLE_OBJECTS = {}


def _bound_objects():
    """
    (Bounds, LamMin), built from the packaged tables on first use and cached for the process.

    The first use may come inside a ``jax.jit`` trace (a traced ``solve_result``); the objects are built under
    ``jax.ensure_compile_time_eval`` so their arrays are concrete constants, not tracers of that trace (which the
    process-wide cache would otherwise leak into every later solve).
    """
    if not _TABLE_OBJECTS:
        import jax

        from . import bounds as B
        from . import tables as T

        with jax.ensure_compile_time_eval():
            _TABLE_OBJECTS["bounds"] = B.Bounds(
                T.certified_tables(), T.pie_tables(), T.nfwe_tables()
            )
            _TABLE_OBJECTS["lammin"] = B.LamMin(T.lammin_tables())
    return _TABLE_OBJECTS["bounds"], _TABLE_OBJECTS["lammin"]


def _require_x64():
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "CertifiedPointSolver needs 64-bit JAX (fp64 is part of its contract): jax_enable_x64 is off. The "
            "PyAuto stack turns it on at import; set JAX_ENABLE_X64=1 or call "
            "jax.config.update('jax_enable_x64', True) before the first solve."
        )


class CertifiedSolveResult:
    """
    The outcome of one certified solve (a JAX pytree with static shapes; ``refusal_reasons`` is static aux data).

    Attributes
    ----------
    positions
        (M, 2) image-plane (y, x) positions; ``inf`` in rows that hold no image.
    magnifications
        (M,) signed magnification of each image; NaN in rows that hold no image.
    image_mask
        (M,) whether the row holds an image (``|mu| > magnification_threshold`` inside the field box).
    certified
        (M,) whether the image's cell passed the ball test (a unique root of the exact model); one of the repair's
        extra images only if the local refinement certifies the same root.
    flag
        ``refused | search_overflow | newton_overflow | (n_unresolved > 0)``: when it is False every image with
        ``|mu| > magnification_threshold`` in the field box is returned.
    refused
        The model is outside the solver's supported domain (static refusal, or traced parameter values); no image
        is returned.
    search_overflow, newton_overflow
        More cells than search slots at some level / more final cells than Newton slots.
    cut_overflow
        The cut test's slots were full at some level (reported only: untested cells stay kept, which is sound).
    n_unresolved
        Final cells not resolved (ball test failed and not proven faint), or holding an uncertified Newton point on a
        singular or NFW centre, after the local refinement (0 when it settled every one of them).
    n_faint
        Final cells not resolved but proven faint (every point ``|mu| < magnification_threshold``).
    slots
        The number of search slots the slot rule gave.
    refusal_reasons
        Static refusal reasons (empty unless the model's composition is unsupported).
    n_refined
        Final cells the search left unresolved and handed to the local refinement (0 when it did not run).
    refine_levels
        Levels of the local refinement that had a live cell of this source.
    refine_overflow
        The local refinement did not have room for this source's cells or images; ``n_unresolved`` then keeps its
        value from before the refinement.
    """

    def __init__(
        self,
        positions,
        magnifications,
        image_mask,
        certified,
        flag,
        refused,
        search_overflow,
        newton_overflow,
        cut_overflow,
        n_unresolved,
        n_faint,
        slots,
        refusal_reasons: Tuple[str, ...] = (),
        n_refined=0,
        refine_levels=0,
        refine_overflow=False,
    ):
        self.positions = positions
        self.magnifications = magnifications
        self.image_mask = image_mask
        self.certified = certified
        self.flag = flag
        self.refused = refused
        self.search_overflow = search_overflow
        self.newton_overflow = newton_overflow
        self.cut_overflow = cut_overflow
        self.n_unresolved = n_unresolved
        self.n_faint = n_faint
        self.slots = slots
        self.n_refined = n_refined
        self.refine_levels = refine_levels
        self.refine_overflow = refine_overflow
        self.refusal_reasons = tuple(refusal_reasons)

    @staticmethod
    def _register():
        from autoarray.abstract_ndarray import register_instance_pytree

        register_instance_pytree(CertifiedSolveResult, no_flatten=("refusal_reasons",))

    def causes(self) -> Tuple[str, ...]:
        """The reasons the flag is raised, as strings (concrete results only; empty when it is not raised)."""
        out = []
        if bool(self.refused):
            if self.refusal_reasons:
                out += [f"refused: {r}" for r in self.refusal_reasons]
            else:
                out.append(
                    "refused: parameter values outside the supported domain (non-finite or non-positive "
                    "amplitude or scale, elliptical dPIE or elliptical NFW axis ratio below 0.2, or an amplitude "
                    "beyond the point-noise cap)"
                )
        if bool(self.search_overflow):
            out.append(
                f"search overflow: more candidate cells than the {int(self.slots)} search slots"
            )
        if bool(self.newton_overflow):
            out.append("newton overflow: more final cells than the Newton slots")
        if int(self.n_unresolved) > 0:
            out.append(f"{int(self.n_unresolved)} unresolved final cell(s)")
        if bool(self.refine_overflow):
            out.append("refinement overflow: more unresolved cells or images than its slots")
        return tuple(out)


class CertifiedPointSolver:
    def __init__(
        self,
        y_min: float,
        y_max: float,
        x_min: float,
        x_max: float,
        scale: Optional[float] = None,
        stop_scale: float = 0.01,
        magnification_threshold: float = 0.1,
        slot_rule: str = "R7",
        repair: bool = False,
        refine_levels: int = 16,
    ):
        """
        A certified image finder for point sources: every image with ``|mu| > magnification_threshold`` inside the
        field box ``[y_min, y_max] x [x_min, x_max]`` is returned, or the result is flagged.

        Opt-in alternative to ``PointSolver`` for one massive lens plane (fp64 JAX). It searches a triangle lattice
        with proven per-profile interpolation-error bounds, discards only cells proven to hold no root (or proven
        faint), certifies each image with a ball test, and raises a flag for anything it cannot resolve. A flagged
        model can be re-solved once with ``fallback()`` (slots doubled, stop scale / 4).

        ``solve`` returns positions as ``PointSolver.solve`` does. Concrete: a flagged solve logs a warning with its
        causes and returns its images; a refused one raises ``exc.CertifiedSolverRefused``. Traced (inside
        ``jax.jit`` / ``jax.vmap``): a flagged or refused solve returns NaN in every row, so it can never be taken
        for a certified one; an unflagged solve returns its images padded with ``inf`` rows. ``solve_result`` is the
        call that gives the flag, its causes and the images of a flagged solve.

        Parameters
        ----------
        y_min, y_max, x_min, x_max
            The field box. Images outside it are never returned; the guarantee covers every image inside it.
        scale
            The side of the step-0 triangle lattice. ``None`` uses the validated choice for the field: 0.4" when the
            longer box side is at most 20", 2.0" above. A scale below 1" is treated as galaxy scale by the slot rule.
        stop_scale
            The cell side at which the search stops and the Newton finish starts.
        magnification_threshold
            Images with ``|mu|`` at or below this are not returned; cells proven to hold only points below it do not
            raise the flag.
        slot_rule
            ``"R7"`` (the default slots: 128 search slots, 256 for models with more than 45 elliptical dPIEs at
            cluster scale) or ``"R7B"`` (the fallback's: 256 search slots, 1024 above 45 elliptical dPIEs).
        repair
            Polar Newton repair next to zero-core centres in uncertified cells: extra, uncertified images in
            flagged solves. Changes no flag or count. Off by default: a model-fit never scores a flagged solve
            (``solve_with_flag``), so the repair's images would never reach a likelihood, and it costs about 10 %
            per solve and a quarter of the compile time on zero-core models. Turn it on for diagnostic
            ``solve_result`` calls on flagged models.
        refine_levels
            The most times the local refinement halves the final cells the search leaves unresolved, before the flag
            is raised (16 takes the default stop scale to about 1e-7"). It changes nothing in a solve without such
            cells. The flag clears only if every one of them is settled by the solver's own proofs; the images found
            on the way are certified. 0 turns the refinement off.
        """
        if slot_rule not in ("R7", "R7B"):
            raise ValueError(f"slot_rule must be 'R7' or 'R7B', not {slot_rule!r}")
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.scale = None if scale is None else float(scale)
        self.stop_scale = float(stop_scale)
        self.magnification_threshold = float(magnification_threshold)
        self.slot_rule = slot_rule
        self.repair = bool(repair)
        self.refine_levels = int(refine_levels)
        if self.refine_levels < 0:
            raise ValueError("refine_levels must be 0 (no refinement) or more")
        if not (self.y_max > self.y_min and self.x_max > self.x_min):
            raise ValueError("the field box must have y_max > y_min and x_max > x_min")
        self._plans = {}
        self._jitted = {}
        self._fallback = None

    def __getstate__(self):
        # the compile caches and the cached fallback hold jitted functions and plans; they are rebuilt on first use
        state = self.__dict__.copy()
        state["_plans"] = {}
        state["_jitted"] = {}
        state["_fallback"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # a pickle from before the local refinement keeps the behaviour it was saved with
        self.__dict__.setdefault("refine_levels", 0)
        self.__dict__.setdefault("_plans", {})
        self.__dict__.setdefault("_jitted", {})
        self.__dict__.setdefault("_fallback", None)

    # ------------------------------------------------------------------ construction
    @classmethod
    def for_grid(
        cls,
        grid: aa.Grid2D,
        scale: Optional[float] = None,
        stop_scale: float = 0.01,
        magnification_threshold: float = 0.1,
        slot_rule: str = "R7",
        repair: bool = False,
        refine_levels: int = 16,
    ):
        """
        A solver whose field box is the grid's full extent: its pixel centres plus half a pixel on every side.
        The grid's pixel scale is not the start scale (see ``scale``).
        """
        values = np.asarray(grid.array if hasattr(grid, "array") else grid, float)
        ps_y, ps_x = grid.pixel_scales
        return cls(
            y_min=values[:, 0].min() - 0.5 * ps_y,
            y_max=values[:, 0].max() + 0.5 * ps_y,
            x_min=values[:, 1].min() - 0.5 * ps_x,
            x_max=values[:, 1].max() + 0.5 * ps_x,
            scale=scale,
            stop_scale=stop_scale,
            magnification_threshold=magnification_threshold,
            slot_rule=slot_rule,
            repair=repair,
            refine_levels=refine_levels,
        )

    @classmethod
    def for_limits_and_scale(
        cls,
        y_min: float = -1.0,
        y_max: float = 1.0,
        x_min: float = -1.0,
        x_max: float = 1.0,
        scale: Optional[float] = None,
        stop_scale: float = 0.01,
        magnification_threshold: float = 0.1,
        slot_rule: str = "R7",
        repair: bool = False,
        refine_levels: int = 16,
    ):
        """A solver whose field box is the given limits."""
        return cls(
            y_min=y_min,
            y_max=y_max,
            x_min=x_min,
            x_max=x_max,
            scale=scale,
            stop_scale=stop_scale,
            magnification_threshold=magnification_threshold,
            slot_rule=slot_rule,
            repair=repair,
            refine_levels=refine_levels,
        )

    def fallback(self) -> "CertifiedPointSolver":
        """The fallback solver for a flagged model: same field and scale, slot rule R7B, stop scale / 4, no
        repair, the same ``refine_levels``. Re-solve a flagged model with it once, outside the vmapped likelihood.

        The instance is built once and cached on this solver (and rebuilt only if this solver's settings change),
        so its compiled solves are reused by every flagged model rather than compiled again per call. The cache is
        never part of the solver's pickle or pytree.
        """
        settings = self.tree_flatten()[1]
        cached = self.__dict__.get("_fallback")
        if cached is not None and cached[0] == settings:
            return cached[1]
        fallback = self._new_fallback()
        self._fallback = (settings, fallback)
        return fallback

    def _new_fallback(self) -> "CertifiedPointSolver":
        return CertifiedPointSolver(
            y_min=self.y_min,
            y_max=self.y_max,
            x_min=self.x_min,
            x_max=self.x_max,
            scale=self.scale,
            stop_scale=self.stop_scale / 4.0,
            magnification_threshold=self.magnification_threshold,
            slot_rule="R7B",
            repair=False,
            refine_levels=self.refine_levels,
        )

    # ------------------------------------------------------------------ geometry
    @property
    def box_centre(self) -> Tuple[float, float]:
        return (0.5 * (self.y_min + self.y_max), 0.5 * (self.x_min + self.x_max))

    @property
    def box_half(self) -> Tuple[float, float]:
        return (0.5 * (self.y_max - self.y_min), 0.5 * (self.x_max - self.x_min))

    @property
    def start_scale(self) -> float:
        if self.scale is not None:
            return self.scale
        longest = max(self.y_max - self.y_min, self.x_max - self.x_min)
        return _SCALE_GALAXY if longest <= _SCALE_SWITCH else _SCALE_CLUSTER

    # ------------------------------------------------------------------ pytree (settings only)
    def tree_flatten(self):
        return (), (
            self.y_min,
            self.y_max,
            self.x_min,
            self.x_max,
            self.scale,
            self.stop_scale,
            self.magnification_threshold,
            self.slot_rule,
            self.repair,
            self.refine_levels,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            y_min,
            y_max,
            x_min,
            x_max,
            scale,
            stop_scale,
            magnification_threshold,
            slot_rule,
            repair,
            refine_levels,
        ) = aux_data
        return cls(
            y_min=y_min,
            y_max=y_max,
            x_min=x_min,
            x_max=x_max,
            scale=scale,
            stop_scale=stop_scale,
            magnification_threshold=magnification_threshold,
            slot_rule=slot_rule,
            repair=repair,
            refine_levels=refine_levels,
        )

    # ------------------------------------------------------------------ static refusal
    def refusal_reasons_from(self, tracer, plane_redshift=None) -> Tuple[str, ...]:
        """The static refusal reasons of a tracer (empty when the model's composition is supported)."""
        from . import adapters

        return adapters.analyse(
            tracer=tracer, plane_redshift=plane_redshift
        ).refusal_reasons

    # ------------------------------------------------------------------ the compiled batch
    def _cache_key(self, structure):
        # the settings are read when a plan or a compiled function is built, so a cache entry is valid only for the
        # settings it was built with: changing a public attribute after a solve gives a new entry
        return (structure, self.tree_flatten()[1])

    def _plan(self, structure) -> _Plan:
        key = self._cache_key(structure)
        if key not in self._plans:
            self._plans[key] = _Plan(self, structure)
        return self._plans[key]

    def _solve_batch(self, params, structure, betas, ratios) -> dict:
        """
        One model (stacked parameters ``params`` of static ``structure``), many sources: ``betas (S, 2)``,
        ``ratios (S,)``. Returns the full output dict (leading axis S), one compiled call per structure.
        """
        import jax

        _require_x64()
        key = self._cache_key(structure)
        fn = self._jitted.get(key)
        if fn is None:
            fn = jax.jit(self._batch_impl_for(structure))
            self._jitted[key] = fn
        return fn(params, betas, ratios)

    def _batch_impl_for(self, structure):
        import jax
        import jax.numpy as jnp
        from jax import lax

        from . import adapters
        from . import bounds as B
        from .finish import finish_batch
        from .refine import refine
        from .search import search

        plan = self._plan(structure)
        bnd, lammin = _bound_objects()

        def impl(params_live, betas, ratios):
            params = jax.tree_util.tree_map(lax.stop_gradient, params_live)

            betas, ratios = jnp.asarray(betas), jnp.asarray(ratios)

            def finish_fn(V, valid, dfps):
                return finish_batch(
                    plan, params_live, params, bnd, lammin, betas, ratios, V, valid, dfps
                )

            out = search(
                plan,
                params,
                bnd,
                lax.stop_gradient(betas),
                lax.stop_gradient(ratios),
                finish_fn,
            )
            out["slots_K"] = jnp.full(out["overflow"].shape, plan.K, jnp.int32)
            refused = ~adapters.domain_ok(
                params, B.Q_MIN_ELLIPTICAL, B.PIE_NOISE_FACTOR, B.NFWE_NOISE_FACTOR
            )
            out["refused"] = jnp.broadcast_to(refused, out["overflow"].shape)
            if plan.refine_levels > 0:
                out = refine(
                    plan,
                    params_live,
                    params,
                    bnd,
                    lammin,
                    betas,
                    ratios,
                    out,
                    refused,
                )
            return out

        return impl

    # ------------------------------------------------------------------ public solves
    def _refused_result(self, analysis, xp):
        K, Kn, M = _slots_of(self, analysis.structure, analysis.profiles)
        return CertifiedSolveResult(
            positions=xp.full((M, 2), xp.inf),
            magnifications=xp.full((M,), xp.nan),
            image_mask=xp.zeros((M,), bool),
            certified=xp.zeros((M,), bool),
            flag=xp.asarray(True),
            refused=xp.asarray(True),
            search_overflow=xp.asarray(False),
            newton_overflow=xp.asarray(False),
            cut_overflow=xp.asarray(False),
            n_unresolved=xp.asarray(0, xp.int32),
            n_faint=xp.asarray(0, xp.int32),
            slots=xp.asarray(K, xp.int32),
            refusal_reasons=analysis.refusal_reasons,
        )

    def solve_result(
        self, tracer, source_plane_coordinate, plane_redshift: Optional[float] = None
    ) -> CertifiedSolveResult:
        """
        Solve for the images of one source-plane coordinate and return the full result (positions,
        magnifications, masks, flag and its causes). Never raises for a refusal: a refused model returns
        ``refused = flag = True`` and no image. Works inside ``jax.jit`` / ``jax.vmap`` (static shapes).
        """
        import jax.numpy as jnp

        from . import adapters

        _require_x64()
        CertifiedSolveResult._register()
        analysis = adapters.analyse(tracer=tracer, plane_redshift=plane_redshift)
        if analysis.refusal_reasons:
            return self._refused_result(analysis, jnp)
        structure = analysis.structure
        params = adapters.params_from(analysis.profiles, structure)
        ratio = adapters.distance_ratio(
            tracer, analysis.redshift_lens, analysis.redshift_target
        )
        beta = jnp.stack(
            [
                jnp.asarray(source_plane_coordinate[0], dtype=jnp.float64),
                jnp.asarray(source_plane_coordinate[1], dtype=jnp.float64),
            ]
        )[None]
        out = self._solve_batch(
            params, structure, beta, jnp.asarray(ratio, dtype=jnp.float64).reshape(1)
        )
        refused = out["refused"][0]
        # a refused model returns no image by construction (its search ran on parameters outside the domain)
        valid = out["image_valid"][0] & ~refused
        flag = (
            refused
            | out["search_overflow"][0]
            | out["newton_overflow"][0]
            | (out["n_unresolved"][0] > 0)
        )
        return CertifiedSolveResult(
            positions=jnp.where(valid[:, None], out["images"][0], jnp.inf),
            magnifications=jnp.where(valid, out["mu"][0], jnp.nan),
            image_mask=valid,
            certified=out["image_certified"][0] & ~refused,
            flag=flag,
            refused=refused,
            search_overflow=out["search_overflow"][0],
            newton_overflow=out["newton_overflow"][0],
            cut_overflow=out["cut_overflow"][0],
            n_unresolved=out["n_unresolved"][0],
            n_faint=out["n_faint"][0],
            slots=out["slots_K"][0],
            refusal_reasons=(),
            **{
                name: out[name][0]
                for name in ("n_refined", "refine_levels", "refine_overflow")
                if name in out  # absent when refine_levels is 0
            },
        )

    def solve_with_flag(
        self,
        tracer,
        source_plane_coordinate,
        xp=None,
        plane_redshift: Optional[float] = None,
    ):
        """
        Solve for the image-plane positions of a source-plane coordinate and return them with the solve's flag:
        the call a point fit makes (``AbstractFitPositionsImagePair``), so a fit never scores a flagged solve.

        Returns ``(positions, flag, magnifications)``: the positions padded with ``inf`` rows (an
        ``aa.Grid2DIrregular``, the static shape on every path), whether the solve is flagged, and the signed
        magnification of each row (NaN in rows that hold no image; every returned image has
        ``|mu| > magnification_threshold``).

        - **Concrete** (NumPy, or eager JAX where the flag is a value): a flagged solve is re-solved once with the
          cached ``fallback()``. If the fallback certifies it, its images are returned with ``flag = False`` (logged
          at debug level, not warned: a search can recover thousands of solves this way); if it is still flagged,
          its images are returned with ``flag = True``. A refused model raises ``exc.CertifiedSolverRefused`` (a
          ``FitException``: a fit resamples), as ``solve`` does.
        - **Traced** (inside ``jax.jit`` / ``jax.vmap``): the flag is returned as a traced boolean with the
          solve's own images. The fallback cannot run inside a trace; PyAutoFit's fallback-analysis hook re-scores
          the model on the host instead (``AnalysisPoint.fallback_analysis``).

        A fallback solver (slot rule ``"R7B"``) does not fall back again. A model whose composition is unsupported
        raises ``exc.CertifiedSolverUnsupported`` on every path, as ``solve`` does.
        """
        import jax

        from . import adapters

        if xp is None:
            xp = np
        analysis = adapters.analyse(tracer=tracer, plane_redshift=plane_redshift)
        if analysis.refusal_reasons:
            raise exc.CertifiedSolverUnsupported(
                "CertifiedPointSolver cannot solve this model: "
                + "; ".join(analysis.refusal_reasons)
            )
        result = self.solve_result(
            tracer=tracer,
            source_plane_coordinate=source_plane_coordinate,
            plane_redshift=plane_redshift,
        )
        if isinstance(result.flag, jax.core.Tracer):
            return (
                aa.Grid2DIrregular(result.positions),
                result.flag,
                result.magnifications,
            )
        if bool(result.refused):
            raise exc.CertifiedSolverRefused(
                "CertifiedPointSolver refused the model: " + "; ".join(result.causes())
            )
        flag = bool(result.flag)
        if flag and self.slot_rule != "R7B":
            causes = result.causes()
            fallback_result = self.fallback().solve_result(
                tracer=tracer,
                source_plane_coordinate=source_plane_coordinate,
                plane_redshift=plane_redshift,
            )
            if bool(fallback_result.refused):
                raise exc.CertifiedSolverRefused(
                    "CertifiedPointSolver refused the model: "
                    + "; ".join(fallback_result.causes())
                )
            result = fallback_result
            flag = bool(result.flag)
            logger.debug(
                f"CertifiedPointSolver flagged source-plane coordinate "
                f"{tuple(float(v) for v in source_plane_coordinate)} ({'; '.join(causes)}); the fallback "
                + ("is still flagged." if flag else "certified it.")
            )
        if xp is np:
            return (
                aa.Grid2DIrregular(values=np.asarray(result.positions)),
                flag,
                np.asarray(result.magnifications),
            )
        return aa.Grid2DIrregular(result.positions), flag, result.magnifications

    def solve(
        self,
        tracer,
        source_plane_coordinate: Tuple[float, float],
        xp=None,
        plane_redshift: Optional[float] = None,
        remove_infinities: Optional[bool] = None,
    ) -> aa.Grid2DIrregular:
        """
        Solve for the image-plane positions of a source-plane coordinate, as ``PointSolver.solve``.

        With concrete inputs and ``xp`` None or NumPy the positions come back as NumPy values with the rows that
        hold no image removed (``remove_infinities`` defaults to True). When the inputs are JAX tracers or ``xp``
        is ``jax.numpy``, the padded static shape is returned with ``inf`` rows (``remove_infinities`` defaults to
        False).

        A flag is never dropped. On the concrete path a flagged solve logs a warning naming its causes and returns
        its images, and a refused one raises ``exc.CertifiedSolverRefused`` (a ``FitException``: a fit resamples).
        On the traced path (the flag is a JAX tracer, e.g. inside ``jax.jit`` or ``jax.vmap``) the solve fails
        closed: wherever the flag is raised (refused, an overflow or an unresolved cell) every row of the returned
        positions is NaN; an unflagged solve returns its images padded with ``inf`` rows, as on the concrete path.
        A model whose composition is unsupported raises ``exc.CertifiedSolverUnsupported`` on every path, at call
        (trace) time. ``solve_result`` is the call that gives the flag, its causes and the images of a flagged
        solve.
        """
        import jax

        from . import adapters

        if xp is None:
            xp = np
        analysis = adapters.analyse(tracer=tracer, plane_redshift=plane_redshift)
        if analysis.refusal_reasons:
            raise exc.CertifiedSolverUnsupported(
                "CertifiedPointSolver cannot solve this model: "
                + "; ".join(analysis.refusal_reasons)
            )
        result = self.solve_result(
            tracer=tracer,
            source_plane_coordinate=source_plane_coordinate,
            plane_redshift=plane_redshift,
        )
        traced = isinstance(result.flag, jax.core.Tracer)
        if remove_infinities is None:
            remove_infinities = (xp is np) and not traced
        if not traced:
            causes = result.causes()
            if bool(result.refused):
                raise exc.CertifiedSolverRefused(
                    "CertifiedPointSolver refused the model: " + "; ".join(causes)
                )
            if bool(result.flag):
                logger.warning(
                    f"CertifiedPointSolver.solve is flagged for source-plane coordinate "
                    f"{tuple(float(v) for v in source_plane_coordinate)}: "
                    + "; ".join(causes)
                    + ". Images may be missing; re-solve with `solver.fallback()`."
                )
        if xp is np and not traced:
            positions = np.asarray(result.positions)
            if remove_infinities:
                positions = positions[np.isfinite(positions).all(axis=1)]
            return aa.Grid2DIrregular(values=positions)
        positions = result.positions
        if traced:
            # fail closed: the flag cannot be reported from inside a trace, so a flagged (or refused) solve returns
            # NaN in every row and can never be taken for a certified one
            import jax.numpy as jnp

            positions = jnp.where(result.flag, jnp.nan, positions)
        if remove_infinities:
            positions = positions[~xp.isinf(positions).any(axis=1)]
        return aa.Grid2DIrregular(positions)
