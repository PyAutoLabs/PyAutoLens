"""
Trace every point-source family of a cluster fit through the lens model once.

A cluster fit is a `FactorGraphModel` of one `AnalysisPoint` per family (the images of one source), compiled as
one function. Fitted family by family, every family adds its own trace of the lens model to that function: its
observed positions back-traced through the deflections, and a forward-mode Jacobian at every image. The compiled
size, compile time and memory then grow with the number of families.

`AnalysisPoint.list_from` builds the analyses of every family around one `PointFamilyContext`. Through
PyAutoFit's shared-state hook (`af.Analysis.shared_state_from`, which a `FactorGraphModel` asks of its lead
factor once per likelihood evaluation and passes to every factor as `shared=`), the context evaluates the lens
plane's deflections and Hessian once, on every family's positions together. Each family rescales them by its own
distance ratio, giving its back-traced positions and Jacobian; for an image-plane fit with the
`CertifiedPointSolver`, every family's source is then solved in one batched solver call. Each factor reads its
own slice through its fit's memo (`autolens.point.fit.abstract._seed`), so the per-family fits, their
log likelihoods, results and visualization are those of the per-family path.

Sharing needs every family to see the same single lens plane:

- every factor fits the same lens model (checked on the models the factors are fitted with, when
  `modify_before_fit` has seen them, and on every factor's tracer structure);
- all mass is in the first plane and every family's source lies behind it (one lens redshift);
- the backend is JAX (the NumPy path stays per family).

Otherwise the analyses compute every family on its own, exactly as analyses built one by one, and the context
logs why, once.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

import autoarray as aa
import autogalaxy as ag

logger = logging.getLogger(__name__)


class PointFamilyContext:
    def __init__(self, dataset_list: List):
        """
        Every family's `PointDataset` of a cluster fit, shared by the `AnalysisPoint` of each family.

        Built by `AnalysisPoint.list_from`; see the module docstring for what it shares and when.

        Parameters
        ----------
        dataset_list
            One `PointDataset` per family, with unique names (each is paired by name to its point-source profile).
        """
        self.dataset_list = list(dataset_list)
        self.names = [dataset.name for dataset in self.dataset_list]

        if len(set(self.names)) != len(self.names):
            raise ValueError(
                "AnalysisPoint.list_from needs one dataset per family with unique names (each is paired by name "
                f"to its point-source profile), but the names are {self.names}."
            )

        positions = [
            np.asarray(getattr(d.positions, "array", d.positions), dtype=float)
            for d in self.dataset_list
        ]
        self.positions = np.concatenate(positions, axis=0)
        stops = np.cumsum([len(p) for p in positions])
        starts = np.concatenate([[0], stops[:-1]])
        self.slices = {
            name: slice(int(start), int(stop))
            for name, start, stop in zip(self.names, starts, stops)
        }

        self._models = {}
        self._logged = set()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_models"] = {}
        state["_logged"] = set()
        return state

    def log_once(self, key: str, message: str) -> None:
        """Log `message` at info level the first time `key` is seen by this context."""
        if key in self._logged:
            return
        self._logged.add(key)
        logger.info(message)

    def register_model(self, name: str, model) -> None:
        """
        Record the model the factor of family `name` is fitted with (`AnalysisPoint.modify_before_fit`), so the
        context can check that every factor fits the same lens model before sharing anything.
        """
        self._models[name] = model

    def models_disagree_reason(self) -> Optional[str]:
        """
        Why the recorded models cannot share a lens model, or `None` when they can (or none is recorded yet).

        Factors fitted with the same model object agree. Factors with different model objects agree when they
        hold the same priors (by identity) and describe the same model (`info`), as the per-factor children of a
        copied graph model do.
        """
        models = list(self._models.values())
        if len(models) < 2:
            return None
        first = models[0]
        if all(model is first for model in models):
            return None

        def signature(model):
            try:
                return (
                    tuple(id(prior) for prior in model.priors_ordered_by_id),
                    model.info,
                )
            except Exception:  # noqa: BLE001 — an unreadable model is not shared
                return None

        first_signature = signature(first)
        if first_signature is not None and all(
            signature(model) == first_signature for model in models[1:]
        ):
            return None
        return "the factors are fitted with different models"

    def shared_state_from(self, analysis, instance) -> Optional["PointFamilySharedState"]:
        """
        The shared state of one likelihood evaluation, computed by the lead factor's `analysis` from its model
        `instance`, or `None` (with a one-time log of the reason) when sharing does not apply, in which case every
        factor computes its own family as analyses built one by one do.
        """
        reason = self._unsupported_reason(analysis)
        if reason is not None:
            self.log_once(
                reason,
                f"AnalysisPoint.list_from: the {len(self.names)} families are fitted one by one, not through "
                f"one shared trace of the lens model, because {reason}.",
            )
            return None

        tracer = analysis.tracer_via_instance_from(instance=instance)

        reason = self._tracer_unsupported_reason(tracer)
        if reason is not None:
            self.log_once(
                reason,
                f"AnalysisPoint.list_from: the {len(self.names)} families are fitted one by one, not through "
                f"one shared trace of the lens model, because {reason}.",
            )
            return None

        return PointFamilySharedState(context=self, analysis=analysis, tracer=tracer)

    def _unsupported_reason(self, analysis) -> Optional[str]:
        from autolens.point.fit.positions.image.abstract import (
            AbstractFitPositionsImagePair,
        )
        from autolens.point.fit.positions.source.separations import FitPositionsSource

        if not analysis._use_jax:
            return "the likelihood uses NumPy (sharing applies to the JAX likelihood)"

        fit_positions_cls = analysis.fit_positions_cls
        if not (
            isinstance(fit_positions_cls, type)
            and issubclass(
                fit_positions_cls, (FitPositionsSource, AbstractFitPositionsImagePair)
            )
        ):
            return (
                f"the positions fit {getattr(fit_positions_cls, '__name__', fit_positions_cls)} is not a "
                f"source-plane (FitPositionsSource) or image-plane pair fit"
            )

        if getattr(fit_positions_cls, "weighting", "jacobian") not in (
            "jacobian",
            "magnification",
        ):
            return f"the positions fit's weighting {fit_positions_cls.weighting!r} is not supported"

        return self.models_disagree_reason()

    def _tracer_unsupported_reason(self, tracer) -> Optional[str]:
        if getattr(tracer, "fields", None):
            return "the tracer has mass fields"

        planes = tracer.planes
        mass_planes = [
            index
            for index, galaxies in enumerate(planes)
            if any(galaxy.cls_list_from(cls=ag.mp.MassProfile) for galaxy in galaxies)
        ]
        if mass_planes != [0]:
            return (
                f"the lens model has mass in planes {mass_planes}, not in one lens plane in front of every source"
            )

        for name in self.names:
            try:
                plane_index = tracer.extract_plane_index_of_profile(profile_name=name)
            except Exception:  # noqa: BLE001 — a missing profile fails in its own fit
                plane_index = None
            if plane_index is None or plane_index < 1:
                return f"family {name!r} has no point-source profile behind the lens plane"

        return None


class PointFamilySharedState:
    def __init__(self, context: PointFamilyContext, analysis, tracer):
        """
        The quantities of one likelihood evaluation shared by every family of a `PointFamilyContext`: the lens
        plane's deflections and Hessian at every family's positions, each family's rescaled slice of them and,
        for a batched image-plane fit, every family's solve.

        Built by `PointFamilyContext.shared_state_from` inside the evaluation (its values depend on the traced
        model parameters), and read by each factor through `seed`.
        """
        import jax.numpy as jnp

        from autogalaxy.profiles.mass.abstract import profile_stack

        from autolens.point.fit.abstract import _contains_tracer
        from autolens.point.fit.positions.image.abstract import (
            AbstractFitPositionsImagePair,
        )
        from autolens.point.fit.solved import (
            SolvedCentre,
            precision_tensor_components_via_jacobian_from,
            solved_centre_from,
        )

        xp = jnp

        self.context = context
        self.solver = analysis.solver
        self.fit_positions_cls = analysis.fit_positions_cls
        self.weighting = getattr(self.fit_positions_cls, "weighting", "jacobian")

        planes = tracer.planes
        plane_redshifts = tracer.plane_redshifts
        self.plane_redshifts = tuple(float(z) for z in plane_redshifts)
        self.n_lens_galaxies = len(planes[0])
        multi_plane = len(planes) > 2

        lens_galaxies = list(planes[0])
        theta = xp.asarray(context.positions)
        grid = aa.Grid2DIrregular(values=theta, xp=xp)

        # A galaxy whose deflections are the sum of its mass profiles' contributes its profiles to one sum over the
        # lens plane, which evaluates dPIEs of the same class in one batched call. A galaxy with no mass profile,
        # or of a class which computes its deflections in its own way, is called as it is.
        profile_list = []
        other_galaxies = []

        for galaxy in lens_galaxies:
            galaxy_profile_list = galaxy.cls_list_from(cls=ag.mp.MassProfile)
            if (
                galaxy_profile_list
                and type(galaxy).deflections_yx_2d_from
                is ag.Galaxy.deflections_yx_2d_from
                and type(galaxy).cls_list_from is ag.Galaxy.cls_list_from
            ):
                profile_list += galaxy_profile_list
            else:
                other_galaxies.append(galaxy)

        # The lens plane's deflections and Hessian, once, at every family's positions, summed over every galaxy (to
        # round-off the tracer's sum, which adds them in another order). A multi-plane tracer evaluates them on the
        # irregular grid it builds (`tracer_util.traced_grid_2d_list_from`), a two-plane tracer on the grid it is
        # given.
        def lens_deflections_from(grid, xp=np):
            if multi_plane:
                grid = aa.Grid2DIrregular(values=xp.asarray(grid.array), xp=xp)
            return profile_stack.deflections_yx_2d_stacked_sum_from(
                profile_list=profile_list, grid=grid
            ) + sum(
                galaxy.deflections_yx_2d_from(grid=grid, xp=xp)
                for galaxy in other_galaxies
            )

        alpha = lens_deflections_from(grid=grid, xp=xp)
        alpha = alpha.array if hasattr(alpha, "array") else alpha

        lens_calc = ag.LensCalc(deflections_yx_2d_from=lens_deflections_from)
        h_yy, h_xy, h_yx, h_xx = lens_calc.hessian_from(
            grid=aa.Grid2DIrregular(values=context.positions), xp=xp
        )

        # As the fits read it: `σ⁻²` of the dataset's (NumPy) noise map.
        noise = {
            d.name: np.asarray(getattr(d.positions_noise_map, "array", d.positions_noise_map))
            for d in context.dataset_list
        }

        self.families: Dict[str, dict] = {}

        for name in context.names:
            sl = context.slices[name]
            theta_j = theta[sl]
            alpha_j = alpha[sl]
            hessian_j = (h_yy[sl], h_xy[sl], h_yx[sl], h_xx[sl])

            plane_index = tracer.extract_plane_index_of_profile(profile_name=name)

            if multi_plane:
                # The tracer's multi-plane deflections between plane 0 and the family's plane: the traced grid
                # `θ - f α` (every plane between them is massless), subtracted from `θ`, with
                # `f = scaling_factor(z_lens, z_j, z_last)`. Their Hessian, as its forward-mode derivative is
                # formed: `1 - (1 - f H)` on the diagonal, `f H` off it.
                f = tracer.cosmology.scaling_factor_between_redshifts_from(
                    redshift_0=plane_redshifts[0],
                    redshift_1=plane_redshifts[plane_index],
                    redshift_final=plane_redshifts[-1],
                    xp=xp,
                )
                traced_j = theta_j - f * alpha_j
                deflections_j = theta_j - traced_j
                hessian_j = (
                    1.0 - (1.0 - f * hessian_j[0]),
                    f * hessian_j[1],
                    f * hessian_j[2],
                    1.0 - (1.0 - f * hessian_j[3]),
                )
            else:
                deflections_j = alpha_j

            beta_hat = aa.Grid2DIrregular(values=theta_j - deflections_j, xp=xp)

            hessian_yy, hessian_xy, hessian_yx, hessian_xx = hessian_j

            # `LensCalc.jacobian_from` and `magnification_2d_via_hessian_from`, from the family's Hessian.
            a_xx = 1 - hessian_xx
            a_xy = -hessian_xy
            a_yx = -hessian_yx
            a_yy = 1 - hessian_yy
            det_a = (1 - hessian_xx) * (1 - hessian_yy) - hessian_xy * hessian_yx
            signed_magnifications = aa.ArrayIrregular(values=1.0 / det_a)

            precision_scalar = noise[name] ** -2.0
            if self.weighting == "magnification":
                mu = abs(signed_magnifications)
                mu = mu.array if hasattr(mu, "array") else mu
                w = (mu**2.0) * precision_scalar
                zero = xp.zeros_like(w)
                precision = (w, zero, zero, w)
            else:
                precision = precision_tensor_components_via_jacobian_from(
                    precision_scalar=precision_scalar,
                    a_xx=a_xx,
                    a_xy=a_xy,
                    a_yx=a_yx,
                    a_yy=a_yy,
                )

            family = {
                "plane_index": plane_index,
                "beta_hat": beta_hat,
                "precision": precision,
                "signed_magnifications": signed_magnifications,
            }
            if issubclass(self.fit_positions_cls, SolvedCentre):
                family["solved_centre"] = solved_centre_from(
                    *precision, beta_hat=beta_hat.array, xp=xp
                )
            self.families[name] = family

        self.batched_solve = False
        if issubclass(self.fit_positions_cls, AbstractFitPositionsImagePair):
            self.batched_solve = self._batch_solve(
                tracer=tracer, traced=_contains_tracer(alpha)
            )

    def _batch_solve(self, tracer, traced: bool) -> bool:
        """
        Solve every family's source in one batched `CertifiedPointSolver` call and store each family's
        `(positions, flag, magnifications)`, exactly as its traced `solve_with_flag` returns them. Returns whether
        it did: only a traced evaluation with the certified solver and a supported lens model is batched; any
        other solve stays per family (a concrete solve re-solves a flagged family with the fallback, which a
        batched trace cannot).
        """
        import jax.numpy as jnp

        solver = self.solver
        if not traced or not hasattr(solver, "_solve_batch"):
            return False

        from autolens.point.solver.certified import adapters

        names = self.context.names
        analysis = adapters.analyse(
            tracer=tracer,
            plane_redshift=self.plane_redshifts[self.families[names[0]]["plane_index"]],
        )
        if analysis.refusal_reasons:
            return False

        centres = []
        ratios = []
        for name in names:
            family = self.families[name]
            centre = family.get("solved_centre")
            if centre is None:
                centre = tracer.extract_profile(profile_name=name).centre
            centres.append(
                jnp.stack(
                    [
                        jnp.asarray(centre[0], dtype=jnp.float64),
                        jnp.asarray(centre[1], dtype=jnp.float64),
                    ]
                )
            )
            ratios.append(
                float(
                    adapters.distance_ratio(
                        tracer,
                        analysis.redshift_lens,
                        self.plane_redshifts[family["plane_index"]],
                    )
                )
            )

        params = adapters.params_from(analysis.profiles, analysis.structure)
        out = solver._solve_batch(
            params,
            analysis.structure,
            jnp.stack(centres),
            jnp.asarray(ratios, dtype=jnp.float64),
        )

        for i, name in enumerate(names):
            # `CertifiedPointSolver.solve_result` and the traced branch of `solve_with_flag`, per family.
            refused = out["refused"][i]
            valid = out["image_valid"][i] & ~refused
            flag = (
                refused
                | out["search_overflow"][i]
                | out["newton_overflow"][i]
                | (out["n_unresolved"][i] > 0)
            )
            self.families[name]["solve"] = (
                aa.Grid2DIrregular(jnp.where(valid[:, None], out["images"][i], jnp.inf)),
                flag,
                jnp.where(valid, out["mu"][i], jnp.nan),
            )

        return True

    def applies_to(self, analysis, fit) -> Optional[str]:
        """
        Why this shared state cannot seed `fit` (the `FitPointDataset` of `analysis`), or `None` when it can: the
        analysis must belong to this context and use the same positions fit and solver, and its tracer must have
        the structure the state was computed from.
        """
        if getattr(analysis, "family_context", None) is not self.context:
            return "a factor's analysis does not belong to the family context"
        name = analysis.dataset.name
        if name not in self.families:
            return f"family {name!r} is not in the family context"
        if analysis.fit_positions_cls is not self.fit_positions_cls:
            return "the factors use different positions fits"
        if analysis.solver is not self.solver and self.batched_solve:
            return "the factors use different solvers"

        tracer = fit.tracer
        if tuple(float(z) for z in tracer.plane_redshifts) != self.plane_redshifts:
            return "the factors' tracers have different planes"
        if len(tracer.planes[0]) != self.n_lens_galaxies:
            return "the factors' tracers have different lens planes"
        if (
            tracer.extract_plane_index_of_profile(profile_name=name)
            != self.families[name]["plane_index"]
        ):
            return f"family {name!r} is in a different plane in its factor's tracer"
        return None

    def seed(self, analysis, fit) -> bool:
        """
        Seed the positions fit of `fit` (a `FitPointDataset`) with its family's slice of the shared quantities,
        so it reads them instead of tracing the lens model itself. Returns whether it did; when the state does
        not apply (`applies_to`), the fit computes its family on its own and the reason is logged once.
        """
        from autolens.point.fit.abstract import AbstractFitPoint, _seed
        from autolens.point.fit.positions.image.abstract import (
            AbstractFitPositionsImagePair,
        )
        from autolens.point.fit.positions.source.separations import FitPositionsSource
        from autolens.point.fit.solved import SolvedCentre

        positions_fit = fit.positions
        if positions_fit is None:
            return False

        reason = self.applies_to(analysis, fit)
        if reason is not None:
            self.context.log_once(
                reason,
                f"AnalysisPoint.list_from: family {analysis.dataset.name!r} is fitted on its own, not through "
                f"the shared trace of the lens model, because {reason}.",
            )
            return False

        family = self.families[analysis.dataset.name]

        _seed(positions_fit, AbstractFitPoint.signed_magnifications_at_positions, family["signed_magnifications"])
        _seed(
            positions_fit,
            ("precision_tensor_components_from", self.weighting),
            family["precision"],
        )
        if isinstance(positions_fit, SolvedCentre):
            _seed(positions_fit, SolvedCentre._beta_hat, family["beta_hat"])
            _seed(
                positions_fit,
                SolvedCentre._solved_source_plane_coordinate,
                family["solved_centre"],
            )
        if isinstance(positions_fit, FitPositionsSource):
            _seed(positions_fit, FitPositionsSource.model_data, family["beta_hat"])
        if isinstance(positions_fit, AbstractFitPositionsImagePair) and "solve" in family:
            _seed(positions_fit, AbstractFitPositionsImagePair._solve, family["solve"])

        return True
