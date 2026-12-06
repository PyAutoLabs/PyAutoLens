"""
Abstract base for image-plane position fitting strategies.

``AbstractFitPositionsImagePair`` solves for the predicted image positions using a
``PointSolver`` and then pairs each observed position with the closest predicted image,
computing a chi-squared from their separation.

Three concrete pairing strategies are provided in this sub-package:

- ``FitPositionsImagePair`` — pairs each observed to its nearest predicted image via
  the Hungarian (linear sum assignment) algorithm.
- ``FitPositionsImagePairAll`` — computes the chi-squared for every observed/predicted
  pair combination and takes the minimum.
- ``FitPositionsImagePairRepeat`` — allows predicted images to be paired to more than
  one observed position, useful for highly magnified systems where some images may be
  too close to separate.
"""

from abc import ABC
import numpy as np
from typing import Optional

import autoarray as aa
import autogalaxy as ag

from autolens.point.solver import PointSolver
from autolens.point.fit.abstract import _cached_property
from autolens.point.fit.positions.abstract import AbstractFitPositions
from autolens.lens.tracer import Tracer


class AbstractFitPositionsImagePair(AbstractFitPositions, ABC):
    def __init__(
        self,
        name: str,
        data: aa.Grid2DIrregular,
        noise_map: aa.ArrayIrregular,
        tracer: Tracer,
        solver: PointSolver,
        profile: Optional[ag.ps.Point] = None,
        xp=np,
    ):
        """
        Abstract class to fit the positions of a point source dataset using a `Tracer` object with an image-plane
        chi-squared, where the specific implementation of the image-plane chi-squared is defined in the sub-class.

        The fit performs the following steps:

        1) Determine the source-plane centre of the point source, which is either a free model parameter read
           from the profile's `centre` (`ag.ps.Point` / `ag.ps.PointFlux`) or, for the `*Solved` fit classes
           (e.g. `FitPositionsImagePairAllSolved`, `FitPositionsImagePairRepeatSolved`), solved for
           analytically given the current tracer (see `autolens.point.fit.solved.SolvedCentre`), using name
           pairing (see below).

        2) Determine the image-plane model positions using the `PointSolver` and the source-plane centre of the point
           source (e.g. ray tracing triangles to and from  the image and source planes), including accounting for
           multi-plane ray-tracing.

        3) Using the sub-class specific chi-squared, compute the residuals of each image-plane position, chi-squared
           and overall log likelihood of the fit.

        Point source fitting uses name pairing, whereby the `name` of the `Point` object is paired to the name of the
        point source dataset to ensure that point source datasets are fitted to the correct point source.

        This fit object is used in the `FitPointDataset` to perform position based fitting of a `PointDataset`,
        which may also fit other components of the point dataset like fluxes or time delays.

        When performing a `model-fit`via an `AnalysisPoint` object the `figure_of_merit` of this object
        is called and returned in the `log_likelihood_function`.

        Parameters
        ----------
        name
            The name of the point source dataset which is paired to a `Point` profile.
        data
            The positions of the point source in the image-plane which are fitted.
        noise_map
            The noise-map of the positions which are used to compute the log likelihood of the positions.
        tracer
            The tracer of galaxies whose point source profile are used to fit the positions.
        solver
            Solves the lens equation in order to determine the image-plane positions of a point source by ray-tracing
            triangles to and from the source-plane.
        profile
            Manually input the profile of the point source, which is used instead of the one extracted from the
            tracer via name pairing if that profile is not found.
        """

        super().__init__(
            name=name,
            data=data,
            noise_map=noise_map,
            tracer=tracer,
            solver=solver,
            profile=profile,
            xp=xp,
        )

    @staticmethod
    def square_distance(
        coord1: np.array,
        coord2: np.array,
    ) -> float:
        """
        Calculate the square distance between two points.

        Parameters
        ----------
        coord1
            The first point to calculate the distance between.
        coord2
            The second point to calculate the distance between.

        Returns
        -------
        The square distance between the two points
        """
        return (coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2

    # Only a visualizer's private copy sets this. A live fit always calls its solver.
    _plot_model_data = None

    @property
    def model_data(self) -> aa.Grid2DIrregular:
        """
        Returns the model positions, which are computed via the point solver once per fit (every chi-squared
        property reads them, so the solve is memoised, see `autolens.point.fit.abstract._FitCache`).
        """
        if self._plot_model_data is not None:
            return self._plot_model_data
        return self._solved_model_data

    @_cached_property
    def _solve(self):
        """
        The solve of the fit's source-plane centre, computed once per fit: `(positions, flag, magnifications)`.

        A solver with `solve_with_flag` (the `CertifiedPointSolver`) returns its flag and its magnifications; on
        the concrete path it has already re-solved a flagged model with its fallback. Any other solver (the
        triangle `PointSolver`) is solved with `solve` and never flags (`flag = False`, `magnifications = None`).
        """
        solve_with_flag = getattr(self.solver, "solve_with_flag", None)
        if solve_with_flag is not None:
            return solve_with_flag(
                tracer=self.tracer,
                source_plane_coordinate=self.source_plane_coordinate,
                xp=self._xp,
                plane_redshift=self.plane_redshift,
            )
        positions = self.solver.solve(
            tracer=self.tracer,
            source_plane_coordinate=self.source_plane_coordinate,
            xp=self._xp,
            plane_redshift=self.plane_redshift,
            remove_infinities=False,
        )
        return positions, False, None

    @property
    def _solved_model_data(self) -> aa.Grid2DIrregular:
        """
        The model positions solved by the point solver for the fit's source-plane centre, computed once per fit.
        """
        return self._solve[0]

    @property
    def solve_flag(self):
        """
        Whether the fit's solve is flagged (the solver could not certify that every image was found). `False`
        for a solver without a flag. A traced boolean inside `jax.jit` / `jax.vmap`.
        """
        return self._solve[1]

    @property
    def solver_magnifications(self):
        """
        The signed magnification of each row of the model positions as the solver computed it (NaN in rows that
        hold no image), or `None` when the solver does not return them.
        """
        return self._solve[2]

    @property
    def log_likelihood(self) -> float:
        """
        The log likelihood of the positions, `-0.5 * (chi_squared + noise_normalization)`, or NaN when the solve
        is flagged.

        A flagged solve may be missing images, so its chi-squared is not a valid score for the model. NaN makes
        `Fitness` return the search's resample value, and PyAutoFit's fallback-analysis hook can then re-score the
        model with the solver's fallback (`AnalysisPoint.fallback_analysis`). A solver without a flag gives the
        unchanged log likelihood.
        """
        log_likelihood = aa.util.fit.log_likelihood_from(
            chi_squared=self.chi_squared, noise_normalization=self.noise_normalization
        )
        flag = self.solve_flag
        if flag is False:
            return log_likelihood
        return self._xp.where(flag, self._xp.nan, log_likelihood)
