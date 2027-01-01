"""
Result classes for **PyAutoLens** model fits.

This module defines the ``Result`` and ``ResultDataset`` classes that wrap the output of
a ``PyAutoFit`` non-linear search for lensing model fits.  Key properties include:

- ``max_log_likelihood_tracer`` — reconstructs the best-fit ``Tracer`` from the stored
  model instance.
- ``source_plane_light_profile_centre_from`` — extracts the source-plane light-profile
  centre, used by automatic position updating to seed position priors for the next
  search in a SLaM pipeline.
- ``image_plane_multiple_image_positions_from`` — uses a ``PointSolver`` to compute the
  image-plane multiple-image positions predicted by the best-fit tracer, optionally
  filtered by a minimum flux threshold.

These results feed directly into downstream pipeline stages and post-processing scripts.
"""
import json
import logging
import os
import numpy as np
from typing import List, Optional, Tuple, Union

import autoarray as aa
import autogalaxy as ag

from autogalaxy.analysis.adapt_images.adapt_images import cache_files_from
from autogalaxy.analysis.result import ResultDataset as AgResultDataset
from autogalaxy.analysis.result_digest import result_digest_from

from autolens.analysis.positions import PositionsLH, physical_separation_from
from autolens.point.max_separation import (
    SourceMaxSeparation,
)
from autolens.lens.tracer import Tracer
from autolens.lens import tracer_util
from autolens.point.solver import PointSolver
from autonerves.test_mode import is_test_mode, skip_checks

logger = logging.getLogger(__name__)


def _mass_profiles_from(values) -> List[ag.mp.MassProfile]:
    """
    The mass profiles in a list of any objects, in order, where a `Basis` (a mass profile by its class, whatever is in it)
    is replaced by those it has in it.
    """
    return [
        mass_profile
        for value in values
        for mass_profile in (
            _mass_profiles_from(value.profile_list)
            if isinstance(value, ag.lp_basis.Basis)
            else [value]
        )
        if isinstance(mass_profile, ag.mp.MassProfile)
    ]


def mass_centre_from(
    tracer: Tracer, plane_redshift: Optional[float] = None
) -> Tuple[float, float]:
    """
    Returns the centre of the mass of the lens, which is that of the first mass profile in the lens plane with a centre
    of mass.

    The lens plane is that of the first mass profile, of any type, in front of the source. The mass of the source is
    therefore never used, and nor is that of the first source of a double source plane lens, which is in front of the
    second, unless it is listed before the lens.

    An `ExternalShear`, `ExternalPotential` or `MassSheet` has no centre of mass: its `centre` is only the origin of its
    coordinates. Neither has a profile given by values on a grid, e.g. an `InputPotential`. They are left out wherever
    they are in the lens plane, and so is a `Basis` which has only light profiles. If the lens plane has no other mass
    profile, the `centre` of the first is returned.

    Parameters
    ----------
    tracer
        The tracer whose galaxies and fields, in the order they were input, have the mass profiles.
    plane_redshift
        The redshift of the source whose multiple images are used. If `None` it is that of the last plane.
    """
    if plane_redshift is None:
        plane_redshift = max(tracer.plane_redshifts)

    # Not `cls_list_from`, which the line-of-sight fields refuse because they are not the sum of their shears.
    mass_profiles_of_members = [
        (member.redshift, _mass_profiles_from(member.__dict__.values()))
        for member in tracer.members
        if member.redshift < plane_redshift - 1.0e-8
    ]

    lens_redshift = next(
        (redshift for redshift, profiles in mass_profiles_of_members if profiles), None
    )

    if lens_redshift is None:
        # No mass is in front of the source, so this is not a lens.
        return tuple(
            tracer.extract_attribute(cls=ag.mp.MassProfile, attr_name="centre")[0]
        )

    mass_profiles = [
        profile
        for redshift, profiles in mass_profiles_of_members
        if abs(redshift - lens_redshift) <= 1.0e-8
        for profile in profiles
    ]

    without_centre = (
        ag.mp.ExternalShear,
        ag.mp.ExternalPotential,
        ag.mp.MassSheet,
        ag.mp.InputDeflections,
        ag.mp.InputPotential,
        ag.mp.GaussianRandomField,
    )

    return next(
        (
            profile.centre
            for profile in mass_profiles
            if not isinstance(profile, without_centre)
        ),
        mass_profiles[0].centre,
    )


class Result(AgResultDataset):

    # The precision, in arc-seconds, that the multiple image positions are solved to.
    multiple_image_positions_precision = 0.001

    @property
    def max_log_likelihood_tracer(self) -> Tracer:
        """
        An instance of a `Tracer` corresponding to the maximum log likelihood model inferred by the non-linear search.
        """
        return self.analysis.tracer_via_instance_from(instance=self.instance)

    @property
    def max_log_likelihood_fields(self) -> List[ag.MassField]:
        """
        An instance of the list of `MassField` objects corresponding to the maximum log likelihood model inferred by
        the non-linear search.

        Mirrors `max_log_likelihood_galaxies` (which reads the galaxies off the same instance), and returns an empty
        list for the overwhelming majority of models, which declare no `fields` collection at all.
        """
        return tracer_util.fields_list_from(getattr(self.instance, "fields", None))

    def source_plane_light_profile_centre_from(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        Return a light profile centre of one of the a galaxies in the maximum log likelihood `Tracer`'s source-plane.
        If there are multiple light profiles, the first light profile's centre is returned.

        These centres are used by automatic position updating to determine the best-fit lens model's image-plane
        multiple-image positions.
        """
        try:
            plane_index = self.max_log_likelihood_tracer.plane_index_via_redshift_from(
                redshift=plane_redshift
            )
        except TypeError:
            plane_index = -1

        centre = self.max_log_likelihood_tracer.planes[plane_index].extract_attribute(
            cls=ag.LightProfile, attr_name="centre"
        )
        if centre is not None:
            return aa.Grid2DIrregular(values=[np.asarray(centre[0])])

    def source_plane_centre_from(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        Return the centre of a source-plane galaxy via the following criteria:

        1) If the source plane contains only light profiles, return the first light's centre.
        2) If it contains an `LEq` return the centre of its brightest pixel instead.

        These centres are used by automatic position updating to determine the multiple-images of a best-fit lens model
        (and thus tracer) by back-tracing the centres to the image plane via the mass model.
        """
        return self.source_plane_light_profile_centre_from(
            plane_redshift=plane_redshift
        )

    def image_plane_multiple_image_positions(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        Backwards ray-trace the source-plane centres (see above) to the image-plane via the mass model, to determine
        the multiple image position of the source(s) in the image-plane.

        These image-plane positions are used by the next search in a pipeline if automatic position updating is turned
        on.

        Parameters
        ----------
        plane_redshift
            The plane redshift of the lensed source, which is only required when a double (or triple) source plane lens
            system is being analysed where the specific plane via its redshift is required to define whihch source
            galaxy is used to compute the multiple images.
        """

        grid = self.analysis.dataset.mask.derive_grid.all_false

        solver = PointSolver.for_grid(
            grid=grid, pixel_scale_precision=self.multiple_image_positions_precision
        )

        source_plane_centre = self.source_plane_centre_from(
            plane_redshift=plane_redshift
        )

        multiple_images = solver.solve(
            tracer=self.max_log_likelihood_tracer,
            source_plane_coordinate=source_plane_centre.in_list[0],
            xp=self.analysis._xp,
            plane_redshift=plane_redshift,
        )

        # `<= 1` rather than `== 1`: the solver can legitimately return zero images (the
        # source-plane coordinate falls outside the region the image-plane grid tiles, or every
        # candidate is rejected by the magnification threshold), and that is the case that most
        # needs the inward-walk recovery below. Zero used to be unreachable here because
        # `PointSolver.solve` raised before returning; now it returns an empty grid, and letting
        # it through would give `SourceMaxSeparation` an empty array to reduce over
        # (`max()` on an empty sequence).
        #
        # Images are counted as *finite rows*, not array rows: under JAX (`xp=jnp`) the solver
        # returns a static-shape array padded with `(inf, inf)` rows, so a single-image (or
        # zero-image) solve still has many rows and a shape test would never trigger the
        # recovery. Only the finite rows are returned, so downstream consumers (`PositionsLH`,
        # the cached `files/multiple_image_positions_v2.json`) never see the padding.
        multiple_images = self._finite_multiple_images_from(multiple_images)

        if multiple_images.shape[0] <= 1:
            return self.image_plane_multiple_image_positions_for_single_image_from(
                plane_redshift=plane_redshift
            )

        return aa.Grid2DIrregular(values=multiple_images)

    @staticmethod
    def _finite_multiple_images_from(multiple_images) -> np.ndarray:
        """
        Drop the non-finite rows of a point-solver output.

        The JAX solver pads its static-shape output with `(inf, inf)` rows; the NumPy solver
        removes them itself, in which case this is the identity.
        """
        multiple_images = np.asarray(multiple_images)
        return multiple_images[np.isfinite(multiple_images).all(axis=1)]

    def image_plane_multiple_image_positions_for_single_image_from(
        self, plane_redshift: Optional[float] = None, increments: int = 20
    ) -> aa.Grid2DIrregular:
        """
        If the standard point solver only locates one multiple image, finds one or more additional images, which are
        not technically multiple image in the point source regime, but are close enough to it they can be used
        in a position threshold likelihood.

        This is performed by incrementally moving the source-plane centre's coordinates towards the centre of the
        source-plane at (0.0", 0.0"). This ensures that the centre will eventually go inside the caustic, where
        multiple images are formed.

        To move the source-plane centre, the original source-plane centre is multiplied by a factor that decreases
        from 1.0 to 0.0 in increments of 1/increments. For example, if the source-plane centre is (1.0", -0.5") and
        the `factor` is 0.5, the input source-plane centre is (0.5", -0.25").

        The multiple images are always computed for the same mass model, thus they will always be valid multiple images
        for the model being fitted, but as the factor decrease the multiple images may move furhter from their observed
        positions.

        Parameters
        ----------
        plane_redshift
            The plane redshift of the lensed source, which is only required when a double (or triple) source plane lens
            system is being analysed where the specific plane via its redshift is required to define whihch source
            galaxy is used to compute the multiple images.
        increments
            The number of increments the source-plane centre is moved to compute multiple images.
        """

        logger.info(
            """
        Could not find multiple images for maximum likelihood lens model.
        
        Incrementally moving source centre inwards towards centre of source-plane until caustic crossing occurs
        and multiple images are formed.        
        """
        )

        grid = self.analysis.dataset.mask.derive_grid.all_false

        centre = self.source_plane_centre_from(plane_redshift=plane_redshift).in_list[0]

        solver = PointSolver.for_grid(
            grid=grid, pixel_scale_precision=self.multiple_image_positions_precision
        )

        for i in range(1, increments):
            factor = 1.0 - (1.0 * (i / increments))

            multiple_images = solver.solve(
                tracer=self.max_log_likelihood_tracer,
                source_plane_coordinate=(centre[0] * factor, centre[1] * factor),
                xp=self.analysis._xp,
                plane_redshift=plane_redshift,
            )

            multiple_images = self._finite_multiple_images_from(multiple_images)

            if multiple_images.shape[0] > 1:
                return aa.Grid2DIrregular(values=multiple_images)

        logger.info(
            """
        Could not find multiple images for maximum likelihood lens model, even after incrementally moving the source
        centre inwards to the centre of the source-plane.

        Set the multiple image postiions to two images at (1.0", 1.0") so code continues to run.
        """
        )
        return aa.Grid2DIrregular(values=[(1.0, 1.0), (1.0, 1.0)])

    def positions_threshold_from(
        self,
        factor=1.0,
        minimum_threshold=None,
        maximum_threshold=None,
        positions: Optional[aa.Grid2DIrregular] = None,
        plane_redshift: Optional[float] = None,
    ) -> float:
        """
        Compute a new position threshold from these results corresponding to the image-plane multiple image positions
        of the maximum log likelihood `Tracer` ray-traced to the source-plane.

        First, we ray-trace forward the multiple-image's to the source-plane via the mass model to determine how far
        apart they are separated. We take the maximum source-plane separation of these points and multiple this by
        the auto_positions_factor to determine a new positions threshold. This value may also be rounded up to the
        input `auto_positions_minimum_threshold`.

        This is used for non-linear search chaining, specifically updating the position threshold of a new model-fit
        using the maximum likelihood model of a previous search.

        The above behaviour assumes a single lens and single source plane, if there are multiple source planes (e.g.
        a double source plane lens) the input `plane_redshift_list` can be used to specify which source planea
        the position threshold is computed for.

        The threshold is in physical units, as `PositionsLH` expects. If the lens has a `MassSheetFrame` its
        source-plane separation is converted to them, so the threshold can be used whether or not the next search
        fits a frame.

        Parameters
        ----------
        factor
            The value the computed threshold is multiplied by to make the position threshold larger or smaller than the
            maximum log likelihood model's threshold.
        minimum_threshold
            The output threshold is rounded up to this value if it is below it, to avoid extremely small threshold
            values.
        maximum_threshold
            The output threshold is rounded down to this value if it is above it, to avoid extremely large threshold
            values.
        positions
            If input, these positions are used instead of the computed multiple image positions from the lens mass
            model.
        plane_redshift
            The plane redshift of the lensed source, which is only required when a double (or triple) source plane lens
            system is being analysed where the specific plane via its redshift is required to define whihch source
            galaxy is used to compute the multiple images.

        Returns
        -------
        float
            The maximum source plane separation of this results maximum likelihood `Tracer` multiple images multiplied
            by `factor` and rounded up to the `threshold`.
        """

        tracer = Tracer(
            galaxies=self.max_log_likelihood_galaxies,
            fields=self.max_log_likelihood_fields,
        )

        positions = (
            self.image_plane_multiple_image_positions(plane_redshift=plane_redshift)
            if positions is None
            else positions
        )

        positions_fits = SourceMaxSeparation(
            data=positions, noise_map=None, tracer=tracer, plane_redshift=plane_redshift
        )

        max_separation = physical_separation_from(
            separation=np.nanmax(positions_fits.max_separation_of_plane_positions),
            tracer=tracer,
        )

        threshold = factor * max_separation

        if minimum_threshold is not None:
            if threshold < minimum_threshold:
                return minimum_threshold

        if maximum_threshold is not None:
            if threshold > maximum_threshold:
                return maximum_threshold

        return threshold

    def _cached_multiple_image_positions_from(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        The multiple image positions of the maximum log likelihood lens model, loaded
        from this result's own ``files/`` folder when previously solved, else solved
        via the point solver and persisted there.

        Solving the multiple image positions runs a point-solver grid search over the
        maximum log likelihood tracer, which on a resumed pipeline (e.g. SLaM) pays a
        fresh JIT compile and dominates resume overhead (autolens_profiling#70) — the
        solved positions themselves are a pure product of the completed fit, so they
        are cached as ``files/multiple_image_positions_v2[_plane_<z>].json``. Results with
        no on-disk output (e.g. ``NullPaths``) always solve.

        The folder's identifier encodes the model and the search but not the data, so the
        file may have been written for another dataset with the same model. It therefore
        holds a digest of everything the positions depend on (``result_digest_from``)
        beside them: ``{"digest": "...", "positions": [[y, x], ...]}``. A file with another
        digest is not used: the positions are solved again and replace it. The files of
        earlier versions, ``multiple_image_positions[_plane_<z>].json``, are bare lists
        which do not say what they belong to, so they are not read; the new name keeps
        those versions from reading this layout.

        Each dataset of a multi-dataset (``FactorGraphModel``) fit has its own folder,
        ``analyses/analysis_<i>/files`` (``af.Result.cache_files``): the datasets'
        results share one ``paths``, and a file in the fit's ``files/`` gave every dataset
        the positions of whichever was solved first.
        """
        name = "multiple_image_positions_v2"
        if plane_redshift is not None:
            name += f"_plane_{str(plane_redshift).replace('.', '_')}"
        name += ".json"

        cache_files = cache_files_from(self)
        digest = None

        if cache_files is not None:
            digest = result_digest_from(
                self,
                positions="image_plane_multiple_images",
                plane_redshift=plane_redshift,
                pixel_scale_precision=self.multiple_image_positions_precision,
            )

        if digest is not None:
            positions = self._positions_via_cache_from(
                data=cache_files.read(name), digest=digest
            )
            if positions is not None:
                return positions

        positions = self.image_plane_multiple_image_positions(
            plane_redshift=plane_redshift
        )

        if digest is not None:
            document = {
                "digest": digest,
                "positions": np.asarray(positions.array).tolist(),
            }
            cache_files.write(name, json.dumps(document).encode("utf-8"))

        return positions

    @staticmethod
    def _positions_via_cache_from(
        data: Optional[bytes], digest: str
    ) -> Optional[aa.Grid2DIrregular]:
        """
        The positions in the contents of a cache file (see
        `_cached_multiple_image_positions_from`), or `None` if there is none, it cannot be
        parsed, or it was written for a result with another digest.
        """
        if data is None:
            return None
        try:
            document = json.loads(data)
        except ValueError:
            return None
        if not isinstance(document, dict) or document.get("digest") != digest:
            return None
        return aa.Grid2DIrregular(values=[tuple(p) for p in document["positions"]])

    def positions_likelihood_from(
        self,
        factor=1.0,
        minimum_threshold=None,
        maximum_threshold=None,
        positions: Optional[aa.Grid2DIrregular] = None,
        mass_centre_radial_distance_min: float = None,
        plane_redshift: Optional[float] = None,
    ) -> PositionsLH:
        """
        Returns a `PositionsLH` object from the result of a lens model-fit, where the maximum log likelihood mass
        and source models are used to determine the multiple image positions in the image-plane and source-plane
        and ray-trace them to the source-plane to determine the threshold.

        In chained fits, for example the SLaM pipelines, this means that a simple initial fit (e.g. SIE mass model,
        parametric source) can be used to determine the multiple image positions and threshold for a more complex
        subsequent fit (e.g. power-law mass model, pixelized source).

        The mass model central image is removed from the solution, as this is rarely physically observed and therefore
        should not be included in the likelihood penalty or resampling. It is removed by setting a positive
        magnification threshold in the `PointSolver`. For strange lens models the central image may still be
        solved for, in which case the `mass_centre_radial_distance_min` parameter can be used to remove it.

        Parameters
        ----------
        factor
            The value the computed threshold is multiplied by to make the position threshold larger or smaller than the
            maximum log likelihood model's threshold.
        minimum_threshold
            The output threshold is rounded up to this value if it is below it, to avoid extremely small threshold
            values.
        maximum_threshold
            The output threshold is rounded down to this value if it is above it, to avoid extremely large threshold
            values.
        positions
            If input, these positions are used instead of the computed multiple image positions from the lens mass
            model.
        mass_centre_radial_distance_min
            The minimum radial distance from the mass model centre that a multiple image position must be to be
            included in the likelihood penalty or resampling. If `None` all positions are used. This is an additional
            method to remove central images that may make it through the point solver's magnification threshold. The
            centre is that of the first mass profile in the lens plane which has one, so not that of an `ExternalShear`
            or `MassSheet`, also if the lens has several galaxies (see `mass_centre_from`).
        plane_redshift
            The plane redshift of the lensed source, which is only required when a double (or triple) source plane lens
            system is being analysed where the specific plane via its redshift is required to define whihch source
            galaxy is used to compute the multiple images.

        Notes
        -----
        Test-mode safeguard (``PYAUTO_TEST_MODE``): integration tests intentionally fit
        random / unphysical mass models and the resulting tracer often back-traces to
        zero, NaN, or inf image-plane positions. Computing a position threshold from
        such positions raises ``ValueError: zero-size array to reduction operation
        fmax`` (or propagates NaN) inside ``positions_threshold_from``. When test mode
        is active and the resolved positions are empty, contain NaN, or contain inf,
        we substitute the synthetic pair ``[(1.0, 0.0), (-1.0, 0.0)]`` so the threshold
        and ``PositionsLH`` still build cleanly and the script runs end-to-end.
        Outside test mode this branch is never taken — bad positions still surface as
        the original error, so production fits are not silently masked.

        Skip-checks safeguard (``PYAUTO_SKIP_CHECKS``): when validation checks are
        skipped *and* test mode is active, we return a ``PositionsLH`` built from the
        same synthetic ``[(1.0, 0.0), (-1.0, 0.0)]`` pair (with threshold set to
        ``minimum_threshold`` or 0.5 if unset). This avoids the expensive
        multiple-image-position computation while still giving callers a usable
        ``PositionsLH``, so workspace scripts that chain ``.positions`` continue to
        work end-to-end. With skip-checks alone (no test mode) the function still
        returns ``None`` — the production opt-out behaviour is unchanged.

        Returns
        -------
        The `PositionsLH` object used to apply a likelihood penalty or resample the positions.
        """

        if skip_checks():
            if is_test_mode():
                synthetic_positions = aa.Grid2DIrregular(
                    values=[(1.0, 0.0), (-1.0, 0.0)]
                )
                synthetic_threshold = (
                    minimum_threshold if minimum_threshold is not None else 0.5
                )
                return PositionsLH(
                    positions=synthetic_positions,
                    threshold=synthetic_threshold,
                    plane_redshift=plane_redshift,
                )
            return

        if positions is None:
            positions = self._cached_multiple_image_positions_from(
                plane_redshift=plane_redshift
            )

        if mass_centre_radial_distance_min is not None:
            distances = positions.distances_to_coordinate_from(
                coordinate=mass_centre_from(
                    tracer=self.max_log_likelihood_tracer,
                    plane_redshift=plane_redshift,
                )
            )

            positions = positions[distances > mass_centre_radial_distance_min]

        positions = aa.Grid2DIrregular(
            np.asarray(positions.array if hasattr(positions, "array") else positions)
        )

        if is_test_mode():
            arr = positions.array
            if arr.shape[0] < 2 or np.isnan(arr).any() or np.isinf(arr).any():
                logger.warning(
                    "positions_likelihood_from: empty/NaN/inf positions in PYAUTO_TEST_MODE — "
                    "substituting synthetic fallback [(1.0, 0.0), (-1.0, 0.0)]."
                )
                positions = aa.Grid2DIrregular(values=[(1.0, 0.0), (-1.0, 0.0)])

        threshold = self.positions_threshold_from(
            factor=factor,
            minimum_threshold=minimum_threshold,
            maximum_threshold=maximum_threshold,
            positions=positions,
            plane_redshift=plane_redshift,
        )

        if maximum_threshold is not None:
            threshold = min(threshold, maximum_threshold)

        return PositionsLH(
            positions=positions, threshold=threshold, plane_redshift=plane_redshift
        )


class ResultDataset(Result):
    @property
    def max_log_likelihood_tracer(self) -> Tracer:
        """
        An instance of a `Tracer` corresponding to the maximum log likelihood model inferred by the non-linear search.

        If a dataset is fitted the adapt images of the adapt image must first be associated with each galaxy.
        """
        instance = self.analysis.instance_with_associated_adapt_images_from(
            instance=self.instance
        )

        return self.analysis.tracer_via_instance_from(instance=instance)

    def source_plane_centre_from(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        Return the centre of a source-plane galaxy via the following criteria:

        1) If the source plane contains only light profiles, return the first light's centre.
        2) If it contains an `LEq` return the centre of its brightest pixel instead.

        These centres are used by automatic position updating to determine the multiple-images of a best-fit lens model
        (and thus tracer) by back-tracing the centres to the image plane via the mass model.
        """
        source_plane_inversion_centre = self.source_plane_inversion_centre_from(
            plane_redshift=plane_redshift
        )

        if source_plane_inversion_centre is not None:
            return source_plane_inversion_centre

        return self.source_plane_light_profile_centre_from(
            plane_redshift=plane_redshift
        )

    def source_plane_inversion_centre_from(
        self, plane_redshift: Optional[float] = None
    ) -> aa.Grid2DIrregular:
        """
        Returns the centre of the brightest source pixel(s) of an `LEq`.

        These centres are used by automatic position updating to determine the best-fit lens model's image-plane
        multiple-image positions.
        """

        if self.max_log_likelihood_fit.inversion is not None:
            if self.max_log_likelihood_fit.inversion.has(cls=aa.Mapper):

                try:
                    plane_index = (
                        self.max_log_likelihood_tracer.plane_index_via_redshift_from(
                            redshift=plane_redshift
                        )
                    )
                    # plane_indexes_with_pixelizations is a list of plane indices that
                    # have a pixelization, in mapper order. The mapper index for a given
                    # plane is the position of that plane index within the list, not the
                    # element at [plane_index].
                    mapper_index = (
                        self.max_log_likelihood_tracer.plane_indexes_with_pixelizations.index(
                            plane_index
                        )
                    )
                except (TypeError, ValueError):
                    mapper_index = 0

                inversion = self.max_log_likelihood_fit.inversion

                return inversion.max_pixel_centre(mapper_index=mapper_index)
