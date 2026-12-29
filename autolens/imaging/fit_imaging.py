"""
Imaging fit class for strong gravitational lens modeling.

``FitImaging`` extends the ``autogalaxy`` ``FitImaging`` base class to work with a
``Tracer`` instead of a plain ``Galaxies`` collection.  The fit pipeline is the same
six-step process as the base class, with the critical addition that light profiles from
source galaxies are evaluated *after* ray-tracing their image-plane grid through the
lens mass distribution:

1. Evaluate all light profiles of the tracer galaxies on the (ray-traced) grid.
2. Blur the summed image with the imaging PSF.
3. Subtract the blurred image from the data to form the profile-subtracted image.
4. If the tracer contains linear light profiles or pixelizations, solve for their
   amplitudes / reconstructed source via an inversion of the profile-subtracted image.
5. Combine blurred image and inversion reconstruction into the ``model_data``.
6. Compute residuals, chi-squared, and log likelihood (or log evidence when an inversion
   is present).

The ``TracerToInversion`` helper is used to assemble the linear system in step 4.
"""
import copy
import functools
import numpy as np
from typing import Dict, List, Optional

from autonerves import cached_property

import autoarray as aa
import autogalaxy as ag

from autogalaxy.abstract_fit import AbstractFitInversion

from autolens.lens.tracer import Tracer
from autolens.lens.to_inversion import (
    TracerToInversion,
)

from autolens import exc


class FitImaging(aa.FitImaging, AbstractFitInversion):
    def __init__(
        self,
        dataset: aa.Imaging,
        tracer: Tracer,
        dataset_model : Optional[aa.DatasetModel] = None,
        adapt_images: Optional[ag.AdaptImages] = None,
        settings: aa.Settings = None,
        xp=np,
        preloads=None,
        inversion: Optional[aa.AbstractInversion] = None,
    ):
        """
        Fits an imaging dataset using a `Tracer` object.

        The fit performs the following steps:

        1) Compute the sum of all images of galaxy light profiles in the `Tracer`.

        2) Blur this with the imaging PSF to created the `blurred_image`.

        3) Subtract this image from the `data` to create the `profile_subtracted_image`.

        4) If the `Tracer` has any linear algebra objects (e.g. linear light profiles, a pixelization / regulariation)
           fit the `profile_subtracted_image` with these objects via an inversion.

        5) Compute the `model_data` as the sum of the `blurred_image` and `reconstructed_data` of the inversion (if
           an inversion is not performed the `model_data` is only the `blurred_image`.

        6) Subtract the `model_data` from the data and compute the residuals, chi-squared and likelihood via the
           noise-map (if an inversion is performed the `log_evidence`, including additional terms describing the linear
           algebra solution, is computed).

        When performing a `model-fit`via an `AnalysisImaging` object the `figure_of_merit` of this object
        is called and returned in the `log_likelihood_function`.

        Parameters
        ----------
        dataset
            The imaging dataset which is fitted by the galaxies in the tracer.
        tracer
            The tracer of galaxies whose light profile images are used to fit the imaging data.
        dataset_model
            Attributes which allow for parts of a dataset to be treated as a model (e.g. the background sky level).
        adapt_images
            Contains the adapt-images which are used to make a pixelization's mesh and regularization adapt to the
            reconstructed galaxy's morphology.
        settings
            Settings controlling how an inversion is fitted for example which linear algebra formalism is used.
        preloads
            An optional `PreloadsImaging` carrying exposure-invariant quantities (the shared
            source-plane mesh geometry) computed once and reused by the fit instead of being
            rebuilt. Supplied by the multi-exposure shared-state path (see
            `AnalysisImaging.shared_state_from`); `None` (the default) fits as normal.
        inversion
            An inversion used in place of the one this fit would compute. `FitImagingJoint` gives each dataset's fit
            the view of the joint inversion for that dataset (`aa.InversionJointView`), so the model data, residuals
            and galaxy images use the joint solution. The `log_evidence` of such a fit raises, because its
            regularization and log determinant terms belong to the joint fit (`FitImagingJoint.log_evidence`).
        """

        super().__init__(dataset=dataset, dataset_model=dataset_model, xp=xp)
        AbstractFitInversion.__init__(
            self=self, model_obj=tracer, settings=settings, xp=xp
        )

        self.tracer = tracer

        self.adapt_images = adapt_images
        self.settings = settings or aa.Settings()
        self.preloads = preloads
        self._inversion = inversion

    @functools.cached_property
    def blurred_image(self) -> aa.Array2D:
        """
        Returns the image of all light profiles in the fit's tracer convolved with the imaging dataset's PSF.
        """

        if len(self.tracer.cls_list_from(cls=ag.LightProfile)) == len(
            self.tracer.cls_list_from(cls=ag.lp_operated.LightProfileOperated)
        ):
            blurred_image = self.tracer.image_2d_from(
                grid=self.grids.lp,
                xp=self._xp,
            )

        else:
            blurred_image = self.tracer.blurred_image_2d_from(
                grid=self.grids.lp,
                psf=self.dataset.psf,
                blurring_grid=self.grids.blurring,
                xp=self._xp,
            )

        return self.image_in_dataset_frame_from(blurred_image)

    @functools.cached_property
    def profile_subtracted_image(self) -> aa.Array2D:
        """
        Returns the dataset's image with all blurred light profile images in the fit's tracer subtracted.
        """
        return self.data - self.blurred_image

    @property
    def _preloads_scoped(self):
        """
        The preloads as consumed by this fit's inversion, scoped to its dataset type.

        Cross-dataset-type shared state (e.g. an interferometer lead factor in a joint
        imaging + interferometer graph) may carry a mapper / curvature matrix that embed the
        OTHER dataset's grids — consuming them here would silently corrupt the fit. Only the
        source-plane mesh geometry is valid across dataset types, so any non-imaging preloads
        are reduced to their mesh-geometry view.
        """
        if self.preloads is None or isinstance(self.preloads, aa.PreloadsImaging):
            return self.preloads

        return aa.PreloadsImaging(
            source_plane_mesh_grid=self.preloads.source_plane_mesh_grid,
            image_plane_mesh_grid=self.preloads.image_plane_mesh_grid,
            source_plane_mesh_grid_relocated=self.preloads.source_plane_mesh_grid_relocated,
        )

    @property
    def tracer_to_inversion(self) -> TracerToInversion:

        dataset = aa.DatasetInterface(
            data=self.profile_subtracted_image,
            noise_map=self.noise_map,
            grids=self.grids,
            psf=self.dataset.psf,
            sparse_operator=self.sparse_operator,
            dataset_model=self.dataset_model,
        )

        return TracerToInversion(
            dataset=dataset,
            dataset_model=self.dataset_model,
            tracer=self.tracer,
            adapt_images=self.adapt_images,
            settings=self.settings,
            xp=self._xp,
            preloads=self._preloads_scoped,
        )

    @cached_property
    def inversion(self) -> Optional[aa.AbstractInversion]:
        """
        If the tracer has linear objects which are used to fit the data (e.g. a linear light profile / pixelization)
        this function returns a linear inversion, where the flux values of these objects (e.g. the `intensity`
        of linear light profiles) are computed via linear matrix algebra.

        The data passed to this function is the dataset's image with all light profile images of the tracer subtracted,
        ensuring that the inversion only fits the data with ordinary light profiles subtracted.

        If an `inversion` was passed to the fit (e.g. the view of a joint inversion), it is returned instead.
        """
        if self._inversion is not None:
            return self._inversion

        if self.perform_inversion:

            return self.tracer_to_inversion.inversion

    @functools.cached_property
    def model_data(self) -> aa.Array2D:
        """
        Returns the model-image that is used to fit the data.

        If the tracer does not have any linear objects and therefore omits an inversion, the model data is the
        sum of all light profile images blurred with the PSF.

        If a inversion is included it is the sum of this image and the inversion's reconstruction of the image.
        """

        if self.perform_inversion:

            return self.blurred_image + self.inversion.mapped_reconstructed_operated_data

        return self.blurred_image

    @property
    def galaxy_image_dict(self) -> Dict[ag.Galaxy, np.ndarray]:
        """
        A dictionary which associates every galaxy in the tracer before operation (e.g. no PSF convolution
        or NUFFT performed).

        This image is the image of the sum of:

        - The images of all ordinary light profiles in that plane summed before any operation is performed on them.
        - The images of all linear objects (e.g. linear light profiles / pixelizations), where the images are solved
          for first via the inversion.

        This dictionary is used to output to .fits file the galaxy images.
        """

        galaxy_image_2d_dict = self.tracer.galaxy_image_2d_dict_from(
            grid=self.grids.lp,
            xp=self._xp
        )

        return self._galaxy_image_dict_with_linear_reconstruction(
            galaxy_image_dict=galaxy_image_2d_dict,
            use_operated=False,
        )

    @cached_property
    def galaxy_model_image_dict(self) -> Dict[ag.Galaxy, np.ndarray]:
        """
        A dictionary which associates every galaxy in the tracer with its `model_image`.

        This image is the image of the sum of:

        - The images of all ordinary light profiles in that plane summed and convolved with the imaging data's PSF.
        - The images of all linear objects (e.g. linear light profiles / pixelizations), where the images are solved
          for first via the inversion.

        For modeling, this dictionary is used to set up the `adapt_images` that adaptmodel_images_of_planes_list
        certain pixelizations to the data being fitted.
        """

        galaxy_blurred_image_2d_dict = self.tracer.galaxy_blurred_image_2d_dict_from(
            grid=self.grids.lp,
            psf=self.dataset.psf,
            blurring_grid=self.grids.blurring,
            xp=self._xp
        )

        return self._galaxy_image_dict_with_linear_reconstruction(
            galaxy_image_dict=galaxy_blurred_image_2d_dict,
            use_operated=True,
        )

    @functools.cached_property
    def subtracted_images_of_galaxies_dict(self) -> Dict[ag.Galaxy, np.ndarray]:
        """
        A dictionary which associates every galaxy in the tracer with its `subtracted image`.

        A subtracted image of a galaxy is the data where all other galaxy images, and the background sky of the
        `dataset_model`, are subtracted from it, therefore showing how a galaxy appears in the data in the absence of
        everything else.

        This is used to visualize the contribution of each galaxy in the data, and divided by the noise-map it is the
        default adapt image of the galaxy in the next fit of a pipeline.
        """

        subtracted_images_of_galaxies_dict = {}

        for (galaxy, galaxy_model_image) in self.galaxy_model_image_dict.items():
            subtracted_images_of_galaxies_dict[galaxy] = copy.copy(self.data)

        for (galaxy, galaxy_model_image) in self.galaxy_model_image_dict.items():
            for (galaxy_other, galaxy_model_image_other) in self.galaxy_model_image_dict.items():
                if galaxy != galaxy_other:
                    subtracted_images_of_galaxies_dict[galaxy] -= galaxy_model_image_other

        return subtracted_images_of_galaxies_dict

    @functools.cached_property
    def subtracted_signal_to_noise_maps_of_galaxies_dict(self) -> Dict[ag.Galaxy, np.ndarray]:
        """
        A dictionary which associates every galaxy in the tracer with its `subtracted image`.

        A subtracted image of a galaxy is the data where all other galaxy images are subtracted from it, therefore
        showing how a galaxy appears in the data in the absence of all other galaxies.

        This is used to visualize the contribution of each galaxy in the data.
        """

        subtracted_signal_to_noise_maps_of_galaxies_dict = {}

        for (galaxy, subtracted_image) in self.subtracted_images_of_galaxies_dict.items():

            subtracted_signal_to_noise_maps_of_galaxies_dict[galaxy] = subtracted_image / self.noise_map

        return subtracted_signal_to_noise_maps_of_galaxies_dict

    @cached_property
    def model_images_of_planes_list(self) -> List[aa.Array2D]:
        """
        A list of every model image of every plane in the tracer.

        This image is the image of the sum of:

        - The images of all ordinary light profiles in that plane summed and convolved with the imaging data's PSF.
        - The images of all linear objects (e.g. linear light profiles / pixelizations), where the images are solved
          for first via the inversion.

        This is used to visualize the different contibutions of light from the image-plane, source-plane and other
        planes in a fit.
        """
        galaxy_model_image_dict = self.galaxy_model_image_dict

        model_images_of_planes_list = [
            aa.Array2D(
            values=np.zeros(self.grids.lp.shape_slim), mask=self.dataset.mask
            )
            for i in range(self.tracer.total_planes)
        ]

        for plane_index, galaxies in enumerate(self.tracer.planes):
            for galaxy in galaxies:
                # A plane may hold a `MassField`, which is not a key of the galaxy dictionary (it has no
                # light, so `Tracer.galaxy_image_2d_dict_from` skips it); indexing it here would KeyError.
                if isinstance(galaxy, ag.MassField):
                    continue

                model_images_of_planes_list[plane_index] += galaxy_model_image_dict[
                    galaxy
                ]

        return model_images_of_planes_list

    @functools.cached_property
    def subtracted_images_of_planes_list(self) -> List[aa.Array2D]:
        """
        A list of the subtracted image of every plane.

        A subtracted image of a plane is the data where all other plane images are subtracted from it, therefore
        showing how a plane appears in the data in the absence of all other planes.

        This is used to visualize the contribution of each plane in the data.
        """

        # TODO: Check why this gives weird results via aggregator.

        subtracted_images_of_planes_list = []

        model_images_of_planes_list = self.model_images_of_planes_list

        for galaxy_index in range(len(self.tracer.planes)):

            other_planes_model_images = [
                model_image
                for i, model_image in enumerate(model_images_of_planes_list)
                if i != galaxy_index
            ]

            subtracted_image = self.data - sum(other_planes_model_images)

            subtracted_images_of_planes_list.append(subtracted_image)

        return subtracted_images_of_planes_list

    @property
    def unmasked_blurred_image(self) -> aa.Array2D:
        """
        The blurred image of the overall fit that would be evaluated without a mask being used.

        Linear objects are tied to the mask defined to used to perform the fit, therefore their unmasked blurred
        image cannot be computed.
        """
        if self.tracer.has(cls=ag.lp_linear.LightProfileLinear):
            exc.raise_linear_light_profile_in_unmasked()

        return self.image_in_dataset_frame_from(
            self.tracer.unmasked_blurred_image_2d_from(
                grid=self.grids.lp, psf=self.dataset.psf
            )
        )

    @property
    def unmasked_blurred_image_of_planes_list(self) -> List[aa.Array2D]:
        """
        The blurred image of every galaxy in the tracer used in this fit, that would be evaluated without a mask being
        used.

        Linear objects are tied to the mask defined to used to perform the fit, therefore their unmasked blurred
        image cannot be computed.
        """
        if self.tracer.has(cls=ag.lp_linear.LightProfileLinear):
            exc.raise_linear_light_profile_in_unmasked()

        return [
            self.image_in_dataset_frame_from(image)
            for image in self.tracer.unmasked_blurred_image_2d_list_from(
                grid=self.grids.lp, psf=self.dataset.psf
            )
        ]

    @property
    def tracer_linear_light_profiles_to_light_profiles(self) -> Tracer:
        """
        The `Tracer` where all linear light profiles have been converted to ordinary light profiles, where their
        `intensity` values are set to the values inferred by this fit.

        This is typically used for visualization, because linear light profiles cannot be used in `LightProfile`
        or `Galaxy` objects.
        """
        return self.model_obj_linear_light_profiles_to_light_profiles
