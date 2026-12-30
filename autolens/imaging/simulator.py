"""
Imaging simulator for strong gravitational lens observations.

``SimulatorImaging`` extends ``aa.SimulatorImaging`` with a ``via_tracer_from`` method
that accepts a ``Tracer`` object and:

1. Uses the tracer's mass profiles to ray-trace the image-plane grid to the source plane.
2. Evaluates the light profiles of all galaxies on the (traced) grid.
3. Passes the result through the standard ``SimulatorImaging`` pipeline: PSF convolution,
   background sky addition, and Poisson noise realisation.

This is the primary entry point for generating synthetic lens datasets for testing,
validation, and mock-data studies.
"""
import warnings
import numpy as np
from typing import List, Optional

import autoarray as aa
import autogalaxy as ag

from autolens import exc
from autolens.lens.tracer import Tracer

class SimulatorImaging(aa.SimulatorImaging):

    @staticmethod
    def _has_operated_light_profile(galaxies: List[ag.Galaxy]) -> bool:
        """
        Return True if any galaxy carries a `LightProfileOperated`, either directly
        or inside a `Basis`.
        """
        for galaxy in galaxies:
            if galaxy.has(cls=ag.lp_operated.LightProfileOperated):
                return True
            for basis in galaxy.cls_list_from(cls=ag.lp_basis.Basis):
                if any(
                    isinstance(profile, ag.lp_operated.LightProfileOperated)
                    for profile in basis.profile_list
                ):
                    return True
        return False

    def _convolve_image_from(self, image: aa.Array2D, xp=np) -> aa.Array2D:
        """
        Convolve an unoperated image with the simulator's PSF using the same
        real-space / FFT setting and warning filter as `aa.SimulatorImaging.via_image_from`.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No blurring_image provided")
            if self.use_real_space_convolution:
                return self.psf.convolved_image_via_real_space_from(
                    image=image,
                    blurring_image=None,
                    xp=xp,
                )
            return self.psf.convolved_image_from(
                image=image,
                blurring_image=None,
                xp=xp,
            )

    def via_tracer_from(self, tracer : Tracer, grid : aa.type.Grid2DLike, xp=None) -> aa.Imaging:
        """
        Simulate an `Imaging` dataset from an input `Tracer` object and a 2D grid of (y,x) coordinates.

        The mass profiles of each galaxy in the tracer are used to perform ray-tracing of the input 2D grid and
        their light profiles are used to generate the image of the galaxies which are simulated.

        The steps of the `SimulatorImaging` simulation process (e.g. PSF convolution, noise addition) are
        described in the `SimulatorImaging` `__init__` method docstring, found in the PyAutoArray project.

        If one of more galaxy light profiles are a `LightProfileSNR` object, the `intensity` of the light profile is
        automatically set such that the signal-to-noise ratio of the light profile is equal to its input
        `signal_to_noise_ratio` value.

        For example, if a `LightProfileSNR` object has a `signal_to_noise_ratio` of 5.0, the intensity of the light
        profile is set such that the peak surface brightness of the profile is 5.0 times the background noise level of
        the image.

        Parameters
        ----------
        tracer
            The tracer, which describes the ray-tracing and strong lens configuration used to simulate the imaging
            dataset as well as the light profiles of the galaxies used to simulate the image of the galaxies.
        grid
            The 2D grid of (y,x) coordinates which the mass profiles of the galaxies in the tracer are ray-traced using
            in order to generate the image of the galaxies via their light profiles.
        """

        if xp is None:
            xp = self._xp

        tracer.set_snr_of_snr_light_profiles(
            grid=grid,
            exposure_time=self.exposure_time,
            background_sky_level=self.background_sky_level,
        )

        if self.psf.convolve_over_sample_size > 1:

            image = tracer.convolved_padded_image_2d_from(
                grid=grid, psf=self.psf, xp=xp
            )

            over_sample_size = grid.over_sample_size.resized_from(
                new_shape=image.shape_native, mask_pad_value=1
            )

            dataset = self.via_image_from(
                image=image,
                over_sample_size=over_sample_size,
                image_is_convolved=True,
                xp=xp,
            )

            return dataset.trimmed_after_convolution_from(
                kernel_shape=self.psf.kernel_shape_image_resolution
            )

        if self._has_operated_light_profile(tracer.galaxies):
            padded_grid = grid.padded_grid_from(
                kernel_shape_native=self.psf.kernel.shape_native
            )

            image_unoperated = tracer.image_2d_from(
                grid=padded_grid, operated_only=False, xp=xp
            )
            image_operated = tracer.image_2d_from(
                grid=padded_grid, operated_only=True, xp=xp
            )

            image = (
                self._convolve_image_from(image=image_unoperated, xp=xp)
                + image_operated
            )

            over_sample_size = grid.over_sample_size.resized_from(
                new_shape=image.shape_native, mask_pad_value=1
            )

            dataset = self.via_image_from(
                image=image,
                over_sample_size=over_sample_size,
                image_is_convolved=True,
                xp=xp,
            )

            return dataset.trimmed_after_convolution_from(
                kernel_shape=self.psf.kernel.shape_native
            )

        image = tracer.padded_image_2d_from(
            grid=grid, psf_shape_2d=self.psf.kernel.shape_native, xp=xp
        )

        over_sample_size = grid.over_sample_size.resized_from(
            new_shape=image.shape_native, mask_pad_value=1
        )

        dataset = self.via_image_from(image=image, over_sample_size=over_sample_size, xp=xp)

        return dataset.trimmed_after_convolution_from(
            kernel_shape=self.psf.kernel.shape_native
        )

    def via_galaxies_from(
        self, galaxies : List[ag.Galaxy], grid : aa.type.Grid2DLike, xp=None
    ) -> aa.Imaging:
        """
        Simulate an `Imaging` dataset from an input list of `Galaxy` objects and a 2D grid of (y,x) coordinates.

        The galaxies are used to create a `Tracer`. The mass profiles of each galaxy in the tracer are used to
        perform ray-tracing of the input 2D grid and their light profiles are used to generate the image of the
        galaxies which are simulated.

        The steps of the `SimulatorImaging` simulation process (e.g. PSF convolution, noise addition) are
        described in the `SimulatorImaging` `__init__` method docstring.

        If one of more galaxy light profiles are a `LightProfileSNR` object, the `intensity` of the light profile is
        automatically set such that the signal-to-noise ratio of the light profile is equal to its input
        `signal_to_noise_ratio` value.

        For example, if a `LightProfileSNR` object has a `signal_to_noise_ratio` of 5.0, the intensity of the light
        profile is set such that the peak surface brightness of the profile is 5.0 times the background noise level of
        the image.

        Parameters
        ----------
        galaxies
            The galaxies used to create the tracer, which describes the ray-tracing and strong lens configuration
            used to simulate the imaging dataset.
        grid
            The image-plane 2D grid of (y,x) coordinates grid which the image of the strong lens is generated on.
        """

        tracer = Tracer(galaxies=galaxies)

        return self.via_tracer_from(tracer=tracer, grid=grid, xp=xp)

    def via_deflections_and_galaxies_from(
        self,
        deflections : aa.VectorYX2D,
        galaxies : List[ag.Galaxy],
        padded_deflections : Optional[aa.VectorYX2D] = None,
        xp=None,
    ) -> aa.Imaging:
        """
        Simulate an `Imaging` dataset from an input deflection angle map and list of galaxies.

        The input deflection angle map ray-traces the image-plane coordinates from the image-plane to source-plane,
        via the lens equation.

        This traced grid is then used to evaluate the light of the list of galaxies, which therefore simulate the
        image of the strong lens.

        This function is used in situations where one has access to a deflection angle map which does not suit being
        ray-traced using a `Tracer` object (e.g. deflection angles from a cosmological simulation of a galaxy).

        The steps of the `SimulatorImaging` simulation process (e.g. PSF convolution, noise addition) are
        described in the `SimulatorImaging` `__init__` method docstring.

        By default the galaxies' light is only evaluated on the image grid of the input `deflections`, so the PSF
        convolution has edge effects: light from just outside the image which the PSF would blur into the edge
        pixels is missing, and the outer rows and columns (half the PSF kernel width) are too faint compared to
        `via_tracer_from`. The deflection angles cannot be extrapolated beyond the image, so to remove these edge
        effects pass `padded_deflections`, computed on the image grid padded by the PSF kernel shape (e.g. via
        `grid.padded_grid_from(kernel_shape_native=psf.kernel.shape_native)`). The galaxies' light is then
        evaluated on this padded grid, convolved and trimmed back to the image shape, exactly as in
        `via_tracer_from`.

        Parameters
        ----------
        deflections
            The deflection angle map on the image-plane grid, which defines the shape and pixel scales of the
            simulated image.
        galaxies
            The galaxies whose light is evaluated on the deflected (source-plane) grid to simulate the image of
            the strong lens.
        padded_deflections
            Optional deflection angle map on the image grid padded by the PSF kernel shape, i.e. of shape
            `(ny + ky - 1, nx + kx - 1)` for an image of shape `(ny, nx)` and kernel of shape `(ky, kx)`. If input,
            the image is simulated on this padded grid and trimmed after convolution, removing PSF edge effects.
        """
        if xp is None:
            xp = self._xp

        if padded_deflections is not None:

            kernel_shape = self.psf.kernel.shape_native

            expected_shape = (
                deflections.shape_native[0] + kernel_shape[0] - 1,
                deflections.shape_native[1] + kernel_shape[1] - 1,
            )

            if tuple(padded_deflections.shape_native) != expected_shape:
                raise exc.DatasetException(
                    f"The padded_deflections have shape {tuple(padded_deflections.shape_native)}, but must "
                    f"have shape {expected_shape}: the deflections shape {tuple(deflections.shape_native)} "
                    f"padded by the PSF kernel shape {tuple(kernel_shape)} (as given by "
                    f"grid.padded_grid_from(kernel_shape_native=psf.kernel.shape_native))."
                )

            dataset = self._via_deflections_dataset_from(
                deflections=padded_deflections, galaxies=galaxies, xp=xp
            )

            return dataset.trimmed_after_convolution_from(kernel_shape=kernel_shape)

        return self._via_deflections_dataset_from(
            deflections=deflections, galaxies=galaxies, xp=xp
        )

    def _via_deflections_dataset_from(
        self, deflections: aa.VectorYX2D, galaxies: List[ag.Galaxy], xp=np
    ) -> aa.Imaging:
        if self._has_operated_light_profile(galaxies):
            image_unoperated = self._image_via_deflections_from(
                deflections=deflections,
                galaxies=galaxies,
                operated_only=False,
                xp=xp,
            )
            image_operated = self._image_via_deflections_from(
                deflections=deflections,
                galaxies=galaxies,
                operated_only=True,
                xp=xp,
            )
            image = (
                self._convolve_image_from(image=image_unoperated, xp=xp)
                + image_operated
            )
            return self.via_image_from(image=image, image_is_convolved=True, xp=xp)

        image = self._image_via_deflections_from(
            deflections=deflections, galaxies=galaxies, xp=xp
        )

        return self.via_image_from(image=image, xp=xp)

    @staticmethod
    def _image_via_deflections_from(
        deflections : aa.VectorYX2D,
        galaxies : List[ag.Galaxy],
        operated_only : Optional[bool] = None,
        xp=np,
    ) -> aa.Array2D:
        """
        Evaluate the summed image of the galaxies on the uniform grid of the input deflection angle map, after
        ray-tracing it to the source-plane via the lens equation. If `operated_only` is specified, only light
        profiles matching that operated flag are included.
        """
        # The grid must have one point for every deflection angle. Small-dataset mode shrinks large uniform grids and
        # gives every grid an over sampler of size 2, so it is opted out of and the over sampler is made explicitly.
        grid = aa.Grid2D.uniform(
            shape_native=deflections.shape_native,
            pixel_scales=deflections.pixel_scales,
            over_sample_size=1,
            respect_small_datasets=False,
        )

        deflected_grid = aa.Grid2D(
            values=grid - deflections,
            mask=grid.mask,
            over_sample_size=1,
            over_sampled=grid - deflections,
            over_sampler=aa.OverSampler(mask=grid.mask, sub_size=1),
        )

        return sum(
            map(
                lambda g: g.image_2d_from(
                    grid=deflected_grid, operated_only=operated_only, xp=xp
                ),
                galaxies,
            )
        )

    def via_source_image_from(self, tracer : Tracer, grid : aa.type.Grid2DLike, source_image : aa.Array2D) -> aa.Imaging:
        """
        Simulate an `Imaging` dataset from an input image of a source galaxy.

        This input image is on a uniform and regular 2D array, meaning it can simulate the source's irregular
        and asymmetric source galaxy morphological features.

        The typical use case is inputting the image of an irregular galaxy in the source-plane (whose values are
        on a uniform array) and using this function to compute the lensed image of this source galaxy.

        The tracer is used to perform ray-tracing and generate the image of the strong lens galaxies (e.g.
        the lens light, lensed source light, etc) which is simulated.

        The source galaxy light profiles are ignored in favour of the input source image, but the emission of
        other galaxies (e.g. the lems galaxy's light) are included.

        The steps of the `SimulatorImaging` simulation process (e.g. PSF convolution, noise addition) are
        described in the `SimulatorImaging` `__init__` method docstring.

        Parameters
        ----------
        tracer
            The tracer, which describes the ray-tracing and strong lens configuration used to simulate the imaging
            dataset.
        grid
            The image-plane 2D grid of (y,x) coordinates grid which the image of the strong lens is generated on.
        source_image
            The image of the source-plane and source galaxy which is interpolated to compute the lensed image.
        """

        # Evaluate the image on the grid padded by the PSF kernel shape, as `via_tracer_from` does, so the
        # convolution blurs in the flux from just outside the image. Zero-padding the image instead would equal
        # the convolver's own zero boundary, leaving PSF edge effects at the image border.
        kernel_shape = self.psf.kernel.shape_native

        padded_grid = grid.padded_grid_from(kernel_shape_native=kernel_shape)

        padded_image = tracer.image_2d_via_input_plane_image_from(
            grid=padded_grid,
            plane_image=source_image,
            operated_only=False,
        )

        if self._has_operated_light_profile(tracer.galaxies):
            # Light which is already convolved is added after the convolution. The light profiles of the source plane
            # are left out, because the source image takes their place.
            image_operated_list = tracer.image_2d_list_from(
                grid=padded_grid, operated_only=True
            )
            image = self._convolve_image_from(image=padded_image) + sum(
                image_operated_list[:-1]
            )
            dataset = self.via_image_from(image=image, image_is_convolved=True)
        else:
            dataset = self.via_image_from(image=padded_image)

        return dataset.trimmed_after_convolution_from(kernel_shape=kernel_shape)