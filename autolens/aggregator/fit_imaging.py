"""
Aggregator interface for loading ``FitImaging`` objects from lens model-fit results.

This module assembles ``FitImaging`` instances offline by combining the imaging dataset,
``Tracer``, dataset model, and adapt images stored in a ``PyAutoFit`` output directory or
SQLite database — reproducing exactly the fit that was evaluated during the original
non-linear search.

Two public objects are provided:

- ``_fit_imaging_from`` — a free function that accepts a single ``PyAutoFit`` ``Fit``
  entry and returns a list of ``FitImaging`` objects (one per summed ``Analysis``).
- ``FitImagingAgg`` — a ``PyAutoFit`` ``AggBase`` subclass wrapping an ``Aggregator``
  that exposes a generator of ``FitImaging`` objects, enabling memory-efficient iteration
  over large result sets.
"""

from __future__ import annotations
from typing import Optional, List

import autofit as af
import autoarray as aa

from autolens.imaging.fit_imaging import FitImaging

from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autogalaxy.aggregator.dataset_model import _dataset_model_from
from autogalaxy.aggregator import agg_util

from autolens.aggregator.tracer import _tracer_from


def _fit_imaging_from(
    fit: af.Fit,
    instance: Optional[af.ModelInstance] = None,
    settings: aa.Settings = None,
) -> List[FitImaging]:
    """
    Returns a list of `FitImaging` object from a `PyAutoFit` loaded directory `Fit` or sqlite database `Fit` object.

    The results of a model-fit can be loaded from hard-disk or stored in a sqlite database, including the following
    attributes of the fit:

    - The imaging data, noise-map, PSF and settings as .fits files (e.g. `dataset/data.fits`).
    - The mask used to mask the `Imaging` data structure in the fit (`dataset.fits[hdu=0]`).
    - The settings of inversions used by the fit (`dataset/settings.json`).

    Each individual attribute can be loaded from the database via the `fit.value()` method.

    This method combines all of these attributes and returns a `FitImaging` object for a given non-linear search sample
    (e.g. the maximum likelihood model). This includes associating adapt images with their respective galaxies.

    If multiple `FitImaging` objects were fitted simultaneously via analysis summing, the `fit.child_values()` method
    is instead used to load lists of the data, noise-map, PSF and mask and combine them into a list of
    `FitImaging` objects.

    The settings of an inversion can be overwritten by inputting a `settings` object, for example
    if you want to use a grid with a different inversion solver.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database..
    instance
        A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
        randomly from the PDF).
    settings
        Optionally overwrite the `Settings` of the `Inversion` object that is created from the fit.
    """

    dataset_list = _imaging_from(fit=fit)

    tracer_list = _tracer_from(fit=fit, instance=instance)

    dataset_model_list = _dataset_model_from(fit=fit, instance=instance)

    adapt_images_list = agg_util.adapt_images_from(fit=fit)

    # The rebuilt dataset, adapt images and masks must be in the sky frame the fit recorded, for every child.
    agg_util.check_sky_frames_of_fit(
        fit=fit, dataset_list=dataset_list, adapt_images_list=adapt_images_list
    )

    settings = settings or fit.value(name="settings")

    fit_dataset_list = []

    for dataset, tracer, dataset_model, adapt_images in zip(
        dataset_list,
        tracer_list,
        dataset_model_list,
        adapt_images_list,
    ):
        fit_dataset_list.append(
            FitImaging(
                dataset=dataset,
                tracer=tracer,
                dataset_model=dataset_model,
                adapt_images=adapt_images,
                settings=settings,
            )
        )

    return fit_dataset_list


class FitImagingAgg(af.AggBase):
    def __init__(
        self,
        aggregator: af.Aggregator,
        settings: Optional[aa.Settings] = None,
    ):
        """
            Interfaces with an `PyAutoFit` aggregator object to create instances of `FitImaging` objects from the results
            of a model-fit.

            The results of a model-fit can be loaded from hard-disk or stored in a sqlite database, including the following
        attributes of the fit:

            - The imaging data, noise-map, PSF and settings as .fits files (e.g. `dataset/data.fits`).
            - The mask used to mask the `Imaging` data structure in the fit (`dataset.fits[hdu=0]`).
            - The settings of inversions used by the fit (`dataset/settings.json`).

            The `aggregator` contains the path to each of these files, and they can be loaded individually. This class
            can load them all at once and create an `FitImaging` object via the `_fit_imaging_from` method.

            This class's methods returns generators which create the instances of the `FitImaging` objects. This ensures
            that large sets of results can be efficiently loaded from the hard-disk and do not require storing all
            `FitImaging` instances in the memory at once.

            For example, if the `aggregator` contains 3 model-fits, this class can be used to create a generator which
            creates instances of the corresponding 3 `FitImaging` objects.

            If multiple `FitImaging` objects were fitted simultaneously via analysis summing, the `fit.child_values()` method
            is instead used to load lists of the data, noise-map, PSF and mask and combine them into a list of
            `FitImaging` objects.

            This can be done manually, but this object provides a more concise API.

            Parameters
            ----------
            aggregator
                A `PyAutoFit` aggregator object which can load the results of model-fits.
            settings
                Optionally overwrite the `Settings` of the `Inversion` object that is created from the fit.
            use_preloaded_grid
                Certain pixelization's construct their mesh in the source-plane from a stochastic KMeans algorithm. This
                grid may be output to hard-disk after the model-fit and loaded via the database to ensure the same grid is
                used as the fit.
        """
        super().__init__(aggregator=aggregator)

        self.settings = settings

    def object_via_gen_from(
        self, fit, instance: Optional[af.ModelInstance] = None
    ) -> List[FitImaging]:
        """
        Returns a generator of `FitImaging` objects from an input aggregator.

        See `__init__` for a description of how the `FitImaging` objects are created by this method.

        Parameters
        ----------
        fit
            A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database..
        instance
            A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
            randomly from the PDF).
        """
        return _fit_imaging_from(
            fit=fit,
            instance=instance,
            settings=self.settings,
        )
