"""
Aggregator interface for reconstructing ``FitImagingJoint`` objects from model-fit results.

A joint fit (`AnalysisImagingJoint`) writes one set of files per dataset rather than one ``dataset.fits``:

- ``image/dataset_<i>.fits``: the mask, data, noise-map, PSF and over sampling of dataset `i`.
- ``image/dataset_<i>/adapt_images.fits`` and ``adapt_image_plane_mesh_grids.fits``: its adapt images, if it has any.
- ``files/band_list.json``: the band of every dataset and the index of the reference dataset.

This module loads them and rebuilds the joint fit, solving the linear parameters of every dataset together again.

Two public objects are provided:

- ``_fit_imaging_joint_from`` — a free function that accepts a single ``PyAutoFit`` ``Fit`` entry and returns a list
  of ``FitImagingJoint`` objects (one per joint ``Analysis``).
- ``FitImagingJointAgg`` — a ``PyAutoFit`` ``AggBase`` subclass wrapping an ``Aggregator`` that exposes a generator of
  these lists.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional

import autofit as af
import autoarray as aa

from autogalaxy.aggregator import agg_util
from autogalaxy.aggregator.dataset_model import _dataset_model_from
from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autogalaxy.analysis.analysis.dataset import check_adapt_images_sky_frame_for
from autogalaxy.imaging.model.joint.model_check import cross_regularization_dict_from

from autolens import exc
from autolens.aggregator.tracer import _tracer_from
from autolens.imaging.model.joint.fit import FitImagingJoint
from autolens.imaging.model.joint.model_check import (
    joint_solve_plan_via_instance_from,
)


class _FitOfDataset:
    """
    One dataset of a joint fit, with the interface of the `Fit` of an analysis of that dataset alone, so the functions
    which load a dataset, its adapt images and its tracer from a `Fit` load those of dataset `index`.
    """

    children = []

    def __init__(self, fit: af.Fit, index: int, instance: af.ModelInstance):
        self.fit = fit
        self.instance = instance

        self.name_dict = {
            "dataset": f"dataset_{index}",
            "adapt_images": f"dataset_{index}.adapt_images",
            "adapt_image_plane_mesh_grids": f"dataset_{index}.adapt_image_plane_mesh_grids",
        }

        # The adapt images are associated with the galaxies of the instance the fit is rebuilt from.
        self.model = SimpleNamespace(
            instance_from_prior_medians=lambda ignore_assertions=True: instance
        )

    def value(self, name: str):
        return self.fit.value(name=self.name_dict.get(name, name))


def _fit_imaging_joint_from(
    fit: af.Fit,
    instance: Optional[af.ModelInstance] = None,
    settings: aa.Settings = None,
) -> List[FitImagingJoint]:
    """
    Returns a list of `FitImagingJoint` objects from a `PyAutoFit` loaded directory `Fit` or sqlite database `Fit`
    object.

    The files of every dataset (see the module docstring), the settings, cosmology and compute setup are loaded via
    the `fit.value()` method and combined with the tracers of a non-linear search sample (by default the maximum
    likelihood model) into the joint fit the search evaluated.

    The list has one entry for a search which fitted one `AnalysisImagingJoint`. If the joint analysis was one factor
    of a `FactorGraphModel`, the list has an entry for every joint factor, factors of other analyses are omitted, and
    every joint fit uses the mesh of its own reference dataset (as `_fit_imaging_from` does for each of its fits),
    even if another factor led the graph.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database.
    instance
        A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
        randomly from the PDF).
    settings
        Optionally overwrite the `Settings` of the inversions that are created from the fit.
    """
    fit_joint_list = []

    for single_fit, single_instance in zip(
        fit.children or [fit], agg_util.instance_list_from(fit=fit, instance=instance)
    ):
        band_dict = single_fit.value(name="band_list")

        if band_dict is None:
            continue

        band_list = band_dict["band_list"]
        reference_index = band_dict["reference_index"]

        dataset_list = []
        tracer_list = []
        dataset_model_list = []
        adapt_images_list = []

        for index, dataset_instance in enumerate(single_instance.datasets):
            dataset_fit = _FitOfDataset(
                fit=single_fit, index=index, instance=dataset_instance
            )

            (dataset,) = _imaging_from(fit=dataset_fit)
            (tracer,) = _tracer_from(fit=dataset_fit, instance=dataset_instance)
            (dataset_model,) = _dataset_model_from(
                fit=dataset_fit, instance=dataset_instance
            )
            (adapt_images,) = agg_util.adapt_images_from(fit=dataset_fit)

            if adapt_images is not None:
                # As in the fit, the image-plane mesh grid is moved into the dataset's own frame.
                adapt_images = adapt_images.updated_via_instance_from(
                    instance=dataset_instance,
                    dataset_model=dataset_model,
                    galaxies=list(tracer.galaxies),
                )

            check_adapt_images_sky_frame_for(dataset=dataset, adapt_images=adapt_images)

            dataset_list.append(dataset)
            tracer_list.append(tracer)
            dataset_model_list.append(dataset_model)
            adapt_images_list.append(adapt_images)

        # The search records the sky frame of the reference dataset.
        agg_util.check_sky_frames_of_fit(
            fit=single_fit,
            dataset_list=[dataset_list[reference_index]],
            adapt_images_list=[adapt_images_list[reference_index]],
        )

        fit_joint_list.append(
            FitImagingJoint(
                dataset_list=dataset_list,
                tracer_list=tracer_list,
                dataset_model_list=dataset_model_list,
                adapt_images_list=adapt_images_list,
                solve_plan=joint_solve_plan_via_instance_from(
                    instance=single_instance,
                    band_list=band_list,
                    reference_index=reference_index,
                ),
                reference_index=reference_index,
                settings=settings or single_fit.value(name="settings"),
                cross_regularization_list=list(
                    cross_regularization_dict_from(single_instance).values()
                ),
            )
        )

    if not fit_joint_list:
        raise exc.AnalysisException(
            f"The fit at {fit} has no band_list.json, which every AnalysisImagingJoint writes, so it holds no joint "
            f"fit. Use FitImagingAgg for the results of an AnalysisImaging."
        )

    return fit_joint_list


class FitImagingJointAgg(af.AggBase):
    def __init__(
        self,
        aggregator: af.Aggregator,
        settings: Optional[aa.Settings] = None,
    ):
        """
        Interfaces with an `PyAutoFit` aggregator object to create instances of `FitImagingJoint` objects from the
        results of a model-fit with an `AnalysisImagingJoint`.

        This class's methods return generators which create the instances of the `FitImagingJoint` objects, via
        `_fit_imaging_joint_from`. This ensures that large sets of results can be efficiently loaded from the
        hard-disk and do not require storing all `FitImagingJoint` instances in the memory at once.

        As for `FitImagingAgg`, each entry of the generator is a list, with one `FitImagingJoint` per joint analysis
        of the search (one, unless the search fitted a `FactorGraphModel`).

        Parameters
        ----------
        aggregator
            A `PyAutoFit` aggregator object which can load the results of model-fits.
        settings
            Optionally overwrite the `Settings` of the inversions that are created from the fit.
        """
        super().__init__(aggregator=aggregator)

        self.settings = settings

    def object_via_gen_from(
        self, fit, instance: Optional[af.ModelInstance] = None
    ) -> List[FitImagingJoint]:
        """
        Returns the `FitImagingJoint` objects of one model-fit.

        See `__init__` for a description of how the `FitImagingJoint` objects are created by this method.

        Parameters
        ----------
        fit
            A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded
            from an output directory or from an sqlite database.
        instance
            A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
            randomly from the PDF).
        """
        return _fit_imaging_joint_from(
            fit=fit,
            instance=instance,
            settings=self.settings,
        )
