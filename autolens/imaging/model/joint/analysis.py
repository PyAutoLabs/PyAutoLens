"""
`AnalysisImagingJoint` — the **PyAutoFit** `Analysis` of one joint fit of a lens model to several imaging datasets.

It is PyAutoGalaxy's `AnalysisImagingJoint` with ray-tracing: all datasets look through one lens, and their linear
parameters (linear light profile intensities, the pixelized source) are solved once for all datasets of a band
(`FitImagingJoint`). The model is one model per dataset, collected as:

    model = af.Collection(datasets=af.Collection(*[base.copy() for dataset in dataset_list]))

so priors are shared by identity, and dataset `i`'s instance is `instance.datasets[i]`.
"""

import logging
from pathlib import Path
from typing import Hashable, List, Optional

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autogalaxy.analysis.setup_util import SETUP_DEFAULT
from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images
from autogalaxy.imaging.model.joint.model_check import cross_regularization_dict_from

from autolens.analysis.analysis.dataset import AnalysisDataset
from autolens.analysis.analysis.setup import raise_if_setup_unresolved
from autolens.analysis.exceptions import raise_fit_exception
from autolens.analysis.positions import PositionsLH
from autolens.imaging.model.analysis import AnalysisImaging
from autolens.imaging.model.joint.fit import FitImagingJoint
from autolens.imaging.model.joint.model_check import joint_model_check
from autolens.imaging.model.joint.model_check import joint_solve_plan_from
from autolens.imaging.model.joint.model_check import (
    joint_solve_plan_via_instance_from,
)
from autolens.imaging.model.joint.result import ResultImagingJoint
from autolens.imaging.model.joint.visualizer import VisualizerImagingJoint
from autolens.lens.tracer import Tracer

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")

_FIT_IMAGING_JOINT_PYTREES_REGISTERED = False


class AnalysisImagingJoint(ag.AnalysisImagingJoint, AnalysisDataset):
    Result = ResultImagingJoint
    Visualizer = VisualizerImagingJoint

    def __init__(
        self,
        dataset_list: List[aa.Imaging],
        band_list: Optional[List[Hashable]] = None,
        reference_index: int = 0,
        adapt_images_list: Optional[List[Optional[ag.AdaptImages]]] = None,
        positions_likelihood_list: Optional[List[PositionsLH]] = None,
        cosmology: ag.cosmo.LensingCosmology = None,
        settings: aa.Settings = None,
        raise_inversion_positions_likelihood_exception: bool = True,
        setup=SETUP_DEFAULT,
        use_jax: Optional[bool] = None,
        title_prefix: str = None,
        **kwargs,
    ):
        """
        Fits a lens model to several imaging datasets with one likelihood, solving the linear parameters of every
        dataset of a band together (`FitImagingJoint`).

        Use it for several exposures of one lens, each with its own PSF, noise map, mask and pixel offset
        (`dataset_model`), whose source is one reconstruction; and, with a `band_list`, for several wavebands whose
        source reconstructions share one source-plane mesh but are solved independently. Compared with a
        `FactorGraphModel` of `AnalysisImaging` objects, the evidence counts the regularization and log determinant
        terms once, and every dataset maps onto one mesh, traced and relocated once from the reference dataset.

        The model is one model per dataset with shared priors:

            per_dataset = [base.copy() for _ in dataset_list]
            per_dataset[1].dataset_model.grid_offset = ...  # per-dataset freedom
            model = af.Collection(datasets=af.Collection(*per_dataset))

        With several bands, a cross regularization can draw the sources of the bands towards the same colour. It has the
        name of the source galaxy and one flux scale per band, in the order the bands first appear in `band_list`:

            model.cross_regularization = af.Collection(
                source=af.Model(al.reg.ColourDifference, flux_scale_list=[1.0, prior])
            )

        Before the fit (`modify_before_fit`) the setup is resolved once for every dataset, the model is checked
        (`joint_model_check`: the reference dataset's grid transform is fixed, the lens model is shared by all
        datasets and the light and source priors by those of a band) and the static solve plan is built
        (`joint_solve_plan_from`).

        In a `FactorGraphModel` which it leads, it shares its source-plane mesh with the other factors
        (`shared_state_from`), e.g. an `AnalysisInterferometer`. If another factor leads, it uses that factor's mesh.

        Parameters
        ----------
        dataset_list
            The imaging datasets fitted together.
        band_list
            The band (e.g. waveband name) of every dataset. Datasets of one band share their linear parameters;
            different bands are solved independently on the shared mesh, unless the model has a
            `cross_regularization`. `None` puts every dataset in one band.
        reference_index
            The index of the reference dataset, which defines the frame every other dataset is registered to and
            supplies the mesh (from its mask and adapt images).
        adapt_images_list
            The adapt images of every dataset (`None` for a dataset without). The reference dataset's give the
            image-plane mesh grid; each band's reference dataset's give its adaptive regularization.
        positions_likelihood_list
            Penalizes mass models whose multiple images do not trace close to one another in the source plane (see
            `AnalysisDataset`). The positions are in the reference dataset's frame, and the penalty is applied once.
        cosmology
            The Cosmology assumed for this analysis.
        settings
            Settings controlling how the inversions are fitted, for example which linear algebra formalism is used.
        raise_inversion_positions_likelihood_exception
            Whether to raise if a pixelized source is fitted without a `positions_likelihood_list` (see
            `AnalysisDataset`).
        setup
            The compute setup (see `AnalysisImaging`), resolved once and applied to every dataset.
        use_jax
            Whether the likelihood is evaluated with JAX (see `AnalysisImaging`). Datasets are a Python loop inside
            the jitted likelihood.
        title_prefix
            A string added before the title of all figures output by visualization.
        """
        super().__init__(
            dataset_list=dataset_list,
            band_list=band_list,
            reference_index=reference_index,
            adapt_images_list=adapt_images_list,
            cosmology=cosmology,
            settings=settings,
            setup=setup,
            use_jax=use_jax,
            title_prefix=title_prefix,
            positions_likelihood_list=positions_likelihood_list,
            raise_inversion_positions_likelihood_exception=raise_inversion_positions_likelihood_exception,
            **kwargs,
        )

    def modify_before_fit(self, paths: af.DirectoryPaths, model: af.Collection):
        """
        Before the fit: check the joint lens model (`joint_model_check`), resolve the setup once for every dataset,
        build the static solve plan (`joint_solve_plan_from`), and check a pixelized source has positions.

        Parameters
        ----------
        paths
            The paths of the non-linear search's output.
        model
            The joint model, `af.Collection(datasets=af.Collection(*per_dataset_models))`.
        """
        joint_model_check(
            model=model,
            band_list=self.band_list,
            reference_index=self.reference_index,
            cosmology=self.cosmology,
        )

        super().modify_before_fit(paths=paths, model=model)

        # The keys of a tracer's inversion are in another order than those of its galaxies.
        self.solve_plan = joint_solve_plan_from(
            model=model, band_list=self.band_list, reference_index=self.reference_index
        )

        self.raise_exceptions(model=model)

        return self

    def runtime_estimate(self, search, model=None, number_of_cores=1) -> None:
        """
        No run-time estimate: the profiled likelihoods fit one dataset, so their cost would be far too low.
        """
        return None

    def log_likelihood_function(
        self, instance: af.ModelInstance, shared: Optional[aa.PreloadsImaging] = None
    ) -> float:
        """
        The figure of merit of the joint fit of `instance` to every dataset (its log evidence when the model has
        linear objects, otherwise its log likelihood), minus the positions likelihood penalty of the reference
        dataset's lens model.

        As for `AnalysisImaging`, a model which cannot be fitted raises a `FitException` without JAX, so the search
        resamples it.

        Parameters
        ----------
        instance
            The joint instance; `instance.datasets[i]` is dataset `i`'s.
        shared
            A mesh shared by another factor of a `FactorGraphModel` which leads it (`shared_state_from`), used in
            place of the reference dataset's.
        """
        raise_if_setup_unresolved(analysis=self)

        preloads = self.preloads_via_shared_from(instance=instance, shared=shared)

        log_likelihood_penalty = self.log_likelihood_penalty_from(
            instance=list(instance.datasets)[self.reference_index]
        )

        if self._use_jax:
            return (
                self.fit_from(instance=instance, preloads=preloads).figure_of_merit
                - log_likelihood_penalty
            )

        try:
            return (
                self.fit_from(instance=instance, preloads=preloads).figure_of_merit
                - log_likelihood_penalty
            )
        except Exception as e:
            raise_fit_exception(e)

    def log_likelihood_penalty_from(self, instance: af.ModelInstance) -> float:
        """
        The positions likelihood penalty (see `AnalysisLens.log_likelihood_penalty_from`) of one dataset's instance,
        which is left as it was.

        `tracer_via_instance_from` ray-traces the centre of a model's subhalo to its redshift in place. The penalty
        is computed for the reference dataset only, so without this its subhalo would be ray-traced twice before the
        fit, and those of the other datasets once.
        """
        subhalo = getattr(
            instance, "perturb", getattr(instance.galaxies, "subhalo", None)
        )

        if subhalo is None:
            return super().log_likelihood_penalty_from(instance=instance)

        centre = subhalo.mass.centre

        log_likelihood_penalty = super().log_likelihood_penalty_from(instance=instance)

        subhalo.mass.centre = centre

        return log_likelihood_penalty

    def tracer_list_via_instance_from(self, instance: af.ModelInstance) -> List[Tracer]:
        """
        The tracer of every dataset, from `instance.datasets[i]`.
        """
        return [
            self.tracer_via_instance_from(instance=dataset_instance)
            for dataset_instance in instance.datasets
        ]

    def fit_from(
        self,
        instance: af.ModelInstance,
        preloads: Optional[aa.PreloadsImaging] = None,
    ) -> FitImagingJoint:
        """
        The joint fit of a model instance to every dataset.

        Parameters
        ----------
        instance
            The joint instance; `instance.datasets[i]` is dataset `i`'s.
        preloads
            A mesh to use in place of the reference dataset's (see `log_likelihood_function`).
        """
        if self._use_jax:
            self._register_fit_imaging_joint_pytrees()

        dataset_instance_list = list(instance.datasets)

        if len(dataset_instance_list) != self.total_datasets:
            raise aa.exc.DatasetException(
                f"The instance of an AnalysisImagingJoint has {len(dataset_instance_list)} datasets, but the "
                f"analysis has {self.total_datasets}."
            )

        tracer_list = self.tracer_list_via_instance_from(instance=instance)

        dataset_model_list = []
        adapt_images_list = []

        for dataset_instance, tracer, adapt_images in zip(
            dataset_instance_list, tracer_list, self.adapt_images_list
        ):
            dataset_model = self.dataset_model_via_instance_from(
                instance=dataset_instance
            )

            if adapt_images is not None:
                adapt_images = adapt_images.updated_via_instance_from(
                    instance=dataset_instance,
                    dataset_model=dataset_model,
                    galaxies=tracer.galaxies,
                    xp=self._xp,
                )

            dataset_model_list.append(dataset_model)
            adapt_images_list.append(adapt_images)

        fit = FitImagingJoint(
            dataset_list=self.dataset_list,
            tracer_list=tracer_list,
            dataset_model_list=dataset_model_list,
            adapt_images_list=adapt_images_list,
            solve_plan=joint_solve_plan_via_instance_from(
                instance=instance,
                band_list=self.band_list,
                reference_index=self.reference_index,
                solve_plan=self.solve_plan,
            ),
            reference_index=self.reference_index,
            settings=self.settings,
            xp=self._xp,
            preloads=preloads,
            check_mask_footprint=not self._mask_footprint_checked,
            cross_regularization_list=list(
                cross_regularization_dict_from(instance).values()
            ),
        )

        self._mask_footprint_checked = True

        return fit

    @staticmethod
    def _register_fit_imaging_joint_pytrees() -> None:
        """
        Register `FitImagingJoint` (and everything `AnalysisImaging` registers for `FitImaging`) with JAX, so
        `jax.jit(fit_from)` can return it. The datasets, adapt images, settings, solve plan and preloads are
        constants of the analysis and ride as static data; the tracers and dataset models are dynamic.
        """
        global _FIT_IMAGING_JOINT_PYTREES_REGISTERED
        if _FIT_IMAGING_JOINT_PYTREES_REGISTERED:
            return

        from autoarray.abstract_ndarray import register_instance_pytree
        from autogalaxy.analysis.jax_pytrees import register_galaxies_pytree

        AnalysisImaging._register_fit_imaging_pytrees()
        register_instance_pytree(aa.reg.ColourDifference)
        register_galaxies_pytree()

        register_instance_pytree(
            FitImagingJoint,
            no_flatten=(
                "dataset_list",
                "adapt_images_list",
                "settings",
                "solve_plan",
                "reference_index",
                "use_jax",
                "_preloads",
            ),
        )

        _FIT_IMAGING_JOINT_PYTREES_REGISTERED = True

    def save_attributes(self, paths: af.AbstractPaths):
        """
        Before the fit, save what PyAutoGalaxy's `AnalysisImagingJoint` saves (the settings, cosmology and setup,
        `dataset_<i>.fits` and `band_list.json`) and the adapt images and image-plane mesh grids of every dataset
        which has them, as `dataset_<i>/adapt_images.fits` and `dataset_<i>/adapt_image_plane_mesh_grids.fits` in the
        `image` folder.

        These are what the aggregator (`al.agg.FitImagingJointAgg`) rebuilds the fit from, so the adapt images are
        written whatever the visualization settings.
        """
        super().save_attributes(paths=paths)

        for index, adapt_images in enumerate(self.adapt_images_list):
            if adapt_images is None:
                continue

            output_path = Path(paths.image_path) / f"dataset_{index}"
            output_path.mkdir(parents=True, exist_ok=True)

            fits_adapt_images(adapt_images=adapt_images, output_path=output_path)
