"""
Analysis class for fitting a ``Tracer`` lens model to an interferometer dataset.

``AnalysisInterferometer`` implements the ``log_likelihood_function`` called by a
``PyAutoFit`` non-linear search at each iteration.  It:

1. Constructs a ``Tracer`` from the current model instance.
2. Optionally applies adaptive galaxy images to linear components.
3. Calls ``FitInterferometer`` to evaluate the log likelihood in the uv-plane.
4. Returns the figure of merit (log likelihood or log evidence).

It also manages result output (``ResultInterferometer``), on-the-fly visualisation
(``VisualizerInterferometer``), and position-based priors via ``PositionsLH``.
"""
import logging
import numpy as np
from typing import Optional

from autonerves.dictable import to_dict

import autofit as af
import autoarray as aa
import autogalaxy as ag
from autogalaxy.interferometer.model.analysis import interferometer_hdu_list_from

from autogalaxy.analysis.setup_util import SETUP_DEFAULT

from autolens import exc
from autolens.analysis.analysis.dataset import AnalysisDataset
from autolens.analysis.analysis.setup import raise_if_setup_unresolved
from autolens.analysis.exceptions import raise_fit_exception
from autolens.analysis.positions import PositionsLH
from autolens.interferometer.model.result import ResultInterferometer
from autolens.interferometer.model.visualizer import VisualizerInterferometer
from autolens.interferometer.fit_interferometer import FitInterferometer

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")


_FIT_INTERFEROMETER_PYTREES_REGISTERED = False


def _grid_transform_values_from(dataset_model: Optional[aa.DatasetModel]) -> list:
    """
    The numbers of a `dataset_model` which transform a dataset's grids (its offset, rotation angle and linear map), as
    one flat list. The entries of a free parameter evaluated by JAX are tracers.
    """
    dataset_model = dataset_model or aa.DatasetModel()

    grid_linear_map = dataset_model.grid_linear_map

    if grid_linear_map is None:
        grid_linear_map = ((1.0, 0.0), (0.0, 1.0))

    return [
        *dataset_model.grid_offset,
        dataset_model.grid_rotation_angle,
        *(value for row in grid_linear_map for value in row),
    ]


def _is_same_value(value, other) -> bool:
    """
    Whether two values are known to be equal. Two JAX tracers are only known to be equal if they are the same object,
    which they are when two factors of a graph share the prior they come from.
    """
    if value is other:
        return True

    try:
        return bool(value == other)
    except Exception:
        # A JAX tracer has no concrete value to compare.
        return False


class AnalysisInterferometer(AnalysisDataset):
    Result = ResultInterferometer
    Visualizer = VisualizerInterferometer

    def __init__(
        self,
        dataset,
        positions_likelihood_list: Optional[PositionsLH] = None,
        adapt_images: Optional[ag.AdaptImages] = None,
        cosmology: ag.cosmo.LensingCosmology = None,
        settings: aa.Settings = None,
        raise_inversion_positions_likelihood_exception: bool = True,
        title_prefix: str = None,
        use_jax: Optional[bool] = None,
        shared_preloads: bool = False,
        setup=SETUP_DEFAULT,
        **kwargs,
    ):
        """
        Analysis classes are used by PyAutoFit to fit a model to a dataset via a non-linear search.

        The `Analysis` class defines the `log_likelihood_function` which fits the model to the dataset and returns the
        log likelihood value defining how well the model fitted the data.

        It handles many other tasks, such as visualization, outputting results to hard-disk and storing results in
        a format that can be loaded after the model-fit is complete.

        This Analysis class is used for all model-fits which fit galaxies (or objects containing galaxies like a
        `Tracer`) to an interferometer dataset.

        This class stores the settings used to perform the model-fit for certain components of the model (e.g. a
        pixelization or inversion), the Cosmology used for the analysis and adapt images used for certain model
        classes.

        Parameters
        ----------
        dataset
            The interferometer dataset that the model is fitted too.
        positions_likelihood_list
            Alters the likelihood function to include a term which accounts for whether image-pixel coordinates in
            arc-seconds corresponding to the multiple images of each lensed source galaxy trace close to one another in
            their source-plane. This is a list, as it may support multiple planes, where a positions likelihood object
            is input for each plane (e.g. double source plane lensing).
        adapt_images
            Contains the adapt-images which are used to make a pixelization's mesh and regularization adapt to the
            reconstructed galaxy's morphology.
        cosmology
            The Cosmology assumed for this analysis.
        settings
            Settings controlling how an inversion is fitted, for example which linear algebra formalism is used.
        raise_inversion_positions_likelihood_exception
            If an inversion is used without the `positions_likelihood_list` it is likely a systematic solution will
            be inferred, in which case an Exception is raised before the model-fit begins to inform the user
            of this. This exception is not raised if this input is False, allowing the user to perform the model-fit
            anyway.
        title_prefix
            A string that is added before the title of all figures output by visualization, for example to
            put the name of the dataset and galaxy in the title.
        use_jax
            Whether the likelihood is evaluated with JAX. Passing it with no `setup` opts out of `"auto"` (the
            manual backend, as `setup=None`); with a `setup`, the resolved setup sets the backend.
        setup
            The compute setup of the likelihood: `"auto"` (the default: the designated setup for the likelihood
            and hardware, chosen at fit start from the model), `None` (the manual opt-out, backend `use_jax`),
            an `aa.Setup` or a setup_id string. See `AnalysisDataset`.
        shared_preloads
            Opts this analysis into the cross-factor shared-state mechanism of a `FactorGraphModel` (see
            `shared_state_from`). Set this to `True` only when this analysis is one of many datacube channels
            that share an identical lens model, so the channel-invariant inversion quantities (e.g. the
            `curvature_matrix`) can be computed once and reused by every channel. `False` by default, leaving
            the standard per-analysis behaviour unchanged.
        """
        super().__init__(
            dataset=dataset,
            positions_likelihood_list=positions_likelihood_list,
            adapt_images=adapt_images,
            cosmology=cosmology,
            settings=settings,
            raise_inversion_positions_likelihood_exception=raise_inversion_positions_likelihood_exception,
            title_prefix=title_prefix,
            use_jax=use_jax,
            setup=setup,
            **kwargs,
        )

        self.shared_preloads = shared_preloads

    @property
    def interferometer(self):
        return self.dataset

    def log_likelihood_function(self, instance, shared=None):
        """
        Given an instance of the model, where the model parameters are set via a non-linear search, fit the model
        instance to the interferometer dataset.

        This function returns a log likelihood which is used by the non-linear search to guide the model-fit.

        For this analysis class, this function performs the following steps:

        1) If the analysis has a adapt image, associated the model galaxy images of this dataset to the galaxies in
           the model instance.

        2) Extract attributes which model aspects of the data reductions, like the scaling the background sky
           and background noise.

        3) Extracts all galaxies from the model instance and set up a `Tracer`, which includes ordering the galaxies
           by redshift to set up each `Plane`.

        4) Use the `Tracer` and other attributes to create a `FitInterferometer` object, which performs steps such as
           creating model images of every galaxy in the plane, transforming them to the uv-plane via a Fourier transform
           and computing residuals, a chi-squared statistic and the log likelihood.

        Certain models will fail to fit the dataset and raise an exception. For example if an `Inversion` is used, the
        linear algebra calculation may be invalid and raise an Exception. In such circumstances the model is discarded
        and its likelihood value is passed to the non-linear search in a way that it ignores it (for example, using a
        value of -1.0e99).

        Parameters
        ----------
        instance
            An instance of the model that is being fitted to the data by this analysis (whose parameters have been set
            via a non-linear search).
        shared
            The cross-factor shared state of a `FactorGraphModel`, computed once per evaluation by the lead
            factor's `shared_state_from` (see that method). For this analysis it is a `PreloadsInterferometer`
            carrying the channel-invariant inversion quantities; when provided it is reused by the fit instead
            of being recomputed. `None` (the default, e.g. a standalone fit) leaves behaviour unchanged.

        Returns
        -------
        float
            The log likelihood indicating how well this model instance fitted the interferometer data.
        """

        raise_if_setup_unresolved(analysis=self)

        preloads = self.preloads_via_shared_from(instance=instance, shared=shared)

        self._raise_if_shared_grid_transform_differs(instance=instance, shared=shared)

        log_likelihood_penalty = self.log_likelihood_penalty_from(
            instance=instance,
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

    def shared_state_from(self, instance: af.ModelInstance):
        """
        Compute the channel-invariant inversion quantities once so they can be shared across the factors of a
        datacube `FactorGraphModel` (see `autofit.Analysis.shared_state_from`).

        When `shared_preloads` is set, every factor of the graph is an interferometer channel sharing the same
        lens model, so the inversion's `curvature_matrix` (`F = LᵀW̃L`) — the dominant inversion-setup cost — is
        identical for every channel. This builds it once on the lead factor and returns it inside a
        `PreloadsInterferometer`, which `FactorGraphModel` forwards as the `shared` argument to every factor's
        `log_likelihood_function`, so each channel reuses it instead of rebuilding it.

        Returns `None` when the analysis has not opted in (`shared_preloads=False`) or when the model performs no
        inversion, in which case no state is shared and every factor fits as normal.

        The caller is responsible for the invariance contract: only enable `shared_preloads` when the inversion
        quantities really are channel-invariant (e.g. the narrow-emission-line regime where `uv_wavelengths` and
        `noise_map` are ~channel-invariant). Outside it, leave `shared_preloads=False` so each channel computes
        its own inversion.

        The mapper and curvature matrix are computed on the lead factor's grids, transformed by its `dataset_model`.
        They are only valid for channels with the same grid transform, so a factor whose `dataset_model` has another
        offset, rotation or linear map raises an exception (`_raise_if_shared_grid_transform_differs`).
        """
        if not self.shared_preloads:
            return None

        fit = self.fit_from(instance=instance)

        if not fit.perform_inversion:
            return None

        # Build the inversion-setup quantities once, from a single `TracerToInversion`, so the
        # mapper is built only once here: the curvature matrix `F` and the mapper (which carries
        # the Delaunay triangulation) are the channel-invariant quantities reused by every factor.
        tracer_to_inversion = fit.tracer_to_inversion
        inversion = tracer_to_inversion.inversion

        # The mesh-geometry fields are also populated so that cross-dataset-type factors of a
        # joint graph (e.g. an imaging factor when this interferometer analysis leads) can share
        # the source-plane mesh; they consume ONLY these fields (see `_preloads_scoped` on the
        # fits) because the mapper and curvature matrix embed this dataset's grids.
        preloads = aa.PreloadsInterferometer(
            curvature_matrix=inversion.curvature_matrix,
            mapper_galaxy_dict=tracer_to_inversion.mapper_galaxy_dict,
            source_plane_mesh_grid=tracer_to_inversion.traced_mesh_grid_pg_list,
            image_plane_mesh_grid=tracer_to_inversion.image_plane_mesh_grid_pg_list,
        )
        # Set here because `PreloadsInterferometer` does not take it as an input. The other factors compare their own
        # to it (`_raise_if_shared_grid_transform_differs`).
        preloads.dataset_model = fit.dataset_model

        return preloads

    def _raise_if_shared_grid_transform_differs(self, instance: af.ModelInstance, shared):
        """
        Raise an `AnalysisException` if this factor would reuse a mapper and curvature matrix which the lead factor of
        a datacube graph computed on grids with another transform (`dataset_model`).

        They map the lead factor's grids to the source-plane, so reusing them would silently ignore this factor's own
        offset, rotation or linear map. Shared state of another dataset type is not checked: only its source-plane
        mesh is reused, onto which this factor maps its own transformed grids.

        This is called outside the `try` of `log_likelihood_function` because it follows from the composition of the
        model. Resampling cannot help, so the model-fit must stop.
        """
        if not isinstance(shared, aa.PreloadsInterferometer) or not hasattr(
            shared, "dataset_model"
        ):
            return

        transform_values, shared_transform_values = (
            _grid_transform_values_from(dataset_model=dataset_model)
            for dataset_model in (
                self.dataset_model_via_instance_from(instance=instance),
                shared.dataset_model,
            )
        )

        if all(
            _is_same_value(value, other)
            for value, other in zip(transform_values, shared_transform_values)
        ):
            return

        raise exc.AnalysisException(
            "An AnalysisInterferometer reuses the inversion of the lead factor of its FactorGraphModel "
            "(shared_preloads=True), but the two models do not have the same dataset_model grid transform "
            "(grid_offset, grid_rotation_angle, grid_linear_map). The shared mapper and curvature matrix are computed "
            "on the lead factor's grids, so they are not valid for this factor. Give every factor the same "
            "dataset_model (the same fixed values or the same priors), or use shared_preloads=False so every factor "
            "computes its own inversion."
        )

    def fit_from(
        self, instance: af.ModelInstance, preloads=None
    ) -> FitInterferometer:
        """
        Given a model instance create a `FitInterferometer` object.

        This function is used in the `log_likelihood_function` to fit the model to the interferometer data and compute
        the log likelihood.

        If the model has a `dataset_model`, its `grid_offset`, `grid_rotation_angle` and `grid_linear_map` are applied
        to the real-space grids and to any image-plane mesh of the `adapt_images`, exactly as for imaging data. Its
        `background_sky_level` has no effect, because an interferometer does not measure a uniform sky.

        Parameters
        ----------
        instance
            An instance of the model that is being fitted to the data by this analysis (whose parameters have been set
            via a non-linear search).
        preloads
            An optional `PreloadsInterferometer` carrying channel-invariant inversion quantities (e.g. the
            `curvature_matrix`) computed once and reused by the fit instead of being rebuilt. Supplied by the
            datacube shared-state path (see `shared_state_from`); `None` (the default) fits as normal.

        Returns
        -------
        FitInterferometer
            The fit of the plane to the interferometer dataset, which includes the log likelihood.
        """

        if self._use_jax:
            self._register_fit_interferometer_pytrees()

        tracer = self.tracer_via_instance_from(
            instance=instance,
        )

        dataset_model = self.dataset_model_via_instance_from(instance=instance)

        adapt_images = self.adapt_images_via_instance_from(
            instance=instance,
            dataset_model=dataset_model,
            galaxies=tracer.galaxies,
            xp=self._xp,
        )

        return FitInterferometer(
            dataset=self.dataset,
            tracer=tracer,
            dataset_model=dataset_model,
            adapt_images=adapt_images,
            settings=self.settings,
            xp=self._xp,
            preloads=preloads,
        )

    @staticmethod
    def _register_fit_interferometer_pytrees() -> None:
        """Register every type reachable from a ``FitInterferometer`` return
        value so ``jax.jit(fit_from)`` can flatten its output.

        ``dataset``, ``adapt_images`` and ``settings`` are constants per
        analysis — ride as aux so JAX does not recurse into them. Everything
        else (``tracer``, ``dataset_model`` and the autoarray wrappers they
        carry) is dynamic per fit.

        Idempotent — guarded by the module-level
        ``_FIT_INTERFEROMETER_PYTREES_REGISTERED`` flag. See
        ``autolens/imaging/model/analysis.py`` for the cross-registration
        rationale.
        """
        global _FIT_INTERFEROMETER_PYTREES_REGISTERED
        if _FIT_INTERFEROMETER_PYTREES_REGISTERED:
            return

        from autoarray.abstract_ndarray import (
            register_instance_pytree,
            _pytree_registered_classes,
        )
        from autoarray.dataset.dataset_model import DatasetModel  # fit-interferometer-pytree-mge
        from autolens.lens.tracer import Tracer

        try:
            from autofit.jax.pytrees import (
                _REGISTERED_INSTANCE_CLASSES as _af_registered,
            )
        except ImportError:
            _af_registered = set()

        for cls in (DatasetModel, Tracer):
            if cls in _af_registered:
                _pytree_registered_classes.add(cls)

        register_instance_pytree(
            FitInterferometer,
            no_flatten=("dataset", "adapt_images", "settings", "preloads"),
        )
        register_instance_pytree(Tracer, no_flatten=("cosmology",))
        register_instance_pytree(DatasetModel)  # fit-interferometer-pytree-mge

        _FIT_INTERFEROMETER_PYTREES_REGISTERED = True

    def save_attributes(self, paths: af.AbstractPaths):
        """
         Before the model-fit begins, this routine saves attributes of the `Analysis` object to the `files` folder
         such that they can be loaded after the analysis using PyAutoFit's database and aggregator tools.

         For this analysis, it uses the `AnalysisDataset` object's method to output the following:

         - The settings associated with the inversion.
         - The settings associated with the pixelization.
         - The Cosmology.
         - The adapt image's model image and galaxy images, as `adapt_images.fits`, if used.

         This function also outputs attributes specific to lens modeling:

        - The positions of the brightest pixels in the lensed source which are used to discard mass models.

        It also outputs, to the `image` folder, the file `dataset.fits`, which contains:

        - The real space mask applied to the dataset, in the `PrimaryHDU`.
        - The interferometer dataset (data / noise-map / uv_wavelengths).
        - The primary beam, as a trailing `PRIMARY_BEAM` HDU, when the dataset carries one.

         It is common for these attributes to be loaded by many of the template aggregator functions given in the
         `aggregator` modules. For example, when using the database tools to perform a fit, the default behaviour is for
         the dataset, settings and other attributes necessary to perform the fit to be loaded via the pickle files
         output by this function.

         Parameters
         ----------
         paths
             The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
             visualization, and the pickled objects used by the aggregator output by this function.
        """
        super().save_attributes(paths=paths)

        # An array-free dataset writes its `SparseTerms` instead of the visibility arrays (see
        # `autogalaxy.interferometer.model.analysis.interferometer_hdu_list_from`).
        hdu_list = interferometer_hdu_list_from(dataset=self.dataset)

        self._save_dataset_fits(paths=paths, hdu_list=hdu_list)

        # An array-free dataset has no transformer; its transformer class name is recorded in
        # the `dataset.fits` header instead.
        if self.dataset.transformer is not None:
            paths.save_json(
                "transformer_class",
                to_dict(self.dataset.transformer.__class__),
            )
