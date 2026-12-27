"""
Abstract analysis class for fitting a ``Tracer`` to imaging or interferometer datasets.

``AnalysisDataset`` is the common base class shared by ``AnalysisImaging`` and
``AnalysisInterferometer``.  It combines the dataset-level machinery from the
``autogalaxy`` base class (``AgAnalysisDataset``) with the lensing-specific logic from
``AnalysisLens``:

- Constructing a ``Tracer`` from a ``PyAutoFit`` model instance.
- Applying optional ``PositionsLH`` priors that penalise mass models where image positions
  do not trace self-consistently to the source plane.
- Managing adaptive galaxy images (``AdaptImages``) for linear component fitting.
- Serialising results and running on-the-fly visualisation during the search.
"""
import logging
import numpy as np
from typing import List, Optional


from autonerves import conf
from autonerves.dictable import output_to_json

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autogalaxy.analysis.setup_util import SETUP_DEFAULT
from autogalaxy.analysis.analysis.dataset import AnalysisDataset as AgAnalysisDataset

from autolens.analysis.analysis.lens import AnalysisLens
from autolens.analysis.runtime_estimate import AnalysisRuntimeEstimate
from autolens.analysis.result import ResultDataset
from autolens.analysis.positions import PositionsLH

from autolens import exc
from autonerves.test_mode import skip_checks

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")


class AnalysisDataset(AnalysisRuntimeEstimate, AgAnalysisDataset, AnalysisLens):
    def __init__(
        self,
        dataset,
        positions_likelihood_list: Optional[List[PositionsLH]] = None,
        adapt_images: Optional[ag.AdaptImages] = None,
        cosmology: ag.cosmo.LensingCosmology = None,
        settings: aa.Settings = None,
        raise_inversion_positions_likelihood_exception: bool = True,
        title_prefix: str = None,
        use_jax: Optional[bool] = None,
        setup=SETUP_DEFAULT,
        **kwargs,
    ):
        """
        Fits a lens model to a dataset via a non-linear search.

        This abstract Analysis class has attributes and methods for all model-fits which fit the model to a dataset
        (e.g. imaging or interferometer data).

        This class stores the Cosmology used for the analysis and settings that control aspects of the calculation,
        including how pixelizations, inversions and lensing calculations are performed.

        If you write a subclass whose own arguments change the likelihood or the model images, override
        `identifier_tag` to name their values. Otherwise the same model fitted with another value has the same output
        folder, where the finished fit, and the adapt images and positions cached from it, are those of the old value:

            class AnalysisScaled(al.AnalysisImaging):
                def __init__(self, noise_factor, **kwargs):
                    super().__init__(**kwargs)
                    self.noise_factor = noise_factor

                def identifier_tag(self):
                    tags = [super().identifier_tag(), f"noise_factor={self.noise_factor}"]
                    return ",".join(tag for tag in tags if tag is not None)

        The datasets of a `FactorGraphModel` must all have the same tag.

        Parameters
        ----------
        dataset
            The imaging, interferometer or other dataset that the model if fitted too.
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
            Settings controlling how an inversion is fitted during the model-fit, for example which linear algebra
            formalism is used.
        raise_inversion_positions_likelihood_exception
            If an inversion is used without the `positions_likelihood_list` it is likely a systematic solution will
            be inferred, in which case an Exception is raised before the model-fit begins to inform the user
            of this. This exception is not raised if this input is False, allowing the user to perform the model-fit
            anyway.
        use_jax
            Whether the likelihood is evaluated with JAX. Passing it with no `setup` opts out of `setup="auto"`:
            the backend is `use_jax`, as with `setup=None`. With a `setup` the resolved setup sets the backend.
        setup
            The compute setup of the likelihood: `"auto"` (the default when neither `setup` nor `use_jax` is
            passed: the designated setup for the likelihood and hardware, chosen at fit start from the model),
            `None` (the manual opt-out: backend `use_jax`, plus one log line saying what `"auto"` would
            choose), an `aa.Setup` or a setup_id string such as `"numba_cpu_sparse_fp64"`. It is resolved first
            in `modify_before_fit` by the **PyAutoGalaxy** base class (see
            `autogalaxy.analysis.analysis.dataset.AnalysisDataset`), or before the fit by
            `prepare_for_model(model)` (e.g. via `print_vram_use(model=...)`). Evaluating the likelihood before
            an explicitly passed setup is resolved raises an `exc.SetupException`; before the default `"auto"`
            is resolved it runs with the constructor backend.
        """

        super().__init__(
            dataset=dataset,
            adapt_images=adapt_images,
            cosmology=cosmology,
            settings=settings,
            title_prefix=title_prefix,
            use_jax=use_jax,
            setup=setup,
            **kwargs,
        )

        # `super().__init__` routes through `af.Analysis.__init__`, the single
        # reader of the disable-jax env var and the jax-availability check, which
        # resolves `self._use_jax`. Forward that resolved value so `AnalysisLens`
        # never overwrites it with the raw parameter.
        AnalysisLens.__init__(
            self=self,
            positions_likelihood_list=positions_likelihood_list,
            cosmology=cosmology,
            use_jax=self._use_jax,
        )

        self.raise_inversion_positions_likelihood_exception = (
            raise_inversion_positions_likelihood_exception
        )

        if skip_checks():
            self.raise_inversion_positions_likelihood_exception = False

    def modify_before_fit(self, paths: af.DirectoryPaths, model: af.Collection):
        """
        This function is called immediately before the non-linear search begins and performs final tasks and checks
        before it begins.

        This function:

        - Resolves and applies the compute `setup` (via the **PyAutoGalaxy** base class, which does this first,
          before the grids are preloaded), keeping the backend (`_use_jax`, and `_xp`, which derives from it) in
          step with the resolved setup.

        - Checks that the adapt-dataset is consistent with previous adapt-datasets if the model-fit is being
          resumed from a previous run.

        - Checks the model and raises exceptions if certain critieria are not met.

        Once inherited from it also visualizes objects which do not change throughout the model fit like the dataset.

        Parameters
        ----------
        paths
            The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
            visualization and the pickled objects used by the aggregator output by this function.
        model
            The model object, which includes model components representing the galaxies that are fitted to
            the imaging data.
        """

        super().modify_before_fit(paths=paths, model=model)

        self.raise_exceptions(model=model)

        return self

    def preloads_via_shared_from(
        self, instance: af.ModelInstance, shared
    ) -> Optional[aa.AbstractPreloads]:
        """
        The shared state of a `FactorGraphModel` as the preloads of this analysis's fit, or `None` if it is not
        preloads.

        A graph passes the state of its lead factor to every factor, whatever their dataset types. The state of an
        analysis built by `AnalysisPoint.list_from` is the lens model traced for the point sources, which holds
        nothing an inversion can use, so this factor is fitted as if no state was shared.

        If this analysis has `shared_preloads=True` and its model has a pixelization, its factors would silently stop
        sharing their mesh, because only one state is shared per graph. This raises an `AnalysisException` instead.

        Parameters
        ----------
        instance
            The model instance this analysis fits.
        shared
            The shared state passed to `log_likelihood_function`, or `None`.
        """
        if shared is None or isinstance(shared, aa.AbstractPreloads):
            return shared

        if getattr(
            self, "shared_preloads", False
        ) and instance.path_instance_tuples_for_class(ag.Pixelization):
            raise exc.AnalysisException(
                f"An {type(self).__name__} has shared_preloads=True, but the factor which leads its FactorGraphModel "
                f"shares a {type(shared).__name__}, and a graph shares the state of one factor only. List the factors "
                f"with shared_preloads=True before the other factors of the graph (e.g. those of "
                f"AnalysisPoint.list_from)."
            )

        return None

    def raise_exceptions(self, model):
        has_pix = model.has_model(cls=(aa.Pixelization,)) or model.has_instance(
            cls=(aa.Pixelization,)
        )

        if has_pix:
            if (
                self.positions_likelihood_list is None
                and self.raise_inversion_positions_likelihood_exception
                and not conf.instance["general"]["test"][
                    "disable_positions_lh_inversion_check"
                ]
            ):
                raise exc.AnalysisException(
                    """
                    You have begun a model-fit which reconstructs the source using a pixelization.
                    However, you have not input a `positions_likelihood_list` object.
                    It is likely your model-fit will infer an inaccurate solution.
                    
                    Please read the following readthedocs page for a description of why this is, and how to set up
                    a positions likelihood object:
                    
                    https://pyautolens.readthedocs.io/en/latest/general/demagnified_solutions.html
                    """
                )

    def save_results(self, paths: af.DirectoryPaths, result: ResultDataset):
        """
        At the end of a model-fit, this routine saves attributes of the `Analysis` object to the `files`
        folder such that they can be loaded after the analysis using PyAutoFit's database and aggregator tools.

        For this analysis it outputs the following:

        - The maximum log likelihood tracer of the fit.

        Parameters
        ----------
        paths
            The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
            visualization and the pickled objects used by the aggregator output by this function.
        result
            The result of a model fit, including the non-linear search, samples and maximum likelihood tracer.
        """
        try:
            output_to_json(
                obj=result.max_log_likelihood_tracer,
                file_path=paths._files_path / "tracer.json",
            )
        except (AttributeError, af.exc.SamplesException, af.exc.FitException) as e:
            # Building the tracer requires materializing the maximum log likelihood sample as a model
            # instance, which the model may reject (e.g. `ell_comps` outside the unit disk). Writing an
            # extra output file must never kill a completed fit before `paths.completed()` is called
            # (PyAutoFit #1535), so the failure is logged and the fit finishes without `tracer.json`.
            logger.warning(
                f"The maximum log likelihood tracer could not be written to tracer.json, "
                f"the model-fit is otherwise unaffected:\n{e}"
            )
