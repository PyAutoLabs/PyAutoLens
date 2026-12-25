"""
Lensing-specific mixin for all **PyAutoLens** ``Analysis`` classes.

``AnalysisLens`` is a mixin that adds lensing-specific behaviour to any analysis class.
It is inherited (alongside dataset-specific base classes) by ``AnalysisDataset``
and ``AnalysisPoint``.

Key responsibilities:

- ``tracer_via_instance_from`` — constructs a ``Tracer`` from a ``PyAutoFit`` model
  instance, including automatic multi-plane ordering of galaxies by redshift.
- Position likelihood application — evaluates ``PositionsLH`` objects against the
  current tracer and adds any penalty to the log likelihood.
- ``use_jax`` flag — forwarded to ``FitImaging`` / ``FitInterferometer`` to enable JAX
  acceleration of the likelihood evaluation.
"""
import logging
import numpy as np
from typing import List, Optional

import autofit as af
import autogalaxy as ag

from autolens.analysis.positions import PositionsLH
from autolens.lens.tracer import Tracer

from autolens.lens import tracer_util

from autolens import exc

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")


def raise_if_dataset_model(model, analysis, only_warn=False):
    """
    Raise a `SetupException` if a model, or an instance of one, has a `dataset_model`.

    Called by the analyses whose fit does not apply a `DatasetModel` (`AnalysisPoint` and `AnalysisWeak`). Without it
    the `dataset_model` would be silently ignored, and any free parameter it has would not be constrained by the data.

    A fit which was completed before this check was added can still be loaded: its results are read with `only_warn`.

    Parameters
    ----------
    model
        The model, or instance of a model, which is fitted.
    analysis
        The analysis which fits it, which the error names.
    only_warn
        If `True`, log a warning instead of raising.
    """
    if getattr(model, "dataset_model", None) is None:
        return

    name = type(analysis).__name__

    message = (
        f"The model has a `dataset_model`, which {name} does not support: its grid offset, rotation, linear map and "
        f"background sky have no effect on the fit, and this dataset does not constrain any free parameter it has. "
        f"Remove `dataset_model` from the model fitted by {name}. If this dataset is fitted jointly with others, give "
        f"{name} a model with the same galaxies and no `dataset_model`; only the models paired with imaging or "
        f"interferometer analyses can have one."
    )

    if only_warn:
        logger.warning(message)
        return

    raise exc.SetupException(message)


class AnalysisLens:
    def __init__(
        self,
        positions_likelihood_list: Optional[List[PositionsLH]] = None,
        cosmology: ag.cosmo.LensingCosmology = None,
        use_jax: bool = True,
    ):
        """
        Analysis classes are used by PyAutoFit to fit a model to a dataset via a non-linear search.

        This abstract Analysis class has attributes and methods for all model-fits which include lensing calculations,
        but does not perform a model-fit by itself (and is therefore only inherited from).

        This class stores the Cosmology used for the analysis and settings that control specific aspects of the lensing
        calculation, for example how close the brightest pixels in the lensed source have to trace within one another
        in the source plane for the model to not be discarded.

        Parameters
        ----------
        cosmology
            The Cosmology assumed for this analysis.
        """
        from autogalaxy.cosmology.model import default_cosmology

        self.cosmology = cosmology or default_cosmology()
        self.positions_likelihood_list = positions_likelihood_list

        # `use_jax` is expected to already be the base-resolved value
        # (`self._use_jax` set by `af.Analysis.__init__`, the single reader of
        # the disable-jax env var and the jax-availability check). This guard is
        # a defensive, idempotent re-check of jax availability only — it never
        # re-reads the env var and does not repeat the parent's loud banner.
        import importlib.util
        if use_jax and importlib.util.find_spec("jax") is None:
            use_jax = False

        self._use_jax = use_jax

    @property
    def _xp(self):
        if self._use_jax:
            import jax.numpy as jnp

            return jnp
        return np

    def tracer_via_instance_from(
        self,
        instance: af.ModelInstance,
    ) -> Tracer:
        """
        Create a `Tracer` from the galaxies contained in a model instance.

        Parameters
        ----------
        instance
            An instance of the model that is fitted to the data by this analysis (whose parameters may have been set
            via a non-linear search).

        Returns
        -------
        Tracer
            An instance of the Tracer class that is used to then fit the dataset.
        """
        if hasattr(instance, "cosmology"):
            cosmology = instance.cosmology
        else:
            cosmology = self.cosmology

        if hasattr(instance, "perturb"):
            instance.galaxies.subhalo = instance.perturb

        # TODO : Need to think about how we do this without building it into the model attribute names.
        # TODO : A Subhalo class that extends the Galaxy class maybe?

        if hasattr(instance.galaxies, "subhalo"):
            galaxy_list = tracer_util.galaxies_with_traced_subhalo_from(
                galaxies=instance.galaxies,
                subhalo=instance.galaxies.subhalo,
                cosmology=cosmology,
                xp=self._xp,
            )
        else:
            galaxy_list = list(instance.galaxies)

        if hasattr(instance, "extra_galaxies"):
            if getattr(instance, "extra_galaxies", None) is not None:
                galaxy_list += list(instance.extra_galaxies)

        if hasattr(instance, "scaling_galaxies"):
            if getattr(instance, "scaling_galaxies", None) is not None:
                galaxy_list += list(instance.scaling_galaxies)

        # A model may declare an external field alongside its galaxies, as
        # `af.Collection(galaxies=..., fields=af.Collection(field=af.Model(al.MassField, ...)))`.
        # It is folded here rather than into `galaxy_list`, because a `MassField` is not a galaxy.
        fields = tracer_util.fields_list_from(getattr(instance, "fields", None))

        return Tracer(
            galaxies=galaxy_list,
            cosmology=cosmology,
            fields=fields,
        )

    def log_likelihood_penalty_from(
        self,
        instance: af.ModelInstance,
    ) -> Optional[float]:
        """
        Call the positions overwrite log likelihood function, which add a penalty term to the likelihood if the
        positions of the multiple images of the lensed source do not trace close to one another in the
        source plane.

        This function handles a number of exceptions which may occur when calling the overwrite function via the
        `PositionsLikelihood` class, so that they do not need to be handled individually for each `Analysis` class.

        Parameters
        ----------
        instance
            An instance of the model that is being fitted to the data by this analysis (whose parameters have been set
            via a non-linear search).

        Returns
        -------
        The summed penalty value of every positions log likelihood, if positions do not trace close in the
        source plane, else an array-valued 0.0 to indicate there is no penalty.
        """
        log_likelihood_penalty = self._xp.array(0.0)

        if self.positions_likelihood_list is not None:

            for positions_likelihood in self.positions_likelihood_list:

                if positions_likelihood is not None:

                    log_likelihood_penalty = (
                        log_likelihood_penalty
                        + positions_likelihood.log_likelihood_penalty_from(
                            instance=instance, analysis=self, xp=self._xp
                        )
                    )

            return log_likelihood_penalty

        return log_likelihood_penalty
