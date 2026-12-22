from typing import List, Optional

import autoarray as aa
import autogalaxy as ag

from autolens.analysis.result import ResultDataset
from autolens.lens.tracer import Tracer
from autolens.lens import tracer_util


class ResultImagingJoint(ag.ResultImagingJoint, ResultDataset):
    """
    The result of a joint fit of a lens model to several imaging datasets (`AnalysisImagingJoint`).

    `max_log_likelihood_fit`, `fit_list`, `source_reconstruction_dict` and `adapt_images_list` are PyAutoGalaxy's.
    Properties of one dataset (e.g. `max_log_likelihood_tracer`, and the multiple image positions and position
    thresholds computed from it) are those of the reference dataset, whose frame the lens model is defined in.
    """

    @property
    def _reference_instance(self):
        return list(self.instance.datasets)[self.analysis.reference_index]

    @property
    def max_log_likelihood_tracer_list(self) -> List[Tracer]:
        """
        The maximum log likelihood `Tracer` of every dataset, with linear light profiles converted to ordinary light
        profiles whose `intensity` is the joint solution.
        """
        return (
            self.max_log_likelihood_fit.model_obj_linear_light_profiles_to_light_profiles_list
        )

    @property
    def max_log_likelihood_tracer(self) -> Tracer:
        """
        The maximum log likelihood `Tracer` of the reference dataset.
        """
        return self.max_log_likelihood_tracer_list[self.analysis.reference_index]

    @property
    def max_log_likelihood_galaxies_list(self) -> List[List[ag.Galaxy]]:
        """
        The galaxies of every dataset's `Tracer` in `max_log_likelihood_tracer_list`.
        """
        return [
            ag.Galaxies(galaxies=list(tracer.galaxies))
            for tracer in self.max_log_likelihood_tracer_list
        ]

    @property
    def max_log_likelihood_fields(self) -> List[ag.MassField]:
        return tracer_util.fields_list_from(
            getattr(self._reference_instance, "fields", None)
        )

    def source_plane_inversion_centre_from(
        self, plane_redshift: Optional[float] = None
    ) -> Optional[aa.Grid2DIrregular]:
        """
        The centre of the brightest pixel of the joint source reconstruction, or `None` without a pixelization.

        `plane_redshift` selects the source plane if there are several; `None` is the first with a pixelization, as
        for a fit to one dataset.
        """
        fit = self.max_log_likelihood_fit

        if fit.inversion is None:
            return None

        view = fit.reference_fit.inversion

        if not view.has(cls=aa.Mapper):
            return None

        mapper_index = 0

        if plane_redshift is not None:
            tracer = fit.reference_fit.tracer
            plane_index = tracer.plane_index_via_redshift_from(redshift=plane_redshift)

            if plane_index in tracer.plane_indexes_with_pixelizations:
                mapper_index = tracer.plane_indexes_with_pixelizations.index(
                    plane_index
                )

        return view.max_pixel_centre(mapper_index=mapper_index)
