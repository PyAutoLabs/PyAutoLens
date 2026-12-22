"""
Visualization of a joint fit of a lens model to several imaging datasets (`AnalysisImagingJoint`).

The figures are those of PyAutoGalaxy's `VisualizerImagingJoint`, in the search's `image` folder:

- `dataset_<i>/fit.png`: the lens fit subplot of dataset `i`, with the joint solution.
- `joint_source.png`: the joint source reconstruction on the shared mesh (and its noise map), beside every dataset's
  normalized residual map.
- `footprints.png`: every dataset's mask border, mapped into the reference frame, over the reference data.
- `inversion_joint.png`: the joint reconstruction, the reference dataset's regularization weights and the mesh.
"""

import logging
from pathlib import Path

import autofit as af
import autogalaxy as ag

from autoarray import exc
from autogalaxy.imaging.model.joint.visualizer import (
    subplot_footprints,
    subplot_inversion_joint,
    subplot_joint_source,
)
from autogalaxy.imaging.model.joint.model_check import (
    DATASET_MODEL_TRANSFORM_NAMES,
)

from autolens.imaging.model.plotter import PlotterImaging
from autolens.imaging.plot import fit_imaging_plots

logger = logging.getLogger(__name__)


def _is_in_reference_frame(dataset_model) -> bool:
    """
    Whether a dataset's grid is the reference frame's (its `dataset_model` has the default grid transform).
    """
    if dataset_model is None:
        return True

    offset, angle, linear_map = [
        getattr(dataset_model, name, None) for name in DATASET_MODEL_TRANSFORM_NAMES
    ]

    return not any(offset or ()) and not angle and linear_map is None


class VisualizerImagingJoint(ag.VisualizerImagingJoint):
    @staticmethod
    def visualize_before_fit(
        analysis,
        paths: af.AbstractPaths,
        model: af.AbstractPriorModel,
    ):
        """
        Before the fit, output every dataset (`dataset_<i>/dataset.png`) and, if there are positions likelihoods, the
        reference dataset's data with the positions, which are defined in its frame.
        """
        ag.VisualizerImagingJoint.visualize_before_fit(
            analysis=analysis, paths=paths, model=model
        )

        positions_list = [
            positions_likelihood.positions
            for positions_likelihood in analysis.positions_likelihood_list or []
            if positions_likelihood is not None
        ]

        if positions_list:
            PlotterImaging(
                image_path=paths.image_path, title_prefix=analysis.title_prefix
            ).image_with_positions(
                image=analysis.dataset.data,
                positions=ag.Grid2DIrregular(positions_list),
            )

    @staticmethod
    def visualize(
        analysis,
        paths: af.DirectoryPaths,
        instance: af.ModelInstance,
        during_analysis: bool,
        quick_update: bool = False,
    ):
        """
        Output the figures of the maximum log likelihood joint fit (see the module docstring). A quick update
        outputs only every dataset's `fit.png`.

        All datasets share one lens model, so the critical curves and caustics are computed once, in the reference
        frame. The critical curves are drawn only on datasets whose grid is that frame (no offset or rotation).
        """
        fit = analysis.fit_for_visualization(instance=instance)

        image_path = Path(paths.image_path)

        output_format = PlotterImaging(
            image_path=image_path, title_prefix=analysis.title_prefix
        ).fmt

        try:
            ip_lines, ip_colors, sp_lines, sp_colors = (
                fit_imaging_plots._compute_critical_curves_from_fit(fit.reference_fit)
            )

            for index, single_fit in enumerate(fit.fit_list):
                in_reference_frame = _is_in_reference_frame(
                    fit.dataset_model_list[index]
                )

                fit_imaging_plots.subplot_fit(
                    fit=single_fit,
                    output_path=image_path / f"dataset_{index}",
                    output_format=output_format,
                    image_plane_lines=ip_lines if in_reference_frame else None,
                    image_plane_line_colors=ip_colors if in_reference_frame else None,
                    # Not `None`, for which the plot would compute the lines itself.
                    source_plane_lines=sp_lines or [],
                    source_plane_line_colors=sp_colors or [],
                    title_prefix=analysis.title_prefix,
                )
        except exc.InversionException:
            logger.info(ag.exc.invalid_linear_algebra_for_visualization_message())
            return

        if quick_update:
            return

        for index, positions_likelihood in enumerate(
            analysis.positions_likelihood_list or []
        ):
            if positions_likelihood is not None:
                positions_likelihood.output_positions_info(
                    output_path=paths.output_path,
                    tracer=fit.reference_fit.tracer,
                    overwrite_file=index == 0,
                )

        subplot_footprints(fit=fit, output_path=image_path, output_format=output_format)

        try:
            subplot_joint_source(
                fit=fit, output_path=image_path, output_format=output_format
            )
            subplot_inversion_joint(
                fit=fit, output_path=image_path, output_format=output_format
            )
        except exc.InversionException:
            logger.info(ag.exc.invalid_linear_algebra_for_visualization_message())
