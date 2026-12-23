"""
Visualization of a joint fit of a lens model to several imaging datasets (`AnalysisImagingJoint`).

The figures are those of PyAutoGalaxy's `VisualizerImagingJoint`, in the search's `image` folder:

- `dataset_<i>/fit.png`: the lens fit subplot of dataset `i`, with the joint solution.
- `fit_combined.png`: one row per dataset, so the data, model and residuals of every dataset can be compared, with the
  source of every band drawn once, at the right of the band's first row.
- `fit_stack.png`: the stack of every band's datasets, with their offsets and rotations undone and the same panels, to
  judge the overall fit.
- `footprints.png`: the outline of every dataset's mask, mapped into the reference frame, over the reference data.
- `source_colour.png`: for a fit of several bands, the source of every band and its ratio to the reference band's.
- `inversion_joint.png`: the joint reconstruction, its noise map, the reference dataset's regularization weights and
  the mesh.
"""

import logging
from pathlib import Path

import autofit as af
import autogalaxy as ag

from autoarray import exc
from autogalaxy.imaging.model.joint.visualizer import (
    subplot_fit_combined_joint,
    subplot_fit_stack_joint,
    subplot_footprints,
    subplot_inversion_joint,
    subplot_source_colour,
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


def _panels_from(fit) -> list:
    """
    The `(title, array)` of the panels of one dataset's row of `fit_combined.png`, before its normalized residuals. A
    fit without a separate lens and source plane has `None` for the panels it cannot fill.
    """

    def _image_from(name, index):
        try:
            return getattr(fit, name)[index]
        except (IndexError, AttributeError):
            return None

    return [
        ("Data", fit.data),
        ("Subtracted Image", _image_from("subtracted_images_of_planes_list", 1)),
        ("Lens Model Image", _image_from("model_images_of_planes_list", 0)),
        ("Source Model Image", _image_from("model_images_of_planes_list", -1)),
    ]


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

        def plot_source(fit, index, ax, title_prefix_func) -> bool:
            plane_index = len(fit.fit_list[index].tracer.planes) - 1

            fit_imaging_plots._plot_source_plane(
                fit.fit_list[index],
                ax,
                plane_index,
                title=title_prefix_func(f"Source Plane {plane_index}"),
                lines=sp_lines,
                line_colors=sp_colors,
            )

            return True

        subplot_footprints(
            fit=fit,
            output_path=image_path,
            output_format=output_format,
            band_list=analysis.band_list,
        )

        try:
            subplot_fit_combined_joint(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
                panels_from=_panels_from,
                plot_source=plot_source,
                band_list=analysis.band_list,
            )
            subplot_fit_stack_joint(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
                panels_from=_panels_from,
                plot_source=plot_source,
                band_list=analysis.band_list,
            )
            subplot_source_colour(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
            )
            subplot_inversion_joint(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                band_list=analysis.band_list,
            )
        except exc.InversionException:
            logger.info(ag.exc.invalid_linear_algebra_for_visualization_message())
