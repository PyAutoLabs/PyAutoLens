"""
`FitImagingJoint`: one fit of a lens model to several imaging datasets whose linear parameters are solved together.

It is PyAutoGalaxy's `FitImagingJoint` with a `Tracer` per dataset in place of galaxies. The mesh of every
pixelization is built from the reference dataset, ray-traced once to the source plane, relocated once against the
reference dataset's traced border and given to every dataset. Each dataset traces its own grid, relocates it against
its own border and maps it onto that mesh.
"""

import functools
from typing import List, Optional

import numpy as np

import autoarray as aa
import autogalaxy as ag

from autogalaxy.imaging.model.joint.model_check import (
    joint_solve_plan_via_key_list_list_from,
)

from autolens.imaging.fit_imaging import FitImaging
from autolens.imaging.model.joint.model_check import linear_obj_key_list_from
from autolens.lens.to_inversion import TracerToInversion
from autolens.lens.tracer import Tracer


class FitImagingJoint(ag.FitImagingJoint):
    def __init__(
        self,
        dataset_list: List[aa.Imaging],
        tracer_list: List[Tracer],
        dataset_model_list: Optional[List[Optional[aa.DatasetModel]]] = None,
        adapt_images_list: Optional[List[Optional[ag.AdaptImages]]] = None,
        solve_plan: Optional[aa.JointSolvePlan] = None,
        reference_index: int = 0,
        settings: aa.Settings = None,
        xp=np,
        preloads: Optional[aa.PreloadsImaging] = None,
        check_mask_footprint: bool = True,
        cross_regularization_list: Optional[List] = None,
    ):
        """
        Fits several imaging datasets with a lens model, solving the linear parameters (linear light profile
        intensities, the source reconstruction) of all datasets together.

        See PyAutoGalaxy's `FitImagingJoint` for the steps of the fit and its evidence, which counts the
        regularization and log determinant terms once. The `log_evidence` of a single dataset's fit in `fit_list`
        raises, because those terms belong to the joint fit.

        Parameters
        ----------
        dataset_list
            The imaging datasets which are fitted.
        tracer_list
            The tracer of every dataset. All must have the same mass and redshifts, because every dataset maps onto
            the mesh traced by the reference dataset's; `AnalysisImagingJoint` checks this of its model before the
            fit. Here only their planes and pixelizations are checked to match.
        dataset_model_list
            The `aa.DatasetModel` of every dataset (e.g. its grid offset to the reference frame).
        adapt_images_list
            The adapt images of every dataset. The reference dataset's give the image-plane mesh grid; each band's
            reference dataset's give its adaptive regularization.
        solve_plan
            Which linear objects of different datasets are the same, built from the model by
            `joint_solve_plan_from`. `None` puts every dataset in one band, keying linear objects by the index of
            their galaxy in the tracer.
        reference_index
            The index of the reference dataset, whose frame and mesh every dataset uses.
        settings
            Settings controlling how the inversions are fitted, for example which linear algebra formalism is used.
        xp
            The array module (`numpy`, or `jax.numpy` for JAX).
        preloads
            A source-plane mesh computed elsewhere, e.g. by another analysis leading a factor graph, used in place of
            the reference dataset's. If it has not been relocated it is relocated once, against the reference
            dataset's border.
        check_mask_footprint
            Whether to warn when a dataset's mask extends beyond the reference dataset's.
        cross_regularization_list
            The cross regularization (e.g. `al.reg.ColourDifference`) of every coupling of the `solve_plan`, which
            draws the sources of different bands towards the same colour.
        """
        self.tracer_list = list(tracer_list)

        if solve_plan is None and len(self.tracer_list) > 0:
            solve_plan = joint_solve_plan_via_key_list_list_from(
                key_list_list=[
                    linear_obj_key_list_from(
                        galaxies=list(tracer.galaxies),
                        galaxy_path_list=list(range(len(list(tracer.galaxies)))),
                        band=0,
                    )
                    for tracer in self.tracer_list
                ],
                band_list=[0] * len(self.tracer_list),
                reference_index=reference_index,
            )

        super().__init__(
            dataset_list=dataset_list,
            galaxies_list=[list(tracer.galaxies) for tracer in self.tracer_list],
            dataset_model_list=dataset_model_list,
            adapt_images_list=adapt_images_list,
            solve_plan=solve_plan,
            reference_index=reference_index,
            settings=settings,
            xp=xp,
            preloads=preloads,
            check_mask_footprint=check_mask_footprint,
            cross_regularization_list=cross_regularization_list,
        )

        self._check_planes()

    def _check_planes(self):
        """
        Raise if the tracers do not have the same planes with the same number of pixelizations in each, in which case
        the reference dataset's mesh, held plane by plane, would be given to the wrong plane of another dataset.
        """
        pixelizations_of_planes_list = [
            [len(plane.cls_list_from(cls=aa.Pixelization)) for plane in tracer.planes]
            for tracer in self.tracer_list
        ]

        reference = pixelizations_of_planes_list[self.reference_index]

        if not any(reference) and not any(map(any, pixelizations_of_planes_list)):
            return

        for index, pixelizations_of_planes in enumerate(pixelizations_of_planes_list):
            if pixelizations_of_planes != reference:
                raise aa.exc.InversionException(
                    f"The tracers of datasets {self.reference_index} and {index} of a FitImagingJoint have different "
                    f"planes: their numbers of pixelizations per plane are {reference} and "
                    f"{pixelizations_of_planes}. Every dataset uses the source-plane mesh of the reference dataset, "
                    f"so all tracers must have the same redshifts and pixelizations."
                )

    def _fit_imaging_from(
        self, index: int, preloads: Optional[aa.PreloadsImaging] = None
    ) -> FitImaging:
        return FitImaging(
            dataset=self.dataset_list[index],
            tracer=self.tracer_list[index],
            dataset_model=self.dataset_model_list[index],
            adapt_images=self.adapt_images_list[index],
            settings=self.settings,
            xp=self._xp,
            preloads=preloads,
        )

    @functools.cached_property
    def reference_preloads(self) -> Optional[aa.PreloadsImaging]:
        """
        The source-plane mesh every dataset maps onto, as `aa.PreloadsImaging`, or `None` if the tracers have no
        pixelization.

        The image-plane mesh grid of every pixelization of the reference dataset (from its `adapt_images`) is
        ray-traced to its plane and relocated once against the border of the reference dataset's traced grid, exactly
        as a single fit to that dataset does it. It is marked as relocated, so no dataset relocates it again.

        If `preloads` with a `source_plane_mesh_grid` were passed to the fit their mesh is used instead, relocated
        against the reference dataset's border if it was not relocated already.
        """
        preloads = self._preloads

        if preloads is not None and preloads.source_plane_mesh_grid is None:
            preloads = None

        if (
            isinstance(preloads, aa.PreloadsImaging)
            and preloads.source_plane_mesh_grid_relocated
        ):
            return preloads

        reference_fit = self._fit_imaging_from(
            index=self.reference_index, preloads=preloads
        )

        # Only grids are needed to build the mesh, so the reference fit's light profiles are not evaluated.
        tracer_to_inversion = TracerToInversion(
            dataset=aa.DatasetInterface(
                data=None, noise_map=None, grids=reference_fit.grids
            ),
            tracer=reference_fit.tracer,
            adapt_images=reference_fit.adapt_images,
            settings=self.settings,
            xp=self._xp,
            preloads=reference_fit._preloads_scoped,
        )

        if not tracer_to_inversion.has_mapper:
            return None

        return aa.PreloadsImaging(
            image_plane_mesh_grid=tracer_to_inversion.image_plane_mesh_grid_pg_list,
            source_plane_mesh_grid=tracer_to_inversion.relocated_mesh_grid_pg_list,
            source_plane_mesh_grid_relocated=True,
        )

    @functools.cached_property
    def _fit_list_and_inversion(self):
        """
        Every dataset's `FitImaging`, on the shared mesh, and the joint inversion of their inversions, whose view
        for each dataset is then given to its fit.
        """
        preloads = self.reference_preloads

        fit_list = [
            self._fit_imaging_from(index=index, preloads=preloads)
            for index in range(self.total_datasets)
        ]

        if self.solve_plan is None:
            return fit_list, None

        # The dataset's own inversion is built through `tracer_to_inversion`, not `fit.inversion`, so the fit's
        # cached `inversion` is the joint view set below, never the dataset's own solution.
        inversion_list = [fit.tracer_to_inversion.inversion for fit in fit_list]

        inversion = aa.JointInversion(
            inversion_list=inversion_list,
            plan=self.solve_plan,
            flux_scale_list=self.flux_scale_list,
            cross_regularization_list=self.cross_regularization_list,
            xp=self._xp,
        )

        for fit, view in zip(fit_list, inversion.inversion_view_list):
            fit._inversion = view

        return fit_list, inversion
