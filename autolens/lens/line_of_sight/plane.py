"""
The lens plane of a tracer whose line-of-sight field changes where light crosses it.

``planes_from`` is the one place where the rest of PyAutoLens meets the line-of-sight fields: every plane of a tracer is
built by it, and it checks all rules on where a field may be used.
"""

from typing import List

import autoarray as aa
import autogalaxy as ag
import numpy as np

from autolens import exc
from autolens.lens.line_of_sight.fields import AbstractLineOfSightField


def _values(obj):
    """The raw array held by a data structure, or the input itself if it is one already."""
    return obj.array if hasattr(obj, "array") else obj


class LineOfSightPlane(ag.Galaxies):
    def __init__(self, galaxies: List, field: AbstractLineOfSightField):
        r"""
        The members of a lens plane, one of which is a line-of-sight field which distorts the others.

        The deflections of the plane are not the sum of those of its members. With :math:`\alpha` the summed deflections
        of the other members and :math:`A_1, A_2, A_3` the matrices of the field's ``plane_matrices_from``, they are

        .. math::

            \theta - A_2\,\theta + A_3\,\alpha(A_1\,\theta)

        The light of the plane is evaluated at the observed positions, as in any `ag.Galaxies`.

        Parameters
        ----------
        galaxies
            All members of the plane, including the field.
        field
            The member which distorts the others.
        """
        super().__init__(galaxies)

        self.field = field

    def _sum_of_masses_from(self, method: str, grid, shape, xp=np):
        """A quantity summed over the other members, at the positions A_1 theta where light crosses the plane."""
        matrix_in = self.field.plane_matrices_from(xp=xp)[0]
        grid = aa.Grid2DIrregular(values=_values(grid) @ matrix_in.T, xp=xp)

        return sum(
            (
                _values(getattr(mass, method)(grid=grid, xp=xp))
                for mass in self
                if mass is not self.field
            ),
            xp.zeros(shape),
        )

    @aa.decorators.to_vector_yx
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Returns the 2D deflection angles of the plane."""
        _, matrix_uniform, matrix_out = self.field.plane_matrices_from(xp=xp)

        alpha = self._sum_of_masses_from(
            "deflections_yx_2d_from", grid=grid, shape=(grid.shape[0], 2), xp=xp
        )

        return _values(grid) @ (xp.eye(2) - matrix_uniform).T + alpha @ matrix_out.T

    @aa.over_sample
    @aa.decorators.to_array
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Returns the 2D convergence of the plane, half the divergence of its deflections."""
        return ag.LensCalc.from_mass_obj(self).convergence_2d_via_hessian_from(
            grid=grid if xp is np else _values(grid), xp=xp
        )

    @aa.over_sample
    @aa.decorators.to_array
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D potential of the plane, or NaNs if its deflections are not the gradient of one.
        """
        if not self.field.has_potential:
            return xp.full(grid.shape[0], xp.nan)

        theta = _values(grid)
        matrix_uniform = self.field.plane_matrices_from(xp=xp)[1]

        return 0.5 * xp.sum(
            theta * (theta @ (xp.eye(2) - matrix_uniform).T), axis=1
        ) + self._sum_of_masses_from(
            "potential_2d_from", grid=grid, shape=grid.shape[0], xp=xp
        )


def planes_from(members_of_planes: List[List]) -> List[ag.Galaxies]:
    """
    Returns the planes of a tracer, the first of which is a `LineOfSightPlane` if it has a field which distorts it.

    Such a field must be the only line-of-sight field and must be in the first of at most two planes. An exception is
    raised otherwise, which stops a model-fit.

    Parameters
    ----------
    members_of_planes
        The galaxies and fields of every plane, in ascending order of redshift.
    """
    planes = [ag.Galaxies(galaxies=members) for members in members_of_planes]

    fields = [
        (index, member)
        for index, members in enumerate(planes)
        for member in members
        if isinstance(member, AbstractLineOfSightField)
    ]

    if all(field.is_sum_of_profiles for _, field in fields):
        return planes

    plane_index, field = fields[0]

    if len(planes) > 2 or len(fields) > 1 or plane_index > 0:
        raise exc.LineOfSightException(
            f"{[field for _, field in fields]} cannot be used in this tracer, which has {len(planes)} planes. There "
            f"must be only one line-of-sight field, with the redshift of the lens, in a tracer with one lens plane and "
            f"at most one source plane. Tracing a grid to a redshift without a plane adds one, so it is not supported. "
            f"A redshift which is a free parameter can also add a plane, so fix the redshifts."
        )

    planes[0] = LineOfSightPlane(galaxies=planes[0], field=field)

    return planes
