"""
How a ``Tracer`` and the code which reads one treat the line-of-sight fields among its members.

``mass_quantity_from`` evaluates the deflections, convergence or potential of the members of one plane, and
``tracer_mass_quantity_from`` those of a whole tracer. Both are the sum over the members unless one of them is a
line-of-sight field which couples to its plane (see ``autolens.lens.line_of_sight.fields``).

The other functions say what a tracer's line-of-sight fields allow. Code which needs the fields to be ordinary mass
profiles calls ``raise_unless_sum_of_profiles``.
"""

from typing import List, Optional, Tuple

import numpy as np

import autoarray as aa

from autolens import exc
from autolens.lens.line_of_sight.fields import AbstractLineOfSightField


def _members_from(obj) -> List:
    """The members of a tracer, the entries of a list of galaxies, or a single mass object as a list."""
    members = getattr(obj, "members", None)

    if members is not None:
        return members

    return list(obj) if isinstance(obj, (list, tuple)) else [obj]


def coupled_field_and_masses_from(
    members: List,
) -> Tuple[Optional[AbstractLineOfSightField], Optional[List]]:
    """
    Returns the line-of-sight field which changes the deflections of the other members, and those other members.

    Both are `None` if there is no such field, in which case the members' mass quantities are summed. An exception is
    raised if the members hold another line-of-sight field beside it.

    Parameters
    ----------
    members
        The galaxies and fields of a plane or of a whole tracer.
    """
    for field in members:
        if isinstance(field, AbstractLineOfSightField) and field.couples_to_plane:
            break
    else:
        return None, None

    masses = [
        member for member in members if not isinstance(member, AbstractLineOfSightField)
    ]

    if len(masses) != len(members) - 1:
        raise exc.LineOfSightException(
            "There is more than one line-of-sight field, and at least one of them changes the deflections of the "
            "other masses. Such a field describes the whole line of sight, so it must be the only one."
        )

    return field, masses


def check_planes(planes: List[List]):
    """
    Raise if a line-of-sight field which couples to its plane is used with more than a lens plane and a source plane.

    Parameters
    ----------
    planes
        The members of every plane, in ascending order of redshift.
    """
    for plane_index, members in enumerate(planes):
        field, _ = coupled_field_and_masses_from(members=members)

        if field is None:
            continue

        if len(planes) > 2 or plane_index > 0:
            raise exc.LineOfSightException(
                f"The {type(field).__name__} at redshift {field.redshift} is in plane {plane_index} of {len(planes)} "
                f"planes. It describes the sight lines between the observer, one lens plane and one source plane, so "
                f"there can be at most two planes and the field must be in the first. Give it the redshift of the "
                f"lens galaxies. If a redshift is traced by JAX, fix the redshifts: a traced redshift always has a "
                f"plane of its own."
            )


def mass_quantity_from(members: List, method: str, grid: aa.type.Grid2DLike, xp=np):
    """
    Returns a lensing quantity of all members of one plane together.

    Parameters
    ----------
    members
        The galaxies and fields of the plane.
    method
        The method which computes the quantity: `deflections_yx_2d_from`, `convergence_2d_from` or `potential_2d_from`.
    grid
        The 2D (y, x) coordinates where the quantity is evaluated.
    """
    field, masses = coupled_field_and_masses_from(members=members)

    if field is None:
        return sum(getattr(member, method)(grid=grid, xp=xp) for member in members)

    return getattr(field, f"plane_{method}")(grid=grid, xp=xp, masses=masses)


def tracer_mass_quantity_from(tracer, method: str, grid: aa.type.Grid2DLike, xp=np):
    """
    Returns a lensing quantity summed over all planes of a tracer, without ray-tracing between them.

    Parameters
    ----------
    tracer
        The tracer whose galaxies and fields are evaluated.
    method
        The method which computes the quantity: `deflections_yx_2d_from`, `convergence_2d_from` or `potential_2d_from`.
    grid
        The 2D (y, x) coordinates where the quantity is evaluated.
    """
    members = tracer.members

    if coupled_field_and_masses_from(members=members)[0] is None:
        return mass_quantity_from(members=members, method=method, grid=grid, xp=xp)

    # The field distorts the masses of its own plane only, so the planes are evaluated one by one.
    planes = tracer.planes
    check_planes(planes=planes)

    return sum(
        mass_quantity_from(members=plane, method=method, grid=grid, xp=xp)
        for plane in planes
    )


def has_potential(obj) -> bool:
    """
    Whether the deflections of a tracer are those of a potential, as far as its line-of-sight fields are concerned.

    Parameters
    ----------
    obj
        A tracer, a list of galaxies and fields, or a single mass object.
    """
    return all(
        member.has_potential
        for member in _members_from(obj)
        if isinstance(member, AbstractLineOfSightField)
    )


def is_sum_of_profiles(obj) -> bool:
    """
    Whether the mass of a tracer is fully described by the sum of the mass profiles of its members.

    This is `False` if a line-of-sight field couples to its plane or has a rotation.

    Parameters
    ----------
    obj
        A tracer, a list of galaxies and fields, or a single mass object.
    """
    return all(
        member.is_sum_of_profiles
        for member in _members_from(obj)
        if isinstance(member, AbstractLineOfSightField)
    )


def raise_unless_sum_of_profiles(obj, feature: str):
    """
    Raise if a feature which needs the mass to be a sum of mass profiles is used with a line-of-sight field which is not.

    Parameters
    ----------
    obj
        A tracer, a list of galaxies and fields, or a single mass object.
    feature
        The name of the feature, which starts the error message.
    """
    if not is_sum_of_profiles(obj):
        raise exc.LineOfSightException(
            f"{feature} not supported for a LineOfSightField, or for a LineOfSightMinimalField with a shear_od or "
            f"an omega_los. Their effect on lensing is not that of a sum of mass profiles. A LineOfSightMinimalField "
            f"with only a shear_los is supported, because it is the same as an ExternalShear."
        )


def image_plane_positions_from(obj, positions: np.ndarray) -> np.ndarray:
    """
    Returns the image-plane positions of points in the lens plane, such as the centres of its mass profiles.

    These are the input positions, unless a line-of-sight field changes where light crosses the lens plane.

    Parameters
    ----------
    obj
        A tracer, a list of galaxies and fields, or a single mass object.
    positions
        The (y,x) positions in the lens plane, as a raw array of shape [total_positions, 2].
    """
    field, _ = coupled_field_and_masses_from(members=_members_from(obj))

    if field is None:
        return positions

    return field.image_plane_positions_from(positions=positions)
