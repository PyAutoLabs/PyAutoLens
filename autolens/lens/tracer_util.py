"""
Utility functions supporting the ``Tracer`` ray-tracing calculations.

This module contains lower-level helpers that are called by ``Tracer`` but kept separate
to avoid cluttering the main class.  Key functions:

- ``fields_list_from`` — normalizes an optional single field or collection to a fresh list.
- ``plane_redshifts_from`` — derives the list of unique plane redshifts from a list of
  galaxies, collapsing multiple galaxies at the same redshift into a single plane.
- ``ordered_plane_redshifts_with_slicing_from`` — extends the above with optional
  redshift slicing for multi-plane calculations that include intermediate planes.
- ``positions_in_ordered_planes_from`` — distributes a set of image-plane positions
  across the ordered plane list so that multi-plane tracing can propagate them.
- ``galaxies_with_traced_subhalo_from`` — ray-traces a subhalo's image-plane centre to its own plane,
  without changing the model instance it came from.
"""
import copy
import numpy as np
from typing import List, Optional, Union

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autogalaxy.profiles.mass.abstract.cosmology import galaxies_in_cosmology_from
import autogalaxy.plot as aplt

from autolens import exc
from autolens.lens.line_of_sight import plane as line_of_sight_plane


def fields_list_from(fields) -> List[ag.MassField]:
    """Return a fresh list from no fields, a single MassField, or a field collection.

    Container and entry validation remain the responsibility of the caller.
    """
    if fields is None:
        return []
    if isinstance(fields, ag.MassField):
        return [fields]
    return list(fields)


def _redshift_is_traced(redshift) -> bool:
    """
    Return True if ``redshift`` is a JAX traced scalar that cannot be coerced to a
    Python float without raising under ``jax.jit``.

    Galaxy redshifts are normally Python ``float`` / ``int`` values, but when a
    ``af.UniformPrior`` is bound to a ``Galaxy.redshift`` field (e.g. for a free-
    parameter subhalo redshift; see PyAutoLens issue #498), the value passed in at
    likelihood-evaluation time becomes a traced scalar under ``jax.jit``. Most
    sort-and-compare helpers in this module need to fall back to a JAX-aware path
    in that case rather than calling ``sorted`` / ``float()`` / ``<=`` on the value.
    """
    if isinstance(redshift, (int, float)):
        return False
    if isinstance(redshift, np.ndarray) and redshift.shape == ():
        return False
    try:
        float(redshift)
    except Exception:
        return True
    return False


def _any_traced(galaxies: List[ag.Galaxy]) -> bool:
    return any(_redshift_is_traced(g.redshift) for g in galaxies)


def plane_redshifts_from(galaxies: List[ag.Galaxy]) -> List[float]:
    """
    Returns a list of plane redshifts from a list of galaxies, using the redshifts of the galaxies to determine the
    unique redshifts of the planes.

    Each plane redshift corresponds to a unique redshift in the list of galaxies, such that the returned list of
    redshifts contains no duplicate values. This means multiple galaxies at the same redshift are assigned to the
    same plane.

    For example, if the input is three galaxies, two at redshift 1.0 and one at redshift 2.0, the returned list of
    redshifts would be [1.0, 2.0].

    When one or more galaxies have a JAX-traced redshift (e.g. a free-parameter
    subhalo redshift under ``jax.jit``), the function cannot Python-sort or
    ``float()``-coerce the values. It instead walks the input list in order,
    deduplicating *concrete* redshifts only and treating each traced redshift as a
    unique plane at its input position. The caller must pass galaxies in
    ascending-redshift order in this case (which ``af.Collection(galaxies=...)``
    naturally does when the user declares them as ``lens, subhalo, source``).

    Parameters
    ----------
    galaxies
        The list of galaxies used to determine the unique redshifts of the planes.

    Returns
    -------
    The list of unique redshifts of the planes.
    """

    if not _any_traced(galaxies):
        galaxies_ascending_redshift = sorted(galaxies, key=lambda galaxy: galaxy.redshift)

        # Coerce to float to avoid issues with other float types not being hashable.
        plane_redshifts = [float(galaxy.redshift) for galaxy in galaxies_ascending_redshift]

        return list(dict.fromkeys(plane_redshifts))

    plane_redshifts: List = []
    seen_concrete: set = set()
    for galaxy in galaxies:
        z = galaxy.redshift
        if _redshift_is_traced(z):
            plane_redshifts.append(z)
        else:
            zf = float(z)
            if zf not in seen_concrete:
                seen_concrete.add(zf)
                plane_redshifts.append(zf)

    return plane_redshifts


def planes_from(
    galaxies: List[ag.Galaxy], plane_redshifts: Optional[List[float]] = None
) -> List[ag.Galaxies]:
    """
    Returns a list of list of galaxies grouped into their planes, where planes contained all galaxies at the same
    unique redshift.

    Each plane redshift corresponds to a unique redshift in the list of galaxies, such that the returned list of
    redshifts contains no duplicate values. This means multiple galaxies at the same redshift are assigned to the
    same plane.

    If the plane redshifts are not input, the redshifts of the galaxies are used to determine the unique redshifts of
    the planes.

    For example, if the input is three galaxies, two at redshift 1.0 and one at redshift 2.0, the returned list of
    list of galaxies would be [[g1, g2], g3]].

    When any galaxy has a JAX-traced redshift, planes are built by walking the
    input galaxies in order and grouping by *concrete* redshift equality only;
    each traced-redshift galaxy gets its own dedicated plane in input position.
    See ``plane_redshifts_from`` for the matching rule and assumption on input
    ordering.

    Parameters
    ----------
    galaxies
        The list of galaxies used to determine the unique redshifts of the planes.
    plane_redshifts
        The redshifts of the planes, which are used to group the galaxies into their respective planes. If not input,
        the redshifts of the galaxies are used to determine the unique redshifts of the planes.

    Returns
    -------
    The list of list of galaxies grouped into their planes.
    """

    if not _any_traced(galaxies):
        galaxies_ascending_redshift = sorted(galaxies, key=lambda galaxy: galaxy.redshift)

        if plane_redshifts is None:
            plane_redshifts = plane_redshifts_from(galaxies=galaxies_ascending_redshift)

        planes = [[] for i in range(len(plane_redshifts))]

        for galaxy in galaxies_ascending_redshift:
            index = (np.abs(np.asarray(plane_redshifts) - galaxy.redshift)).argmin()
            planes[index].append(galaxy)

        return line_of_sight_plane.planes_from(planes)

    plane_groups: List = []  # list of (key, [galaxies])
    for galaxy in galaxies:
        z = galaxy.redshift
        if _redshift_is_traced(z):
            plane_groups.append((z, [galaxy]))
        else:
            zf = float(z)
            for i, (key, _) in enumerate(plane_groups):
                if not _redshift_is_traced(key) and float(key) == zf:
                    plane_groups[i][1].append(galaxy)
                    break
            else:
                plane_groups.append((zf, [galaxy]))

    return line_of_sight_plane.planes_from([group for _, group in plane_groups])


def traced_grid_2d_list_from(
    planes: List[List[ag.Galaxy]],
    grid: aa.type.Grid2DLike,
    cosmology: ag.cosmo.LensingCosmology = None,
    plane_index_limit: Optional[int] = None,
    xp=np,
):
    """
    Returns a ray-traced grid of 2D Cartesian (y,x) coordinates which accounts for multi-plane ray-tracing.

    This uses the redshifts and mass profiles of the galaxies contained within the tracer to perform the multi-plane
    ray-tracing calculation.

    This function returns a list of 2D (y,x) grids, corresponding to each redshift in the input list of planes. The
    plane redshifts are determined from the redshifts of the galaxies in each plane, whereby there is a unique plane
    at each redshift containing all galaxies at the same redshift.

    For example, if the `planes` list contains three lists of galaxies with `redshift`'s z0.5, z=1.0 and z=2.0, the
    returned list of traced grids will contain three entries corresponding to the input grid after ray-tracing to
    redshifts 0.5, 1.0 and 2.0.

    An input cosmology object can change the cosmological model, which is used to compute the scaling
    factors between planes (which are derived from their redshifts and angular diameter distances). It is these
    scaling factors that account for multi-plane ray tracing effects.

    The calculation can be terminated early by inputting a `plane_index_limit`. All planes whose integer indexes are
    above this value are omitted from the calculation and not included in the returned list of grids (the size of
    this list is reduced accordingly).

    For example, if `planes` has 3 lists of galaxies, but `plane_index_limit=1`, the third plane (corresponding to
    index 2) will not be calculated. The `plane_index_limit` is used to avoid uncessary ray tracing calculations
    of higher redshift planes whose galaxies do not have mass profile (and only have light profiles).

    Parameters
    ----------
    galaxies
        The galaxies whose mass profiles are used to perform multi-plane ray-tracing, where the list of galaxies
        has an index for each plane, correspond to each unique redshift in the multi-plane system.
    grid
        The 2D (y, x) coordinates on which multi-plane ray-tracing calculations are performed.
    cosmology
        The cosmology used for ray-tracing from which angular diameter distances between planes are computed.
    plane_index_limit
        The integer index of the last plane which is used to perform ray-tracing, all planes with an index above
        this value are omitted.

    Returns
    -------
    traced_grid_list
        A list of 2D (y,x) grids each of which are the input grid ray-traced to a redshift of the input list of planes.
    """
    cosmology = cosmology or ag.cosmo.default_cosmology()

    planes = [
        galaxies_in_cosmology_from(galaxies=galaxies, cosmology=cosmology)
        for galaxies in planes
    ]

    traced_grid_list = []
    traced_deflection_list = []

    redshift_list = [galaxies[0].redshift for galaxies in planes]

    for plane_index, galaxies in enumerate(planes):

        scaled_grid = xp.asarray(grid.array)

        if plane_index > 0:

            for previous_plane_index in range(plane_index):
                scaling_factor = cosmology.scaling_factor_between_redshifts_from(
                    redshift_0=redshift_list[previous_plane_index],
                    redshift_1=galaxies[0].redshift,
                    redshift_final=redshift_list[-1],
                    xp=xp,
                )

                scaled_deflections = (
                    scaling_factor * traced_deflection_list[previous_plane_index].array
                )

                scaled_grid = scaled_grid - scaled_deflections

        scaled_grid = aa.Grid2DIrregular(
            values=scaled_grid, xp=xp
        )

        traced_grid_list.append(scaled_grid)

        if plane_index_limit is not None:
            if plane_index == plane_index_limit:
                return traced_grid_list

        deflections_yx_2d = galaxies.deflections_yx_2d_from(grid=scaled_grid, xp=xp)

        traced_deflection_list.append(deflections_yx_2d)

    return traced_grid_list


def grid_2d_at_redshift_from(
    redshift: float,
    galaxies: List[ag.Galaxy],
    grid: aa.type.Grid2DLike,
    cosmology: ag.cosmo.LensingCosmology = None,
    xp=np,
) -> aa.type.Grid2DLike:
    """
    Returns a ray-traced grid of 2D Cartesian (y,x) coordinates, which accounts for multi-plane ray-tracing, at a
    specified input redshift which may be different to the redshifts of all planes.

    Given a list of galaxies whose redshifts define a multi-plane lensing system and an input grid of (y,x) arc-second
    coordinates (e.g. an image-plane grid), ray-trace the grid to an input redshift in of the multi-plane system.

    This is performed using multi-plane ray-tracing and a list of galaxies which are converted into a list of planes
    at a set of redshift. The galaxy mass profiles are used to compute deflection angles. Any redshift can be input
    even if a plane does not exist there, including redshifts before the first plane of the lens system.

    An input cosmology object can change the cosmological model, which is used to compute the scaling
    factors between planes (which are derived from their redshifts and angular diameter distances). It is these
    scaling factors that account for multi-plane ray tracing effects.

    There are two ways the calculation may be performed:

    1) If the input redshift is the same as the redshift of a plane in the multi-plane system, the grid is ray-traced
    to that plane and the traced grid returned.

    2) If the input redshift is not the same as the redshift of a plane in the multi-plane system, a plane is inserted
    at this redshift and the grid is ray-traced to this plane.

    For example, the input list `galaxies` may contained three `ag.Galaxy` objects at redshifts z=0.5, z=1.0 and z=2.0.
    We can input an image-plane grid and request that its coordinates are ray-traced to a plane at z=1.75 in this
    multi-plane system. This will insert a plane at z=1.75 and use the galaxy's at z=0.5 and z=1.0 to compute
    deflection angles, alongside accounting for multi-plane lensing effects via the angular diameter distances
    between the different galaxy redshifts.

    Parameters
    ----------
    redshift
        The redshift the input (image-plane) grid is traced too.
    galaxies
        A list of galaxies which make up a multi-plane strong lens ray-tracing system.
    grid
        The 2D (y, x) coordinates which is ray-traced to the input redshift.
    cosmology
        The cosmology used for ray-tracing from which angular diameter distances between planes are computed.
    """
    cosmology = cosmology or ag.cosmo.default_cosmology()

    if _redshift_is_traced(redshift) or _any_traced(galaxies):
        # JAX path: the requested redshift always matches the redshift of one of
        # the input galaxies (this is how AnalysisLens.tracer_via_instance_from
        # invokes the function — it passes ``redshift=instance.galaxies.subhalo.
        # redshift`` and the subhalo galaxy is in ``galaxies`` too). So we just
        # need to identify which plane that galaxy lives in (via Python identity,
        # not value comparison) and return the traced grid at that plane.
        planes = planes_from(galaxies=galaxies)

        plane_index_match = None
        for plane_index, plane_galaxies in enumerate(planes):
            for plane_galaxy in plane_galaxies:
                if plane_galaxy.redshift is redshift:
                    plane_index_match = plane_index
                    break
            if plane_index_match is not None:
                break

        if plane_index_match is None:
            raise exc.RayTracingException(
                "grid_2d_at_redshift_from was called under JAX with a traced "
                "redshift that does not match any galaxy in the input list by "
                "Python identity. The current implementation only supports the "
                "case where the requested redshift is the same object as one of "
                "the galaxy redshifts (e.g. instance.galaxies.subhalo.redshift). "
                "Insertion at an arbitrary traced redshift is not yet supported."
            )

        traced_grid_list = traced_grid_2d_list_from(
            planes=planes, grid=grid, cosmology=cosmology, xp=xp
        )

        return traced_grid_list[plane_index_match]

    # A massless galaxy at the redshift gives it a plane, if it does not have one already.
    planes = planes_from(galaxies=[*galaxies, ag.Galaxy(redshift=redshift)])

    plane_index = [plane.redshift for plane in planes].index(redshift)

    if plane_index == 0:
        return grid.copy()

    return traced_grid_2d_list_from(
        planes=planes,
        grid=grid,
        cosmology=cosmology,
        plane_index_limit=plane_index,
        xp=xp,
    )[plane_index]


def galaxies_with_traced_subhalo_from(
    galaxies: Union[af.ModelInstance, List[ag.Galaxy]],
    subhalo: ag.Galaxy,
    cosmology: ag.cosmo.LensingCosmology = None,
    xp=np,
) -> List[ag.Galaxy]:
    """
    Returns the galaxies as a list, with the subhalo's centre ray-traced from the image-plane to the subhalo's plane.

    The centre of a subhalo is a model parameter in the image-plane, whereas a `Tracer` expects the centre of a mass
    profile in the plane of its galaxy. For a subhalo behind the lens these differ, so the centre is ray-traced to the
    subhalo's redshift. For one at or in front of the lens the centre is unchanged.

    The traced centre is put on a copy of the subhalo and the input galaxies are not changed. One model instance is
    used to make many tracers (e.g. by the positions likelihood and then the fit), and each must trace the image-plane
    centre of the model, not a centre which has already been traced.

    Parameters
    ----------
    galaxies
        The galaxies of the lens model, including the subhalo.
    subhalo
        The subhalo galaxy, which must be one of the `galaxies` and whose centre is in the image-plane.
    cosmology
        The cosmology used for ray-tracing from which angular diameter distances between planes are computed.
    """
    centre = grid_2d_at_redshift_from(
        galaxies=galaxies,
        redshift=subhalo.redshift,
        grid=aa.Grid2DIrregular(values=[subhalo.mass.centre], xp=xp),
        cosmology=cosmology,
        xp=xp,
    )

    subhalo_traced = copy.copy(subhalo)
    subhalo_traced.mass = copy.copy(subhalo.mass)
    subhalo_traced.mass.centre = tuple(centre.in_list[0])

    return [subhalo_traced if galaxy is subhalo else galaxy for galaxy in galaxies]


def time_delays_from(
    galaxies: List[ag.Galaxy],
    grid: aa.type.Grid2DLike,
    xp=np,
    cosmology: ag.cosmo.LensingCosmology = None,
    plane_j: int = -1,
) -> aa.type.Grid2DLike:
    r"""
    Returns the gravitational lensing time delay in days for a grid of 2D (y, x) image-plane coordinates.

    This is the arrival time of the light which crosses the image-plane at each coordinate, minus the arrival time of
    light which would travel from the same point of the source on a straight line without any lensing. It is the sum of
    a geometric term, as the lensed path is longer, and a gravitational (Shapiro) term.

    Only the difference between two images of the same source can be observed.

    **Two planes**

    The time delay is computed from the Fermat potential :math:`\phi`:

    .. math::
        \Delta t(\boldsymbol{\theta}) = \frac{D_{\Delta t}}{c} \, \phi(\boldsymbol{\theta})

    where the time-delay distance is given by:

    .. math::
        D_{\Delta t} = (1 + z_l) \frac{D_d D_s}{D_{ds}}

    with :math:`D_d, D_s, D_{ds}` the angular diameter distances to the lens, to the source, and from lens to source.

    **More than two planes**

    Every plane which the light crosses adds its own two terms (Schneider, Ehlers & Falco 1992; Petters et al. 2001;
    McCully et al. 2014, arXiv:1401.0197). For a source in the plane :math:`j`:

    .. math::
        \Delta t_j(\boldsymbol{\theta}) = \sum_{i<j} \left[
        \frac{\tau_{i,i+1}}{2} |\boldsymbol{x}_{i+1} - \boldsymbol{x}_i|^2
        - \tau_{i,s} \, \psi_i(\boldsymbol{x}_i) \right]
        \qquad
        \tau_{ik} = \frac{1 + z_i}{c} \frac{D_i D_k}{D_{ik}}

    where:

    - :math:`\boldsymbol{x}_i` is the coordinate where the light crosses the plane :math:`i`, which is
      :math:`\boldsymbol{\theta}` for the first plane.
    - :math:`\psi_i` is the potential of the plane :math:`i`. Like all deflection angles of a multi-plane system, it is
      defined for a source in the last plane :math:`s`. Its factor is :math:`\tau_{i,s}` whichever plane the source is
      in, because this equals :math:`\tau_{ij}` times the factor which scales the potential to the plane :math:`j`.

    For any number of planes, the mass in the plane of the source and behind it does not contribute.

    Parameters
    ----------
    galaxies
        List of galaxies whose mass profiles define the lens and source planes. Must contain at least two redshifts.
    grid
        The 2D (y, x) image-plane coordinates where the time delay is computed.
    cosmology
        The cosmological model used to calculate angular diameter distances. Defaults to that of `default_cosmology`.
    plane_j
        The index of the plane of the source whose light is delayed, which is the last plane by default.

    Returns
    -------
    The time delay at each (y, x) coordinate in the input grid, in units of days.
    """
    cosmology = cosmology or ag.cosmo.default_cosmology()

    galaxies = galaxies_in_cosmology_from(galaxies=galaxies, cosmology=cosmology)

    plane_redshifts = plane_redshifts_from(galaxies=galaxies)
    total_planes = len(plane_redshifts)

    if total_planes < 2:
        raise exc.RayTracingException(
            "The time delay calculation requires at least two planes, but the input galaxies have "
            f"{total_planes} planes with redshifts {plane_redshifts}."
        )

    if not -total_planes <= plane_j < total_planes:
        raise exc.RayTracingException(
            f"The time delay of a source in the plane with index {plane_j} was requested, but the input galaxies have "
            f"{total_planes} planes with redshifts {plane_redshifts}."
        )

    plane_j = plane_j % total_planes

    # -----------------
    # Constants (SI)
    # -----------------
    kpc_in_m = xp.asarray(3.085677581491367e19)  # kpc in meters
    arcsec_to_rad = xp.pi / 648000.0  # arcsec -> rad (pi / (180*3600))
    seconds_per_day = xp.asarray(86400.0)
    c = xp.asarray(299792458.0)  # m/s

    # This factor converts Fermat potential in arcsec^2 into days once multiplied by D_dt/c
    factor = (arcsec_to_rad * arcsec_to_rad) / seconds_per_day

    def time_delay_distance_in_m_from(z_l, z_s):
        # -----------------
        # Angular diameter distances (kpc)
        # -----------------
        Dd_kpc = cosmology.angular_diameter_distance_to_earth_in_kpc_from(z_l, xp=xp)
        Ds_kpc = cosmology.angular_diameter_distance_to_earth_in_kpc_from(z_s, xp=xp)
        Dds_kpc = cosmology.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=z_l, redshift_1=z_s, xp=xp
        )

        # Time-delay distance in meters: (1+z_l) * Dd * Ds / Dds
        return (1.0 + z_l) * (Dd_kpc * Ds_kpc / Dds_kpc) * kpc_in_m

    planes = planes_from(galaxies=galaxies)

    if total_planes == 2 and plane_j == 1:
        D_dt_m = time_delay_distance_in_m_from(
            z_l=plane_redshifts[0], z_s=plane_redshifts[1]
        )

        # Fermat potential (should be in arcsec^2 for this formula). Light from the source plane is only deflected by
        # the first plane. Its mass profiles are summed, which a line-of-sight field does not support and raises for: the
        # potential of a `LineOfSightPlane`, which includes the field, does not give the delays.

        lens_plane = ag.Galaxies(galaxies=list(planes[0]))

        fermat_potential = ag.LensCalc.from_mass_obj(lens_plane).fermat_potential_from(
            grid=grid, xp=xp
        )

        # Final time delay in days
        return (D_dt_m / c) * fermat_potential * factor

    traced_grid_list = traced_grid_2d_list_from(
        planes=planes,
        grid=grid,
        cosmology=cosmology,
        plane_index_limit=plane_j,
        xp=xp,
    )

    time_delays = xp.zeros(grid.shape[0])

    for i in range(plane_j):
        # The input grid is used for the first plane, so that its potential is over sampled as it is for two planes.
        potential = planes[i].potential_2d_from(
            grid=grid if i == 0 else traced_grid_list[i], xp=xp
        )
        geometry_term = 0.5 * xp.sum(
            (traced_grid_list[i + 1].array - traced_grid_list[i].array) ** 2, axis=1
        )

        D_geometry_m = time_delay_distance_in_m_from(
            z_l=plane_redshifts[i], z_s=plane_redshifts[i + 1]
        )
        D_potential_m = time_delay_distance_in_m_from(
            z_l=plane_redshifts[i], z_s=plane_redshifts[-1]
        )

        time_delays = time_delays + (factor / c) * (
            D_geometry_m * geometry_term - D_potential_m * potential.array
        )

    if isinstance(grid, aa.Grid2DIrregular):
        return aa.ArrayIrregular(values=time_delays)
    return aa.Array2D(values=time_delays, mask=grid.mask)


def ordered_plane_redshifts_with_slicing_from(
    lens_redshifts, planes_between_lenses, source_plane_redshift
):
    """
    Given a set of lens plane redshifts, the source-plane redshift and the number of planes between each, setup the \
    plane redshifts using these values. A lens redshift corresponds to the 'main' lens galaxy(s),
    whereas the slices collect line-of-sight halos over a range of redshifts.

    The source-plane redshift is removed from the ordered plane redshifts that are returned, so that galaxies are not \
    planed at the source-plane redshift.

    For example, if the main plane redshifts are [1.0, 2.0], and the bin sizes are [1,3], the following redshift
    slices for planes will be used::

        z=0.5
        z=1.0
        z=1.25
        z=1.5
        z=1.75
        z=2.0

    Parameters
    ----------
    lens_redshifts : [float]
        The redshifts of the main-planes (e.g. the lens galaxy), which determine where redshift intervals are placed.
    planes_between_lenses : [int]
        The number of slices between each main plane. The first entry in this list determines the number of slices \
        between Earth (redshift 0.0) and main plane 0, the next between main planes 0 and 1, etc.
    source_plane_redshift
        The redshift of the source-plane, which is input explicitly to ensure galaxies are not placed in the \
        source-plane.
    """

    # Check that the number of slices between lens planes is equal to the number of intervals between the lens planes.
    if len(lens_redshifts) != len(planes_between_lenses) - 1:
        raise exc.PlaneException(
            "The number of lens_plane_redshifts input is not equal to the number of "
            "slices_between_lens_planes+1."
        )

    plane_redshifts = []

    # Add redshift 0.0 and the source plane redshifit to the lens plane redshifts, so that calculation below can use
    # them when dividing slices. These will be removed by the return function at the end from the plane redshifts.

    lens_redshifts.insert(0, 0.0)
    lens_redshifts.append(source_plane_redshift)

    for lens_plane_index in range(1, len(lens_redshifts)):
        previous_plane_redshift = lens_redshifts[lens_plane_index - 1]
        plane_redshift = lens_redshifts[lens_plane_index]
        slice_total = planes_between_lenses[lens_plane_index - 1]
        plane_redshifts += list(
            np.linspace(previous_plane_redshift, plane_redshift, slice_total + 2)
        )[1:]

    return plane_redshifts[0:-1]



