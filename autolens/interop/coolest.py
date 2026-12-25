"""
Import / export of lens models to COOLEST JSON template files
(https://github.com/aymgal/COOLEST).

This module writes and reads the analytic profile parameters of a lens model
— galaxies with light and mass profiles — as a COOLEST template, so PyAutoLens
results can be exchanged with other lens modeling codes (lenstronomy,
herculens, ...). Deflection / convergence maps and other derived data products
are not exported; use the profile objects returned by ``from_coolest`` to
compute them in either code.

Pixel grid exports
------------------

Two components have no analytic COOLEST profile but are exported as pixel
grids when ``to_coolest`` is given the ``fit`` they came from:

- A ``Basis`` light profile (e.g. an MGE of Gaussians) is evaluated on the
  observation pixel grid and written as a COOLEST ``PixelatedRegularGrid``.
- A pixelized source (any mesh: Delaunay, Voronoi, rectangular) is written as a
  COOLEST ``IrregularGrid``: the source-plane mesh centres and the fit's
  reconstructed values.

Each grid is a FITS file written beside the JSON template, which names it by
its file name alone (COOLEST requires a path relative to the template), so
COOLEST's ``check_external_files`` finds it. The grid exports are one-way:
PyAutoLens has no light profile defined by an image or a reconstruction, so
``from_coolest`` skips grid profiles with a warning and imports the rest of
the model.

The parameter-level conversions (ellipticity, position angle, intermediate-axis
radii, Einstein radius rescaling) live in ``autogalaxy.interop.coolest`` — see
that package's docstrings for the exact conventions and derivations.

Einstein radius definition
--------------------------

The ``theta_E`` written for SIE / PEMD profiles is the profile *parameter* in
the COOLEST convention: the Einstein radius of the equivalent circular profile
defined via the intermediate axis r = sqrt(a b) of the elliptical isodensity
contours. It is a property of the individual mass profile and does **not**
include external shear or other profiles. This differs from curve-based
definitions such as the Euclid DR1 catalogue's Einstein radius (the effective
radius of the area enclosed by the tangential critical curve, which responds
to shear); convert between the two through the ray-tracing API, not by
rescaling parameters.

NFW profiles require a physical density normalization (``rho_c``), so their
conversion uses the critical surface mass density between the galaxy's
redshift and the highest galaxy redshift in the model, computed from the
model's cosmology in units of solar masses per arcsec**2 (``rho_c`` is then
solar masses per arcsec**3).

The ``coolest`` package (``pip install autolens[coolest]``) is required only
by this module and is imported lazily.
"""

import os
import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

import autoarray as aa
import autogalaxy as ag

from autogalaxy.galaxy.galaxy import Galaxy
from autogalaxy.interop.coolest.light import coolest_dict_from_light
from autogalaxy.interop.coolest.light import light_profile_from
from autogalaxy.interop.coolest.mass import coolest_dict_from_mass
from autogalaxy.interop.coolest.mass import mass_profile_from
from autogalaxy.profiles.light.abstract import LightProfile
from autogalaxy.profiles.light.linear import LightProfileLinear
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.dark.nfw import NFW
from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear
from autogalaxy.profiles.mass.sheets.mass_sheet import MassSheet

from autolens.lens.tracer import Tracer


def _coolest_modules():
    try:
        from coolest.template.classes.fits_file import FitsFile
        from coolest.template.classes.parameter import PointEstimate
        from coolest.template import lazy
        from coolest.template.standard import COOLEST
        from coolest.template.json import JSONSerializer
    except ImportError as e:
        raise ImportError(
            "The COOLEST interop module requires the `coolest` package, which "
            "is an optional dependency of PyAutoLens. Install it via "
            "`pip install autolens[coolest]` or `pip install coolest`."
        ) from e
    return PointEstimate, lazy, COOLEST, JSONSerializer, FitsFile


def _path_no_ext(file_path: str) -> str:
    # The coolest JSONSerializer rejects relative paths.
    file_path = os.path.abspath(file_path)
    if file_path.endswith(".json"):
        return file_path[: -len(".json")]
    return file_path


def _sigma_crit_from(cosmology, redshift_0: float, redshift_1: float) -> float:
    """
    The critical surface mass density between two redshifts in units of solar
    masses per arcsec**2 (the unit system the NFW converter documents).
    """
    sigma_crit_kpc2 = (
        cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
            redshift_0=redshift_0, redshift_1=redshift_1
        )
    )
    kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_0)
    return float(sigma_crit_kpc2 * kpc_per_arcsec**2)


def _profile_name_from(profile) -> str:
    """
    The name a profile is recorded under in the template's
    ``meta.skipped_profiles`` list.

    A ``Basis`` (e.g. an MGE) is a single profile holding many inner profiles,
    so it is named ``Basis(<inner profile> x N)`` to make clear how many
    components were omitted.
    """
    name = type(profile).__name__

    profile_list = getattr(profile, "profile_list", None)

    if profile_list is None:
        return name

    inner = [type(inner_profile).__name__ for inner_profile in profile_list]
    unique = sorted(set(inner))

    if len(unique) == 1:
        return f"{name}({unique[0]} x {len(inner)})"
    return f"{name}({len(inner)} profiles)"


def _record_skipped(metadata: Dict, galaxy_name: str, profile_name: str):
    metadata.setdefault("skipped_profiles", []).append(
        {"galaxy": galaxy_name, "profile": profile_name}
    )


def _observation_from(lazy, shape_native, pixel_size: float):
    """
    The COOLEST ``Observation`` block, whose pixel grid gives the template the
    field of view and pixel count that COOLEST's plotting API requires.

    A template written without it has a ``PixelatedRegularGrid`` of zeros,
    which COOLEST's plotting cannot use, so a warning is raised.
    """
    if shape_native is None:
        warnings.warn(
            "The COOLEST template is being written with no observation pixel "
            "grid, so its `observation.pixels` field of view and pixel counts "
            "are all 0 and COOLEST's plotting API cannot render it. Pass "
            "`shape_native=(y_pixels, x_pixels)` (with `pixel_size`) or "
            "`dataset=` the imaging the model was fitted to.",
            UserWarning,
        )
        return lazy.Observation()

    pixels_y, pixels_x = int(shape_native[0]), int(shape_native[1])
    pixel_size = float(pixel_size)

    grid = lazy.PixelatedRegularGrid(
        field_of_view_x=(
            -pixels_x * pixel_size / 2.0,
            pixels_x * pixel_size / 2.0,
        ),
        field_of_view_y=(
            -pixels_y * pixel_size / 2.0,
            pixels_y * pixel_size / 2.0,
        ),
        num_pix_x=pixels_x,
        num_pix_y=pixels_y,
    )

    return lazy.Observation(pixels=grid)


def _field_of_view_from(shape_native, pixel_size: float):
    """
    The ``(field_of_view_x, field_of_view_y)`` of a pixel grid centred on the
    origin, matching the observation block ``_observation_from`` writes.
    """
    pixels_y, pixels_x = int(shape_native[0]), int(shape_native[1])
    half_x = pixels_x * pixel_size / 2.0
    half_y = pixels_y * pixel_size / 2.0
    return (-half_x, half_x), (-half_y, half_y)


def _square_for_coolest(shape_native) -> bool:
    """
    Whether a regular grid of this shape can be read back by COOLEST, whose
    reader takes ``num_pix_x`` from the FITS array's row count and so rejects
    any non-square regular grid. A non-square shape warns.
    """
    if int(shape_native[0]) == int(shape_native[1]):
        return True

    warnings.warn(
        f"The observation grid {tuple(shape_native)} is not square, and COOLEST's "
        "reader cannot load a non-square `PixelatedRegularGrid`, so a `Basis` light "
        "profile is not exported as a pixel grid and is treated as unsupported.",
        UserWarning,
    )
    return False


def _is_light_basis(profile) -> bool:
    """
    Whether a light profile is a ``Basis`` of light profiles only. A ``Basis``
    holding a mass profile is left to the analytic converters, so its mass is
    never dropped by the light-grid export.
    """
    profile_list = getattr(profile, "profile_list", None)

    if not profile_list:
        return False

    return all(
        isinstance(inner_profile, LightProfile)
        and not isinstance(inner_profile, MassProfile)
        for inner_profile in profile_list
    )


def _basis_is_evaluable(profile) -> bool:
    """
    Whether a ``Basis`` light profile can be evaluated as an image: a linear
    inner profile has no intensity of its own (the fit solves for it), so a
    ``Basis`` holding one cannot be.
    """
    return not any(
        isinstance(inner_profile, LightProfileLinear)
        for inner_profile in profile.profile_list
    )


def _attach_fits(grid_parameter, fits_name: str):
    """
    Point a COOLEST grid parameter at its FITS file by file name.

    The ``FitsFile`` is attached directly rather than through ``set_grid``,
    because ``IrregularGrid.set_grid`` reads any file of that name in the
    current working directory and overwrites the grid's field of view with it.
    """
    _, _, _, _, FitsFile = _coolest_modules()

    grid_parameter.fits_file = FitsFile(fits_name)


def _write_basis_pixel_grid(
    coolest_profile,
    profile,
    shape_native,
    pixel_size: float,
    json_dir: str,
    fits_name: str,
):
    """
    Evaluate a ``Basis`` light profile on the observation pixel grid, write the
    image to ``json_dir/fits_name`` and point ``coolest_profile`` (a COOLEST
    ``PixelatedRegularGrid`` light profile) at it.

    COOLEST indexes a regular grid from its bottom-left pixel (row 0 is the
    lowest y), whereas a PyAutoLens native array starts at the top row, so the
    image is flipped vertically before it is written.
    """
    from astropy.io import fits

    grid = aa.Grid2D.uniform(shape_native=tuple(shape_native), pixel_scales=pixel_size)

    image = np.asarray(profile.image_2d_from(grid=grid).native)

    fits.PrimaryHDU(data=np.flipud(image)).writeto(
        os.path.join(json_dir, fits_name), overwrite=True
    )

    field_of_view_x, field_of_view_y = _field_of_view_from(
        shape_native=shape_native, pixel_size=pixel_size
    )

    pixels = coolest_profile.parameters["pixels"]
    pixels.field_of_view_x = field_of_view_x
    pixels.field_of_view_y = field_of_view_y
    pixels.num_pix_x = int(shape_native[1])
    pixels.num_pix_y = int(shape_native[0])
    _attach_fits(grid_parameter=pixels, fits_name=fits_name)


def _mesh_reconstructions_from(fit, galaxy) -> List:
    """
    The ``(mapper, reconstruction)`` pairs of a fit's inversion that belong to
    ``galaxy`` (one of ``fit.tracer.galaxies``).
    """
    inversion = getattr(fit, "inversion", None)

    if inversion is None:
        return []

    linear_obj_galaxy_dict = getattr(inversion, "linear_obj_galaxy_dict", None) or {}

    reconstruction_dict = inversion.reconstruction_dict

    return [
        (linear_obj, reconstruction_dict[linear_obj])
        for linear_obj, linear_obj_galaxy in linear_obj_galaxy_dict.items()
        if linear_obj_galaxy is galaxy and isinstance(linear_obj, aa.Mapper)
    ]


def _write_mesh_irregular_grid(
    coolest_profile,
    mapper,
    reconstruction,
    mirror_y: bool,
    json_dir: str,
    fits_name: str,
):
    """
    Write a pixelized source's reconstruction to ``json_dir/fits_name`` as the
    binary table COOLEST's ``IrregularGrid`` reads (columns x, y, z: the
    source-plane mesh centres in arcsec and the reconstructed values) and
    point ``coolest_profile`` (a COOLEST ``IrregularGrid`` light profile) at
    it.
    """
    from astropy.io import fits

    mesh_grid = np.asarray(mapper.source_plane_mesh_grid)

    y = mesh_grid[:, 0].astype(float)
    x = mesh_grid[:, 1].astype(float)
    z = np.asarray(reconstruction, dtype=float)

    if mirror_y:
        y = -y

    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="x", format="D", array=x),
            fits.Column(name="y", format="D", array=y),
            fits.Column(name="z", format="D", array=z),
        ]
    ).writeto(os.path.join(json_dir, fits_name), overwrite=True)

    pixels = coolest_profile.parameters["pixels"]
    pixels.field_of_view_x = (float(np.min(x)), float(np.max(x)))
    pixels.field_of_view_y = (float(np.min(y)), float(np.max(y)))
    pixels.num_pix = int(len(z))
    _attach_fits(grid_parameter=pixels, fits_name=fits_name)


def _set_parameters(coolest_profile, parameters: Dict, point_estimate_cls):
    for name, value in parameters.items():
        coolest_profile.parameters[name].set_point_estimate(
            point_estimate_cls(float(value))
        )


def to_coolest(
    galaxies: Optional[Union[List[Galaxy], Tracer]],
    file_path: str,
    cosmology: Optional[ag.cosmo.LensingCosmology] = None,
    mode: str = "MAP",
    pixel_size: float = 0.1,
    shape_native: Optional[Tuple[int, int]] = None,
    dataset=None,
    on_unsupported: str = "raise",
    metadata: Optional[Dict] = None,
    fit=None,
    mirror_fit_y: bool = False,
) -> str:
    """
    Export a lens model's analytic profile parameters to a COOLEST JSON
    template file.

    Every galaxy becomes a COOLEST ``Galaxy`` lensing entity with its light
    and mass profiles converted to COOLEST conventions. ``ExternalShear`` and
    ``MassSheet`` profiles attached to a galaxy are peeled off and exported as
    COOLEST ``MassField`` entities named ``mass_field_{i}`` (the standard treats
    external fields separately from galaxies).

    A ``Tracer``'s own ``fields`` -- its ``ag.MassField`` objects -- are exported
    as COOLEST ``MassField`` entities too, named ``field_{j}``, carrying every
    mass profile they hold (not only shears and sheets).

    Passing the ``fit`` the model came from also exports the two components
    COOLEST has no analytic profile for, as pixel grids written to FITS files
    beside the JSON (see the module docstring):

    - A ``Basis`` light profile (e.g. an MGE) whose inner profiles all have
      their intensities set is evaluated on the observation pixel grid and
      written as a ``PixelatedRegularGrid`` light profile, in the data's units
      per pixel. ``result.max_log_likelihood_tracer`` and
      ``fit.tracer_linear_light_profiles_to_light_profiles`` hold the solved
      intensities of linear profiles; a ``Basis`` still holding linear profiles
      cannot be evaluated and is treated as unsupported.
    - A galaxy's ``Pixelization`` is written as an ``IrregularGrid`` light
      profile: the source-plane mesh centres of the fit's reconstruction and
      its reconstructed values, for any mesh.

    Without ``fit`` neither is exported and both are treated as unsupported,
    as before. COOLEST's reader takes a regular grid's ``num_pix_x`` from the
    FITS array's row count, so it cannot load a non-square regular grid: for a
    non-square observation a ``Basis`` is not exported as a grid (a
    ``UserWarning`` says so) and is treated as unsupported. The DR1 cut-outs
    are square.

    Parameters
    ----------
    galaxies
        The galaxies of the lens model (each with a ``redshift``), or a
        ``Tracer`` whose galaxies, fields and cosmology are used.
    file_path
        The output path of the template; a ``.json`` extension is appended by
        the COOLEST serializer if not present.
    cosmology
        The cosmology written to the template and used to compute the critical
        surface density NFW profiles need. If a ``Tracer`` is passed its
        cosmology is used; defaults to ``ag.cosmo.default_cosmology()``.
    mode
        The COOLEST template mode, e.g. "MAP" for an inferred model or "MOCK"
        for a simulated one.
    pixel_size
        The instrument pixel size (arcsec) written to the template's minimal
        instrument block and used to compute the observation grid's field of
        view. Overridden by ``dataset`` if one is passed.
    shape_native
        The ``(y_pixels, x_pixels)`` shape of the observation, which with
        ``pixel_size`` writes the template's ``observation.pixels`` grid (its
        field of view and pixel counts). COOLEST's plotting API requires this
        grid; if neither ``shape_native`` nor ``dataset`` is passed the grid is
        written as zeros and a ``UserWarning`` is raised.
    dataset
        The dataset the model was fitted to (e.g. an ``al.Imaging``), or any
        object with ``shape_native`` and ``pixel_scales`` attributes, from
        which ``shape_native`` and ``pixel_size`` are taken.
    on_unsupported
        What to do with profiles COOLEST cannot represent (e.g. a ``Basis`` of
        Gaussians, an MGE, or a ``Pixelization``). "raise" (default) raises the
        converter's error naming the profile; "skip" omits the profile from the
        template and records it in the template's
        ``meta["skipped_profiles"]`` as ``{"galaxy": ..., "profile": ...}``,
        so the supported parts of the model still export.
    metadata
        Extra metadata stored in the template's ``meta`` block.
    fit
        The fit (e.g. an ``al.FitImaging``) the model came from. Turns on the
        pixel grid exports above, and sets ``dataset`` to ``fit.dataset`` when
        no ``dataset`` is passed. Its ``tracer.galaxies`` are matched to
        ``galaxies`` by position, so both must hold the same galaxies in the
        same order. If ``galaxies`` is ``None``,
        ``fit.tracer_linear_light_profiles_to_light_profiles`` is exported.
    mirror_fit_y
        Set to True when ``galaxies`` were mirrored ``y -> -y`` relative to
        ``fit`` (for example into a +y-north frame) so that the source-plane
        mesh coordinates read from the fit are mirrored to match. A ``Basis``
        is evaluated from ``galaxies`` and needs no mirroring.

    Returns
    -------
    The path of the written ``.json`` template file.
    """
    if on_unsupported not in ("raise", "skip"):
        raise ValueError(
            f"The `on_unsupported` input of `to_coolest` must be 'raise' or "
            f"'skip', but '{on_unsupported}' was passed."
        )
    PointEstimate, lazy, COOLEST, JSONSerializer, _ = _coolest_modules()

    if galaxies is None:
        if fit is None:
            raise ValueError(
                "`to_coolest` needs `galaxies` (a list of galaxies or a `Tracer`), "
                "or a `fit` whose tracer is exported."
            )
        galaxies = fit.tracer_linear_light_profiles_to_light_profiles

    if isinstance(galaxies, Tracer):
        cosmology = cosmology or galaxies.cosmology
        # Read `fields` before rebinding the name: a list of galaxies has no fields.
        fields = list(galaxies.fields)
        galaxies = list(galaxies.galaxies)
    else:
        galaxies = list(galaxies)
        fields = []
        cosmology = cosmology or ag.cosmo.default_cosmology()

    fit_galaxies = None

    if fit is not None:
        fit_galaxies = list(fit.tracer.galaxies)
        if len(fit_galaxies) != len(galaxies):
            raise ValueError(
                f"The `fit` passed to `to_coolest` has {len(fit_galaxies)} galaxies "
                f"but {len(galaxies)} galaxies were passed; they are matched by "
                "position, so both must hold the same galaxies in the same order."
            )
        if dataset is None:
            dataset = fit.dataset

    if dataset is not None:
        pixel_size = float(dataset.pixel_scales[0])
        shape_native = tuple(dataset.shape_native)

    redshift_max = max(
        [galaxy.redshift for galaxy in galaxies] + [field.redshift for field in fields]
    )

    metadata = dict(metadata or {})

    path_no_ext = _path_no_ext(file_path)
    json_dir = os.path.dirname(path_no_ext)
    json_stem = os.path.basename(path_no_ext)
    os.makedirs(json_dir, exist_ok=True)

    entities = []

    for i, galaxy in enumerate(galaxies):
        galaxy_name = f"galaxy_{i}"

        # A `Basis` is both a `LightProfile` and a `MassProfile`, so it appears
        # in both lists below and is recorded only once.
        skipped_ids = set()

        # Each entry is (COOLEST profile type, kind, content): an "analytic"
        # profile's parameters, a "basis" light profile, or a "mesh"
        # (mapper, reconstruction) pair.
        light_entries = []

        for profile in galaxy.cls_list_from(cls=LightProfile):
            if (
                fit is not None
                and shape_native is not None
                and _is_light_basis(profile)
                and _basis_is_evaluable(profile)
                and _square_for_coolest(shape_native)
            ):
                light_entries.append(("PixelatedRegularGrid", "basis", profile))
                skipped_ids.add(id(profile))
                continue
            try:
                profile_dict = coolest_dict_from_light(profile=profile)
                light_entries.append(
                    (profile_dict["type"], "analytic", profile_dict["parameters"])
                )
            except (ag.exc.ProfileException, ValueError):
                if on_unsupported == "raise":
                    raise
                skipped_ids.add(id(profile))
                _record_skipped(
                    metadata=metadata,
                    galaxy_name=galaxy_name,
                    profile_name=_profile_name_from(profile),
                )

        mesh_reconstructions = []
        if fit is not None:
            mesh_reconstructions = _mesh_reconstructions_from(
                fit=fit, galaxy=fit_galaxies[i]
            )

        for mapper, reconstruction in mesh_reconstructions:
            light_entries.append(("IrregularGrid", "mesh", (mapper, reconstruction)))

        if on_unsupported == "skip" and not mesh_reconstructions:
            for pixelization in galaxy.cls_list_from(cls=aa.Pixelization):
                _record_skipped(
                    metadata=metadata,
                    galaxy_name=galaxy_name,
                    profile_name=(f"Pixelization({type(pixelization.mesh).__name__})"),
                )

        mass_profiles = galaxy.cls_list_from(cls=MassProfile)

        sigma_crit = None
        if any(isinstance(profile, NFW) for profile in mass_profiles):
            if galaxy.redshift < redshift_max:
                sigma_crit = _sigma_crit_from(
                    cosmology=cosmology,
                    redshift_0=galaxy.redshift,
                    redshift_1=redshift_max,
                )

        field_profiles = []
        mass_dicts = []

        for profile in mass_profiles:
            if id(profile) in skipped_ids:
                continue
            if isinstance(profile, (ExternalShear, MassSheet)):
                field_profiles.append(profile)
            else:
                try:
                    mass_dicts.append(
                        coolest_dict_from_mass(profile=profile, sigma_crit=sigma_crit)
                    )
                except (ag.exc.ProfileException, ValueError):
                    if on_unsupported == "raise":
                        raise
                    skipped_ids.add(id(profile))
                    _record_skipped(
                        metadata=metadata,
                        galaxy_name=galaxy_name,
                        profile_name=_profile_name_from(profile),
                    )

        light_model = lazy.LightModel(*[entry[0] for entry in light_entries])
        mass_model = lazy.MassModel(*[d["type"] for d in mass_dicts])

        for k, (coolest_profile, (_, kind, content)) in enumerate(
            zip(list(light_model), light_entries)
        ):
            fits_name = f"{json_stem}_{galaxy_name}_light_{k}.fits"
            if kind == "analytic":
                _set_parameters(
                    coolest_profile=coolest_profile,
                    parameters=content,
                    point_estimate_cls=PointEstimate,
                )
            elif kind == "basis":
                _write_basis_pixel_grid(
                    coolest_profile=coolest_profile,
                    profile=content,
                    shape_native=shape_native,
                    pixel_size=pixel_size,
                    json_dir=json_dir,
                    fits_name=fits_name,
                )
            else:
                _write_mesh_irregular_grid(
                    coolest_profile=coolest_profile,
                    mapper=content[0],
                    reconstruction=content[1],
                    mirror_y=mirror_fit_y,
                    json_dir=json_dir,
                    fits_name=fits_name,
                )

        for coolest_profile, profile_dict in zip(list(mass_model), mass_dicts):
            _set_parameters(
                coolest_profile=coolest_profile,
                parameters=profile_dict["parameters"],
                point_estimate_cls=PointEstimate,
            )

        entities.append(
            lazy.Galaxy(
                galaxy_name,
                float(galaxy.redshift),
                light_model=light_model,
                mass_model=mass_model,
            )
        )

        if field_profiles:
            field_dicts = [
                coolest_dict_from_mass(profile=profile) for profile in field_profiles
            ]
            field_model = lazy.MassModel(*[d["type"] for d in field_dicts])
            for coolest_profile, profile_dict in zip(list(field_model), field_dicts):
                _set_parameters(
                    coolest_profile=coolest_profile,
                    parameters=profile_dict["parameters"],
                    point_estimate_cls=PointEstimate,
                )
            entities.append(
                lazy.MassField(
                    f"mass_field_{i}",
                    float(galaxy.redshift),
                    mass_model=field_model,
                )
            )

    # The tracer's own `MassField` objects. Unlike the legacy peel above, which pulls only
    # `ExternalShear` / `MassSheet` off a galaxy, a field carries *every* mass profile it holds --
    # it is already the container for external mass, so there is nothing to select.
    for j, field in enumerate(fields):
        field_name = f"field_{j}"

        field_mass_profiles = field.cls_list_from(cls=MassProfile)

        sigma_crit = None
        if any(isinstance(profile, NFW) for profile in field_mass_profiles):
            if field.redshift < redshift_max:
                sigma_crit = _sigma_crit_from(
                    cosmology=cosmology,
                    redshift_0=field.redshift,
                    redshift_1=redshift_max,
                )

        field_dicts = []

        for profile in field_mass_profiles:
            try:
                field_dicts.append(
                    coolest_dict_from_mass(profile=profile, sigma_crit=sigma_crit)
                )
            except (ag.exc.ProfileException, ValueError):
                if on_unsupported == "raise":
                    raise
                _record_skipped(
                    metadata=metadata,
                    galaxy_name=field_name,
                    profile_name=_profile_name_from(profile),
                )

        field_mass_model = lazy.MassModel(*[d["type"] for d in field_dicts])

        for coolest_profile, profile_dict in zip(list(field_mass_model), field_dicts):
            _set_parameters(
                coolest_profile=coolest_profile,
                parameters=profile_dict["parameters"],
                point_estimate_cls=PointEstimate,
            )

        entities.append(
            lazy.MassField(
                field_name,
                float(field.redshift),
                mass_model=field_mass_model,
            )
        )

    h0 = getattr(cosmology.H0, "value", cosmology.H0)
    om0 = getattr(cosmology.Om0, "value", cosmology.Om0)

    metadata.setdefault(
        "generated_by",
        "PyAutoLens (autolens.interop.coolest); theta_E is the profile's "
        "intermediate-axis Einstein radius, NFW rho_c is in solar masses per "
        "arcsec**3 with Sigma_crit in solar masses per arcsec**2.",
    )

    root = COOLEST(
        mode,
        lazy.CoordinatesOrigin(),
        lazy.LensingEntityList(*entities),
        _observation_from(lazy=lazy, shape_native=shape_native, pixel_size=pixel_size),
        lazy.Instrument(pixel_size),
        cosmology=lazy.Cosmology(H0=float(h0), Om0=float(om0)),
        metadata=metadata,
    )

    JSONSerializer(path_no_ext, obj=root, check_external_files=False).dump_simple()

    return f"{path_no_ext}.json"


def _parameters_from(coolest_profile) -> Dict:
    parameters = {}
    for name, parameter in coolest_profile.parameters.items():
        point_estimate = parameter.point_estimate
        value = None if point_estimate is None else point_estimate.value
        if value is None:
            raise ValueError(
                f"The COOLEST profile '{coolest_profile.type}' has no point "
                f"estimate for its parameter '{name}' — the template does not "
                "define a complete model."
            )
        parameters[name] = float(value)
    return parameters


def from_coolest(
    file_path: str,
    cosmology: Optional[ag.cosmo.LensingCosmology] = None,
    intermediate: bool = False,
) -> Tracer:
    """
    Build a ``Tracer`` from the analytic profiles of a COOLEST JSON template
    file.

    Every COOLEST ``Galaxy`` entity becomes a PyAutoLens galaxy with its light
    profiles (``light_0``, ``light_1``, ...) and mass profiles (``mass_0``,
    ...); every ``MassField`` entity becomes an ``ag.MassField`` holding its
    external mass profiles (``mass_0``, ...), returned in the tracer's
    ``fields`` rather than its ``galaxies``. All parameters are converted from
    COOLEST conventions to PyAutoLens conventions (see
    ``autogalaxy.interop.coolest``).

    Pixel grid light profiles (``PixelatedRegularGrid``, ``IrregularGrid``),
    such as the MGE images and pixelized source reconstructions ``to_coolest``
    writes from a fit, have no PyAutoLens light profile: they are skipped with
    a ``UserWarning`` naming them, and the rest of the model is imported.

    Parameters
    ----------
    file_path
        The path of the ``.json`` template file.
    cosmology
        The cosmology of the returned ``Tracer``. Defaults to a
        ``FlatLambdaCDM`` built from the template's H0 / Om0 (or
        ``ag.cosmo.default_cosmology()`` if the template has none).
    intermediate
        If True, PEMD profiles are built as ``ag.mp.PowerLawIntermediate``
        (whose ``einstein_radius`` is the template's ``theta_E`` unchanged)
        instead of the default ``ag.mp.PowerLaw``. Both give the identical
        mass distribution.
    """
    _, _, _, JSONSerializer, _ = _coolest_modules()

    root = JSONSerializer(_path_no_ext(file_path), check_external_files=False).load(
        verbose=False
    )

    if cosmology is None:
        if root.cosmology is not None:
            cosmology = ag.cosmo.FlatLambdaCDM(
                H0=float(root.cosmology.H0),
                Om0=float(root.cosmology.Om0),
                m_nu=0.0,
            )
        else:
            cosmology = ag.cosmo.default_cosmology()

    entities = list(root.lensing_entities)

    redshift_max = max(float(entity.redshift) for entity in entities)

    galaxies = []
    fields = []
    grid_profiles = []

    for entity in entities:
        # A COOLEST `MassField` is the standard's own external-field entity, so it maps onto
        # PyAutoLens's `MassField` rather than onto a galaxy holding external mass profiles.
        is_field = type(entity).__name__ == "MassField"

        profiles = {}

        light_model = getattr(entity, "light_model", None) or []
        for i, coolest_profile in enumerate(light_model):
            # A pixel grid (an exported MGE image or a pixelized source's
            # reconstruction) has no PyAutoLens light profile: the export is one-way.
            if "Grid" in coolest_profile.type:
                grid_profiles.append(f"{entity.name}: {coolest_profile.type}")
                continue
            profiles[f"light_{i}"] = light_profile_from(
                profile_type=coolest_profile.type,
                parameters=_parameters_from(coolest_profile),
            )

        mass_model = getattr(entity, "mass_model", None) or []
        redshift = float(entity.redshift)

        sigma_crit = None
        if (
            any(coolest_profile.type == "NFW" for coolest_profile in mass_model)
            and redshift < redshift_max
        ):
            sigma_crit = _sigma_crit_from(
                cosmology=cosmology,
                redshift_0=redshift,
                redshift_1=redshift_max,
            )

        for i, coolest_profile in enumerate(mass_model):
            profiles[f"mass_{i}"] = mass_profile_from(
                profile_type=coolest_profile.type,
                parameters=_parameters_from(coolest_profile),
                sigma_crit=sigma_crit,
                intermediate=intermediate,
            )

        if is_field:
            fields.append(ag.MassField(redshift=float(entity.redshift), **profiles))
        else:
            galaxies.append(Galaxy(redshift=float(entity.redshift), **profiles))

    if grid_profiles:
        warnings.warn(
            "The COOLEST template holds pixel grid light profiles, which have no "
            "PyAutoLens equivalent and are not imported (the grid export is "
            f"one-way): {', '.join(grid_profiles)}. The rest of the model is "
            "imported.",
            UserWarning,
        )

    return Tracer(galaxies=galaxies, fields=fields, cosmology=cosmology)
