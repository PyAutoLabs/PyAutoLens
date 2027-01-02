"""
Linear-algebra utilities of the gravitational-imaging (potential correction)
technique: source-gradient and dpsi-gradient operator assembly, the explicit
PSF blur matrix, noise covariance, log-determinants, anchor-point rescaling
and arc-mask generation.

Ported from the ``potential_correction`` package of Cao et al. 2025
(https://github.com/caoxiaoyue/lensing_potential_correction). If you use this
functionality in your research, please cite Cao et al. 2025; citation
materials are provided at
https://github.com/caoxiaoyue/potential_correction_paper.
"""

import copy

import numpy as np
from scipy.sparse import csr_matrix, csc_matrix, diags, vstack
from scipy.sparse.linalg import splu

import autoarray as aa
from autoarray import exc, numba_util
from autoarray.operators.derivative_util import cleaned_mask_from

from autogalaxy.galaxy.galaxies import Galaxies
from autogalaxy.interferometer.fit_interferometer import _has_light_profile_non_linear
from autogalaxy.profiles.basis import Basis
from autogalaxy.profiles.light.abstract import LightProfile
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.input.gaussian_random_field import GaussianRandomField
from autogalaxy.profiles.mass.input.input_deflections import InputDeflections
from autogalaxy.profiles.mass.input.input_potential import InputPotential

from autolens.lens.tracer import Tracer
from autolens.potential_correction import dense_util


def gradient_points_from(points: np.ndarray, cross_size: float = 0.001) -> np.ndarray:
    """
    The cross-shaped evaluation points used to estimate function gradients at
    a set of (y, x) positions by central differences.

    Parameters
    ----------
    points
        The [n_points, 2] array of (y, x) positions.
    cross_size
        The half-length of each cross arm.

    Returns
    -------
    The [n_points * 4, 2] array of evaluation points, in per-point order
    (+y, -y, +x, -x).
    """
    points = np.asarray(points)
    cross = np.array(
        [
            [cross_size, 0.0],
            [-cross_size, 0.0],
            [0.0, cross_size],
            [0.0, -cross_size],
        ]
    )
    return (points[:, None, :] + cross[None, :, :]).reshape((-1, 2))


def source_gradient_from(
    values_on_gradient_points: np.ndarray, gradient_points: np.ndarray
) -> np.ndarray:
    """
    The (dS/dy, dS/dx) central-difference gradients of a source function from
    its values on the cross points of ``gradient_points_from``.
    """
    values_on_gradient_points = np.asarray(values_on_gradient_points).reshape((-1, 4))
    gradient_points = np.asarray(gradient_points).reshape((-1, 4, 2))

    step_y = gradient_points[:, 0, 0] - gradient_points[:, 1, 0]
    step_x = gradient_points[:, 2, 1] - gradient_points[:, 3, 1]
    y_diff = (
        values_on_gradient_points[:, 0] - values_on_gradient_points[:, 1]
    ) / step_y
    x_diff = (
        values_on_gradient_points[:, 2] - values_on_gradient_points[:, 3]
    ) / step_x

    return np.stack((y_diff, x_diff), axis=1)


@numba_util.jit()
def source_gradient_matrix_triplets_from(source_gradient):
    """
    The (rows, cols, values) sparse triplets of the source-gradient matrix
    (see ``source_gradient_matrix_from``).
    """
    n_unmasked_data_points = source_gradient.shape[0]
    rows_idx = np.full(n_unmasked_data_points * 2, -1, dtype=np.int64)
    cols_idx = np.full(n_unmasked_data_points * 2, -1, dtype=np.int64)
    values = np.full(n_unmasked_data_points * 2, 0.0, dtype=np.float64)

    count = 0
    for i in range(n_unmasked_data_points):
        rows_idx[count] = i
        cols_idx[count] = i * 2
        values[count] = source_gradient[i, 1]  # x-derivative
        count += 1
        rows_idx[count] = i
        cols_idx[count] = i * 2 + 1
        values[count] = source_gradient[i, 0]  # y-derivative
        count += 1

    return rows_idx, cols_idx, values


def source_gradient_matrix_from(source_gradient: np.ndarray) -> csr_matrix:
    """
    The sparse source-gradient matrix D_s of shape
    [n_unmasked_data_points, 2 * n_unmasked_data_points], which multiplies the
    interleaved (x, y) dpsi-gradient vector to produce the brightness
    correction of each image pixel (eq. 9 of the potential-correction
    formalism).

    Parameters
    ----------
    source_gradient
        The [n_unmasked_data_points, 2] array of (dS/dy, dS/dx) source
        gradients at the ray-traced positions of the image pixels.
    """
    source_gradient = np.asarray(source_gradient)
    rows_idx, cols_idx, values = source_gradient_matrix_triplets_from(source_gradient)
    return csr_matrix(
        (values, (rows_idx, cols_idx)),
        shape=(source_gradient.shape[0], 2 * source_gradient.shape[0]),
    )


def dpsi_gradient_matrix_from(itp_mat, Hx, Hy) -> csr_matrix:
    """
    The sparse dpsi-gradient operator D_psi of shape
    [2 * n_unmasked_data_points, n_unmasked_dpsi_points]: interpolates the
    dpsi mesh onto the data grid and takes its (x, y) gradients, with the
    per-pixel rows interleaved as (x_0, y_0, x_1, y_1, ...) (eq. 8 of the
    potential-correction formalism).

    Parameters
    ----------
    itp_mat
        The sparse [n_unmasked_data_points, n_unmasked_dpsi_points]
        coarse-to-fine interpolation matrix.
    Hx
        The sparse x first-derivative operator of the dpsi mesh.
    Hy
        The sparse y first-derivative operator of the dpsi mesh.
    """
    n_unmasked_data_points = itp_mat.shape[0]
    Hx_itp = itp_mat @ Hx
    Hy_itp = itp_mat @ Hy

    indices = np.empty(2 * n_unmasked_data_points, dtype=int)
    indices[0::2] = np.arange(n_unmasked_data_points)
    indices[1::2] = np.arange(n_unmasked_data_points, 2 * n_unmasked_data_points)

    return vstack([Hx_itp, Hy_itp]).tocsr()[indices, :]


@numba_util.jit()
def psf_matrix_from(psf_kernel, mask):
    """
    The explicit PSF blur matrix B of shape [n_unmasked, n_unmasked]: entry
    (j, i) is the fraction of pixel i's flux blurred into pixel j. The kernel
    must be odd-sized and is renormalized to unit sum if required.

    Parameters
    ----------
    psf_kernel
        The 2D PSF kernel (odd-sized).
    mask
        The 2D bool mask (``True`` = masked) defining the fitted pixels.
    """
    psf_hw = int(psf_kernel.shape[0] / 2)
    if psf_hw * 2 + 1 != psf_kernel.shape[0]:
        raise ValueError("The psf kernel size is not an odd number")

    if not np.isclose(np.sum(psf_kernel), 1.0):
        psf_kernel = psf_kernel / np.sum(psf_kernel)

    mask_ext = np.ones(
        (mask.shape[0] + psf_hw * 2, mask.shape[1] + psf_hw * 2), dtype="bool"
    )
    mask_ext[psf_hw:-psf_hw, psf_hw:-psf_hw] = mask
    image_ext_shape = mask_ext.shape

    indice_0, indice_1 = np.nonzero(~mask_ext)
    n_unmasked_pix = len(indice_0)
    psf_mat = np.zeros((n_unmasked_pix, n_unmasked_pix), dtype=np.float64)

    for ii in range(n_unmasked_pix):
        image_unit = np.zeros(image_ext_shape, dtype=np.float64)
        image_unit[
            indice_0[ii] - psf_hw : indice_0[ii] + psf_hw + 1,
            indice_1[ii] - psf_hw : indice_1[ii] + psf_hw + 1,
        ] = psf_kernel[:, :]
        for jj in range(n_unmasked_pix):
            psf_mat[jj, ii] = image_unit[indice_0[jj], indice_1[jj]]

    return psf_mat


def inverse_covariance_matrix_from(noise_slim) -> csr_matrix:
    """
    The sparse diagonal inverse noise-covariance matrix 1/sigma_i^2 of a 1D
    (slim) noise map.
    """
    noise_slim = np.asarray(noise_slim)
    return diags(1.0 / noise_slim**2, format="csr")


def log_det_mat(square_matrix, sparse: bool = False) -> float:
    """
    The log-determinant of a positive-definite matrix, via sparse LU
    decomposition when ``sparse`` (falling back to dense ``slogdet``).

    Raises ``np.linalg.LinAlgError`` if the determinant is not positive.
    """
    if sparse:
        try:
            lu = splu(csc_matrix(square_matrix))
            diagL = lu.L.diagonal().astype(np.complex128)
            diagU = lu.U.diagonal().astype(np.complex128)
            return float(np.real(np.log(diagL).sum() + np.log(diagU).sum()))
        except RuntimeError:
            pass

    if not isinstance(square_matrix, np.ndarray):
        square_matrix = square_matrix.toarray()
    sign, logdet = np.linalg.slogdet(square_matrix)
    if sign <= 0:
        raise np.linalg.LinAlgError(
            "The matrix is not positive definite: determinant sign is non-positive"
        )
    return float(logdet)


def lens_galaxies_from(lens):
    """
    The galaxies of the lens, which is one `Galaxy` or the `Galaxies` in the plane of the lens.
    """
    return list(lens) if isinstance(lens, Galaxies) else [lens]


def source_redshift_from(lens) -> float:
    """
    A redshift for the source of a potential correction fit, which is behind every galaxy of the lens.

    It is not the redshift of the true source and does not change the fit, so it is not an input. The deflections of a
    lens are in units of those at the last plane of a tracer, so with one lens plane the source is deflected by exactly
    these whatever its redshift is, as long as it is behind the lens. A source which is not is fitted without lensing.

    It is 1.0, unless a galaxy of the lens is there or further.

    Parameters
    ----------
    lens
        The lens of the starting model: one `Galaxy`, or the `Galaxies` in the plane of the lens.
    """
    redshift = max(galaxy.redshift for galaxy in lens_galaxies_from(lens))

    return 1.0 if redshift < 1.0 else 2.0 * redshift


def _includes_profile(profiles, cls) -> bool:
    """
    Whether any of the profiles is a `cls`, where a `Basis` is what it has in it: its own class is that of a light and
    a mass profile, whatever that is.
    """
    return any(
        _includes_profile(profile.profile_list, cls)
        if isinstance(profile, Basis)
        else isinstance(profile, cls)
        for profile in profiles
    )


def _has_deflections(profile) -> bool:
    """
    Whether a mass profile deflects light, which one of zero strength (e.g. an `einstein_radius` of zero) does not.

    The profiles have no common parameter for their strength, so this is whether their deflections are exactly zero at
    a few points around their centre, which are on no axis of symmetry. Those of a profile given by values on a grid can
    be zero there and not elsewhere, so such a profile always counts as one which deflects, and so does one whose
    deflections are not finite.
    """
    if isinstance(profile, Basis):
        return any(_has_deflections(profile) for profile in profile.mass_profile_list)

    if isinstance(profile, (InputPotential, InputDeflections, GaussianRandomField)):
        return True

    offsets = np.array([(0.01, 0.02), (0.3, -0.7), (1.1, 0.4), (-3.0, 5.0)])
    grid = aa.Grid2DIrregular(values=np.asarray(profile.centre) + offsets)

    return bool(np.any(profile.deflections_yx_2d_from(grid=grid).array != 0.0))


def check_one_lens_plane(galaxies):
    """
    Raises a `ValueError` if any galaxy of the lens is behind the mass of another, by more than the rounding of a
    redshift.

    The potential correction fits ray-trace all galaxies of the lens in one plane, which would leave out the deflection
    of that galaxy. The redshift of a galaxy with only light in front of all mass, or with no light and no mass, does
    not change the fit. A pixelization is light too, and a mass profile of zero strength is no mass.
    """
    redshifts = [galaxy.redshift for galaxy in galaxies]

    if max(redshifts) - min(redshifts) <= 1.0e-8:
        return

    mass_redshifts = [
        galaxy.redshift
        for galaxy in galaxies
        if any(
            _has_deflections(profile)
            for profile in galaxy.cls_list_from(cls=MassProfile)
        )
    ]
    light_cls = (LightProfile, aa.Pixelization)
    light_redshifts = [
        galaxy.redshift
        for galaxy in galaxies
        if _includes_profile(galaxy.cls_list_from(cls=light_cls), light_cls)
    ]

    if (
        mass_redshifts
        and max(mass_redshifts + light_redshifts) - min(mass_redshifts) > 1.0e-8
    ):
        raise ValueError(
            "The galaxies of `lens_start` which have mass must have the same redshift, and none which has light "
            "(or a pixelization) can be behind them, because a potential correction fit uses one lens plane."
        )


def galaxies_in_one_plane_from(lens):
    """
    The galaxies of the lens, all at the redshift of the first, so that a tracer puts them in one plane.

    They are the input galaxies if these have one redshift, and otherwise copies of them. The redshift is the
    `redshift` of a `Galaxies`, at which the imaging fits put all of it. Raises a `ValueError` if this would change the
    fit (see `check_one_lens_plane`).

    Parameters
    ----------
    lens
        The lens of the starting model: one `Galaxy`, or the `Galaxies` in the plane of the lens.
    """
    galaxies = lens_galaxies_from(lens)

    check_one_lens_plane(galaxies=galaxies)

    if len({galaxy.redshift for galaxy in galaxies}) == 1:
        return galaxies

    galaxies_in_one_plane = [copy.copy(galaxy) for galaxy in galaxies]

    for galaxy in galaxies_in_one_plane:
        galaxy.redshift = galaxies[0].redshift

    return galaxies_in_one_plane


def lens_light_fit_from(fit_cls, dataset, galaxies):
    """
    The fit of the ordinary (not linear) light profiles of the lens to the dataset, with no source, whose profile
    subtracted data a potential correction fit uses in place of the data. It is `None` if the lens has none.

    The corrections to the potential do not change this light, because it is in the plane of the lens.

    Parameters
    ----------
    fit_cls
        The class of the fit, `FitImaging` or `FitInterferometer`.
    dataset
        The dataset, whose `over_sample_size_lp` is used for the light.
    galaxies
        The lens of the starting model, as the list the potential correction fit gives its tracer.
    """
    if not _has_light_profile_non_linear(
        galaxies=[galaxy for lens in galaxies for galaxy in lens_galaxies_from(lens)]
    ):
        return None

    return fit_cls(dataset=dataset, tracer=Tracer(galaxies=galaxies))


def check_linear_light_profiles_have_regularization(inversion):
    """
    Raises an `autoarray.exc.PixelizationException` if the inversion of a potential correction fit has linear light
    profiles without a regularization (e.g. those of the lens galaxy).

    The prior of the joint system, whose determinant is in the evidence, is not defined for their intensities. It is for
    those of a `Basis` with its own regularization, which are part of the system like the pixels of the source. This
    follows from the composition of the model, so a search must stop (see `source_constant_mode_from` for why the
    exception has this type).
    """
    if any(
        not isinstance(linear_obj, aa.Mapper) and linear_obj.regularization is None
        for linear_obj in inversion.linear_obj_list
    ):
        raise exc.PixelizationException(
            "The evidence of a potential correction fit is not defined for linear light profiles without a "
            "regularization, but the lens galaxy has one or more. Subtract the lens light from the data before the "
            "fit, and remove its light profiles from the lens galaxy, put them in a `Basis` with a regularization, or "
            "give them as ordinary light profiles with an `intensity` (e.g. `lp.Sersic`), which the fit subtracts."
        )


def source_mapper_from(inversion):
    """
    The mapper of the source, for the potential correction fits which support no other linear object: they map the
    solution of the inversion to one mesh.

    Raises an `autoarray.exc.PixelizationException` if the lens galaxy has linear light profiles, with or without a
    regularization, or a pixelization.
    """
    mappers = inversion.linear_obj_list

    if any(not isinstance(linear_obj, aa.Mapper) for linear_obj in mappers):
        raise exc.PixelizationException(
            "This potential correction fit does not support linear light profiles (including those of a `Basis`, e.g. "
            "an MGE), but the lens galaxy has one or more. Subtract the lens light from the data before the fit, and "
            "remove its light profiles from the lens galaxy, or give them as ordinary light profiles with an `intensity` "
            "(e.g. `lp.Sersic`), which the fit subtracts."
        )

    if len(mappers) > 1:
        raise exc.PixelizationException(
            f"This potential correction fit reconstructs one source, but its inversion has {len(mappers)} "
            f"pixelizations. Remove the pixelization of the lens galaxy, and subtract its light from the data before "
            f"the fit."
        )

    return mappers[0]


def source_constant_mode_from(inversion) -> np.ndarray:
    """
    Whether each parameter of the source inversion is in the constant mode which its regularization scheme leaves free.

    The `Constant` and `Adapt` schemes do not constrain the overall level of the source, so the rows of their matrix sum
    to zero. The schemes state these sums exactly, which distinguishes them from a very weak constraint on the level
    (`dense_util.source_constant_mode_from` can only use the rounded entries of the matrix). Parameters without such a
    scheme, for example those of a linear light profile, are not in the mode.

    Raises an `autoarray.exc.PixelizationException` if the levels of two or more meshes are free (the lens galaxy has a
    pixelization too). Uniform sources give the same image whichever mesh they are on, so the data cannot tell the
    levels apart, and the evidence of the joint system is not defined. This follows from the composition of the model,
    so a search must stop: the exception is neither the `InversionException` which the analyses turn into a very low
    likelihood nor a `FitException`, which makes a search sample the model again.
    """
    in_mode = np.zeros(inversion.regularization_matrix.shape[0], dtype=bool)
    free_levels = 0

    for offset, params in inversion.constant_mode_blocks:
        block = slice(offset, offset + params)
        in_mode[block] = np.asarray(inversion.regularization_row_sums[block]) == 0.0
        free_levels += int(np.any(in_mode[block]))

    if free_levels > 1:
        raise exc.PixelizationException(
            f"A potential correction fit reconstructs one source, but its inversion has {free_levels} "
            f"pixelizations whose regularization leaves the overall level free (e.g. Constant or "
            f"Adapt), which the data cannot tell apart. Remove the pixelization of the lens galaxy, "
            f"or give it a regularization which constrains its level (e.g. ConstantZeroth)."
        )

    return in_mode


def log_det_source_from(
    src_reg_matrix, src_constant_mode=None, sparse: bool = True
) -> float:
    """
    The log determinant of the source regularization matrix which the evidence uses: the log of its pseudo-determinant if
    the matrix leaves the level of the source free, and otherwise the ordinary one (see
    `dense_util.source_log_det_matrix_from`).
    """
    matrix, log_pixels = dense_util.source_log_det_matrix_from(
        src_reg_matrix, src_constant_mode=src_constant_mode
    )

    return float(log_det_mat(matrix, sparse=sparse) + log_pixels)


def dpsi_rescale_factors_from(anchor_points, dpsi_values):
    """
    The rescaling plane (a_y, a_x, c) which zeroes the dpsi solution at three
    anchor points — Suyu et al.'s rescaling scheme, removing the wandering
    source position and the unconstrained constant of the lensing potential.

    Parameters
    ----------
    anchor_points
        The [3, 2] array of (y, x) anchor positions.
    dpsi_values
        The dpsi values interpolated at the anchor positions.
    """
    anchor_points = np.asarray(anchor_points)
    dpsi_values = np.asarray(dpsi_values)
    A_matrix = np.hstack(
        [anchor_points, np.ones((3, 1), dtype=anchor_points.dtype)]
    )
    b_vector = -1.0 * dpsi_values
    a_y, a_x, c = np.linalg.solve(A_matrix, b_vector)
    return a_y, a_x, c


def split_cross_from(points: np.ndarray) -> np.ndarray:
    """
    Cross-shaped gradient-evaluation points for an irregular grid, with
    per-point arm lengths set by the square root of each point's Voronoi cell
    area (clipped at the 90th percentile; unbounded cells use the clip value).

    Parameters
    ----------
    points
        The [n_points, 2] array of (y, x) positions.

    Returns
    -------
    The [n_points * 4, 2] array of evaluation points, in per-point order
    (+y, -y, +x, -x).
    """
    from scipy.spatial import Voronoi

    vor = Voronoi(points)
    n_pixels = len(points)
    region_areas = np.zeros(n_pixels)

    for i in range(n_pixels):
        region_vertices_indexes = vor.regions[vor.point_region[i]]
        if -1 in region_vertices_indexes or len(region_vertices_indexes) == 0:
            region_areas[i] = -1
        else:
            polygon = vor.vertices[region_vertices_indexes]
            x = polygon[:, 0]
            y = polygon[:, 1]
            region_areas[i] = 0.5 * np.abs(
                np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
            )

    # the percentile must be taken over bounded cells only: with many
    # unbounded cells (small meshes) a percentile over the -1 sentinels goes
    # negative and the arm lengths become NaN
    positive_areas = region_areas[region_areas > 0]
    if positive_areas.size == 0:
        from scipy.spatial import cKDTree

        distances, _ = cKDTree(points).query(points, k=2)
        max_area = float(np.median(distances[:, 1])) ** 2
    else:
        max_area = np.percentile(positive_areas, 90.0)
    region_areas[region_areas <= 0] = max_area
    region_areas[region_areas > max_area] = max_area

    half_lengths = 0.5 * np.sqrt(region_areas)

    splitted_array = np.zeros((n_pixels, 4, 2))
    splitted_array[:, 0, 0] = points[:, 0] + half_lengths
    splitted_array[:, 0, 1] = points[:, 1]
    splitted_array[:, 1, 0] = points[:, 0] - half_lengths
    splitted_array[:, 1, 1] = points[:, 1]
    splitted_array[:, 2, 0] = points[:, 0]
    splitted_array[:, 2, 1] = points[:, 1] + half_lengths
    splitted_array[:, 3, 0] = points[:, 0]
    splitted_array[:, 3, 1] = points[:, 1] - half_lengths

    return splitted_array.reshape(n_pixels * 4, 2)


def arc_mask_from(
    snr_map: np.ndarray,
    threshold: float = 3.0,
    ignore_size: int = 25,
    ext_size: int = 5,
) -> np.ndarray:
    """
    A cleaned mask tracing the lensed arcs of a signal-to-noise map: pixels
    above ``threshold`` are kept, connected islands smaller than
    ``ignore_size`` pixels are dropped, the result is dilated by an
    ``ext_size`` square footprint and finally cleaned so every unmasked pixel
    supports a finite-difference scheme.

    Implemented with ``scipy.ndimage`` (8-connectivity labelling, matching
    the original's ``skimage`` behaviour) to avoid a scikit-image dependency.
    """
    bool_map = snr_map > threshold

    from scipy import ndimage

    labels, _ = ndimage.label(bool_map, structure=np.ones((3, 3), dtype=int))
    label_sizes = np.bincount(labels.ravel())
    small_islands = np.where(label_sizes < ignore_size)[0]
    small_islands = small_islands[small_islands != 0]

    mask = np.copy(bool_map)
    for island_label in small_islands:
        mask[labels == island_label] = 0
    mask = ndimage.binary_dilation(
        mask, structure=np.ones((ext_size, ext_size), dtype=bool)
    )

    mask, _ = cleaned_mask_from(~mask, max_iter=50)
    return mask
