r"""
Tidal matrices of the line of sight of a strong lens.

Structure between the observer, the deflector and the source distorts light on three sight lines: observer to
deflector (``od``), observer to source (``os``) and deflector to source (``ds``). In the tidal regime each is described
by one matrix :math:`A = 1 - \Gamma`, with a convergence, a shear and a rotation:

.. math::

    \Gamma = \begin{pmatrix} \kappa + \gamma_1 & \gamma_2 - \omega \\ \gamma_2 + \omega & \kappa - \gamma_1
    \end{pmatrix} \quad \text{on } (x, y) \text{ vectors.}

Grids are ordered :math:`(y, x)`, so the matrices in this module are the same matrices with rows and columns swapped:

.. math::

    A = \begin{pmatrix} 1 - \kappa + \gamma_1 & -\gamma_2 - \omega \\ -\gamma_2 + \omega & 1 - \kappa - \gamma_1
    \end{pmatrix}

With :math:`\kappa = \omega = 0`, :math:`(1 - A)\,\theta` is the deflection of an ``ExternalShear`` with the same
:math:`\gamma_1` and :math:`\gamma_2`.

A deflector with deflection field :math:`\alpha` then maps the image plane to the source plane as

.. math::

    \beta = A_{\rm os}\,\theta - A_{\rm ds}\,\alpha(A_{\rm od}\,\theta)

and the source transformation :math:`M = A_{\rm od}^T A_{\rm ds}^{-1}` turns this into the minimal form

.. math::

    M \beta = A_{\rm LOS}\,\theta - A_{\rm od}^T\,\alpha(A_{\rm od}\,\theta), \qquad
    A_{\rm LOS} = A_{\rm od}^T A_{\rm ds}^{-1} A_{\rm os}

References
----------
- Fleury, Larena & Uzan 2021, arXiv:2104.08883
- Hogg et al. 2025, arXiv:2501.16292
"""

from typing import TYPE_CHECKING, Tuple

import numpy as np

from autoarray.validate import is_concrete_scalar

from autolens import exc

if TYPE_CHECKING:
    from autogalaxy.cosmology.model import LensingCosmology


def distortion_matrix_from(
    kappa: float = 0.0,
    gamma_1: float = 0.0,
    gamma_2: float = 0.0,
    omega: float = 0.0,
    xp=np,
) -> np.ndarray:
    """
    Returns the 2x2 distortion matrix A = 1 - Gamma which acts on (y,x) vectors.

    Parameters
    ----------
    kappa
        The convergence.
    gamma_1
        The gamma_1 component of the shear, in the convention of `ExternalShear`.
    gamma_2
        The gamma_2 component of the shear, in the convention of `ExternalShear`.
    omega
        The rotation.
    """
    return xp.array(
        [
            [1.0 - kappa + gamma_1, -gamma_2 - omega],
            [-gamma_2 + omega, 1.0 - kappa - gamma_1],
        ]
    )


def convergence_shear_rotation_from(
    distortion_matrix: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Returns the `(kappa, gamma_1, gamma_2, omega)` of a distortion matrix, the inverse of `distortion_matrix_from`.

    The shear is the unreduced shear.

    Parameters
    ----------
    distortion_matrix
        The 2x2 matrix A = 1 - Gamma which acts on (y,x) vectors.
    """
    a = distortion_matrix

    kappa = 1.0 - 0.5 * (a[0, 0] + a[1, 1])
    gamma_1 = 0.5 * (a[0, 0] - a[1, 1])
    gamma_2 = -0.5 * (a[0, 1] + a[1, 0])
    omega = 0.5 * (a[1, 0] - a[0, 1])

    return kappa, gamma_1, gamma_2, omega


def grid_distorted_from(grid, distortion_matrix: np.ndarray) -> np.ndarray:
    """
    Returns the matrix applied to every (y,x) row of a grid, as a raw array of shape [total_coordinates, 2].

    Parameters
    ----------
    grid
        The (y,x) coordinates or vectors, as a grid structure or a raw array of shape [total_coordinates, 2].
    distortion_matrix
        The 2x2 matrix which acts on (y,x) vectors.
    """
    values = grid.array if hasattr(grid, "array") else grid

    return values @ distortion_matrix.T


def source_transformation_from(
    distortion_matrix_od: np.ndarray, distortion_matrix_ds: np.ndarray, xp=np
) -> np.ndarray:
    """
    Returns the matrix M = A_od^T inv(A_ds) which maps source-plane positions of the full tidal lens equation to those
    of the minimal form.

    Lensing observables do not determine M, because it can be absorbed by an unknown source. This is exact for any
    invertible matrices.

    Parameters
    ----------
    distortion_matrix_od
        The distortion matrix from the observer to the deflector.
    distortion_matrix_ds
        The distortion matrix from the deflector to the source.
    """
    return distortion_matrix_od.T @ xp.linalg.inv(distortion_matrix_ds)


def distortion_matrix_los_from(
    distortion_matrix_od: np.ndarray,
    distortion_matrix_os: np.ndarray,
    distortion_matrix_ds: np.ndarray,
    xp=np,
) -> np.ndarray:
    """
    Returns the exact line-of-sight distortion matrix A_LOS = A_od^T inv(A_ds) A_os.

    To first order its shear is gamma_od + gamma_os - gamma_ds. At second order it has a convergence and a rotation,
    even when all three inputs are pure shears.

    Parameters
    ----------
    distortion_matrix_od
        The distortion matrix from the observer to the deflector.
    distortion_matrix_os
        The distortion matrix from the observer to the source.
    distortion_matrix_ds
        The distortion matrix from the deflector to the source.
    """
    return (
        source_transformation_from(
            distortion_matrix_od=distortion_matrix_od,
            distortion_matrix_ds=distortion_matrix_ds,
            xp=xp,
        )
        @ distortion_matrix_os
    )


def gamma_los_first_order_from(
    gamma_od: Tuple[float, float],
    gamma_os: Tuple[float, float],
    gamma_ds: Tuple[float, float],
) -> Tuple[float, float]:
    """
    Returns the line-of-sight shear gamma_od + gamma_os - gamma_ds, which is correct to first order in the shears.

    Parameters
    ----------
    gamma_od
        The (gamma_1, gamma_2) shear from the observer to the deflector.
    gamma_os
        The (gamma_1, gamma_2) shear from the observer to the source.
    gamma_ds
        The (gamma_1, gamma_2) shear from the deflector to the source.
    """
    return (
        gamma_od[0] + gamma_os[0] - gamma_ds[0],
        gamma_od[1] + gamma_os[1] - gamma_ds[1],
    )


def reduced_shear_from(unreduced_shear, kappa):
    """
    Returns the reduced shear g = gamma / (1 - kappa), for which A = (1 - kappa) (1 - G_reduced).

    Parameters
    ----------
    unreduced_shear
        The shear gamma which enters A = 1 - Gamma: one component, or an array of components.
    kappa
        The convergence.
    """
    return unreduced_shear / (1.0 - kappa)


def unreduced_shear_from(reduced_shear, kappa):
    """
    Returns the shear gamma = (1 - kappa) g which enters A = 1 - Gamma, the inverse of `reduced_shear_from`.

    Parameters
    ----------
    reduced_shear
        The reduced shear g: one component, or an array of components.
    kappa
        The convergence.
    """
    return (1.0 - kappa) * reduced_shear


def _validate_redshifts(
    redshift_perturber: float, redshift_lens: float, redshift_source: float
):
    """
    Raise unless 0 < redshift_lens < redshift_source and 0 < redshift_perturber < redshift_source.

    Values which are not concrete scalars (e.g. JAX tracers) are not checked.
    """
    if not is_concrete_scalar(redshift_source):
        return

    for name, redshift in (
        ("redshift_lens", redshift_lens),
        ("redshift_perturber", redshift_perturber),
    ):
        if is_concrete_scalar(redshift) and not 0.0 < redshift < redshift_source:
            raise exc.GalaxyException(
                f"{name} must lie strictly between 0 and redshift_source, but {name} = {redshift} and "
                f"redshift_source = {redshift_source}."
            )


def shear_ratio_od_from(
    redshift_perturber: float,
    redshift_lens: float,
    redshift_source: float,
    cosmology: "LensingCosmology",
    xp=np,
) -> float:
    """
    Returns gamma_od / gamma_os for one perturber, where gamma_os is its shear relative to the final source.

    This is D_pl D_s / (D_l D_ps) for a perturber p in front of the lens l, and zero for one at or behind it.

    Parameters
    ----------
    redshift_perturber
        The redshift of the perturber, strictly between 0 and `redshift_source`.
    redshift_lens
        The redshift of the main deflector, strictly between 0 and `redshift_source`.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology which provides the distances.
    """
    _validate_redshifts(redshift_perturber, redshift_lens, redshift_source)

    # The scaling factor is zero for equal redshifts, so a perturber behind the lens is moved to it.
    return cosmology.scaling_factor_between_redshifts_from(
        redshift_0=xp.minimum(redshift_perturber, redshift_lens),
        redshift_1=redshift_lens,
        redshift_final=redshift_source,
        xp=xp,
    )


def shear_ratio_ds_from(
    redshift_perturber: float,
    redshift_lens: float,
    redshift_source: float,
    cosmology: "LensingCosmology",
    xp=np,
) -> float:
    """
    Returns gamma_ds / gamma_os for one perturber, where gamma_os is its shear relative to the final source.

    This is D_lp D_s / (D_p D_ls) for a perturber p behind the lens l, and zero for one at or in front of it.

    Parameters
    ----------
    redshift_perturber
        The redshift of the perturber, strictly between 0 and `redshift_source`.
    redshift_lens
        The redshift of the main deflector, strictly between 0 and `redshift_source`.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology which provides the distances.
    """
    _validate_redshifts(redshift_perturber, redshift_lens, redshift_source)

    # The scaling factor is zero for equal redshifts, so a perturber in front of the lens is moved to it.
    return cosmology.scaling_factor_between_redshifts_from(
        redshift_0=redshift_lens,
        redshift_1=xp.maximum(redshift_perturber, redshift_lens),
        redshift_final=redshift_source,
        xp=xp,
    )
