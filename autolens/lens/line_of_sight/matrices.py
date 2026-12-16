r"""
The distortion matrices of the line of sight of a strong lens.

Structure along the line of sight distorts light between the observer and the deflector (``od``), the observer and the
source (``os``), and the deflector and the source (``ds``). Each distortion is a matrix :math:`A = 1 - \Gamma` with a
shear and a rotation, where

.. math::

    \Gamma = \begin{pmatrix} \gamma_1 & \gamma_2 - \omega \\ \gamma_2 + \omega & -\gamma_1 \end{pmatrix}
    \quad \text{on } (x, y) \text{ vectors.}

Grids are ordered :math:`(y, x)`, so this module swaps the rows and columns of these matrices. Products, inverses and
transposes are unchanged by the swap, so the equations below hold for either order.

A deflector with deflections :math:`\alpha = \nabla\psi` maps the image plane to the source plane as

.. math::

    \beta = A_{\rm os}\,\theta - A_{\rm ds}\,\alpha(A_{\rm od}\,\theta)

The source transformation :math:`M = A_{\rm od}^T A_{\rm ds}^{-1}` turns this into the minimal form

.. math::

    M \beta = A_{\rm LOS}\,\theta - A_{\rm od}^T\,\alpha(A_{\rm od}\,\theta), \qquad
    A_{\rm LOS} = A_{\rm od}^T A_{\rm ds}^{-1} A_{\rm os}

The transpose makes the last deflection term the gradient of the potential :math:`\psi(A_{\rm od}\,\theta)`. The matrix
of a pure shear is symmetric, so the transpose matters only for a distortion with a rotation.

References
----------
- Fleury, Larena & Uzan 2021, arXiv:2104.08883
- Hogg et al. 2025, arXiv:2501.16292
"""

from typing import Optional, Tuple

import numpy as np

from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear


def distortion_matrix_from(
    shear: Optional[ExternalShear] = None, omega: Optional[float] = None, xp=np
) -> np.ndarray:
    """
    Returns the matrix A = 1 - Gamma, which acts on (y,x) vectors, of a shear and a rotation (`None` is zero).

    Without a rotation, (1 - A) theta is the deflection of the `ExternalShear`.
    """
    shear = shear or ExternalShear()
    omega = 0.0 if omega is None else omega

    return xp.array(
        [
            [1.0 + shear.gamma_1, -shear.gamma_2 - omega],
            [-shear.gamma_2 + omega, 1.0 - shear.gamma_1],
        ]
    )


def shear_and_rotation_from(matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Returns the (gamma_1, gamma_2, omega) of a distortion matrix which acts on (y,x) vectors.

    Its convergence, 1 - trace(A) / 2, is not returned.
    """
    return (
        0.5 * (matrix[0, 0] - matrix[1, 1]),
        -0.5 * (matrix[0, 1] + matrix[1, 0]),
        0.5 * (matrix[1, 0] - matrix[0, 1]),
    )
