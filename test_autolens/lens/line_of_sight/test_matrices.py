import numpy as np
import pytest

import autolens as al

from autolens.lens.line_of_sight import matrices

SHEAR = al.mp.ExternalShear(gamma_1=0.2, gamma_2=0.03)


def test__distortion_matrix_from():
    assert matrices.distortion_matrix_from() == pytest.approx(np.eye(2), abs=1.0e-15)

    # 1 - Gamma on (x,y) vectors, with its rows and columns swapped.
    gamma = np.array([[0.2, 0.03 - 0.004], [0.03 + 0.004, -0.2]])

    assert matrices.distortion_matrix_from(shear=SHEAR, omega=0.004) == pytest.approx(
        (np.eye(2) - gamma)[::-1, ::-1], abs=1.0e-15
    )


def test__distortion_matrix_from__pure_shear_is_the_external_shear_deflection():
    theta = np.array([[0.3, -1.1], [1.4, 0.2], [-0.7, 0.9], [-1.2, -1.6]])

    assert theta - theta @ matrices.distortion_matrix_from(
        shear=SHEAR
    ).T == pytest.approx(
        SHEAR.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=theta)).array,
        abs=1.0e-12,
    )


def test__distortion_matrix_from__rotation_turns_vectors():
    # A rotation omega moves a point on the x axis to negative y, since Gamma_yx = +omega.
    rotated = np.eye(2)[::-1] @ matrices.distortion_matrix_from(omega=0.01).T

    assert rotated == pytest.approx(np.array([[-0.01, 1.0], [1.0, 0.01]]), abs=1.0e-15)


def test__shear_and_rotation_from__ignores_the_convergence():
    matrix = matrices.distortion_matrix_from(shear=SHEAR, omega=0.004)

    for kappa in (0.0, 0.1):
        assert matrices.shear_and_rotation_from(
            matrix - kappa * np.eye(2)
        ) == pytest.approx((0.2, 0.03, 0.004), abs=1.0e-15)
