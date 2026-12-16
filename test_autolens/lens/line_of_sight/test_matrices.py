import numpy as np
import pytest

import autolens as al

from autolens import exc

los = al.line_of_sight

# (kappa, gamma_1, gamma_2, omega) of three tidal matrices which do not commute, two of them with a rotation.
OD = (0.02, 0.03, -0.05, 0.015)
OS = (0.04, -0.06, 0.02, 0.0)
DS = (-0.01, 0.05, 0.04, -0.02)

THETA = np.array([[0.3, -1.1], [1.4, 0.2], [-0.7, 0.9], [-1.2, -1.6]])


def matrix(kappa, gamma_1, gamma_2, omega):
    """A = 1 - Gamma on (x,y) vectors, then swapped to (y,x) order."""
    gamma = np.array(
        [[kappa + gamma_1, gamma_2 - omega], [gamma_2 + omega, kappa - gamma_1]]
    )

    return (np.eye(2) - gamma)[::-1, ::-1]


def alpha(theta):
    """A nonlinear, elliptical and off-centre deflection field, the gradient of sqrt(0.1 + q(theta))."""
    h = np.array([[1.3, 0.2], [0.2, 0.8]])
    offset = theta - np.array([0.1, -0.2])
    gradient = offset @ h

    return gradient / np.sqrt(0.1 + np.sum(offset * gradient, axis=1))[:, None]


@pytest.fixture(name="cosmology")
def make_cosmology():
    """An Einstein-de Sitter universe, whose distances have a closed form."""
    return al.cosmo.FlatLambdaCDM(H0=70.0, Om0=1.0, Tcmb0=0.0, Neff=0.0, m_nu=0.0)


def comoving(redshift):
    return 1.0 - 1.0 / np.sqrt(1.0 + redshift)


def test__distortion_matrix_from():
    assert los.distortion_matrix_from() == pytest.approx(np.eye(2), abs=1.0e-15)

    assert los.distortion_matrix_from(
        kappa=0.1, gamma_1=0.2, gamma_2=0.03, omega=0.004
    ) == pytest.approx(np.array([[1.1, -0.034], [-0.026, 0.7]]), abs=1.0e-15)

    for values in (OD, OS, DS):
        assert los.distortion_matrix_from(*values) == pytest.approx(
            matrix(*values), abs=1.0e-15
        )


def test__distortion_matrix_from__pure_shear_is_the_external_shear_deflection():
    shear = al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.05)

    deflections = THETA - los.grid_distorted_from(
        grid=THETA,
        distortion_matrix=los.distortion_matrix_from(gamma_1=0.03, gamma_2=-0.05),
    )

    assert deflections == pytest.approx(
        shear.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=THETA)).array,
        abs=1.0e-12,
    )


def test__distortion_matrix_from__rotation_turns_vectors():
    # A rotation omega moves a point on the x axis to negative y, since Gamma_yx = +omega.
    rotated = los.grid_distorted_from(
        grid=np.array([[0.0, 1.0], [1.0, 0.0]]),
        distortion_matrix=los.distortion_matrix_from(omega=0.01),
    )

    assert rotated == pytest.approx(np.array([[-0.01, 1.0], [1.0, 0.01]]), abs=1.0e-15)


def test__convergence_shear_rotation_from__inverts_distortion_matrix_from():
    for values in (OD, OS, DS, (0.0, 0.0, 0.0, 0.0)):
        assert los.convergence_shear_rotation_from(matrix(*values)) == pytest.approx(
            values, abs=1.0e-15
        )


def test__grid_distorted_from__arrays_and_grid_structures():
    a = np.array([[1.1, 0.2], [-0.3, 0.9]])

    expected = np.array([[1.1 * y + 0.2 * x, -0.3 * y + 0.9 * x] for y, x in THETA])

    assert los.grid_distorted_from(grid=THETA, distortion_matrix=a) == pytest.approx(
        expected, abs=1.0e-15
    )

    distorted = los.grid_distorted_from(
        grid=al.Grid2DIrregular(values=THETA), distortion_matrix=a
    )

    assert isinstance(distorted, np.ndarray)
    assert distorted == pytest.approx(expected, abs=1.0e-15)


@pytest.mark.parametrize(
    "od, os, ds, expected",
    [
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        ((0.03, -0.02), (0.0, 0.0), (0.0, 0.0), (0.03, -0.02)),
        ((0.0, 0.0), (0.03, -0.02), (0.0, 0.0), (0.03, -0.02)),
        ((0.0, 0.0), (0.0, 0.0), (0.03, -0.02), (-0.03, 0.02)),
        ((0.03, -0.02), (0.01, 0.04), (0.04, 0.02), (0.0, 0.0)),
    ],
)
def test__gamma_los_first_order_from(od, os, ds, expected):
    assert los.gamma_los_first_order_from(
        gamma_od=od, gamma_os=os, gamma_ds=ds
    ) == pytest.approx(expected, abs=1.0e-15)


def test__distortion_matrix_los_from__single_sight_lines():
    identity = np.eye(2)
    shear = matrix(0.0, 0.03, -0.02, 0.0)

    def a_los(od=identity, os=identity, ds=identity):
        return los.distortion_matrix_los_from(
            distortion_matrix_od=od, distortion_matrix_os=os, distortion_matrix_ds=ds
        )

    assert a_los() == pytest.approx(identity, abs=1.0e-15)
    assert a_los(od=shear) == pytest.approx(shear, abs=1.0e-15)
    assert a_los(os=shear) == pytest.approx(shear, abs=1.0e-15)

    # The inverse of a pure shear matrix is the matrix of the opposite shear over the determinant.
    determinant = 1.0 - 0.03**2 - 0.02**2

    assert a_los(ds=shear) == pytest.approx(
        matrix(0.0, -0.03, 0.02, 0.0) / determinant, abs=1.0e-15
    )

    # Background shear on the deflector cancels the same shear of the source exactly.
    assert a_los(os=shear, ds=shear) == pytest.approx(identity, abs=1.0e-15)


def test__distortion_matrix_los_from__order_and_transpose_of_matrices_which_do_not_commute():
    a_od, a_os, a_ds = matrix(*OD), matrix(*OS), matrix(*DS)

    (p, q), (r, s) = a_ds
    inverse_ds = np.array([[s, -q], [-r, p]]) / (p * s - q * r)

    expected = np.einsum("ji,jk,kl->il", a_od, inverse_ds, a_os)

    result = los.distortion_matrix_los_from(
        distortion_matrix_od=a_od, distortion_matrix_os=a_os, distortion_matrix_ds=a_ds
    )

    assert result == pytest.approx(expected, abs=1.0e-14)

    # Neither another order nor a missing transpose gives the same matrix.
    assert np.abs(result - a_os @ inverse_ds @ a_od.T).max() > 1.0e-3
    assert np.abs(result - a_od @ inverse_ds @ a_os).max() > 1.0e-3


def test__distortion_matrix_los_from__pure_shears_have_a_second_order_rotation():
    # For pure shears od and os, A_od A_os has the rotation g_od x g_os and the convergence -g_od . g_os.
    a_los = los.distortion_matrix_los_from(
        distortion_matrix_od=matrix(0.0, 0.03, 0.0, 0.0),
        distortion_matrix_os=matrix(0.0, 0.0, 0.05, 0.0),
        distortion_matrix_ds=np.eye(2),
    )

    kappa, gamma_1, gamma_2, omega = los.convergence_shear_rotation_from(a_los)

    assert kappa == pytest.approx(0.0, abs=1.0e-15)
    assert (gamma_1, gamma_2) == pytest.approx((0.03, 0.05), abs=1.0e-15)
    assert omega == pytest.approx(0.03 * 0.05, abs=1.0e-15)


def test__source_transformation_from__maps_the_full_lens_equation_to_the_minimal_one():
    a_od, a_os, a_ds = matrix(*OD), matrix(*OS), matrix(*DS)

    beta = np.array([a_os @ t - a_ds @ alpha((a_od @ t)[None])[0] for t in THETA])

    m = los.source_transformation_from(
        distortion_matrix_od=a_od, distortion_matrix_ds=a_ds
    )
    a_los = los.distortion_matrix_los_from(
        distortion_matrix_od=a_od, distortion_matrix_os=a_os, distortion_matrix_ds=a_ds
    )

    beta_minimal = np.array(
        [a_los @ t - a_od.T @ alpha((a_od @ t)[None])[0] for t in THETA]
    )

    assert beta @ m.T == pytest.approx(beta_minimal, abs=1.0e-14)

    # A_od has a rotation, so the identity fails if its transpose is forgotten on the deflection.
    beta_wrong = np.array(
        [a_los @ t - a_od @ alpha((a_od @ t)[None])[0] for t in THETA]
    )

    assert np.abs(beta @ m.T - beta_wrong).max() > 1.0e-2


def test__gamma_los_first_order_from__error_is_second_order():
    def error(scale):
        od, os, ds = (
            scale * np.array(gamma)
            for gamma in ((0.04, -0.02), (-0.03, 0.05), (0.02, 0.03))
        )
        a_los = los.distortion_matrix_los_from(
            distortion_matrix_od=matrix(0.0, *od, 0.0),
            distortion_matrix_os=matrix(0.0, *os, 0.0),
            distortion_matrix_ds=matrix(0.0, *ds, 0.0),
        )
        gamma_los = los.gamma_los_first_order_from(
            gamma_od=od, gamma_os=os, gamma_ds=ds
        )
        return np.abs(a_los - matrix(0.0, *gamma_los, 0.0)).max()

    assert error(1.0) > 1.0e-4
    assert error(0.5) / error(1.0) == pytest.approx(0.25, abs=0.02)
    assert error(0.25) / error(0.5) == pytest.approx(0.25, abs=0.01)


def test__rotated_axes__shears_are_spin_2_and_convergence_and_rotation_are_scalars():
    phi = np.deg2rad(25.0)
    cos, sin = np.cos(phi), np.sin(phi)

    # The (y,x) components of a vector on axes turned anticlockwise by phi.
    rotation = np.array([[cos, -sin], [sin, cos]])

    def rotated(values):
        kappa, gamma_1, gamma_2, omega = values
        gamma = (gamma_1 + 1j * gamma_2) * np.exp(-2j * phi)
        return kappa, gamma.real, gamma.imag, omega

    matrices = [los.distortion_matrix_from(*values) for values in (OD, OS, DS)]
    matrices_rotated = [
        los.distortion_matrix_from(*rotated(values)) for values in (OD, OS, DS)
    ]

    for a, a_rotated in zip(matrices, matrices_rotated):
        assert a_rotated == pytest.approx(rotation @ a @ rotation.T, abs=1.0e-15)

    values_los = los.convergence_shear_rotation_from(
        los.distortion_matrix_los_from(*matrices)
    )
    values_los_rotated = los.convergence_shear_rotation_from(
        los.distortion_matrix_los_from(*matrices_rotated)
    )

    assert values_los_rotated == pytest.approx(rotated(values_los), abs=1.0e-14)


def test__reflected_coordinates__gamma_2_and_omega_change_sign():
    reflection = np.diag([1.0, -1.0])  # x -> -x

    def reflected(values):
        kappa, gamma_1, gamma_2, omega = values
        return kappa, gamma_1, -gamma_2, -omega

    matrices = [los.distortion_matrix_from(*values) for values in (OD, OS, DS)]
    matrices_reflected = [
        los.distortion_matrix_from(*reflected(values)) for values in (OD, OS, DS)
    ]

    for a, a_reflected in zip(matrices, matrices_reflected):
        assert a_reflected == pytest.approx(reflection @ a @ reflection, abs=1.0e-15)

    values_los = los.convergence_shear_rotation_from(
        los.distortion_matrix_los_from(*matrices)
    )

    assert los.convergence_shear_rotation_from(
        los.distortion_matrix_los_from(*matrices_reflected)
    ) == pytest.approx(reflected(values_los), abs=1.0e-14)


def test__reduced_and_unreduced_shear():
    assert los.reduced_shear_from(unreduced_shear=0.04, kappa=0.2) == pytest.approx(
        0.05, abs=1.0e-15
    )
    assert los.unreduced_shear_from(reduced_shear=0.05, kappa=0.2) == pytest.approx(
        0.04, abs=1.0e-15
    )

    unreduced = np.array([0.03, -0.05])
    reduced = los.reduced_shear_from(unreduced_shear=unreduced, kappa=0.2)

    assert 0.8 * matrix(0.0, *reduced, 0.0) == pytest.approx(
        matrix(0.2, *unreduced, 0.0), abs=1.0e-15
    )


@pytest.mark.parametrize("redshift", [0.1, 0.3, 0.49])
def test__shear_ratios__perturber_in_front_of_the_lens(redshift, cosmology):
    chi_p, chi_l, chi_s = map(comoving, (redshift, 0.5, 2.0))

    assert los.shear_ratio_od_from(
        redshift_perturber=redshift,
        redshift_lens=0.5,
        redshift_source=2.0,
        cosmology=cosmology,
    ) == pytest.approx((chi_l - chi_p) * chi_s / (chi_l * (chi_s - chi_p)), rel=1.0e-6)

    assert (
        los.shear_ratio_ds_from(
            redshift_perturber=redshift,
            redshift_lens=0.5,
            redshift_source=2.0,
            cosmology=cosmology,
        )
        == 0.0
    )


@pytest.mark.parametrize("redshift", [0.51, 1.0, 1.9])
def test__shear_ratios__perturber_behind_the_lens(redshift, cosmology):
    chi_p, chi_l, chi_s = map(comoving, (redshift, 0.5, 2.0))

    assert los.shear_ratio_ds_from(
        redshift_perturber=redshift,
        redshift_lens=0.5,
        redshift_source=2.0,
        cosmology=cosmology,
    ) == pytest.approx((chi_p - chi_l) * chi_s / (chi_p * (chi_s - chi_l)), rel=1.0e-6)

    assert (
        los.shear_ratio_od_from(
            redshift_perturber=redshift,
            redshift_lens=0.5,
            redshift_source=2.0,
            cosmology=cosmology,
        )
        == 0.0
    )


def test__shear_ratios__perturber_at_the_lens_redshift__both_zero(cosmology):
    for func in (los.shear_ratio_od_from, los.shear_ratio_ds_from):
        assert (
            func(
                redshift_perturber=0.5,
                redshift_lens=0.5,
                redshift_source=2.0,
                cosmology=cosmology,
            )
            == 0.0
        )


@pytest.mark.parametrize(
    "perturber, lens, source, name",
    [
        (0.3, 0.0, 2.0, "redshift_lens"),
        (0.3, -0.5, 2.0, "redshift_lens"),
        (0.3, 2.0, 2.0, "redshift_lens"),
        (0.3, 2.5, 2.0, "redshift_lens"),
        (0.3, float("nan"), 2.0, "redshift_lens"),
        (0.0, 0.5, 2.0, "redshift_perturber"),
        (2.0, 0.5, 2.0, "redshift_perturber"),
        (2.5, 0.5, 2.0, "redshift_perturber"),
    ],
)
def test__shear_ratios__invalid_redshifts_raise(
    perturber, lens, source, name, cosmology
):
    for func in (los.shear_ratio_od_from, los.shear_ratio_ds_from):
        with pytest.raises(exc.GalaxyException, match=name):
            func(
                redshift_perturber=perturber,
                redshift_lens=lens,
                redshift_source=source,
                cosmology=cosmology,
            )
