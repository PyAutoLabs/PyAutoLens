import copy
import json

import numpy as np
import pytest

import autolens as al

from autonerves.dictable import from_json, output_to_json

from autolens import exc
from autolens.lens.line_of_sight.prediction import (
    shear_ratio_ds_from,
    shear_ratio_od_from,
)

Z_LENS = 0.5
Z_SOURCE = 1.0

SIGHT_LINES = ("od", "os", "ds", "los")

# The (redshift, centre, einstein_radius) of perturbers in front of, at and behind the lens.
FRONT = [(0.2, (14.0, 9.0), 1.2), (0.35, (-11.0, 13.0), 1.0)]
LENS_PLANE = [(0.5, (5.0, -16.0), 1.3)]
BEHIND = [(0.7, (-15.0, -8.0), 1.1), (0.85, (12.0, -10.0), 0.9)]


def perturbers_from(values, scale=1.0):
    return [
        al.Galaxy(
            redshift=redshift,
            mass=al.mp.IsothermalSph(centre=centre, einstein_radius=scale * radius),
        )
        for redshift, centre, radius in values
    ]


def prediction_from(perturbers, **kwargs):
    return al.LineOfSightPrediction(
        perturbers=perturbers,
        redshift_lens=Z_LENS,
        redshift_source=Z_SOURCE,
        **kwargs,
    )


def shear_of(field, sight_line):
    shear = getattr(field, f"shear_{sight_line}")
    return np.array([shear.gamma_1, shear.gamma_2])


@pytest.fixture(name="prediction")
def make_prediction():
    return prediction_from(
        perturbers_from(FRONT + LENS_PLANE + BEHIND), position=(0.4, -0.3)
    )


@pytest.fixture(name="lens")
def make_lens():
    return al.Galaxy(
        redshift=Z_LENS,
        mass=al.mp.Isothermal(
            centre=(0.1, -0.2), ell_comps=(0.1, 0.15), einstein_radius=1.2
        ),
    )


@pytest.fixture(name="source")
def make_source():
    return al.Galaxy(redshift=Z_SOURCE, bulge=al.lp.SersicSph())


### Ratios ###


@pytest.fixture(name="cosmology")
def make_cosmology():
    """An Einstein-de Sitter universe, whose distances have a closed form."""
    return al.cosmo.FlatLambdaCDM(H0=70.0, Om0=1.0, Tcmb0=0.0, Neff=0.0, m_nu=0.0)


def comoving(redshift):
    return 1.0 - 1.0 / np.sqrt(1.0 + redshift)


def ratios_from(redshift_perturber, redshift_lens, redshift_source, cosmology):
    return tuple(
        ratio_from(
            redshift_perturber=redshift_perturber,
            redshift_lens=redshift_lens,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )
        for ratio_from in (shear_ratio_od_from, shear_ratio_ds_from)
    )


@pytest.mark.parametrize("redshift", [0.1, 0.3, 0.49])
def test__shear_ratios__perturber_in_front_of_the_lens(redshift, cosmology):
    chi_p, chi_l, chi_s = map(comoving, (redshift, 0.5, 2.0))

    ratio_od, ratio_ds = ratios_from(redshift, 0.5, 2.0, cosmology)

    assert ratio_od == pytest.approx(
        (chi_l - chi_p) * chi_s / (chi_l * (chi_s - chi_p)), rel=1.0e-6
    )
    assert ratio_ds == 0.0


@pytest.mark.parametrize("redshift", [0.51, 1.0, 1.9])
def test__shear_ratios__perturber_behind_the_lens(redshift, cosmology):
    chi_p, chi_l, chi_s = map(comoving, (redshift, 0.5, 2.0))

    ratio_od, ratio_ds = ratios_from(redshift, 0.5, 2.0, cosmology)

    assert ratio_od == 0.0
    assert ratio_ds == pytest.approx(
        (chi_p - chi_l) * chi_s / (chi_p * (chi_s - chi_l)), rel=1.0e-6
    )


def test__shear_ratios__perturber_at_the_lens_redshift__both_zero(cosmology):
    assert ratios_from(0.5, 0.5, 2.0, cosmology) == (0.0, 0.0)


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
    for ratio_from in (shear_ratio_od_from, shear_ratio_ds_from):
        with pytest.raises(exc.GalaxyException, match=name):
            ratio_from(
                redshift_perturber=perturber,
                redshift_lens=lens,
                redshift_source=source,
                cosmology=cosmology,
            )


### Full multi-plane ray tracing ###


def traced_from(galaxies, position, redshift):
    """Where the ray observed at `position` crosses the plane at a redshift."""
    tracer = al.Tracer(galaxies=galaxies)
    plane_index = tracer.plane_redshifts.index(redshift)

    return tracer.traced_grid_2d_list_from(
        grid=al.Grid2DIrregular(values=[tuple(position)])
    )[plane_index].array[0]


def derivative_from(func, step=1.0e-3):
    """The matrix d(func) / d(vector) at the vector zero, by central differences."""
    return np.array(
        [(func(offset) - func(-offset)) / (2.0 * step) for offset in step * np.eye(2)]
    ).T


def ray_traced_matrices_from(perturbers, position):
    """The (y,x) matrices A_od, A_os, A_ds and A_LOS of full multi-plane ray tracing through the perturbers."""
    position = np.array(position)
    source = al.Galaxy(redshift=Z_SOURCE)
    galaxies = perturbers + [al.Galaxy(redshift=Z_LENS), source]

    matrix_od, matrix_os = (
        derivative_from(
            lambda offset: traced_from(galaxies, position + offset, redshift)
        )
        for redshift in (Z_LENS, Z_SOURCE)
    )

    # A_ds is the distortion of light which leaves one point of the lens plane in different directions and travels to
    # the source, so it depends only on the perturbers behind the lens. A deflection by `offset` in the lens plane
    # changes the direction of a ray but not where it leaves that plane. If nothing is behind the lens it moves the
    # source position by -offset, and the perturbers distort this to -A_ds offset. A mass sheet with kappa = 1 and its
    # centre at crossing - offset deflects the ray which crosses the lens plane at `crossing` by exactly `offset`. No
    # distance ratio or Hessian of the code under test is used.
    crossing = traced_from(galaxies, position, Z_LENS)

    def source_position_from(offset):
        sheet = al.mp.MassSheet(centre=tuple(crossing - offset), kappa=1.0)

        return traced_from(
            perturbers + [al.Galaxy(redshift=Z_LENS, sheet=sheet), source],
            position,
            Z_SOURCE,
        )

    matrix_ds = -derivative_from(source_position_from)

    return {
        "od": matrix_od,
        "os": matrix_os,
        "ds": matrix_ds,
        "los": matrix_od.T @ np.linalg.inv(matrix_ds) @ matrix_os,
    }


def shear_and_convergence_from(matrix):
    """The (gamma_1, gamma_2, kappa) of a matrix 1 - Gamma on (y,x) vectors."""
    return np.array(
        [
            0.5 * (matrix[0, 0] - matrix[1, 1]),
            -0.5 * (matrix[0, 1] + matrix[1, 0]),
            1.0 - 0.5 * (matrix[0, 0] + matrix[1, 1]),
        ]
    )


@pytest.mark.parametrize("position", [(0.0, 0.0), (1.5, -2.0)])
def test__agrees_with_multi_plane_ray_tracing_to_first_order(position):
    """
    The prediction leaves out products of perturbers, so its error falls by four when their masses are halved.

    The masses are small because terms of third order change the ratio at larger ones.
    """
    values = FRONT + LENS_PLANE + BEHIND

    def errors_from(scale):
        perturbers = perturbers_from(values, scale=scale)
        truth = ray_traced_matrices_from(perturbers, position=position)

        prediction = prediction_from(perturbers, position=position)
        shears = prediction.shears_from()
        convergences = prediction.convergences_from()

        errors = {
            name: np.abs(
                np.append(shears[name].sum(axis=0), convergences[name].sum())
                - shear_and_convergence_from(matrix)
            )
            for name, matrix in truth.items()
        }

        errors["gamma_los"] = np.abs(
            np.array(prediction.gamma_los)
            - shear_and_convergence_from(truth["los"])[:2]
        )

        return {
            **{f"shear {name}": error[:2].max() for name, error in errors.items()},
            **{f"kappa {name}": errors[name][2] for name in SIGHT_LINES},
        }

    errors = [errors_from(scale) for scale in (0.125, 0.0625, 0.03125)]

    for name in errors[0]:
        coarse, middle, fine = (error[name] for error in errors)

        assert coarse < 5.0e-4, name
        assert coarse / middle == pytest.approx(4.0, rel=0.1), name
        assert middle / fine == pytest.approx(4.0, rel=0.1), name


### Multi-plane totals ###


def point_masses_from(values):
    """Point masses, which have the same shears on a straight path from the origin as those of `perturbers_from`."""
    return [
        al.Galaxy(
            redshift=redshift,
            mass=al.mp.PointMass(
                centre=centre, einstein_radius=np.sqrt(0.5 * radius * np.hypot(*centre))
            ),
        )
        for redshift, centre, radius in values
    ]


def multi_plane_matrices_from(prediction):
    """The (y,x) matrices with the convergences, unreduced shears and rotations of `multi_plane_from`."""
    matrices = {}

    for name, values in prediction.multi_plane_from().items():
        gamma_1, gamma_2 = values["shear"]
        kappa, omega = values["convergence"], values["omega"]

        matrices[name] = np.array(
            [
                [1.0 - kappa + gamma_1, -gamma_2 - omega],
                [-gamma_2 + omega, 1.0 - kappa - gamma_1],
            ]
        )

    return matrices


def first_order_matrices_from(prediction):
    """The (y,x) matrices with the summed first-order convergences and shears."""
    shears = prediction.shears_from()
    convergences = prediction.convergences_from()

    return {
        name: (1.0 - convergences[name].sum()) * np.eye(2)
        + np.array([[gamma_1, -gamma_2], [-gamma_2, -gamma_1]])
        for name in SIGHT_LINES
        for gamma_1, gamma_2 in [shears[name].sum(axis=0)]
    }


def assert_matrices_agree(matrices, expected, tolerance):
    assert tuple(matrices) == SIGHT_LINES

    for name in SIGHT_LINES:
        np.testing.assert_allclose(
            matrices[name], expected[name], rtol=0.0, atol=tolerance, err_msg=name
        )


@pytest.mark.parametrize("profiles_from", [point_masses_from, perturbers_from])
@pytest.mark.parametrize("position", [(0.0, 0.0), (1.5, -2.0)])
def test__multi_plane__agrees_with_multi_plane_ray_tracing(profiles_from, position):
    """The finite differences of the rays have an error of step^2 / 6 times the third derivative of the deflections."""
    perturbers = profiles_from(FRONT + LENS_PLANE + BEHIND)
    prediction = prediction_from(perturbers, position=position)

    truth = ray_traced_matrices_from(perturbers, position=position)

    assert_matrices_agree(
        multi_plane_matrices_from(prediction), truth, tolerance=1.0e-9
    )

    # The test is sensitive to the terms which the first-order values leave out.
    first_order = first_order_matrices_from(prediction)

    for name in SIGHT_LINES:
        assert np.abs(first_order[name] - truth[name]).max() > 1.0e-4, name

    values = prediction.multi_plane_from()

    if profiles_from is perturbers_from:
        assert 0.1 < values["los"]["convergence"] < 0.3

    # A_LOS is symmetric, because the deflections of every plane are gradients. Without the transpose of A_od its
    # rotation would be about twice that of A_od, which is far larger than the tolerances.
    assert abs(values["od"]["omega"]) > 1.0e-6
    assert values["los"]["omega"] == pytest.approx(0.0, abs=1.0e-12)

    for name in SIGHT_LINES:
        assert values[name]["reduced_shear"] == pytest.approx(
            values[name]["shear"] / (1.0 - values[name]["convergence"]), abs=1.0e-14
        )


def test__multi_plane__first_order_limit():
    """The first-order values leave out products of perturbers, so the difference falls by four per halving of mass."""

    def differences_from(scale):
        prediction = prediction_from(
            perturbers_from(FRONT + LENS_PLANE + BEHIND, scale=scale),
            position=(1.5, -2.0),
        )
        matrices = multi_plane_matrices_from(prediction)
        first_order = first_order_matrices_from(prediction)

        return [
            np.abs(matrices[name] - first_order[name]).max() for name in SIGHT_LINES
        ]

    coarse, middle, fine = map(differences_from, (0.125, 0.0625, 0.03125))

    assert np.divide(coarse, middle) == pytest.approx(4.0, rel=0.1)
    assert np.divide(middle, fine) == pytest.approx(4.0, rel=0.05)


def test__multi_plane__no_perturbers__zeros():
    for perturbers in ([], [al.Galaxy(redshift=0.3), al.MassField(redshift=0.7)]):
        values = prediction_from(perturbers, position=(0.4, -0.3)).multi_plane_from()

        assert tuple(values) == SIGHT_LINES

        for name in SIGHT_LINES:
            assert values[name]["shear"].shape == (2,)
            assert values[name]["reduced_shear"].shape == (2,)

            for value in values[name].values():
                assert not np.any(value)


@pytest.mark.parametrize(
    "values, sight_lines",
    [
        (FRONT[:1], ("od", "os")),
        (LENS_PLANE, ("os",)),
        (BEHIND[:1], ("os", "ds")),
        # Perturbers at one redshift do not act on each other, so they behave like a single perturber.
        ([FRONT[0], (0.2, (-9.0, 11.0), 0.7)], ("od", "os")),
        ([LENS_PLANE[0], (0.5, (-9.0, 11.0), 0.7)], ("os",)),
        ([BEHIND[0], (0.7, (-9.0, 11.0), 0.7)], ("os", "ds")),
    ],
)
def test__multi_plane__one_plane_of_perturbers(values, sight_lines):
    """The matrices of one plane of perturbers are exact at first order, except for their product A_LOS."""
    prediction = prediction_from(perturbers_from(values), position=(0.4, -0.3))

    matrices = multi_plane_matrices_from(prediction)
    expected = first_order_matrices_from(prediction)

    expected["los"] = expected["od"].T @ np.linalg.inv(expected["ds"]) @ expected["os"]

    assert_matrices_agree(matrices, expected, tolerance=1.0e-13)

    for name in ("od", "os", "ds"):
        assert (np.abs(matrices[name] - np.eye(2)).max() > 1.0e-3) == (
            name in sight_lines
        )


def test__multi_plane__input_order_does_not_matter(prediction):
    # The last perturber has the redshift of the first.
    perturbers = prediction.perturbers + perturbers_from([(0.2, (-9.0, 11.0), 0.7)])

    expected = multi_plane_matrices_from(
        prediction_from(perturbers, position=prediction.position)
    )

    for order in ([5, 4, 3, 2, 1, 0], [3, 0, 4, 2, 5, 1]):
        shuffled = prediction_from(
            [perturbers[index] for index in order], position=prediction.position
        )

        assert_matrices_agree(
            multi_plane_matrices_from(shuffled), expected, tolerance=1.0e-14
        )


def test__multi_plane__mass_field_perturber():
    components = {
        "shear": al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.05),
        "sheet": al.mp.MassSheet(centre=(3.0, 1.0), kappa=0.04),
    }
    halos = perturbers_from(FRONT + BEHIND)
    position = (0.4, -0.3)

    prediction = prediction_from(
        [al.MassField(redshift=0.3, **components)] + halos, position=position
    )

    assert_matrices_agree(
        multi_plane_matrices_from(prediction),
        ray_traced_matrices_from(
            [al.Galaxy(redshift=0.3, **components)] + halos, position=position
        ),
        tolerance=1.0e-9,
    )


### Configurations of perturbers ###


def test__no_perturbers__no_shear(lens, source):
    massless = [al.Galaxy(redshift=0.3), al.MassField(redshift=0.7)]

    for perturbers in ([], massless, perturbers_from(FRONT + BEHIND, scale=0.0)):
        prediction = prediction_from(perturbers)

        shears = prediction.shears_from()
        convergences = prediction.convergences_from()

        assert tuple(shears) == tuple(convergences) == SIGHT_LINES

        for name in SIGHT_LINES:
            assert shears[name].shape == (len(perturbers), 2)
            assert convergences[name].shape == (len(perturbers),)
            assert not shears[name].any()
            assert not convergences[name].any()

        assert prediction.gamma_los == (0.0, 0.0)

    grid = al.Grid2DIrregular(values=[(0.3, -1.1), (1.4, 0.2)])

    assert prediction_from([]).tracer_from(
        galaxies=[lens, source]
    ).traced_grid_2d_list_from(grid=grid)[-1].array == pytest.approx(
        al.Tracer(galaxies=[lens, source])
        .traced_grid_2d_list_from(grid=grid)[-1]
        .array,
        abs=1.0e-12,
    )


@pytest.mark.parametrize(
    "values, non_zero", [(FRONT, "od"), (BEHIND, "ds"), (LENS_PLANE, None)]
)
def test__perturbers_in_one_region(values, non_zero):
    prediction = prediction_from(perturbers_from(values))

    for sight_lines in (prediction.shears_from(), prediction.convergences_from()):
        assert (sight_lines["os"] != 0.0).all()

        for name in ("od", "ds"):
            if name == non_zero:
                # The ratios are between zero and one.
                assert (sight_lines[name] / sight_lines["os"] > 0.01).all()
                assert (sight_lines[name] / sight_lines["os"] < 1.0).all()
            else:
                assert (sight_lines[name] == 0.0).all()

        sign = {"od": 1.0, "ds": -1.0, None: 0.0}[non_zero]

        assert sight_lines["los"] == pytest.approx(
            sight_lines["os"] + sign * sight_lines[non_zero or "od"], abs=1.0e-14
        )


def test__singular_isothermal_sphere__analytic_values(cosmology):
    """The shear of an isothermal sphere is tangential, with gamma = kappa = einstein_radius / (2 distance)."""
    chi_p, chi_l, chi_s = map(comoving, (0.2, Z_LENS, Z_SOURCE))
    ratio_od = (chi_l - chi_p) * chi_s / (chi_l * (chi_s - chi_p))

    position = np.array([0.4, -0.3])

    for angle, (gamma_1, gamma_2) in ((0.0, (-1.0, 0.0)), (45.0, (0.0, -1.0))):
        offset = 12.0 * np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])

        prediction = prediction_from(
            perturbers_from([(0.2, tuple(position + offset), 1.2)]),
            position=tuple(position),
            cosmology=cosmology,
        )

        # A mass on the x-axis stretches images along the y-axis, which is a negative gamma_1: its potential
        # einstein_radius * |theta - centre| has second derivatives H_xx = 0 and H_yy = einstein_radius / distance.
        expected = 0.05 * np.array([[gamma_1, gamma_2]])

        assert prediction.shears_from()["os"] == pytest.approx(expected, abs=1.0e-7)
        assert prediction.shears_from()["od"] == pytest.approx(
            ratio_od * expected, abs=1.0e-7
        )
        assert prediction.convergences_from()["os"] == pytest.approx(0.05, abs=1.0e-7)


def test__external_shear_and_mass_sheet_perturber():
    """The (gamma_1, gamma_2) of the prediction are those of `ExternalShear`."""
    field = al.MassField(
        redshift=Z_LENS,
        shear=al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.05),
        sheet=al.mp.MassSheet(centre=(3.0, 1.0), kappa=0.02),
    )
    prediction = prediction_from([field], position=(0.4, -0.3))

    assert prediction.gamma_los == pytest.approx((0.03, -0.05), abs=1.0e-9)
    assert prediction.convergences_from()["los"] == pytest.approx(0.02, abs=1.0e-9)


def test__perturbers_which_cancel():
    """Equal masses at the same distance and 90 degrees apart have opposite shears, but their convergences add."""
    prediction = prediction_from(
        perturbers_from([(0.3, (0.0, 12.0), 1.2), (0.3, (12.0, 0.0), 1.2)])
    )

    for name in ("od", "os", "los"):
        shears = prediction.shears_from()[name]

        assert np.abs(shears).max() > 1.0e-2
        assert shears.sum(axis=0) == pytest.approx(0.0, abs=1.0e-8)

    assert prediction.gamma_los == pytest.approx((0.0, 0.0), abs=1.0e-8)
    assert prediction.convergences_from()["os"].sum() == pytest.approx(0.1, abs=1.0e-7)


def test__additive(prediction):
    singles = [
        prediction_from([perturber], position=prediction.position)
        for perturber in prediction.perturbers
    ]

    for name in SIGHT_LINES:
        assert prediction.shears_from()[name] == pytest.approx(
            np.concatenate([single.shears_from()[name] for single in singles]),
            abs=1.0e-14,
        )

    assert prediction.gamma_los == pytest.approx(
        np.sum([single.gamma_los for single in singles], axis=0), abs=1.0e-14
    )

    # Profiles of one perturber add like separate perturbers.
    first, second = perturbers_from([FRONT[0], (0.2, (-9.0, 11.0), 0.7)])
    together = al.Galaxy(redshift=0.2, first=first.mass, second=second.mass)

    assert prediction_from([together]).gamma_los == pytest.approx(
        prediction_from([first, second]).gamma_los, abs=1.0e-9
    )


def test__rotation_and_reflection():
    """A rotation by an angle rotates the shear by twice the angle, and a reflection in the x-axis flips gamma_2."""

    def shears_from(transform, angle_sign=1.0, angle=0.0):
        perturbers = []

        for redshift, centre, radius in FRONT + LENS_PLANE + BEHIND:
            ell_angle = 2.0 * (angle_sign * 0.4 + angle)

            perturbers.append(
                al.Galaxy(
                    redshift=redshift,
                    mass=al.mp.Isothermal(
                        centre=tuple(transform @ centre),
                        ell_comps=(0.2 * np.sin(ell_angle), 0.2 * np.cos(ell_angle)),
                        einstein_radius=radius,
                    ),
                )
            )

        return prediction_from(
            perturbers, position=tuple(transform @ (0.4, -0.3))
        ).shears_from()

    shears = shears_from(np.eye(2))

    angle = np.radians(25.0)
    cos, sin = np.cos(angle), np.sin(angle)

    # The matrices act on (y,x) vectors, and the rotation is counter-clockwise.
    rotated = shears_from(np.array([[cos, sin], [-sin, cos]]), angle=angle)
    reflected = shears_from(np.diag([-1.0, 1.0]), angle_sign=-1.0)

    cos_2, sin_2 = np.cos(2.0 * angle), np.sin(2.0 * angle)

    for name in SIGHT_LINES:
        gamma_1, gamma_2 = shears[name].T

        assert rotated[name] == pytest.approx(
            np.stack(
                [
                    cos_2 * gamma_1 - sin_2 * gamma_2,
                    sin_2 * gamma_1 + cos_2 * gamma_2,
                ],
                axis=1,
            ),
            abs=1.0e-8,
        )
        assert reflected[name] == pytest.approx(
            np.stack([gamma_1, -gamma_2], axis=1), abs=1.0e-8
        )


def test__position__only_the_offset_from_the_perturbers_matters(prediction):
    shift = np.array([2.0, 3.0])

    shifted = prediction_from(
        perturbers_from(
            [
                (redshift, tuple(shift + centre), radius)
                for redshift, centre, radius in FRONT + LENS_PLANE + BEHIND
            ]
        ),
        position=tuple(shift + prediction.position),
    )
    elsewhere = prediction_from(prediction.perturbers, position=shifted.position)

    assert shifted.gamma_los == pytest.approx(prediction.gamma_los, abs=1.0e-9)
    assert elsewhere.gamma_los != pytest.approx(prediction.gamma_los, abs=1.0e-3)


def test__convergence_is_that_of_the_profiles():
    position = (0.4, -0.3)
    perturbers = [
        al.Galaxy(
            redshift=redshift,
            mass=al.mp.PowerLaw(
                centre=centre,
                ell_comps=(0.1, -0.2),
                einstein_radius=radius,
                slope=1.8,
            ),
        )
        for redshift, centre, radius in FRONT + LENS_PLANE + BEHIND
    ]
    grid = al.Grid2DIrregular(values=[position])

    assert prediction_from(perturbers, position=position).convergences_from()[
        "os"
    ] == pytest.approx(
        np.array([p.convergence_2d_from(grid=grid).array[0] for p in perturbers]),
        rel=1.0e-5,
    )


### Fields and tracers ###


def test__fields(prediction):
    shears = prediction.shears_from()
    field = prediction.field_from()

    assert type(field) is al.LineOfSightField
    assert field.redshift == Z_LENS

    for name in ("od", "os", "ds"):
        assert shear_of(field, name) == pytest.approx(
            shears[name].sum(axis=0), abs=1.0e-15
        )

    assert field.gamma_los == prediction.gamma_los
    assert prediction.gamma_los == pytest.approx(shears["los"].sum(axis=0), abs=1.0e-15)

    minimal = prediction.minimal_field_from()
    expected = field.minimal_field_from()

    assert type(minimal) is al.LineOfSightMinimalField
    assert minimal.gamma_los == expected.gamma_los
    assert minimal.omega_los == expected.omega_los
    np.testing.assert_array_equal(shear_of(minimal, "od"), shear_of(field, "od"))

    # The shear of the minimal field is exact, so it has terms of second order.
    difference = np.abs(np.subtract(minimal.gamma_los, prediction.gamma_los)).max()

    assert 1.0e-6 < difference < 1.0e-2


def test__tracer_from(prediction, lens, source, cosmology):
    prediction = prediction_from(prediction.perturbers, cosmology=cosmology)
    tracer = prediction.tracer_from(galaxies=[lens, source])

    assert tracer.galaxies == [lens, source]
    assert tracer.cosmology is cosmology
    assert tracer.total_planes == 2
    assert len(tracer.fields) == 1
    assert tracer.fields[0].gamma_los == prediction.gamma_los

    # The order of the galaxies does not matter.
    prediction.tracer_from(galaxies=[source, lens])


def test__tracer_from__perturber_in_the_galaxies__raises(prediction, lens, source):
    companion = prediction.perturbers[2]
    merged = al.Galaxy(
        redshift=Z_LENS, mass=lens.mass, companion=copy.deepcopy(companion.mass)
    )

    for galaxies in (
        [lens, companion, source],
        [lens, copy.deepcopy(companion), source],
        [lens, perturbers_from(LENS_PLANE)[0], source],
        [merged, source],
        [lens, prediction.perturbers[0], source],
    ):
        with pytest.raises(exc.LineOfSightException, match="counted twice"):
            prediction.tracer_from(galaxies=galaxies)

    # A perturber without mass can only be found by its identity.
    massless = al.Galaxy(redshift=Z_LENS)

    with pytest.raises(exc.LineOfSightException, match="counted twice"):
        prediction_from([massless]).tracer_from(galaxies=[lens, massless, source])


def test__tracer_from__similar_galaxies_are_not_duplicates(prediction, source):
    mass = prediction.perturbers[0].mass

    for galaxy in (
        # An equal profile at a different redshift.
        al.Galaxy(redshift=Z_LENS, mass=copy.deepcopy(mass)),
        # A different profile at the redshift of a perturber.
        al.Galaxy(
            redshift=Z_LENS,
            mass=al.mp.IsothermalSph(centre=LENS_PLANE[0][1], einstein_radius=1.4),
        ),
    ):
        prediction.tracer_from(galaxies=[galaxy, source])


def test__tracer_from__wrong_source_redshift__raises(prediction, lens, source):
    for galaxies in (
        [lens],
        [lens, al.Galaxy(redshift=0.9)],
        [lens, source, al.Galaxy(redshift=2.0)],
    ):
        with pytest.raises(exc.LineOfSightException, match="scaled to a source"):
            prediction.tracer_from(galaxies=galaxies)


### Invalid inputs ###


@pytest.mark.parametrize(
    "perturber, lens, source, name",
    [
        (0.3, 0.0, 1.0, "redshift_lens"),
        (0.3, 1.0, 1.0, "redshift_lens"),
        (0.3, 1.5, 1.0, "redshift_lens"),
        (None, 1.5, 1.0, "redshift_lens"),
        (0.0, 0.5, 1.0, "redshift_perturber"),
        (1.0, 0.5, 1.0, "redshift_perturber"),
        (1.2, 0.5, 1.0, "redshift_perturber"),
    ],
)
def test__invalid_redshifts__raise(perturber, lens, source, name):
    perturbers = [] if perturber is None else [al.Galaxy(redshift=perturber)]

    with pytest.raises(exc.GalaxyException, match=name):
        al.LineOfSightPrediction(
            perturbers=perturbers, redshift_lens=lens, redshift_source=source
        )


def test__invalid_perturbers__raise():
    shear = al.mp.ExternalShear(gamma_1=0.01)
    galaxy = al.Galaxy(redshift=0.3)

    for perturber in (
        al.LineOfSightField(redshift=Z_LENS, shear_od=shear),
        al.LineOfSightMinimalField(redshift=Z_LENS, shear_los=shear),
        al.mp.IsothermalSph(),
        None,
    ):
        with pytest.raises(exc.GalaxyException, match="index 1"):
            prediction_from([galaxy, perturber])

    for perturbers in (galaxy, None, "galaxy"):
        with pytest.raises(exc.GalaxyException, match="must be a list"):
            prediction_from(perturbers)


### JAX and serialisation ###


def test__jax__jit_and_gradient():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    values = [FRONT[0], LENS_PLANE[0], BEHIND[0]]
    radii = np.array([radius for _, _, radius in values])

    def prediction_of(radii):
        return prediction_from(
            perturbers_from(
                [(z, centre, radius) for (z, centre, _), radius in zip(values, radii)]
            ),
            position=(0.4, -0.3),
        )

    def minimal_values_from(radii, xp=np):
        minimal = prediction_of(radii).minimal_field_from(xp=xp)

        return xp.array([*minimal.gamma_los, minimal.omega_los])

    @jax.jit
    def jitted(radii):
        prediction = prediction_of(radii)

        return (
            prediction.shears_from(xp=jnp),
            prediction.convergences_from(xp=jnp),
            prediction.field_from(xp=jnp).gamma_los,
            minimal_values_from(radii, xp=jnp),
            jax.jacrev(minimal_values_from)(radii, xp=jnp),
        )

    shears, convergences, gamma_los, minimal_values, gradients = jitted(radii)

    prediction = prediction_of(radii)

    for name in SIGHT_LINES:
        assert np.asarray(shears[name]) == pytest.approx(
            prediction.shears_from()[name], abs=1.0e-8
        )
        assert np.asarray(convergences[name]) == pytest.approx(
            prediction.convergences_from()[name], abs=1.0e-8
        )

    assert np.asarray(gamma_los) == pytest.approx(prediction.gamma_los, abs=1.0e-8)
    assert np.asarray(minimal_values) == pytest.approx(
        minimal_values_from(radii), abs=1.0e-8
    )

    # The gradients with respect to the mass of every perturber, with one row for each of gamma_1, gamma_2 and omega.
    finite_differences = np.array(
        [
            (minimal_values_from(radii + step) - minimal_values_from(radii - step))
            / 0.02
            for step in 0.01 * np.eye(3)
        ]
    ).T

    assert np.isfinite(gradients).all()
    assert np.abs(gradients[:2]).min() > 1.0e-4
    assert np.asarray(gradients) == pytest.approx(finite_differences, abs=1.0e-7)


def test__multi_plane__jax__jit_and_gradient():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    values = FRONT + BEHIND[:1]
    radii = np.array([radius for _, _, radius in values])

    def multi_plane_of(radii, xp=np):
        return prediction_from(
            perturbers_from(
                [(z, centre, radius) for (z, centre, _), radius in zip(values, radii)]
            ),
            position=(0.4, -0.3),
        ).multi_plane_from(xp=xp)

    def values_from(radii, xp=np):
        values = multi_plane_of(radii, xp=xp)

        return xp.array(
            [
                *values["los"]["reduced_shear"],
                values["los"]["convergence"],
                values["od"]["omega"],
            ]
        )

    @jax.jit
    def jitted(radii):
        return (
            multi_plane_of(radii, xp=jnp),
            jax.jacrev(values_from)(radii, xp=jnp),
        )

    result, gradients = jitted(radii)
    expected = multi_plane_of(radii)

    for name in SIGHT_LINES:
        assert set(result[name]) == set(expected[name])

        for key, value in expected[name].items():
            assert np.asarray(result[name][key]) == pytest.approx(value, abs=1.0e-9)

    finite_differences = np.array(
        [
            (values_from(radii + step) - values_from(radii - step)) / 0.02
            for step in 0.01 * np.eye(len(radii))
        ]
    ).T

    assert np.isfinite(gradients).all()
    assert np.abs(gradients[:3]).min() > 1.0e-4
    assert np.asarray(gradients) == pytest.approx(finite_differences, abs=1.0e-6)


def test__multi_plane__traced_redshift__raises():
    """The perturbers are ordered by redshift, so it must be known. The first-order values do not need the order."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def prediction_of(redshift):
        return prediction_from(
            perturbers_from([(redshift, *FRONT[0][1:]), FRONT[1]]), position=(0.4, -0.3)
        )

    gamma_los = jax.jit(
        lambda redshift: jnp.array(prediction_of(redshift).field_from(xp=jnp).gamma_los)
    )(0.2)

    assert np.asarray(gamma_los) == pytest.approx(
        prediction_of(0.2).gamma_los, abs=1.0e-8
    )

    with pytest.raises(exc.GalaxyException, match="orders the perturbers by redshift"):
        jax.jit(lambda redshift: prediction_of(redshift).multi_plane_from(xp=jnp))(0.2)


def test__json_round_trip(prediction, cosmology, tmp_path):
    perturbers = prediction.perturbers + [
        al.MassField(redshift=0.3, shear=al.mp.ExternalShear(gamma_1=0.01))
    ]

    for prediction in (
        prediction_from(perturbers, position=(0.4, -0.3), cosmology=cosmology),
        prediction_from([]),
    ):
        output_to_json(obj=prediction, file_path=tmp_path / "prediction.json")
        restored = from_json(file_path=tmp_path / "prediction.json")

        assert type(restored) is al.LineOfSightPrediction
        assert restored.perturbers == prediction.perturbers
        assert type(restored.cosmology) is type(prediction.cosmology)
        assert restored.summary == prediction.summary


def test__summary(prediction):
    summary = prediction.summary

    assert json.loads(json.dumps(summary)) == summary

    assert summary["redshift_lens"] == Z_LENS
    assert summary["redshift_source"] == Z_SOURCE
    assert summary["position"] == [0.4, -0.3]
    assert summary["perturber_redshifts"] == [0.2, 0.35, 0.5, 0.7, 0.85]
    assert summary["approximation_order"] == 1
    assert "Unreduced" in summary["convention"]

    for key, sight_lines in (
        ("shears", prediction.shears_from()),
        ("convergences", prediction.convergences_from()),
    ):
        for name in SIGHT_LINES:
            np.testing.assert_array_equal(
                summary[key]["per_perturber"][name], sight_lines[name]
            )
            np.testing.assert_array_equal(
                summary[key]["total"][name], sight_lines[name].sum(axis=0)
            )


def test__perturbers_with_physical_parameters__follow_the_cosmology():
    """
    A halo mass in solar masses is converted with the cosmology of the prediction, as it is in a `Tracer`.
    """
    cosmology = al.cosmo.FlatLambdaCDM(H0=50.0, Om0=0.3)

    def halo_from(**kwargs):
        return al.Galaxy(
            redshift=0.8,
            mass=al.mp.NFWM200Sph(
                centre=(3.0, 1.0),
                mass_at_200=1.0e13,
                c200=8.0,
                redshift_object=0.8,
                redshift_source=Z_SOURCE,
                **kwargs,
            ),
        )

    shear = prediction_from([halo_from()], cosmology=cosmology).shears_from()["los"]

    assert shear == pytest.approx(
        prediction_from(
            [halo_from(cosmology=cosmology)], cosmology=cosmology
        ).shears_from()["los"],
        rel=1.0e-8,
    )
    assert not np.allclose(
        shear, prediction_from([halo_from()]).shears_from()["los"], rtol=1.0e-3
    )
