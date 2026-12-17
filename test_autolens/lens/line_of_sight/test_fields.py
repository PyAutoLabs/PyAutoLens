import numpy as np
import pytest

from autonerves.dictable import from_dict

import autofit as af
import autolens as al

from autolens import exc
from autolens.lens.line_of_sight.plane import LineOfSightPlane, planes_from

GAMMA_OD = (0.03, -0.05)
GAMMA_OS = (-0.06, 0.02)
GAMMA_DS = (0.05, 0.04)
GAMMA_LOS = (0.02, -0.07)
OMEGA_LOS = 0.015


def shear_from(gamma):
    return al.mp.ExternalShear(gamma_1=gamma[0], gamma_2=gamma[1])


def matrix(gamma, omega=0.0):
    """A = 1 - Gamma on (y,x) vectors."""
    gamma_1, gamma_2 = gamma
    return np.array(
        [[1.0 + gamma_1, -gamma_2 - omega], [-gamma_2 + omega, 1.0 - gamma_1]]
    )


@pytest.fixture(name="grid")
def make_grid():
    return al.Grid2DIrregular(
        values=[(0.3, -1.1), (1.4, 0.2), (-0.7, 0.9), (-1.2, -1.6), (0.8, 0.75)]
    )


@pytest.fixture(name="lens")
def make_lens():
    """An elliptical lens which is not at the origin."""
    return al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=1.0),
        mass=al.mp.Isothermal(
            centre=(0.1, -0.2), ell_comps=(0.1, 0.15), einstein_radius=1.2
        ),
    )


@pytest.fixture(name="satellite")
def make_satellite():
    return al.Galaxy(
        redshift=0.5,
        mass=al.mp.PowerLaw(
            centre=(-0.9, 0.4), ell_comps=(0.05, 0.0), einstein_radius=0.2, slope=1.8
        ),
    )


@pytest.fixture(name="field")
def make_field():
    return al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from(GAMMA_OD),
        shear_os=shear_from(GAMMA_OS),
        shear_ds=shear_from(GAMMA_DS),
    )


@pytest.fixture(name="minimal")
def make_minimal():
    return al.LineOfSightMinimalField(
        redshift=0.5,
        shear_los=shear_from(GAMMA_LOS),
        shear_od=shear_from(GAMMA_OD),
        omega_los=OMEGA_LOS,
    )


def plane_from(field, masses):
    return planes_from([[*masses, field]])[0]


def expected_deflections(masses, grid, a_in, a_uniform, a_out):
    """theta - A_uniform theta + A_out alpha(A_in theta), one position at a time."""
    deflections = []

    for theta in grid.array:
        position = al.Grid2DIrregular(values=[tuple(a_in @ theta)])
        alpha = sum(m.deflections_yx_2d_from(grid=position).array[0] for m in masses)
        deflections.append(theta - a_uniform @ theta + a_out @ alpha)

    return np.array(deflections)


def divergence_from(func, grid, step=1.0e-4):
    """Half the divergence of a deflection field, by central differences."""

    def component(axis):
        offset = np.zeros(2)
        offset[axis] = step
        up = func(grid=al.Grid2DIrregular(values=grid.array + offset)).array
        down = func(grid=al.Grid2DIrregular(values=grid.array - offset)).array
        return (up - down)[:, axis] / (2.0 * step)

    return 0.5 * (component(0) + component(1))


### Construction ###


def test__construction__optional_arguments_default_to_none():
    field = al.LineOfSightField(redshift=0.5)

    assert isinstance(field, al.MassField)
    assert (field.shear_od, field.shear_os, field.shear_ds) == (None, None, None)

    shear = shear_from(GAMMA_LOS)
    minimal = al.LineOfSightMinimalField(redshift=0.5, shear_los=shear)

    assert isinstance(minimal, al.MassField)
    assert minimal.shear_los is shear
    assert minimal.shear_od is None
    assert minimal.omega_los is None


@pytest.mark.parametrize("value", [0.05, (0.05, 0.05), al.mp.MassSheet(kappa=0.1)])
def test__construction__shear_which_is_not_an_external_shear__raises(value):
    for name in ("shear_od", "shear_os", "shear_ds"):
        with pytest.raises(exc.GalaxyException, match=name):
            al.LineOfSightField(redshift=0.5, **{name: value})

    with pytest.raises(exc.GalaxyException, match="shear_los"):
        al.LineOfSightMinimalField(redshift=0.5, shear_los=value)

    with pytest.raises(exc.GalaxyException, match="shear_od"):
        al.LineOfSightMinimalField(
            redshift=0.5, shear_los=shear_from(GAMMA_LOS), shear_od=value
        )


def test__construction__missing_shear_los_and_unknown_arguments__raise():
    with pytest.raises(exc.GalaxyException, match="shear_los"):
        al.LineOfSightMinimalField(redshift=0.5, shear_los=None)

    with pytest.raises(TypeError, match="mass_sheet"):
        al.LineOfSightField(redshift=0.5, mass_sheet=al.mp.MassSheet(kappa=0.1))

    # A model with an unknown component raises too, rather than fit a parameter which has no effect.
    model = af.Model(
        al.LineOfSightMinimalField,
        redshift=0.5,
        shear_los=al.mp.ExternalShear,
        shear_os=al.mp.ExternalShear,
    )

    with pytest.raises(TypeError, match="shear_os"):
        model.instance_from_prior_medians()


def test__repr__names_the_arguments_which_are_given(field, minimal):
    assert repr(field) == (
        "LineOfSightField(redshift=0.5, shear_od, shear_os, shear_ds)"
    )
    assert repr(minimal) == (
        "LineOfSightMinimalField(redshift=0.5, shear_los, shear_od, omega_los)"
    )
    assert repr(al.LineOfSightField(redshift=0.5)) == "LineOfSightField(redshift=0.5)"


def test__planes_from__depends_on_arguments_not_values():
    zero = al.mp.ExternalShear(gamma_1=0.0, gamma_2=0.0)

    for field, plane_cls in (
        (al.LineOfSightField(redshift=0.5), LineOfSightPlane),
        (al.LineOfSightMinimalField(redshift=0.5, shear_los=zero), al.Galaxies),
        (
            al.LineOfSightMinimalField(redshift=0.5, shear_los=zero, omega_los=0.0),
            LineOfSightPlane,
        ),
        (
            al.LineOfSightMinimalField(redshift=0.5, shear_los=zero, shear_od=zero),
            LineOfSightPlane,
        ),
    ):
        assert type(plane_from(field, [])) is plane_cls


### Deflections ###


@pytest.mark.parametrize(
    "od, os, ds",
    [
        (None, None, None),
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        (GAMMA_OD, None, None),
        (None, GAMMA_OS, None),
        (None, None, GAMMA_DS),
        (GAMMA_OD, GAMMA_OS, GAMMA_DS),
    ],
)
def test__full__plane_deflections(od, os, ds, grid, lens, satellite):
    field = al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from(od) if od else None,
        shear_os=shear_from(os) if os else None,
        shear_ds=shear_from(ds) if ds else None,
    )

    expected = expected_deflections(
        masses=[lens, satellite],
        grid=grid,
        a_in=matrix(od or (0.0, 0.0)),
        a_uniform=matrix(os or (0.0, 0.0)),
        a_out=matrix(ds or (0.0, 0.0)),
    )

    deflections = plane_from(field, [lens, satellite]).deflections_yx_2d_from(grid=grid)

    assert isinstance(deflections, al.VectorYX2DIrregular)
    assert deflections.array == pytest.approx(expected, abs=1.0e-10)


def test__minimal__plane_deflections__an_additive_shear_is_not_the_same(
    grid, lens, minimal
):
    a_od = matrix(GAMMA_OD)

    expected = expected_deflections(
        masses=[lens],
        grid=grid,
        a_in=a_od,
        a_uniform=matrix(GAMMA_LOS, omega=OMEGA_LOS),
        a_out=a_od.T,
    )

    deflections = plane_from(minimal, [lens]).deflections_yx_2d_from(grid=grid).array

    assert deflections == pytest.approx(expected, abs=1.0e-10)

    additive = (
        lens.deflections_yx_2d_from(grid=grid).array
        + (np.eye(2) - matrix(GAMMA_LOS, omega=OMEGA_LOS)).dot(grid.array.T).T
    )

    assert np.abs(deflections - additive).max() > 1.0e-2


def test__plane_deflections__no_other_masses__uniform_term_alone(grid, field, minimal):
    assert plane_from(field, []).deflections_yx_2d_from(
        grid=grid
    ).array == pytest.approx(
        shear_from(GAMMA_OS).deflections_yx_2d_from(grid=grid).array, abs=1.0e-10
    )

    y, x = grid.array.T
    gamma_1, gamma_2 = GAMMA_LOS

    assert plane_from(minimal, []).deflections_yx_2d_from(
        grid=grid
    ).array == pytest.approx(
        np.stack(
            [
                -gamma_1 * y + (gamma_2 + OMEGA_LOS) * x,
                (gamma_2 - OMEGA_LOS) * y + gamma_1 * x,
            ],
            axis=1,
        ),
        abs=1.0e-14,
    )


def test__full_and_minimal__same_plane_after_the_source_transformation(
    grid, lens, field
):
    a_od, a_os, a_ds = matrix(GAMMA_OD), matrix(GAMMA_OS), matrix(GAMMA_DS)

    m = a_od.T @ np.linalg.inv(a_ds)
    a_los = m @ a_os
    kappa_los = 1.0 - 0.5 * np.trace(a_los)

    assert field.source_transformation_from() == pytest.approx(m, abs=1.0e-14)

    minimal = field.minimal_field_from()

    assert isinstance(minimal, al.LineOfSightMinimalField)
    assert minimal.redshift == 0.5
    assert minimal.shear_od is field.shear_od
    assert matrix(minimal.gamma_los, omega=minimal.omega_los) == pytest.approx(
        a_los + kappa_los * np.eye(2), abs=1.0e-14
    )
    assert abs(minimal.omega_los) > 1.0e-4

    beta = (
        grid.array - plane_from(field, [lens]).deflections_yx_2d_from(grid=grid).array
    )
    beta_minimal = (
        grid.array - plane_from(minimal, [lens]).deflections_yx_2d_from(grid=grid).array
    )

    # The minimal field has no convergence, so the second-order kappa_LOS of A_LOS is the whole difference.
    assert beta_minimal - beta @ m.T == pytest.approx(
        kappa_los * grid.array, abs=1.0e-10
    )


def test__minimal_field_from__pure_shears_have_a_second_order_rotation():
    # For pure shears od and os, A_od A_os has the rotation gamma_od x gamma_os.
    minimal = al.LineOfSightField(
        redshift=0.5, shear_od=shear_from((0.03, 0.0)), shear_os=shear_from((0.0, 0.05))
    ).minimal_field_from()

    assert minimal.gamma_los == pytest.approx((0.03, 0.05), abs=1.0e-15)
    assert minimal.omega_los == pytest.approx(0.03 * 0.05, abs=1.0e-15)


def test__gamma_los(field, minimal):
    assert field.gamma_los == pytest.approx((-0.08, -0.07), abs=1.0e-15)
    assert minimal.gamma_los == GAMMA_LOS
    assert al.LineOfSightField(redshift=0.5).gamma_los == (0.0, 0.0)

    cancelling = al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from((0.03, -0.02)),
        shear_os=shear_from((0.01, 0.04)),
        shear_ds=shear_from((0.04, 0.02)),
    )

    assert cancelling.gamma_los == pytest.approx((0.0, 0.0), abs=1.0e-15)


def test__gamma_los__error_is_second_order():
    def error(scale):
        field = al.LineOfSightField(
            redshift=0.5,
            shear_od=shear_from(scale * np.array(GAMMA_OD)),
            shear_os=shear_from(scale * np.array(GAMMA_OS)),
            shear_ds=shear_from(scale * np.array(GAMMA_DS)),
        )
        a_los = (
            matrix(scale * np.array(GAMMA_OD)).T
            @ np.linalg.inv(matrix(scale * np.array(GAMMA_DS)))
            @ matrix(scale * np.array(GAMMA_OS))
        )
        return np.abs(a_los - matrix(field.gamma_los)).max()

    assert error(1.0) > 1.0e-4
    assert error(0.1) / error(1.0) == pytest.approx(0.01, rel=0.1)


### The full field of a minimal field ###


def scaled_field_from(scale):
    return al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from(scale * np.array(GAMMA_OD)),
        shear_os=shear_from(scale * np.array(GAMMA_OS)),
        shear_ds=shear_from(scale * np.array(GAMMA_DS)),
    )


def test__field_from__explicit_matrices(minimal):
    shear_ds = shear_from(GAMMA_DS)
    field = minimal.field_from(shear_ds=shear_ds)

    assert isinstance(field, al.LineOfSightField)
    assert field.redshift == 0.5
    assert field.shear_od is minimal.shear_od
    assert field.shear_ds is shear_ds

    # A_os = A_ds inv(A_od) A_LOS for symmetric A_od.
    a_os = (
        matrix(GAMMA_DS)
        @ np.linalg.inv(matrix(GAMMA_OD))
        @ matrix(GAMMA_LOS, omega=OMEGA_LOS)
    )

    assert (field.shear_os.gamma_1, field.shear_os.gamma_2) == pytest.approx(
        (0.5 * (a_os[0, 0] - a_os[1, 1]), -0.5 * (a_os[0, 1] + a_os[1, 0])),
        abs=1.0e-14,
    )


def test__field_from__round_trip_error_is_third_order():
    def error(scale):
        field = scaled_field_from(scale)
        restored = field.minimal_field_from().field_from(shear_ds=field.shear_ds)

        assert restored.shear_od is field.shear_od
        assert restored.shear_ds is field.shear_ds

        return max(
            abs(restored.shear_os.gamma_1 - field.shear_os.gamma_1),
            abs(restored.shear_os.gamma_2 - field.shear_os.gamma_2),
        )

    assert 1.0e-5 < error(1.0) < 1.0e-3
    assert error(0.5) / error(1.0) == pytest.approx(1.0 / 8.0, rel=0.05)
    assert error(0.25) / error(0.5) == pytest.approx(1.0 / 8.0, rel=0.05)


def test__field_from__shears_which_are_none_are_zero():
    field = al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear_from(GAMMA_LOS)
    ).field_from()

    assert field.shear_od is None
    assert field.shear_ds is None
    assert (field.shear_os.gamma_1, field.shear_os.gamma_2) == pytest.approx(
        GAMMA_LOS, abs=1.0e-15
    )

    # Without its shear_od, a minimal field gives a shear_os which contains the foreground shear.
    od, os = 1.0e-4 * np.array(GAMMA_OD), 1.0e-4 * np.array(GAMMA_OS)
    minimal = al.LineOfSightField(
        redshift=0.5, shear_od=shear_from(od), shear_os=shear_from(os)
    ).minimal_field_from()
    field = al.LineOfSightMinimalField(
        redshift=0.5, shear_los=minimal.shear_los
    ).field_from()

    assert (field.shear_os.gamma_1, field.shear_os.gamma_2) == pytest.approx(
        tuple(os + od), abs=1.0e-10
    )


def test__field_from__shear_ds_which_is_not_an_external_shear__raises(minimal):
    with pytest.raises(exc.GalaxyException, match="shear_ds"):
        minimal.field_from(shear_ds=GAMMA_DS)


def test__field_from__jax_jit():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def shear_os_from(values, xp=np):
        minimal = al.LineOfSightMinimalField(
            redshift=0.5,
            shear_los=shear_from(values[0:2]),
            shear_od=shear_from(values[2:4]),
            omega_los=values[4],
        )
        shear_os = minimal.field_from(shear_ds=shear_from(values[5:7]), xp=xp).shear_os

        return xp.array([shear_os.gamma_1, shear_os.gamma_2])

    values = np.array([*GAMMA_LOS, *GAMMA_OD, OMEGA_LOS, *GAMMA_DS])

    jitted = jax.jit(lambda values: shear_os_from(values, xp=jnp))(values)

    assert isinstance(jitted, jax.Array)
    assert np.asarray(jitted) == pytest.approx(shear_os_from(values), abs=1.0e-8)


### Convergence and potential ###


def test__plane_convergence__half_the_divergence_of_the_deflections(
    grid, lens, satellite, field, minimal
):
    for los_field in (field, minimal):
        convergence = plane_from(los_field, [lens, satellite]).convergence_2d_from(
            grid=grid
        )

        assert isinstance(convergence, al.ArrayIrregular)
        assert convergence.array == pytest.approx(
            divergence_from(
                func=lambda grid: plane_from(
                    los_field, [lens, satellite]
                ).deflections_yx_2d_from(grid=grid),
                grid=grid,
            ),
            abs=1.0e-6,
        )

        # The foreground changes the convergence, so it is not that of the masses.
        assert (
            np.abs(
                convergence.array
                - lens.convergence_2d_from(grid=grid).array
                - satellite.convergence_2d_from(grid=grid).array
            ).max()
            > 1.0e-3
        )


def test__plane_convergence__no_distortion_or_no_masses(grid_2d_7x7, lens):
    field = al.LineOfSightField(redshift=0.5)

    assert plane_from(field, [lens]).convergence_2d_from(
        grid=grid_2d_7x7
    ).array == pytest.approx(
        lens.convergence_2d_from(grid=grid_2d_7x7).array, rel=1.0e-8
    )

    assert plane_from(field, []).convergence_2d_from(
        grid=grid_2d_7x7
    ).array == pytest.approx(np.zeros(9), abs=1.0e-15)


def test__minimal__plane_potential__gradient_is_the_deflections(grid, lens, satellite):
    field = al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear_from(GAMMA_LOS), shear_od=shear_from(GAMMA_OD)
    )

    def potential(offset):
        return (
            plane_from(field, [lens, satellite])
            .potential_2d_from(
                grid=al.Grid2DIrregular(values=grid.array + np.array(offset))
            )
            .array
        )

    step = 1.0e-4

    gradient = np.stack(
        [
            potential((step, 0.0)) - potential((-step, 0.0)),
            potential((0.0, step)) - potential((0.0, -step)),
        ],
        axis=1,
    ) / (2.0 * step)

    assert gradient == pytest.approx(
        plane_from(field, [lens, satellite]).deflections_yx_2d_from(grid=grid).array,
        abs=1.0e-6,
    )


def test__plane_potential__nan_if_there_is_none(grid, lens, field, minimal):
    for los_field in (field, minimal):
        potential = plane_from(los_field, [lens]).potential_2d_from(grid=grid)

        assert isinstance(potential, al.ArrayIrregular)
        assert np.isnan(potential.array).all()


### The field on its own ###


def test__coupled__standalone_quantities_raise(grid, grid_2d_7x7, field, minimal):
    for los_field in (field, minimal):
        for grid_ in (grid, grid_2d_7x7):
            for name in (
                "deflections_yx_2d_from",
                "convergence_2d_from",
                "potential_2d_from",
            ):
                with pytest.raises(exc.GalaxyException, match="does not support"):
                    getattr(los_field, name)(grid=grid_)


def test__coupled__profiles_cannot_be_listed(field, minimal, lens):
    for los_field in (field, minimal):
        assert los_field.has(cls=al.mp.MassProfile) is True
        assert los_field.cls_list_from(cls=al.LightProfile) == []

        tracer = al.Tracer(galaxies=[lens], fields=[los_field])

        with pytest.raises(exc.GalaxyException):
            los_field.profile_dict

        for obj in (los_field, tracer):
            with pytest.raises(exc.GalaxyException):
                obj.cls_list_from(cls=al.mp.MassProfile)

        assert tracer.cls_list_from(cls=al.LightProfile) == [lens.bulge]


def test__has_potential_and_is_sum_of_profiles(field, minimal):
    shear = shear_from(GAMMA_LOS)

    uncoupled = al.LineOfSightMinimalField(redshift=0.5, shear_los=shear)
    coupled = al.LineOfSightMinimalField(redshift=0.5, shear_los=shear, shear_od=shear)
    rotating = al.LineOfSightMinimalField(redshift=0.5, shear_los=shear, omega_los=0.0)

    for los_field, has_potential, is_sum_of_profiles in (
        (field, False, False),
        (minimal, False, False),
        (uncoupled, True, True),
        (coupled, True, False),
        (rotating, False, False),
    ):
        assert los_field.has_potential is has_potential
        assert los_field.is_sum_of_profiles is is_sum_of_profiles


def test__uncoupled__identical_to_external_shear(grid, grid_2d_7x7):
    shear = shear_from(GAMMA_LOS)
    field = al.LineOfSightMinimalField(redshift=0.5, shear_los=shear)

    for grid_ in (grid, grid_2d_7x7):
        for name in (
            "deflections_yx_2d_from",
            "convergence_2d_from",
            "potential_2d_from",
        ):
            result = getattr(field, name)(grid=grid_)
            expected = getattr(shear, name)(grid=grid_)

            assert type(result) is type(expected)
            np.testing.assert_array_equal(result.array, expected.array)

    assert field.cls_list_from(cls=al.mp.MassProfile) == [shear]
    assert field.extract_attribute(
        cls=al.mp.ExternalShear, attr_name="gamma_1"
    ).in_list == [GAMMA_LOS[0]]


def test__uncoupled__omega_los_adds_a_rotation(grid):
    shear = shear_from(GAMMA_LOS)
    field = al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear, omega_los=OMEGA_LOS
    )

    y, x = grid.array.T

    plane = plane_from(field, [])

    assert plane.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        shear.deflections_yx_2d_from(grid=grid).array
        + np.stack([OMEGA_LOS * x, -OMEGA_LOS * y], axis=1),
        abs=1.0e-14,
    )
    assert plane.convergence_2d_from(grid=grid).array == pytest.approx(0.0, abs=1.0e-8)
    assert np.isnan(plane.potential_2d_from(grid=grid).array).all()

    # No profile holds the rotation, so listing the profiles would lose it.
    with pytest.raises(exc.GalaxyException):
        field.cls_list_from(cls=al.mp.MassProfile)


### Serialisation and model composition ###


def test__dict_round_trip(field, minimal):
    for los_field in (
        field,
        minimal,
        al.LineOfSightField(redshift=0.5, shear_ds=shear_from(GAMMA_DS)),
        al.LineOfSightMinimalField(redshift=0.5, shear_los=shear_from(GAMMA_LOS)),
    ):
        restored = from_dict(los_field.dict())

        assert type(restored) is type(los_field)
        assert restored == los_field
        assert repr(restored) == repr(los_field)

    restored = from_dict(minimal.dict())

    assert restored.shear_los.gamma_1 == GAMMA_LOS[0]
    assert restored.shear_od.gamma_2 == GAMMA_OD[1]
    assert restored.omega_los == OMEGA_LOS

    assert minimal != al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear_from(GAMMA_LOS), shear_od=shear_from(GAMMA_OD)
    )


def test__model__prior_counts_and_instances():
    model = af.Model(
        al.LineOfSightMinimalField, redshift=0.5, shear_los=al.mp.ExternalShear
    )

    assert model.prior_count == 2

    instance = model.instance_from_prior_medians()

    assert isinstance(instance, al.LineOfSightMinimalField)
    assert isinstance(instance.shear_los, al.mp.ExternalShear)
    assert instance.shear_od is None
    assert instance.omega_los is None
    assert instance.is_sum_of_profiles is True

    # The nested shears use the priors of `ExternalShear`.
    prior = af.Model(al.mp.ExternalShear).gamma_1

    assert model.shear_los.gamma_1.lower_limit == prior.lower_limit
    assert model.shear_los.gamma_1.upper_limit == prior.upper_limit

    model = af.Model(
        al.LineOfSightMinimalField,
        redshift=0.5,
        shear_los=al.mp.ExternalShear,
        shear_od=al.mp.ExternalShear,
        omega_los=af.UniformPrior(lower_limit=-0.1, upper_limit=0.1),
    )

    assert model.prior_count == 5

    instance = model.instance_from_prior_medians()

    assert instance.omega_los == pytest.approx(0.0, abs=1.0e-12)
    assert instance.is_sum_of_profiles is False

    model = af.Model(
        al.LineOfSightField,
        redshift=0.5,
        shear_od=al.mp.ExternalShear,
        shear_os=al.mp.ExternalShear,
        shear_ds=al.mp.ExternalShear,
    )

    assert model.prior_count == 6
    assert isinstance(model.instance_from_prior_medians(), al.LineOfSightField)

    assert af.Model(al.LineOfSightField, redshift=0.5).prior_count == 0
