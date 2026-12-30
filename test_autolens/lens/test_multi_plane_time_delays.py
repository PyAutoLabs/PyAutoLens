"""
Time delays of tracers with more than two planes, against an oracle which shares no code with ``tracer_util``.

The oracle is the light travel time itself, not the time-delay distances the library uses. In a flat universe light
goes in straight lines through comoving space between the lens planes, and one comoving metre of extra path delays it
by 1 / c for an observer today, whatever its redshift. The geometric delay is therefore the length of the path minus
that of the direct line to the source. A point mass M at redshift z adds the Shapiro delay
-(1 + z) (4 G M / c^3) ln(r), with r its distance from the light ray.

The delays of the oracle are in days and its masses in kilograms, so it also fixes the absolute scale.
"""

import numpy as np
import pytest
from scipy.integrate import quad

import autolens as al
from autolens import exc

C = 299792458.0
GM_SUN = 1.32712440018e20
MPC_IN_M = 3.085677581491367e22
ARCSEC = np.pi / 648000.0

H0, OM0 = 70.0, 0.3


def _cosmology():
    return al.cosmo.FlatLambdaCDM(H0=H0, Om0=OM0, Tcmb0=0.0, m_nu=0.0)


def _comoving_distance_from(redshift):
    integral = quad(
        lambda z: 1.0 / np.sqrt(OM0 * (1.0 + z) ** 3 + 1.0 - OM0),
        0.0,
        redshift,
        epsabs=0.0,
        epsrel=1.0e-13,
    )[0]
    return integral * C / (H0 * 1.0e3) * MPC_IN_M


def _einstein_radius_from(mass, redshift, redshift_final):
    """The Einstein radius in arcsec of a point mass in solar masses, for a source at `redshift_final`."""
    chi, chi_final = _comoving_distance_from(redshift), _comoving_distance_from(redshift_final)
    ratio = (1.0 + redshift) * (chi_final - chi) / (chi * chi_final)
    return np.sqrt(4.0 * GM_SUN * mass / C**2 * ratio) / ARCSEC


def _oracle_days_from(path, redshifts, masses):
    """
    The delay in days of one light ray relative to the direct line from its source.

    Parameters
    ----------
    path
        The positions in arcsec where the ray crosses every plane, the last of which is that of the source.
    redshifts
        The redshifts of these planes.
    masses
        The `(mass in solar masses, centre)` of every point mass in each plane before that of the source.
    """
    path = np.asarray(path, dtype=float)
    chi = [_comoving_distance_from(z) for z in redshifts]

    seconds = 0.0

    for i in range(len(path) - 1):
        # The length of the segment (law of cosines) minus the radial distance, without a loss of precision.
        angle = np.linalg.norm(path[i + 1] - path[i]) * ARCSEC
        radial = chi[i + 1] - chi[i]
        excess_squared = 4.0 * chi[i] * chi[i + 1] * np.sin(0.5 * angle) ** 2
        length = np.sqrt(radial**2 + excess_squared)
        seconds += excess_squared / (length + radial) / C

        for mass, centre in masses[i]:
            distance = np.linalg.norm(path[i] - np.asarray(centre))
            seconds -= (
                (1.0 + redshifts[i]) * 4.0 * GM_SUN * mass / C**3 * np.log(distance)
            )

    return seconds / 86400.0


# Two planes of point masses, the first with two galaxies, and a third deflector which is also a source.
REDSHIFTS = [0.3, 0.8, 1.5, 3.0]
MASSES = [
    [(8.0e11, (0.0, 0.0)), (2.0e11, (0.9, -0.6))],
    [(3.0e11, (-0.4, 0.5))],
    [(1.0e11, (0.2, 0.3))],
]
POSITIONS = [(1.5, 0.4), (-1.1, -0.7), (0.3, 1.9), (-1.6, 1.2)]


def _tracer_from(redshifts=REDSHIFTS, masses=MASSES, cosmology=None):
    galaxies = [
        al.Galaxy(
            redshift=redshift,
            mass=al.mp.PointMass(
                centre=centre,
                einstein_radius=_einstein_radius_from(mass, redshift, redshifts[-1]),
            ),
        )
        for redshift, masses_of_plane in zip(redshifts, masses)
        for mass, centre in masses_of_plane
    ]
    source = al.Galaxy(redshift=redshifts[-1], point_0=al.ps.Point())
    # The input order of the galaxies must not matter.
    return al.Tracer(galaxies=[source, *galaxies], cosmology=cosmology or _cosmology())


@pytest.mark.parametrize("plane_j", [1, 2, 3])
def test__time_delays_from__equal_the_light_travel_time_in_days(plane_j):
    tracer = _tracer_from()
    grid = al.Grid2DIrregular(POSITIONS)

    traced = tracer.traced_grid_2d_list_from(grid=grid)

    expected = [
        _oracle_days_from(
            path=[traced[k].array[i] for k in range(plane_j + 1)],
            redshifts=REDSHIFTS[: plane_j + 1],
            masses=MASSES,
        )
        for i in range(len(POSITIONS))
    ]

    delays = tracer.time_delays_from(grid=grid, plane_j=plane_j)

    assert isinstance(delays, al.ArrayIrregular)
    assert np.array(delays) == pytest.approx(np.array(expected), rel=1.0e-7)

    if plane_j == 3:
        assert np.array(tracer.time_delays_from(grid=grid)) == pytest.approx(
            np.array(expected), rel=1.0e-7
        )


@pytest.mark.parametrize("plane_j", [1, 2, 3])
def test__traced_path__is_stationary_in_the_light_travel_time(plane_j):
    """Fermat's principle, which shows that the oracle and the ray-tracing are of the same masses."""
    traced = _tracer_from().traced_grid_2d_list_from(
        grid=al.Grid2DIrregular(POSITIONS)
    )
    step = 1.0e-4

    for i in range(len(POSITIONS)):
        path = np.array([traced[k].array[i] for k in range(plane_j + 1)])

        def gradient_from(path, k, axis):
            offset = np.zeros(path.shape)
            offset[k, axis] = step
            upper, lower = (
                _oracle_days_from(p, REDSHIFTS[: plane_j + 1], MASSES)
                for p in (path + offset, path - offset)
            )
            return (upper - lower) / (2.0 * step)

        # The size of the gradient if the source is moved, for comparison.
        scale = max(abs(gradient_from(path, plane_j, axis)) for axis in (0, 1))

        for k in range(plane_j):
            for axis in (0, 1):
                assert abs(gradient_from(path, k, axis)) < 1.0e-5 * scale


@pytest.mark.parametrize("redshift", [0.1, 0.5, 0.7, 1.9])
@pytest.mark.parametrize(
    "grid",
    [
        al.Grid2DIrregular(POSITIONS),
        al.Grid2D.uniform(shape_native=(6, 6), pixel_scales=0.7),
    ],
    ids=["irregular", "uniform"],
)
def test__massless_plane__does_not_change_the_two_plane_delays(redshift, grid):
    """A redshift of 0.5 is that of the lens, so there are two planes."""
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(einstein_radius=1.2, ell_comps=(0.1, 0.05)),
        shear=al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02),
    )
    source = al.Galaxy(redshift=2.0)

    expected = al.Tracer(galaxies=[lens, source]).time_delays_from(grid=grid)
    delays = al.Tracer(
        galaxies=[lens, al.Galaxy(redshift=redshift), source]
    ).time_delays_from(grid=grid)

    assert type(delays) is type(expected)
    assert np.array(delays) == pytest.approx(np.array(expected), rel=1.0e-8)


@pytest.mark.parametrize(
    "grid",
    [
        al.Grid2DIrregular(POSITIONS),
        al.Grid2D.uniform(shape_native=(6, 6), pixel_scales=0.7),
    ],
    ids=["irregular", "uniform"],
)
def test__mass_of_the_source__does_not_change_the_two_plane_delays(grid):
    """The light is not deflected in the plane it comes from."""
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(einstein_radius=1.2, ell_comps=(0.1, 0.05)),
        shear=al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02),
    )
    mass = al.mp.IsothermalSph(centre=(0.1, -0.05), einstein_radius=0.3)
    source = al.Galaxy(redshift=2.0, mass=mass)

    expected = np.array(
        al.Tracer(galaxies=[lens, al.Galaxy(redshift=2.0)]).time_delays_from(grid=grid)
    )

    two_planes = al.Tracer(galaxies=[source, lens]).time_delays_from(grid=grid)
    assert np.array_equal(np.array(two_planes), expected)

    three_planes = al.Tracer(
        galaxies=[lens, al.Galaxy(redshift=1.0), source]
    ).time_delays_from(grid=grid)
    assert np.array(two_planes) == pytest.approx(np.array(three_planes), abs=1.0e-8)


def test__two_planes_and_a_source_with_mass__equal_the_light_travel_time_in_days():
    redshifts = [REDSHIFTS[0], REDSHIFTS[-1]]

    tracer = _tracer_from(redshifts=redshifts, masses=MASSES[:1])
    tracer = al.Tracer(
        galaxies=[
            *tracer.galaxies,
            al.Galaxy(
                redshift=redshifts[-1],
                mass=al.mp.PointMass(centre=(0.2, 0.3), einstein_radius=0.3),
            ),
        ],
        cosmology=_cosmology(),
    )
    grid = al.Grid2DIrregular(POSITIONS)
    traced = tracer.traced_grid_2d_list_from(grid=grid)

    expected = [
        _oracle_days_from(
            path=[traced[0].array[i], traced[1].array[i]],
            redshifts=redshifts,
            masses=MASSES,
        )
        for i in range(len(POSITIONS))
    ]
    assert np.array(tracer.time_delays_from(grid=grid)) == pytest.approx(
        np.array(expected), rel=1.0e-7
    )


def test__source_which_is_not_in_the_last_plane__equals_a_two_plane_tracer_of_it():
    """
    The first source of a double source plane lens. Its delays do not depend on its own mass or the source behind it,
    but Einstein radii are defined for the last plane, so the lens has a smaller one in the two-plane tracer.
    """
    cosmology = al.cosmo.Planck15()
    grid = al.Grid2DIrregular(POSITIONS)

    def lens_from(einstein_radius):
        return al.Galaxy(
            redshift=0.3,
            mass=al.mp.Isothermal(
                einstein_radius=einstein_radius, ell_comps=(0.1, 0.05)
            ),
        )

    source_0 = al.Galaxy(redshift=0.8, mass=al.mp.IsothermalSph(einstein_radius=0.3))
    source_1 = al.Galaxy(redshift=2.0)

    tracer = al.Tracer(
        galaxies=[lens_from(1.4), source_0, source_1], cosmology=cosmology
    )
    scaling_factor = cosmology.scaling_factor_between_redshifts_from(
        redshift_0=0.3, redshift_1=0.8, redshift_final=2.0
    )
    tracer_0 = al.Tracer(
        galaxies=[lens_from(1.4 * scaling_factor), al.Galaxy(redshift=0.8)],
        cosmology=cosmology,
    )

    expected = np.array(tracer_0.time_delays_from(grid=grid))

    for plane_j in (1, -2):
        assert np.array(
            tracer.time_delays_from(grid=grid, plane_j=plane_j)
        ) == pytest.approx(expected, rel=1.0e-8)

    assert np.array(tracer.time_delays_from(grid=grid)) != pytest.approx(
        expected, rel=1.0e-2
    )
    assert np.all(np.array(tracer.time_delays_from(grid=grid, plane_j=0)) == 0.0)


def test__mass_sheets_in_two_planes__closed_form():
    """
    In one dimension along x, with sheets of convergence k_0 and k_1: x_1 = (1 - b k_0) x, alpha_1 = k_1 x_1 and
    x_2 = x - k_0 x - alpha_1, and each potential is k_i x_i^2 / 2.
    """
    cosmology = al.cosmo.Planck15()
    redshifts = (0.4, 0.9, 2.2)
    k_0, k_1, x = 0.3, 0.2, 1.7

    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=redshifts[2])],
        fields=[
            al.MassField(redshift=redshifts[0], sheet=al.mp.MassSheet(kappa=k_0)),
            al.MassField(redshift=redshifts[1], sheet=al.mp.MassSheet(kappa=k_1)),
        ],
        cosmology=cosmology,
    )

    chi = [
        (1.0 + z) * cosmology.angular_diameter_distance_to_earth_in_kpc_from(z)
        for z in redshifts
    ]

    def days_from(i, k):
        """The time (1 + z_i) D_i D_k / (c D_ik) of one square arcsec."""
        distance = chi[i] * chi[k] / (chi[k] - chi[i])
        return distance * MPC_IN_M * 1.0e-3 / C * ARCSEC**2 / 86400.0

    b = (chi[1] - chi[0]) * chi[2] / (chi[1] * (chi[2] - chi[0]))
    x_1 = (1.0 - b * k_0) * x
    x_2 = x - k_0 * x - k_1 * x_1

    expected = 0.5 * (
        days_from(0, 1) * (x_1 - x) ** 2
        + days_from(1, 2) * (x_2 - x_1) ** 2
        - days_from(0, 2) * k_0 * x**2
        - days_from(1, 2) * k_1 * x_1**2
    )

    assert tracer.time_delays_from(
        grid=al.Grid2DIrregular([(0.0, x)])
    ).in_list == pytest.approx([expected], rel=1.0e-8)


def test__cosmology_of_the_tracer_is_used():
    """At fixed Einstein radii a delay is proportional to 1 / H0."""
    galaxies = _tracer_from().galaxies
    grid = al.Grid2DIrregular(POSITIONS)

    delays, delays_h = (
        np.array(
            al.Tracer(
                galaxies=galaxies,
                cosmology=al.cosmo.FlatLambdaCDM(H0=h, Om0=OM0, Tcmb0=0.0, m_nu=0.0),
            ).time_delays_from(grid=grid)
        )
        for h in (H0, 2.0 * H0)
    )

    assert delays == pytest.approx(2.0 * delays_h, rel=1.0e-10)


def test__planes_which_do_not_exist__raise():
    grid = al.Grid2DIrregular(POSITIONS)
    tracer = _tracer_from()

    for plane_j in (4, -5):
        with pytest.raises(exc.RayTracingException, match="4 planes"):
            tracer.time_delays_from(grid=grid, plane_j=plane_j)

    with pytest.raises(exc.RayTracingException, match="at least two planes"):
        al.util.tracer.time_delays_from(galaxies=[al.Galaxy(redshift=0.5)], grid=grid)


def test__plane_with_a_profile_without_a_potential__raises():
    """The delays of a source in front of it do not need its potential."""
    broken = al.Galaxy(redshift=0.8, mass=al.mp.PowerLawBrokenSph(einstein_radius=0.5))
    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(redshift=0.3, mass=al.mp.IsothermalSph(einstein_radius=1.0)),
            broken,
            al.Galaxy(redshift=2.0),
        ]
    )
    grid = al.Grid2DIrregular(POSITIONS)

    with pytest.raises(NotImplementedError):
        tracer.time_delays_from(grid=grid)

    assert np.all(np.isfinite(np.array(tracer.time_delays_from(grid=grid, plane_j=1))))


def test__jax__same_delays_and_a_finite_correct_gradient():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def delays_from(parameters, xp):
        """The delays of the source at redshift 1.5 and of that at 3.0."""
        tracer = al.Tracer(
            galaxies=[
                al.Galaxy(
                    redshift=0.3,
                    mass=al.mp.Isothermal(
                        centre=(0.0, 0.0),
                        ell_comps=(0.1, 0.05),
                        einstein_radius=parameters[0],
                    ),
                ),
                al.Galaxy(redshift=0.3, mass=al.mp.PointMass((0.9, -0.6), 0.2)),
                al.Galaxy(
                    redshift=1.5,
                    mass=al.mp.IsothermalSph((-0.4, 0.5), parameters[1]),
                ),
                al.Galaxy(redshift=3.0),
            ],
            cosmology=al.cosmo.FlatLambdaCDM(H0=parameters[2]),
        )
        grid = al.Grid2DIrregular(POSITIONS, xp=xp)
        return xp.concatenate(
            [
                tracer.time_delays_from(grid=grid, xp=xp, plane_j=plane_j).array
                for plane_j in (1, 2)
            ]
        )

    parameters = np.array([1.3, 0.4, 70.0])

    expected = delays_from(parameters, np)

    with jax.enable_x64(True):
        delays = np.array(jax.jit(lambda p: delays_from(p, jnp))(parameters))
        jacobian = np.array(jax.jacrev(lambda p: delays_from(p, jnp))(parameters))

    assert delays == pytest.approx(expected, rel=1.0e-10)

    for i, step in enumerate((1.0e-4, 1.0e-4, 1.0e-2)):
        offset = step * np.eye(3)[i]
        difference = (
            delays_from(parameters + offset, np) - delays_from(parameters - offset, np)
        ) / (2.0 * step)
        assert jacobian[:, i] == pytest.approx(difference, rel=1.0e-5, abs=1.0e-6)


### LensCalc, which holds one potential and so cannot sum the terms of more than one plane ###


def test__lens_calc__fermat_potential_of_more_than_two_planes__raises():
    tracer = _tracer_from()
    grid = al.Grid2DIrregular(POSITIONS)

    lens_calc_list = [
        al.LensCalc.from_tracer(tracer, plane_j=plane_j) for plane_j in (0, 1, 2, 3, -1)
    ] + [
        al.LensCalc.from_tracer(tracer, use_multi_plane=False),
        al.LensCalc.from_mass_obj(tracer),
    ]

    for lens_calc in lens_calc_list:
        with pytest.raises(ValueError, match="Tracer.time_delays_from"):
            lens_calc.fermat_potential_from(grid=grid)


def test__lens_calc__fermat_potential_of_two_planes__only_that_of_the_first():
    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.2))
    mass = al.mp.IsothermalSph(centre=(0.1, 0.1), einstein_radius=0.4)
    grid = al.Grid2DIrregular(POSITIONS)

    expected = np.array(
        al.LensCalc.from_mass_obj(lens).fermat_potential_from(grid=grid)
    )

    for source in (al.Galaxy(redshift=1.0), al.Galaxy(redshift=1.0, mass=mass)):
        tracer = al.Tracer(galaxies=[lens, source])

        for lens_calc in (
            al.LensCalc.from_tracer(tracer),
            al.LensCalc.from_tracer(tracer, plane_j=1),
            al.LensCalc.from_tracer(tracer, use_multi_plane=False),
            al.LensCalc.from_mass_obj(tracer),
        ):
            assert np.array(
                lens_calc.fermat_potential_from(grid=grid)
            ) == pytest.approx(expected, rel=1.0e-12)

        with pytest.raises(ValueError, match="Tracer.time_delays_from"):
            al.LensCalc.from_tracer(tracer, plane_j=0).fermat_potential_from(grid=grid)
