"""
Tests of `Tracer(fields=...)` with a `LineOfSightField` or a `LineOfSightMinimalField`.
"""

import autofit as af
import autolens as al
import numpy as np
import pytest

from astropy.io import fits
from autonerves.dictable import from_json, output_to_json

from autolens import exc
from autolens.lens.plot.tracer_plots import fits_tracer, subplot_tracer

GAMMA_OD = (0.03, -0.05)
GAMMA_OS = (-0.06, 0.02)
GAMMA_DS = (0.05, 0.04)
GAMMA_LOS = (0.02, -0.07)
OMEGA_LOS = 0.015

METHODS = ("deflections_yx_2d_from", "convergence_2d_from", "potential_2d_from")


def shear_from(gamma):
    return al.mp.ExternalShear(gamma_1=float(gamma[0]), gamma_2=float(gamma[1]))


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


@pytest.fixture(name="grid_2d")
def make_grid_2d():
    return al.Grid2D.uniform(shape_native=(6, 6), pixel_scales=0.5, over_sample_size=2)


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


@pytest.fixture(name="source")
def make_source():
    return al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.05, 0.1),
            ell_comps=(0.1, 0.0),
            intensity=1.0,
            effective_radius=0.5,
        ),
    )


@pytest.fixture(name="full")
def make_full():
    return al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from(GAMMA_OD),
        shear_os=shear_from(GAMMA_OS),
        shear_ds=shear_from(GAMMA_DS),
    )


@pytest.fixture(name="five")
def make_five():
    """The five-parameter minimal model of Hogg et al. 2025."""
    return al.LineOfSightMinimalField(
        redshift=0.5,
        shear_los=shear_from(GAMMA_LOS),
        shear_od=shear_from(GAMMA_OD),
        omega_los=OMEGA_LOS,
    )


@pytest.fixture(name="coupled")
def make_coupled():
    """A field which couples to its plane and has a potential."""
    return al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear_from(GAMMA_LOS), shear_od=shear_from(GAMMA_OD)
    )


@pytest.fixture(name="rotating")
def make_rotating():
    """A field which does not couple to its plane and has no potential."""
    return al.LineOfSightMinimalField(
        redshift=0.5, shear_los=shear_from(GAMMA_LOS), omega_los=OMEGA_LOS
    )


@pytest.fixture(name="uncoupled")
def make_uncoupled():
    return al.LineOfSightMinimalField(redshift=0.5, shear_los=shear_from(GAMMA_LOS))


@pytest.fixture(name="mass_field")
def make_mass_field():
    return al.MassField(redshift=0.5, shear=shear_from(GAMMA_LOS))


def expected_beta(masses, positions, a_in, a_uniform, a_out):
    """A_uniform theta - A_out alpha(A_in theta), one position at a time."""
    beta = []

    for theta in positions:
        position = al.Grid2DIrregular(values=[tuple(a_in @ theta)])
        alpha = sum(m.deflections_yx_2d_from(grid=position).array[0] for m in masses)
        beta.append(a_uniform @ theta - a_out @ alpha)

    return np.array(beta)


def matrices_of(name):
    if name == "full":
        return matrix(GAMMA_OD), matrix(GAMMA_OS), matrix(GAMMA_DS)

    return matrix(GAMMA_OD), matrix(GAMMA_LOS, omega=OMEGA_LOS), matrix(GAMMA_OD).T


### Ray tracing ###


@pytest.mark.parametrize("name", ["full", "five"])
def test__traced_grids__explicit_matrices(
    name, grid, grid_2d, lens, satellite, source, request
):
    field = request.getfixturevalue(name)
    a_in, a_uniform, a_out = matrices_of(name)

    def expected_from(positions):
        return expected_beta([lens, satellite], positions, a_in, a_uniform, a_out)

    # The order of the galaxies does not matter.
    for galaxies in ([lens, satellite, source], [source, satellite, lens]):
        tracer = al.Tracer(galaxies=galaxies, fields=[field])
        traced = tracer.traced_grid_2d_list_from(grid=grid)

        assert len(traced) == 2
        np.testing.assert_array_equal(traced[0].array, grid.array)
        assert traced[1].array == pytest.approx(expected_from(grid.array), abs=1.0e-10)

        assert tracer.deflections_yx_2d_from(grid=grid).array == pytest.approx(
            grid.array - expected_from(grid.array), abs=1.0e-10
        )
        assert tracer.deflections_of_planes_summed_from(
            grid=grid
        ).array == pytest.approx(grid.array - expected_from(grid.array), abs=1.0e-10)
        assert tracer.grid_2d_at_redshift_from(
            grid=grid, redshift=1.0
        ).array == pytest.approx(expected_from(grid.array), abs=1.0e-10)

    traced = tracer.traced_grid_2d_list_from(grid=grid_2d)[1]
    beta_over_sampled = expected_from(grid_2d.over_sampled.array)

    assert traced.array == pytest.approx(expected_from(grid_2d.array), abs=1.0e-10)
    assert traced.over_sampled.array == pytest.approx(beta_over_sampled, abs=1.0e-10)

    # The lens light is evaluated at the observed positions and the source light at the traced ones.
    source_light = source.image_2d_from(
        grid=al.Grid2DIrregular(values=beta_over_sampled)
    ).array.reshape(-1, 4)

    assert tracer.image_2d_from(grid=grid_2d).array == pytest.approx(
        lens.image_2d_from(grid=grid_2d).array + source_light.mean(axis=1), rel=1.0e-8
    )


def test__full__agrees_with_multi_plane_ray_tracing_to_first_order(
    lens, satellite, source
):
    """
    Shears in planes in front of, at and behind the lens are an independent description of the same line of sight.

    The multi-plane lens equation has terms of second order in the shears which differ from those of the tidal lens
    equation, so the two agree to first order: the residual falls by four when the shears are halved.
    """
    cosmology = al.cosmo.Planck15()
    z_front, z_lens, z_behind, z_source = 0.2, 0.5, 0.7, 1.0

    def scaling(redshift_0, redshift_1):
        return cosmology.scaling_factor_between_redshifts_from(
            redshift_0=redshift_0, redshift_1=redshift_1, redshift_final=z_source
        )

    grid = al.Grid2D.uniform(shape_native=(12, 12), pixel_scales=0.3)

    def residual_from(scale):
        gamma_od, gamma_os, gamma_ds = (
            scale * np.array(gamma) for gamma in (GAMMA_OD, GAMMA_OS, GAMMA_DS)
        )
        gamma_front = gamma_od / scaling(z_front, z_lens)
        gamma_behind = gamma_ds / scaling(z_lens, z_behind)

        multi_plane = al.Tracer(
            galaxies=[lens, satellite, source],
            fields=[
                al.MassField(redshift=redshift, shear=shear_from(gamma))
                for redshift, gamma in (
                    (z_front, gamma_front),
                    (z_lens, gamma_os - gamma_front - gamma_behind),
                    (z_behind, gamma_behind),
                )
            ],
            cosmology=cosmology,
        )
        line_of_sight = al.Tracer(
            galaxies=[lens, satellite, source],
            fields=al.LineOfSightField(
                redshift=z_lens,
                shear_od=shear_from(gamma_od),
                shear_os=shear_from(gamma_os),
                shear_ds=shear_from(gamma_ds),
            ),
            cosmology=cosmology,
        )

        return np.abs(
            multi_plane.traced_grid_2d_list_from(grid=grid)[-1].array
            - line_of_sight.traced_grid_2d_list_from(grid=grid)[-1].array
        ).max()

    residuals = [residual_from(scale) for scale in (0.5, 0.25, 0.125)]

    assert residuals[0] < 2.0e-2
    assert residuals[0] / residuals[1] == pytest.approx(4.0, rel=0.1)
    assert residuals[1] / residuals[2] == pytest.approx(4.0, rel=0.1)


### Convergence and potential ###


def test__convergence_is_half_the_divergence__source_mass_is_not_distorted(
    grid, lens, satellite, source, full, five
):
    step = 1.0e-4

    for field in (full, five):
        tracer = al.Tracer(galaxies=[lens, satellite, source], fields=[field])

        def component(axis):
            offset = np.zeros(2)
            offset[axis] = step
            up, down = (
                tracer.deflections_yx_2d_from(
                    grid=al.Grid2DIrregular(values=grid.array + sign * offset)
                ).array
                for sign in (1.0, -1.0)
            )
            return (up - down)[:, axis] / (2.0 * step)

        convergence = tracer.convergence_2d_from(grid=grid).array

        assert convergence == pytest.approx(
            0.5 * (component(0) + component(1)), abs=1.0e-6
        )

        source_mass = al.Galaxy(
            redshift=1.0, bulge=al.lp.SersicSph(), mass=al.mp.IsothermalSph()
        )
        tracer = al.Tracer(galaxies=[lens, satellite, source_mass], fields=[field])

        assert tracer.convergence_2d_from(grid=grid).array == pytest.approx(
            convergence + source_mass.convergence_2d_from(grid=grid).array, abs=1.0e-10
        )


def test__potential(grid, lens, source, full, five, coupled, rotating, uncoupled):
    tracer = al.Tracer(galaxies=[lens, source], fields=[coupled])

    assert tracer.potential_2d_from(grid=grid).array == pytest.approx(
        shear_from(GAMMA_LOS).potential_2d_from(grid=grid).array
        + lens.potential_2d_from(
            grid=al.Grid2DIrregular(values=grid.array @ matrix(GAMMA_OD).T)
        ).array,
        abs=1.0e-10,
    )

    for field in (full, five, rotating):
        tracer = al.Tracer(galaxies=[lens, source], fields=[field])

        assert np.isnan(tracer.potential_2d_from(grid=grid).array).all()


def test__fermat_potential__stationary_at_the_images_of_a_source(
    grid, lens, source, coupled
):
    """The gradient of |theta - beta|^2 / 2 - psi(theta) at fixed beta is zero where theta is an image of beta."""
    tracer = al.Tracer(galaxies=[lens, source], fields=[coupled])
    beta = tracer.traced_grid_2d_list_from(grid=grid)[-1].array
    step = 1.0e-4

    def fermat_from(theta):
        theta = al.Grid2DIrregular(values=theta)
        return (
            0.5 * np.sum((theta.array - beta) ** 2, axis=1)
            - tracer.potential_2d_from(grid=theta).array
        )

    assert al.LensCalc.from_tracer(tracer).fermat_potential_from(
        grid=grid
    ).array == pytest.approx(fermat_from(grid.array), abs=1.0e-12)

    for offset in step * np.eye(2):
        gradient = fermat_from(grid.array + offset) - fermat_from(grid.array - offset)

        assert gradient / (2.0 * step) == pytest.approx(0.0, abs=1.0e-6)


### A field with only shear_los is an ExternalShear ###


def test__uncoupled__identical_to_a_mass_field(
    grid_2d, lens, satellite, source, uncoupled, mass_field
):
    galaxies = [lens, satellite, source]

    tracer = al.Tracer(galaxies=galaxies, fields=[uncoupled])
    tracer_mass_field = al.Tracer(galaxies=galaxies, fields=[mass_field])

    for traced, traced_mass_field in zip(
        tracer.traced_grid_2d_list_from(grid=grid_2d),
        tracer_mass_field.traced_grid_2d_list_from(grid=grid_2d),
    ):
        np.testing.assert_array_equal(traced.array, traced_mass_field.array)
        np.testing.assert_array_equal(
            traced.over_sampled.array, traced_mass_field.over_sampled.array
        )

    for method in METHODS + ("image_2d_from", "time_delays_from"):
        np.testing.assert_array_equal(
            getattr(tracer, method)(grid=grid_2d).array,
            getattr(tracer_mass_field, method)(grid=grid_2d).array,
        )


def test__uncoupled__identical_likelihood(
    masked_imaging_7x7, lens, source, uncoupled, mass_field
):
    fit, fit_mass_field = (
        al.FitImaging(
            dataset=masked_imaging_7x7,
            tracer=al.Tracer(galaxies=[lens, source], fields=[field]),
        )
        for field in (uncoupled, mass_field)
    )

    assert fit.log_likelihood == fit_mass_field.log_likelihood


def test__uncoupled__can_be_used_with_more_planes_and_fields(
    grid, lens, source, uncoupled, rotating, mass_field
):
    galaxies = [lens, al.Galaxy(redshift=0.7, mass=al.mp.IsothermalSph()), source]

    tracer = al.Tracer(galaxies=galaxies, fields=[uncoupled, mass_field])
    tracer_mass_field = al.Tracer(galaxies=galaxies, fields=[mass_field, mass_field])

    np.testing.assert_array_equal(
        tracer.traced_grid_2d_list_from(grid=grid)[-1].array,
        tracer_mass_field.traced_grid_2d_list_from(grid=grid)[-1].array,
    )

    beta = al.Tracer(galaxies=[lens, source], fields=[rotating])
    beta = beta.traced_grid_2d_list_from(grid=grid)[-1].array

    assert beta == pytest.approx(
        expected_beta(
            [lens], grid.array, np.eye(2), matrix(GAMMA_LOS, OMEGA_LOS), np.eye(2)
        ),
        abs=1.0e-10,
    )


### Tracers a coupled field cannot be used in ###


def test__coupled__invalid_planes_and_fields__raise(
    lens, source, full, five, coupled, uncoupled
):
    middle = al.Galaxy(redshift=0.7)

    for field in (full, five, coupled):
        al.Tracer(galaxies=[lens, source], fields=[field]).planes
        al.Tracer(galaxies=[lens], fields=[field]).planes

        with pytest.raises(exc.LineOfSightException, match="at most one source plane"):
            al.Tracer(galaxies=[lens, middle, source], fields=[field]).planes

        for other in (uncoupled, full):
            with pytest.raises(exc.LineOfSightException, match="only one"):
                al.Tracer(galaxies=[lens, source], fields=[field, other]).planes

    for redshift in (0.4, 0.7, 1.0):
        field = al.LineOfSightField(redshift=redshift, shear_os=shear_from(GAMMA_OS))

        with pytest.raises(exc.LineOfSightException, match="at most one source plane"):
            al.Tracer(galaxies=[lens, source], fields=[field]).planes

    # A model-fit must stop on these exceptions, not resample.
    assert not issubclass(exc.LineOfSightException, af.exc.FitException)


def test__coupled__no_grid_at_other_redshifts(grid, lens, source, full, uncoupled):
    tracer = al.Tracer(galaxies=[lens, source], fields=[full])

    for redshift in (0.3, 0.7, 1.5):
        with pytest.raises(exc.LineOfSightException, match="without a plane"):
            tracer.grid_2d_at_redshift_from(grid=grid, redshift=redshift)

    tracer = al.Tracer(galaxies=[lens, source], fields=[uncoupled])
    tracer.grid_2d_at_redshift_from(grid=grid, redshift=0.7)


### Features which need a sum of mass profiles ###


@pytest.mark.parametrize("name", ["full", "five", "coupled", "rotating"])
def test__unsupported_features__raise(name, grid, lens, source, tmp_path, request):
    tracer = al.Tracer(galaxies=[lens, source], fields=[request.getfixturevalue(name)])

    with pytest.raises(exc.LineOfSightException, match="does not support"):
        tracer.time_delays_from(grid=grid)

    pytest.importorskip("coolest")

    for on_unsupported in ("raise", "skip"):
        with pytest.raises(exc.LineOfSightException, match="does not support"):
            al.interop.coolest.to_coolest(
                galaxies=tracer,
                file_path=str(tmp_path / "model"),
                on_unsupported=on_unsupported,
            )

    assert list(tmp_path.iterdir()) == []


def test__weak_lensing__full_field_is_the_shear_of_the_jacobian(lens, source, full):
    grid = al.Grid2DIrregular(values=[(8.0, -5.0), (-6.0, 7.0)])
    tracer = al.Tracer(galaxies=[lens, source], fields=[full])

    shear = al.SimulatorShearYX(noise_sigma=0.1).via_tracer_from(
        tracer=tracer, grid=grid
    )
    assert np.isfinite(np.asarray(shear.shear_yx)).all()

    # Far from the lens the shear is that of the sight line to the source.
    tracer = al.Tracer(galaxies=[al.Galaxy(redshift=0.5), source], fields=[full])
    shear = al.LensCalc.from_tracer(tracer).shear_yx_2d_via_hessian_from(grid=grid)

    assert np.asarray(shear) == pytest.approx(
        np.array(2 * [GAMMA_OS[::-1]]), abs=1.0e-8
    )


def weak_shears_from(galaxies, field, grid):
    """The (gamma_2, gamma_1) shears of background galaxies, without the check of the weak-lensing classes."""
    lens_calc = al.LensCalc.from_tracer(al.Tracer(galaxies=galaxies, fields=[field]))

    return np.asarray(lens_calc.shear_yx_2d_via_hessian_from(grid=grid))


def scaled_full_from(scale):
    return al.LineOfSightField(
        redshift=0.5,
        shear_od=shear_from(scale * np.array(GAMMA_OD)),
        shear_os=shear_from(scale * np.array(GAMMA_OS)),
        shear_ds=shear_from(scale * np.array(GAMMA_DS)),
    )


def test__weak_lensing__offset_of_the_minimal_field(grid, lens, source):
    def error(galaxies, scale):
        full = scaled_full_from(scale)

        offset = weak_shears_from(
            galaxies, full.minimal_field_from(), grid
        ) - weak_shears_from(galaxies, full, grid)

        convergence = np.asarray(
            al.LensCalc.from_tracer(
                al.Tracer(galaxies=galaxies, fields=[full])
            ).convergence_2d_via_hessian_from(grid=grid)
        )
        expected = scale * (np.array(GAMMA_OD) - np.array(GAMMA_DS))[::-1]

        return np.abs(offset - (1.0 - convergence)[:, None] * expected).max()

    # The transformation multiplies the whole Jacobian, so the offset is smaller where the lens has convergence.
    galaxies = [lens, source]

    assert 1.0e-3 < error(galaxies, 1.0) < 5.0e-3
    assert error(galaxies, 0.5) / error(galaxies, 1.0) == pytest.approx(0.25, rel=0.05)

    # Without a lens, the offset is the same everywhere and the error is of third order.
    galaxies = [al.Galaxy(redshift=0.5), source]

    assert 1.0e-4 < error(galaxies, 1.0) < 1.0e-3
    assert error(galaxies, 0.5) / error(galaxies, 1.0) == pytest.approx(0.125, rel=0.05)


def test__weak_lensing__field_from_restores_the_shears_to_third_order(
    grid, lens, source
):
    def error(scale):
        full = scaled_full_from(scale)
        restored = full.minimal_field_from().field_from(shear_ds=full.shear_ds)

        return np.abs(
            weak_shears_from([lens, source], restored, grid)
            - weak_shears_from([lens, source], full, grid)
        ).max()

    assert 1.0e-5 < error(1.0) < 1.0e-3
    assert error(0.5) / error(1.0) == pytest.approx(1.0 / 8.0, rel=0.05)


def test__has_true_source_plane(
    lens, source, full, five, coupled, rotating, uncoupled, mass_field
):
    galaxies = [lens, source]

    assert al.Tracer(galaxies=galaxies).has_true_source_plane is True

    for field in (full, mass_field):
        tracer = al.Tracer(galaxies=galaxies, fields=[field])
        assert tracer.has_true_source_plane is True

    for field in (five, coupled, rotating, uncoupled):
        tracer = al.Tracer(galaxies=galaxies, fields=[mass_field, field])
        assert tracer.has_true_source_plane is False

    # A field in the list of galaxies is a member of the tracer too.
    tracer = al.Tracer(galaxies=[lens, source, uncoupled])
    assert tracer.has_true_source_plane is False


def test__coolest__uncoupled_field_is_an_external_shear(
    lens, source, uncoupled, tmp_path
):
    pytest.importorskip("coolest")

    file_path = al.interop.coolest.to_coolest(
        galaxies=al.Tracer(galaxies=[lens, source], fields=[uncoupled]),
        file_path=str(tmp_path / "model"),
        shape_native=(10, 10),
    )
    shear = (
        al.interop.coolest.from_coolest(file_path)
        .fields[0]
        .cls_list_from(cls=al.mp.ExternalShear)[0]
    )

    assert (shear.gamma_1, shear.gamma_2) == pytest.approx(GAMMA_LOS, abs=1.0e-10)


### Critical curves and visualization ###


@pytest.mark.parametrize("name", ["full", "five"])
def test__critical_curves__magnification_diverges(name, lens, source, request):
    tracer = al.Tracer(galaxies=[lens, source], fields=[request.getfixturevalue(name)])

    lens_calc = al.LensCalc.from_tracer(tracer)
    curve = lens_calc.tangential_critical_curve_list_from(
        grid=al.Grid2D.uniform(shape_native=(80, 80), pixel_scales=0.05)
    )[0]
    magnification = lens_calc.magnification_2d_via_hessian_from(grid=curve)

    assert np.abs(1.0 / magnification.array).max() < 2.0e-3


@pytest.mark.parametrize("name", ["full", "five", "rotating", "coupled"])
def test__plots__potential_is_nan_if_there_is_none(
    name, lens, source, grid_2d_7x7, tmp_path, plot_patch, monkeypatch, request
):
    from autolens.lens.plot import tracer_plots

    tracer = al.Tracer(galaxies=[lens, source], fields=[request.getfixturevalue(name)])

    titles = []
    monkeypatch.setattr(
        tracer_plots,
        "save_figure",
        lambda fig, **kwargs: titles.extend(ax.get_title() for ax in fig.axes),
    )
    subplot_tracer(tracer=tracer, grid=grid_2d_7x7, output_path=tmp_path)

    assert "Potential" in titles

    fits_tracer(tracer=tracer, grid=grid_2d_7x7, output_path=tmp_path)

    with fits.open(tmp_path / "tracer.fits") as hdu_list:
        assert [hdu.name for hdu in hdu_list] == [
            "MASK",
            "CONVERGENCE",
            "POTENTIAL",
            "DEFLECTIONS_Y",
            "DEFLECTIONS_X",
        ]
        assert np.isfinite(hdu_list["convergence"].data).all()
        # Masked pixels are zero in every extension.
        assert np.isnan(hdu_list["potential"].data).sum() == (
            0 if name == "coupled" else (~grid_2d_7x7.mask).sum()
        )


def test__subplot_tracer_from_fit__five_parameters(
    masked_imaging_7x7, interferometer_7, lens, source, five, tmp_path, monkeypatch
):
    from autolens.imaging.plot import fit_imaging_plots
    from autolens.interferometer.plot import fit_interferometer_plots

    tracer = al.Tracer(galaxies=[lens, source], fields=[five])

    for module, fit in (
        (fit_imaging_plots, al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)),
        (
            fit_interferometer_plots,
            al.FitInterferometer(dataset=interferometer_7, tracer=tracer),
        ),
    ):
        titles = []
        monkeypatch.setattr(
            module,
            "save_figure",
            lambda fig, **kwargs: titles.extend(ax.get_title() for ax in fig.axes),
        )
        module.subplot_tracer_from_fit(fit=fit, output_path=tmp_path)

        assert "Potential" in titles
        assert "Convergence" in titles


### Serialisation, registration and modelling ###


def test__json_round_trip(grid, lens, source, full, five, tmp_path):
    for field in (full, five):
        tracer = al.Tracer(galaxies=[lens, source], fields=[field])

        output_to_json(obj=tracer, file_path=tmp_path / "tracer.json")
        restored = from_json(file_path=tmp_path / "tracer.json")

        assert type(restored.fields[0]) is type(field)
        np.testing.assert_array_equal(
            restored.traced_grid_2d_list_from(grid=grid)[-1].array,
            tracer.traced_grid_2d_list_from(grid=grid)[-1].array,
        )


@pytest.mark.parametrize(
    "cls, kwargs, prior_count",
    [
        (al.LineOfSightMinimalField, {"shear_los": al.mp.ExternalShear}, 2),
        (
            al.LineOfSightMinimalField,
            {
                "shear_los": al.mp.ExternalShear,
                "shear_od": al.mp.ExternalShear,
                "omega_los": "prior",
            },
            5,
        ),
        (
            al.LineOfSightField,
            {
                "shear_od": al.mp.ExternalShear,
                "shear_os": al.mp.ExternalShear,
                "shear_ds": al.mp.ExternalShear,
            },
            6,
        ),
    ],
)
def test__model_fit(cls, kwargs, prior_count, masked_imaging_7x7, lens, source):
    kwargs = {
        name: (
            af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
            if value == "prior"
            else value
        )
        for name, value in kwargs.items()
    }

    model = af.Collection(
        galaxies=af.Collection(lens=lens, source=source),
        fields=af.Collection(line_of_sight=af.Model(cls, redshift=0.5, **kwargs)),
    )

    assert model.prior_count == prior_count

    instance = model.instance_from_vector(
        vector=[0.01 * (i + 1) for i in range(prior_count)]
    )

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    tracer = analysis.tracer_via_instance_from(instance=instance)

    assert type(tracer.fields[0]) is cls
    assert tracer.total_planes == 2
    assert np.isfinite(analysis.log_likelihood_function(instance=instance))


def test__twins__field_model(full, five, coupled, rotating, uncoupled):
    from autolens.twins.model import _field_model_from

    assert _field_model_from(uncoupled, free_shear=True).prior_count == 2

    for field in (full, five, coupled, rotating):
        with pytest.raises(exc.LineOfSightException):
            _field_model_from(field, free_shear=True)


def test__positions_likelihood__mass_centre(analysis_imaging_7x7, lens, source, five):
    from autolens.analysis.result import Result

    result = Result(
        samples_summary=al.m.MockSamplesSummary(
            max_log_likelihood_instance=al.Tracer(
                galaxies=[lens, source], fields=[five]
            )
        ),
        analysis=analysis_imaging_7x7,
    )

    positions_likelihood = result.positions_likelihood_from(
        factor=0.1,
        minimum_threshold=0.2,
        positions=al.Grid2DIrregular(values=[(0.1, -0.201), (1.0, 0.5), (-1.0, -0.5)]),
        mass_centre_radial_distance_min=0.05,
    )

    assert positions_likelihood.positions.array == pytest.approx(
        np.array([[1.0, 0.5], [-1.0, -0.5]])
    )
