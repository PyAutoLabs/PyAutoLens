"""
A lens with a `MassSheetFrame` has a source plane which is the physical one divided by the frame's
`lambda0`. These tests compare it with its physical lens wherever PyAutoLens measures a length, a
penalty or a time delay in that plane.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import fsolve

import autofit as af
import autolens as al
from autolens import exc
from autolens.analysis import latent as latent_module
from autolens.analysis import positions as positions_module
from autolens.analysis import result as res

CENTRE = (0.03, -0.02)
SHEAR = (0.05, -0.03)

positions = al.Grid2DIrregular([(0.3, 1.1), (-0.9, 0.4), (1.2, -0.7), (0.05, -1.4)])


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax, jax.numpy


def _xp_from(backend):
    return np if backend == "numpy" else _jax()[1]


def _isothermal():
    """
    The frame of an isothermal sphere, its physical lens and its lambda_0, all known exactly.

    The sphere has lambda_0 = 1/2, so its physical mean convergence inside `theta_ap` is
    1 + 0.2 / 2 and its Einstein radius is `theta_ap` times that.
    """
    frame = al.mp.MassSheetFrame(
        profile_list=[al.mp.IsothermalSph(centre=CENTRE, einstein_radius=0.7)],
        mass_offset=0.2,
        theta_ap=1.25,
    )

    return frame, al.mp.IsothermalSph(centre=CENTRE, einstein_radius=1.25 * 1.1), 0.5


def _stars_and_halo():
    frame = al.mp.MassSheetFrame(
        profile_list=[
            al.mp.SersicApertureMass(
                centre=CENTRE,
                ell_comps=(0.05, 0.11),
                effective_radius=1.1,
                sersic_index=3.5,
                mass_ap=0.4,
                theta_ap=1.2,
            ),
            al.mp.gNFWApertureMassSph(
                centre=CENTRE,
                mass_ap=0.6,
                inner_slope=1.5,
                scale_radius=10.0,
                theta_ap=1.2,
            ),
        ],
        mass_offset=0.15,
        theta_ap=1.2,
    )

    return frame, frame.physical, frame.lambda0


all_lenses = pytest.mark.parametrize("lens_from", [_isothermal, _stars_and_halo])


def _tracer_from(mass, shear_scale=1.0, shear_in_field=False, mass_in_field=False):
    shear = al.mp.ExternalShear(
        gamma_1=shear_scale * SHEAR[0], gamma_2=shear_scale * SHEAR[1]
    )

    in_field = {}
    in_galaxy = {}

    (in_field if shear_in_field else in_galaxy)["shear"] = shear
    (in_field if mass_in_field else in_galaxy)["mass"] = mass

    return al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, **in_galaxy), al.Galaxy(redshift=1.0)],
        fields=[al.MassField(redshift=0.5, **in_field)] if in_field else None,
    )


def _penalty_from(tracer, threshold, xp=np):
    analysis = SimpleNamespace(tracer_via_instance_from=lambda instance: tracer)

    return float(
        al.PositionsLH(
            positions=positions, threshold=threshold
        ).log_likelihood_penalty_from(instance=None, analysis=analysis, xp=xp)
    )


def _max_separation_from(tracer):
    source_plane = tracer.traced_grid_2d_list_from(grid=positions)[-1].array

    return max(np.hypot(*(a - b)) for a in source_plane for b in source_plane)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@all_lenses
def test__positions_penalty__is_that_of_the_physical_lens(lens_from, backend):
    xp = _xp_from(backend)
    frame, physical, lambda0 = lens_from()

    tracer_physical = _tracer_from(physical)
    separation = _max_separation_from(tracer_physical)

    for kwargs in ({}, {"shear_in_field": True}, {"mass_in_field": True}):
        tracer = _tracer_from(frame, shear_scale=1.0 / lambda0, **kwargs)

        assert _max_separation_from(tracer) == pytest.approx(
            separation / lambda0, rel=1.0e-8
        )

        for factor in (0.1, 0.9):
            penalty = _penalty_from(tracer_physical, factor * separation, xp=xp)

            assert penalty == pytest.approx(
                1.0e8 * (1.0 - factor) * separation, rel=1.0e-6
            )
            assert _penalty_from(tracer, factor * separation, xp=xp) == pytest.approx(
                penalty, rel=1.0e-8
            )

        # This threshold is above the physical separation and below the one in frame units.
        assert _penalty_from(tracer, 1.1 * separation, xp=xp) == 0.0
        assert _penalty_from(tracer_physical, 1.1 * separation, xp=xp) == 0.0


def test__positions_penalty__no_frame__is_unchanged(monkeypatch):
    # A traced separation of 0.6" for images at +/-1" and an Einstein radius of 0.7".
    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=0.7))
    tracer = al.Tracer(galaxies=[lens, al.Galaxy(redshift=1.0)])
    positions_lh = al.PositionsLH(
        positions=al.Grid2DIrregular([(0.0, 1.0), (0.0, -1.0)]), threshold=0.1
    )
    analysis = SimpleNamespace(tracer_via_instance_from=lambda instance: tracer)

    assert float(
        positions_lh.log_likelihood_penalty_from(instance=None, analysis=analysis)
    ) == pytest.approx(0.5e8, rel=1.0e-8)

    separation = object()
    assert (
        positions_module.physical_separation_from(separation=separation, tracer=tracer)
        is separation
    )

    jax, jnp = _jax()

    def jaxpr():
        def penalty_from(einstein_radius):
            mass = al.mp.IsothermalSph(einstein_radius=einstein_radius)
            traced = al.Tracer(
                galaxies=[al.Galaxy(redshift=0.5, mass=mass), al.Galaxy(redshift=1.0)]
            )
            return positions_lh.log_likelihood_penalty_from(
                instance=None,
                analysis=SimpleNamespace(
                    tracer_via_instance_from=lambda instance: traced
                ),
                xp=jnp,
            )

        return str(jax.make_jaxpr(penalty_from)(0.7))

    with_lookup = jaxpr()
    monkeypatch.setattr(
        positions_module,
        "physical_separation_from",
        lambda separation, tracer, xp=np: separation,
    )

    assert with_lookup == jaxpr()


def test__more_than_one_frame__raises():
    frame, _, _ = _isothermal()
    frame_1, _, _ = _isothermal()

    lens = al.Galaxy(redshift=0.5, mass=frame)
    source = al.Galaxy(redshift=1.0)

    for tracer in (
        al.Tracer(galaxies=[lens, al.Galaxy(redshift=0.5, mass=frame_1), source]),
        al.Tracer(galaxies=[al.Galaxy(redshift=0.5, a=frame, b=frame_1), source]),
        al.Tracer(
            galaxies=[lens, source], fields=[al.MassField(redshift=0.5, mass=frame_1)]
        ),
    ):
        with pytest.raises(exc.SetupException, match="2 MassSheetFrame") as error:
            _penalty_from(tracer, threshold=0.1)

        # A search resamples on a `FitException`, which would hide the message.
        assert not isinstance(error.value, af.exc.FitException)

        # The latents are not defined, and do not stop the output of the others.
        assert np.isnan(
            latent_module.mass_sheet_frame_lambda0(fit=SimpleNamespace(tracer=tracer))
        )


@all_lenses
def test__output_positions_info__writes_the_physical_separation(lens_from, tmp_path):
    frame, physical, lambda0 = lens_from()
    separation = _max_separation_from(_tracer_from(physical))

    al.PositionsLH(positions=positions, threshold=0.3).output_positions_info(
        output_path=tmp_path, tracer=_tracer_from(frame, shear_scale=1.0 / lambda0)
    )

    info = (tmp_path / "positions.info").read_text()

    assert "Threshold = 0.3 " in info
    assert float(info.split("Maximum Likelihood Model = ")[1]) == pytest.approx(
        separation, rel=1.0e-8
    )


@all_lenses
def test__positions_threshold_from__is_in_physical_units(
    lens_from, analysis_imaging_7x7
):
    frame, physical, lambda0 = lens_from()
    tracer_physical = _tracer_from(physical)
    separation = _max_separation_from(tracer_physical)

    for tracer in (tracer_physical, _tracer_from(frame, shear_scale=1.0 / lambda0)):
        result = res.Result(
            samples_summary=al.m.MockSamplesSummary(max_log_likelihood_instance=tracer),
            analysis=analysis_imaging_7x7,
        )

        assert result.positions_threshold_from(
            factor=3.0, positions=positions
        ) == pytest.approx(3.0 * separation, rel=1.0e-8)

        # The minimum is compared with the physical separation.
        assert (
            result.positions_threshold_from(
                positions=positions, minimum_threshold=1.1 * separation
            )
            == 1.1 * separation
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__latents(backend):
    xp = _xp_from(backend)
    frame, physical, lambda0 = _isothermal()

    fit = SimpleNamespace(tracer=_tracer_from(frame))

    assert float(
        latent_module.mass_sheet_frame_lambda0(fit=fit, xp=xp)
    ) == pytest.approx(0.5, rel=1.0e-8)
    assert float(
        latent_module.mass_sheet_frame_m_ap_physical(fit=fit, xp=xp)
    ) == pytest.approx(
        physical.mass_angular_within_circle_from(radius=1.25), rel=1.0e-6
    )

    fit = SimpleNamespace(tracer=_tracer_from(physical))

    assert np.isnan(latent_module.mass_sheet_frame_lambda0(fit=fit, xp=xp))
    assert np.isnan(latent_module.mass_sheet_frame_m_ap_physical(fit=fit, xp=xp))


def test__latents__through_the_jit_path_of_an_analysis(masked_imaging_7x7, monkeypatch):
    jax, _ = _jax()

    monkeypatch.setattr(
        latent_module,
        "latent_keys_enabled",
        lambda: ["mass_sheet_frame_lambda0", "mass_sheet_frame_m_ap_physical"],
    )

    mass = af.Model(
        al.mp.MassSheetFrame,
        profile_list=[af.Model(al.mp.PowerLawSph, centre=CENTRE, einstein_radius=1.0)],
        theta_ap=1.25,
    )
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=mass),
            source=al.Galaxy(redshift=1.0, light=al.lp.SersicSph()),
        )
    )
    assert [path[-1] for path in model.paths] == ["slope", "mass_offset"]

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=True)

    lambda0, m_ap = jax.jit(
        lambda parameters: latent_module.LatentLens.variables(
            analysis, parameters=parameters, model=model
        )
    )(np.array([2.2, 0.1]))

    assert float(lambda0) == pytest.approx(0.6, rel=1.0e-6)
    assert float(m_ap) == pytest.approx(np.pi * 1.25**2 * 1.06, rel=1.0e-6)


def test__latents_are_off_by_default():
    import yaml
    from pathlib import Path

    config = yaml.safe_load(
        (Path(al.__file__).parent / "config" / "latent.yaml").read_text()
    )

    assert config["mass_sheet_frame_lambda0"] is False
    assert config["mass_sheet_frame_m_ap_physical"] is False


@all_lenses
def test__time_delays__those_of_the_frame_are_too_large_by_one_over_lambda0(lens_from):
    frame, physical, lambda0 = lens_from()
    centre = np.array(CENTRE)

    tracer_physical = _tracer_from(physical)
    tracer_frame = _tracer_from(frame, shear_scale=1.0 / lambda0)

    source_centre = np.array([0.05, 0.04])

    def source_plane_from(points, tracer):
        return tracer.traced_grid_2d_list_from(
            grid=al.Grid2DIrregular(np.reshape(points, (-1, 2)))
        )[-1].array

    # Two images of one source, solved for with the physical lens.
    images = np.array(
        [
            fsolve(
                lambda point: source_plane_from(point, tracer_physical)[0]
                - source_centre,
                x0=start,
                xtol=1.0e-13,
            )
            for start in ([0.1, 1.4], [0.1, -1.2])
        ]
    )
    assert source_plane_from(images, tracer_physical) == pytest.approx(
        np.array([source_centre, source_centre]), abs=1.0e-10
    )
    assert np.hypot(*(images[0] - images[1])) > 1.0

    # The same two points are images of the matching source in the frame.
    source_centre_frame = centre + (source_centre - centre) / lambda0
    assert source_plane_from(images, tracer_frame) == pytest.approx(
        np.array([source_centre_frame, source_centre_frame]), abs=1.0e-9
    )

    delays_physical, delays_frame = (
        tracer.time_delays_from(grid=al.Grid2DIrregular(images)).array
        for tracer in (tracer_physical, tracer_frame)
    )

    delay = delays_physical[0] - delays_physical[1]

    assert abs(delay) > 1.0
    assert delays_frame[0] - delays_frame[1] == pytest.approx(
        delay / lambda0, rel=1.0e-7
    )
