import json
import sys
from pathlib import Path

import numpy as np
import pytest

import autolens as al
from autolens.interop import coolest as interop_coolest

pytest.importorskip("coolest")


def grid():
    return al.Grid2D.uniform(shape_native=(10, 10), pixel_scales=0.12)


def lens_model_galaxies():
    """
    The Slack-thread parity model: PowerLaw + ExternalShear lens with Sersic
    light, Sersic source.
    """
    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(
            centre=(0.05, -0.03),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=70.0),
            intensity=1.2,
            effective_radius=0.9,
            sersic_index=3.5,
        ),
        mass=al.mp.PowerLaw(
            centre=(0.05, -0.03),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=45.0),
            einstein_radius=1.3,
            slope=2.1,
        ),
        shear=al.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.03),
    )
    source = al.Galaxy(
        redshift=1.5,
        bulge=al.lp.Sersic(
            centre=(0.1, 0.2),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.6, angle=-30.0),
            intensity=0.7,
            effective_radius=0.3,
            sersic_index=1.2,
        ),
    )
    return [lens, source]


def test__to_coolest__writes_template_with_coolest_conventions(tmp_path):
    file_path = interop_coolest.to_coolest(
        galaxies=lens_model_galaxies(), file_path=str(tmp_path / "template")
    )

    with open(file_path) as f:
        template = json.load(f)

    entities = template["lensing_entities"]

    types = [entity["type"] for entity in entities]
    assert types.count("Galaxy") == 2
    assert types.count("MassField") == 1

    lens_entity = [
        e for e in entities if e["type"] == "Galaxy" and e["redshift"] == 0.5
    ][0]
    pemd = lens_entity["mass_model"][0]
    assert pemd["type"] == "PEMD"

    parameters = pemd["parameters"]
    assert parameters["gamma"]["point_estimate"]["value"] == pytest.approx(2.1)
    # theta_E is converted to the COOLEST intermediate-axis convention.
    assert parameters["theta_E"]["point_estimate"]["value"] == pytest.approx(
        1.3 * np.sqrt(0.7) * (2.0 / 1.7) ** (1.0 / 1.1)
    )
    assert parameters["q"]["point_estimate"]["value"] == pytest.approx(0.7)
    assert parameters["phi"]["point_estimate"]["value"] == pytest.approx(-45.0)

    # ag.cosmo.Planck15, the default cosmology, has H0 = 67.74.
    assert template["cosmology"]["H0"] == pytest.approx(67.74, rel=1e-3)


def test__round_trip__tracer_is_numerically_identical(tmp_path):
    galaxies = lens_model_galaxies()
    tracer = al.Tracer(galaxies=galaxies)

    file_path = interop_coolest.to_coolest(
        galaxies=tracer, file_path=str(tmp_path / "template")
    )
    tracer_back = interop_coolest.from_coolest(file_path=file_path)

    deflections = tracer.deflections_yx_2d_from(grid=grid())
    deflections_back = tracer_back.deflections_yx_2d_from(grid=grid())

    assert np.asarray(deflections_back) == pytest.approx(
        np.asarray(deflections), rel=1e-6, abs=1e-10
    )

    image = tracer.image_2d_from(grid=grid())
    image_back = tracer_back.image_2d_from(grid=grid())

    assert np.asarray(image_back) == pytest.approx(
        np.asarray(image), rel=1e-6, abs=1e-12
    )


def test__round_trip__nfw_uses_sigma_crit_from_cosmology(tmp_path):
    galaxies = [
        al.Galaxy(
            redshift=0.3,
            mass=al.mp.NFW(
                centre=(0.0, 0.1),
                ell_comps=al.convert.ell_comps_from(axis_ratio=0.85, angle=10.0),
                kappa_s=0.15,
                scale_radius=6.0,
            ),
        ),
        al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=0.5)),
    ]

    # A COOLEST template stores only H0 / Om0, so exact kappa_s recovery is
    # guaranteed only when the same cosmology is supplied to both directions
    # (the template's H0 / Om0 alone recover it to ~1e-5).
    cosmology = al.cosmo.Planck15()

    file_path = interop_coolest.to_coolest(
        galaxies=galaxies, file_path=str(tmp_path / "template"), cosmology=cosmology
    )
    tracer_back = interop_coolest.from_coolest(file_path=file_path, cosmology=cosmology)

    nfw_back = [galaxy for galaxy in tracer_back.galaxies if galaxy.redshift == 0.3][
        0
    ].mass_0

    assert nfw_back.kappa_s == pytest.approx(0.15, rel=1e-8)
    assert nfw_back.scale_radius == pytest.approx(6.0, rel=1e-8)

    tracer_back_default = interop_coolest.from_coolest(file_path=file_path)
    nfw_default = [
        galaxy for galaxy in tracer_back_default.galaxies if galaxy.redshift == 0.3
    ][0].mass_0

    assert nfw_default.kappa_s == pytest.approx(0.15, rel=1e-3)


def test__from_coolest__intermediate_returns_power_law_intermediate(tmp_path):
    import autogalaxy as ag

    galaxies = [
        al.Galaxy(
            redshift=0.5,
            mass=al.mp.PowerLawIntermediate(
                centre=(0.0, 0.0),
                ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=45.0),
                einstein_radius=1.2,
                slope=2.1,
            ),
        ),
        al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph(intensity=0.5)),
    ]

    file_path = interop_coolest.to_coolest(
        galaxies=galaxies, file_path=str(tmp_path / "template")
    )

    tracer_back = interop_coolest.from_coolest(file_path=file_path, intermediate=True)

    mass_back = [g for g in tracer_back.galaxies if g.redshift == 0.5][0].mass_0

    assert isinstance(mass_back, ag.mp.PowerLawIntermediate)
    assert mass_back.einstein_radius == pytest.approx(1.2, rel=1e-12)

    grid = al.Grid2DIrregular([[1.0, 0.5], [-0.3, 0.7]])
    tracer = al.Tracer(galaxies=galaxies)
    assert np.asarray(tracer_back.deflections_yx_2d_from(grid=grid)) == pytest.approx(
        np.asarray(tracer.deflections_yx_2d_from(grid=grid)), rel=1e-8
    )


def test__round_trip__relative_file_path(tmp_path, monkeypatch):
    # The coolest JSONSerializer rejects relative paths — to_coolest /
    # from_coolest must absolutize them.
    monkeypatch.chdir(tmp_path)

    file_path = interop_coolest.to_coolest(
        galaxies=lens_model_galaxies(), file_path="template"
    )

    assert file_path == str(tmp_path / "template.json")

    tracer_back = interop_coolest.from_coolest(file_path="template.json")

    # Two galaxies and one field: a COOLEST `MassField` entity (here the shear peeled off
    # the lens galaxy on export) is imported as an `al.MassField` in `tracer.fields`, not as
    # a third galaxy. The three lensing entities are unchanged; only where they land is.
    assert len(tracer_back.galaxies) == 2
    assert len(tracer_back.fields) == 1


def test__from_coolest__missing_point_estimate_raises(tmp_path):
    pytest.importorskip("coolest")
    from coolest.template.lazy import (
        CoordinatesOrigin,
        Galaxy,
        Instrument,
        LensingEntityList,
        LightModel,
        MassModel,
        Observation,
    )
    from coolest.template.json import JSONSerializer
    from coolest.template.standard import COOLEST

    galaxy = Galaxy("lens", 0.5, mass_model=MassModel("SIE"))
    root = COOLEST(
        "MAP",
        CoordinatesOrigin(),
        LensingEntityList(galaxy),
        Observation(),
        Instrument(0.1),
    )
    path = str(tmp_path / "incomplete")
    JSONSerializer(path, obj=root, check_external_files=False).dump_simple()

    with pytest.raises(ValueError):
        interop_coolest.from_coolest(file_path=f"{path}.json")


def unsupported_model_galaxies():
    """
    A model COOLEST cannot fully represent: an MGE (`Basis` of Gaussians) lens
    light, an isothermal mass with shear and a pixelized (Delaunay) source.
    """
    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_basis.Basis(
            profile_list=[
                al.lp.GaussianSph(intensity=1.0, sigma=0.1),
                al.lp.GaussianSph(intensity=0.5, sigma=0.3),
            ]
        ),
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=45.0),
            einstein_radius=1.6,
        ),
        shear=al.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.03),
    )
    source = al.Galaxy(
        redshift=1.0,
        pixelization=al.Pixelization(
            mesh=al.mesh.Delaunay(pixels=100),
            regularization=al.reg.Constant(coefficient=1.0),
        ),
    )
    return [lens, source]


def test__to_coolest__shape_native_writes_observation_pixel_grid(tmp_path):
    file_path = interop_coolest.to_coolest(
        galaxies=lens_model_galaxies(),
        file_path=str(tmp_path / "template"),
        shape_native=(10, 12),
        pixel_size=0.05,
    )

    with open(file_path) as f:
        template = json.load(f)

    pixels = template["observation"]["pixels"]

    assert pixels["field_of_view_x"] == pytest.approx([-0.3, 0.3])
    assert pixels["field_of_view_y"] == pytest.approx([-0.25, 0.25])
    assert pixels["num_pix_x"] == 12
    assert pixels["num_pix_y"] == 10

    # The grid's pixel scale is the instrument pixel size, which is what
    # COOLEST's plotting API uses to lay the image out.
    pixel_size = (pixels["field_of_view_x"][1] - pixels["field_of_view_x"][0]) / pixels[
        "num_pix_x"
    ]

    assert pixel_size == pytest.approx(template["instrument"]["pixel_size"])


def test__to_coolest__dataset_writes_observation_pixel_grid(tmp_path):
    dataset = al.Imaging(
        data=al.Array2D.no_mask(
            values=np.ones((8, 6)),
            pixel_scales=0.2,
        ),
        noise_map=al.Array2D.no_mask(
            values=np.ones((8, 6)),
            pixel_scales=0.2,
        ),
    )

    file_path = interop_coolest.to_coolest(
        galaxies=lens_model_galaxies(),
        file_path=str(tmp_path / "template"),
        dataset=dataset,
    )

    with open(file_path) as f:
        template = json.load(f)

    pixels = template["observation"]["pixels"]

    assert pixels["num_pix_y"] == 8
    assert pixels["num_pix_x"] == 6
    assert pixels["field_of_view_y"] == pytest.approx([-0.8, 0.8])
    assert pixels["field_of_view_x"] == pytest.approx([-0.6, 0.6])
    assert template["instrument"]["pixel_size"] == pytest.approx(0.2)


def test__to_coolest__no_grid_warns_and_writes_zeros(tmp_path):
    with pytest.warns(UserWarning):
        file_path = interop_coolest.to_coolest(
            galaxies=lens_model_galaxies(), file_path=str(tmp_path / "template")
        )

    with open(file_path) as f:
        template = json.load(f)

    pixels = template["observation"]["pixels"]

    assert pixels["num_pix_x"] == 0
    assert pixels["num_pix_y"] == 0
    assert pixels["field_of_view_x"] == pytest.approx([0.0, 0.0])


def test__to_coolest__unsupported_profiles_raise_by_default(tmp_path):
    import autogalaxy as ag

    with pytest.raises(ag.exc.ProfileException):
        interop_coolest.to_coolest(
            galaxies=unsupported_model_galaxies(),
            file_path=str(tmp_path / "template"),
            shape_native=(10, 10),
        )


def test__to_coolest__on_unsupported_skip_records_skipped_profiles(tmp_path):
    file_path = interop_coolest.to_coolest(
        galaxies=unsupported_model_galaxies(),
        file_path=str(tmp_path / "template"),
        shape_native=(10, 10),
        on_unsupported="skip",
    )

    with open(file_path) as f:
        template = json.load(f)

    skipped = template["meta"]["skipped_profiles"]

    profiles = [entry["profile"] for entry in skipped]

    assert any(
        profile.startswith("Basis(") and "Gaussian" in profile for profile in profiles
    )
    assert "Pixelization(Delaunay)" in profiles

    # The `Basis` is both a light and a mass profile but is recorded once.
    assert len([p for p in profiles if p.startswith("Basis(")]) == 1

    assert [entry["galaxy"] for entry in skipped if "Basis" in entry["profile"]] == [
        "galaxy_0"
    ]

    entities = template["lensing_entities"]

    lens_entity = [
        entity
        for entity in entities
        if entity["type"] == "Galaxy" and entity["redshift"] == 0.5
    ][0]

    # The supported mass profile is still exported, with no light profiles.
    assert [profile["type"] for profile in lens_entity["mass_model"]] == ["SIE"]
    assert lens_entity["light_model"] == []

    # The shear is still written as its own MassField entity.
    assert [entity["type"] for entity in entities].count("MassField") == 1


def test__to_coolest__on_unsupported_invalid_raises(tmp_path):
    with pytest.raises(ValueError):
        interop_coolest.to_coolest(
            galaxies=lens_model_galaxies(),
            file_path=str(tmp_path / "template"),
            shape_native=(10, 10),
            on_unsupported="ignore",
        )


def test__from_coolest__skipped_template_returns_mass_profiles_only(tmp_path):
    file_path = interop_coolest.to_coolest(
        galaxies=unsupported_model_galaxies(),
        file_path=str(tmp_path / "template"),
        shape_native=(10, 10),
        on_unsupported="skip",
    )

    tracer_back = interop_coolest.from_coolest(file_path=file_path)

    from autogalaxy.profiles.light.abstract import LightProfile
    from autogalaxy.profiles.mass.abstract.abstract import MassProfile

    light_profiles = []
    mass_profiles = []

    # `members`, not `galaxies`: the exported `MassField` entity now imports as an
    # `al.MassField` in `tracer.fields`, so the shear is a member of the tracer rather than
    # a profile of a galaxy. The set of imported profiles is unchanged.
    for galaxy in tracer_back.members:
        light_profiles += galaxy.cls_list_from(cls=LightProfile)
        mass_profiles += galaxy.cls_list_from(cls=MassProfile)

    assert light_profiles == []

    types = sorted(type(profile).__name__ for profile in mass_profiles)

    assert types == ["ExternalShear", "Isothermal"]


# ======================================================================================
# MassField
# ======================================================================================


def legacy_galaxy_attached_tracer():
    """
    The galaxy-attached form: an `ExternalShear` and a `MassSheet` bolted onto the lens
    galaxy. This form remains fully supported and its export must never change, which is
    what `test__to_coolest__legacy_galaxy_attached_export_is_byte_identical` pins.
    """
    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(
            centre=(0.05, -0.03),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=70.0),
            intensity=1.2,
            effective_radius=0.9,
            sersic_index=3.5,
        ),
        mass=al.mp.Isothermal(
            centre=(0.05, -0.03),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=45.0),
            einstein_radius=1.3,
        ),
        shear=al.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.03),
        mass_sheet=al.mp.MassSheet(centre=(0.0, 0.0), kappa=0.05),
    )
    source = al.Galaxy(
        redshift=1.5,
        bulge=al.lp.Sersic(
            centre=(0.1, 0.2),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.6, angle=-30.0),
            intensity=0.7,
            effective_radius=0.3,
            sersic_index=1.2,
        ),
    )
    return al.Tracer(galaxies=[lens, source], cosmology=al.cosmo.Planck15())


def test__to_coolest__legacy_galaxy_attached_export_is_byte_identical(tmp_path):
    """
    Regression: the template written for a galaxy-attached external field must be exactly
    what it was before the `fields` slot existed — same entity names (`mass_field_{i}`),
    same ordering, same numbers.

    The fixture was written from the pre-change tree. The comparison is of the JSON text,
    normalised only through `json.load` (the template's `meta` carries no timestamp, only
    the coolest version and a fixed `generated_by` string, so nothing volatile is elided).
    """
    file_path = interop_coolest.to_coolest(
        galaxies=legacy_galaxy_attached_tracer(),
        file_path=str(tmp_path / "template"),
        shape_native=(10, 10),
        pixel_size=0.12,
    )

    # `fixtures/`, not `files/`: the repository's root `.gitignore` excludes every directory
    # named `files`, so a fixture written there would never reach CI.
    fixture_path = (
        Path(__file__).resolve().parent / "fixtures" / "legacy_galaxy_attached.json"
    )

    with open(file_path) as f:
        written = f.read()

    with open(fixture_path) as f:
        expected = f.read()

    assert written == expected

    names = [entity["name"] for entity in json.loads(written)["lensing_entities"]]

    assert names == ["galaxy_0", "mass_field_0", "galaxy_1"]


def test__from_coolest__legacy_export_imports_its_peeled_sheets_as_a_mass_field(
    tmp_path,
):
    """
    The one import behaviour change: a COOLEST `MassField` entity — including the one the
    legacy peel writes for a galaxy-attached shear/sheet — comes back as an `al.MassField`
    in `tracer.fields`, not as an extra galaxy in `tracer.galaxies`.
    """
    file_path = interop_coolest.to_coolest(
        galaxies=legacy_galaxy_attached_tracer(),
        file_path=str(tmp_path / "template"),
        shape_native=(10, 10),
    )

    tracer_back = interop_coolest.from_coolest(file_path=file_path)

    assert len(tracer_back.galaxies) == 2
    assert len(tracer_back.fields) == 1
    assert isinstance(tracer_back.fields[0], al.MassField)
    assert tracer_back.fields[0].redshift == 0.5

    types = sorted(
        type(profile).__name__
        for profile in tracer_back.fields[0].cls_list_from(cls=al.mp.MassProfile)
    )

    assert types == ["ExternalShear", "MassSheet"]


def test__to_coolest__tracer_fields_are_written_as_their_own_entities(tmp_path):
    tracer = al.Tracer(
        galaxies=lens_model_galaxies(),
        fields=[
            al.MassField(
                redshift=0.5,
                shear=al.mp.ExternalShear(gamma_1=0.01, gamma_2=0.02),
                mass_sheet=al.mp.MassSheet(centre=(0.0, 0.0), kappa=0.04),
            )
        ],
    )

    file_path = interop_coolest.to_coolest(
        galaxies=tracer, file_path=str(tmp_path / "template"), shape_native=(10, 10)
    )

    with open(file_path) as f:
        template = json.load(f)

    entities = template["lensing_entities"]
    names = [entity["name"] for entity in entities]

    # `mass_field_0` is the legacy peel of the lens galaxy's own shear; `field_0` is the
    # tracer's `MassField`, carrying both of its profiles.
    assert "field_0" in names

    field_entity = [e for e in entities if e["name"] == "field_0"][0]

    assert field_entity["type"] == "MassField"
    assert field_entity["redshift"] == 0.5
    assert sorted(p["type"] for p in field_entity["mass_model"]) == [
        "ConvergenceSheet",
        "ExternalShear",
    ]


def test__round_trip__a_tracer_with_fields_returns_its_field(tmp_path):
    shear = al.mp.ExternalShear(gamma_1=0.01, gamma_2=0.02)
    mass_sheet = al.mp.MassSheet(centre=(0.0, 0.0), kappa=0.04)

    tracer = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.Isothermal(
                    centre=(0.05, -0.03),
                    ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=45.0),
                    einstein_radius=1.3,
                ),
            ),
            al.Galaxy(redshift=1.5, bulge=al.lp.Sersic(intensity=0.7)),
        ],
        fields=[al.MassField(redshift=0.5, shear=shear, mass_sheet=mass_sheet)],
    )

    file_path = interop_coolest.to_coolest(
        galaxies=tracer, file_path=str(tmp_path / "template"), shape_native=(10, 10)
    )
    tracer_back = interop_coolest.from_coolest(file_path=file_path)

    assert len(tracer_back.fields) == 1
    assert all(not isinstance(galaxy, al.MassField) for galaxy in tracer_back.galaxies)

    profiles = {
        type(profile).__name__: profile
        for profile in tracer_back.fields[0].cls_list_from(cls=al.mp.MassProfile)
    }

    assert profiles["ExternalShear"].gamma_1 == pytest.approx(shear.gamma_1, abs=1e-12)
    assert profiles["ExternalShear"].gamma_2 == pytest.approx(shear.gamma_2, abs=1e-12)
    assert profiles["MassSheet"].kappa == pytest.approx(mass_sheet.kappa, abs=1e-12)

    deflections = tracer.deflections_yx_2d_from(grid=grid())
    deflections_back = tracer_back.deflections_yx_2d_from(grid=grid())

    assert np.asarray(deflections_back) == pytest.approx(
        np.asarray(deflections), rel=1e-6, abs=1e-10
    )


def test__to_coolest__a_field_with_an_unsupported_profile_raises_or_is_recorded(
    tmp_path,
):
    tracer = al.Tracer(
        galaxies=lens_model_galaxies(),
        fields=[
            al.MassField(
                redshift=0.5,
                potential=al.mp.ExternalPotential(gamma_1=0.01, tau_1=0.02),
            )
        ],
    )

    with pytest.raises((al.exc.ProfileException, ValueError)):
        interop_coolest.to_coolest(
            galaxies=tracer,
            file_path=str(tmp_path / "template_raise"),
            shape_native=(10, 10),
        )

    file_path = interop_coolest.to_coolest(
        galaxies=tracer,
        file_path=str(tmp_path / "template_skip"),
        shape_native=(10, 10),
        on_unsupported="skip",
    )

    with open(file_path) as f:
        template = json.load(f)

    skipped = template["meta"]["skipped_profiles"]

    assert {"galaxy": "field_0", "profile": "ExternalPotential"} in skipped


# ======================================================================================
# Pixel grid exports (a fit's MGE lens light and pixelized source)
# ======================================================================================


def _mge_delaunay_fit(shape_native=(15, 15)):
    """
    A DR1-style fit: an MGE (a `Basis` of linear Gaussians) lens light, an
    isothermal mass with shear and a Delaunay pixelized source, on a small
    simulated imaging dataset.
    """
    grid = al.Grid2D.uniform(shape_native=shape_native, pixel_scales=0.2)

    true_lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(intensity=0.5, effective_radius=0.6, sersic_index=3.0),
        mass=al.mp.Isothermal(einstein_radius=1.0),
    )
    true_source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Exponential(centre=(0.1, 0.1), intensity=1.0, effective_radius=0.3),
    )

    psf = al.Convolver.from_gaussian(shape_native=(3, 3), sigma=0.2, pixel_scales=0.2)

    simulator = al.SimulatorImaging(
        exposure_time=300.0,
        psf=psf,
        add_poisson_noise_to_data=False,
        noise_seed=1,
    )

    dataset = simulator.via_tracer_from(
        tracer=al.Tracer(galaxies=[true_lens, true_source]), grid=grid
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native, pixel_scales=0.2, radius=1.4
    )
    dataset = dataset.apply_mask(mask=mask)

    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp_basis.Basis(
            profile_list=[
                al.lp_linear.Gaussian(sigma=sigma) for sigma in (0.1, 0.3, 0.9)
            ]
        ),
        mass=al.mp.Isothermal(einstein_radius=1.0),
        shear=al.mp.ExternalShear(gamma_1=0.01, gamma_2=0.0),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=16, zeroed_pixels=0),
        regularization=al.reg.Constant(coefficient=1.0),
    )
    source = al.Galaxy(redshift=1.0, pixelization=pixelization)

    image_plane_mesh_grid = al.image_mesh.Overlay(
        shape=(4, 4)
    ).image_plane_mesh_grid_from(mask=dataset.mask)

    adapt_images = al.AdaptImages(
        galaxy_image_dict={source: dataset.data},
        galaxy_image_plane_mesh_grid_dict={source: image_plane_mesh_grid},
    )

    return al.FitImaging(
        dataset=dataset,
        tracer=al.Tracer(galaxies=[lens, source]),
        adapt_images=adapt_images,
    )


def test__to_coolest__fit_exports_mge_and_delaunay_source_as_pixel_grids(tmp_path):
    from astropy.io import fits
    from coolest.template.json import JSONSerializer

    fit = _mge_delaunay_fit()

    tracer = fit.tracer_linear_light_profiles_to_light_profiles

    file_path = interop_coolest.to_coolest(
        galaxies=tracer,
        file_path=str(tmp_path / "coolest"),
        fit=fit,
        on_unsupported="skip",
    )

    with open(file_path) as f:
        template = json.load(f)

    # Neither the MGE nor the pixelization is skipped any more.
    assert "skipped_profiles" not in template["meta"]

    lens_entity, source_entity = [
        entity for entity in template["lensing_entities"] if entity["type"] == "Galaxy"
    ]

    assert [p["type"] for p in lens_entity["light_model"]] == ["PixelatedRegularGrid"]
    assert [p["type"] for p in lens_entity["mass_model"]] == ["SIE"]
    assert [p["type"] for p in source_entity["light_model"]] == ["IrregularGrid"]

    lens_pixels = lens_entity["light_model"][0]["parameters"]["pixels"]
    source_pixels = source_entity["light_model"][0]["parameters"]["pixels"]

    # The FITS files sit beside the JSON and are named by file name alone.
    assert lens_pixels["fits_file"]["path"] == "coolest_galaxy_0_light_0.fits"
    assert source_pixels["fits_file"]["path"] == "coolest_galaxy_1_light_0.fits"
    assert (tmp_path / "coolest_galaxy_0_light_0.fits").exists()
    assert (tmp_path / "coolest_galaxy_1_light_0.fits").exists()

    assert lens_pixels["num_pix_x"] == 15
    assert lens_pixels["num_pix_y"] == 15
    assert lens_pixels["field_of_view_x"] == pytest.approx([-1.5, 1.5])
    assert lens_pixels["field_of_view_y"] == pytest.approx([-1.5, 1.5])

    # The lens light image is the solved MGE evaluated on the observation grid,
    # stored bottom row first as COOLEST indexes it.
    basis = tracer.galaxies[0].bulge
    image = basis.image_2d_from(
        grid=al.Grid2D.uniform(shape_native=(15, 15), pixel_scales=0.2)
    ).native
    lens_fits = fits.getdata(tmp_path / "coolest_galaxy_0_light_0.fits")
    assert np.max(np.abs(np.asarray(image))) > 0.0
    assert lens_fits == pytest.approx(np.flipud(np.asarray(image)), rel=1e-6)

    # The source is the fit's reconstruction at its source-plane mesh centres.
    mapper = fit.inversion.cls_list_from(cls=al.Mapper)[0]
    reconstruction = fit.inversion.reconstruction_dict[mapper]
    mesh_grid = np.asarray(mapper.source_plane_mesh_grid)
    table = fits.getdata(tmp_path / "coolest_galaxy_1_light_0.fits")
    assert table["x"] == pytest.approx(mesh_grid[:, 1])
    assert table["y"] == pytest.approx(mesh_grid[:, 0])
    assert table["z"] == pytest.approx(np.asarray(reconstruction))
    assert source_pixels["num_pix"] == len(reconstruction)

    # COOLEST's loader reads both grids back, and each FITS passes the check
    # `check_external_files` makes: its relative path resolves beside the JSON.
    # (The observation block carries no FITS, so a whole-template load with
    # `check_external_files=True` still stops there.)
    from coolest.template.classes.grid import IrregularGrid, PixelatedRegularGrid

    root = JSONSerializer(str(tmp_path / "coolest"), check_external_files=False).load(
        verbose=False
    )

    lens_grid = root.lensing_entities[0].light_model[0].parameters["pixels"]
    assert lens_grid.get_pixels(directory=str(tmp_path)) == pytest.approx(lens_fits)

    checked_lens_grid = PixelatedRegularGrid(
        lens_pixels["fits_file"]["path"],
        field_of_view_x=tuple(lens_pixels["field_of_view_x"]),
        field_of_view_y=tuple(lens_pixels["field_of_view_y"]),
        num_pix_x=15,
        num_pix_y=15,
        check_fits_file=True,
        fits_file_dir=str(tmp_path),
    )
    assert checked_lens_grid.pixel_size == pytest.approx(0.2)

    checked_source_grid = IrregularGrid(
        source_pixels["fits_file"]["path"],
        check_fits_file=True,
        fits_file_dir=str(tmp_path),
    )
    assert checked_source_grid.num_pix == len(reconstruction)
    _, _, z = checked_source_grid.get_xyz()
    assert z == pytest.approx(np.asarray(reconstruction))


def test__to_coolest__mirror_fit_y_mirrors_the_source_mesh(tmp_path):
    from astropy.io import fits

    fit = _mge_delaunay_fit()

    interop_coolest.to_coolest(
        galaxies=fit.tracer_linear_light_profiles_to_light_profiles,
        file_path=str(tmp_path / "coolest"),
        fit=fit,
        mirror_fit_y=True,
    )

    mapper = fit.inversion.cls_list_from(cls=al.Mapper)[0]
    mesh_grid = np.asarray(mapper.source_plane_mesh_grid)
    table = fits.getdata(tmp_path / "coolest_galaxy_1_light_0.fits")

    assert table["y"] == pytest.approx(-mesh_grid[:, 0])
    assert table["x"] == pytest.approx(mesh_grid[:, 1])


def test__to_coolest__fit_with_no_galaxies_exports_its_solved_tracer(tmp_path):
    fit = _mge_delaunay_fit()

    file_path = interop_coolest.to_coolest(
        galaxies=None, file_path=str(tmp_path / "coolest"), fit=fit
    )

    with open(file_path) as f:
        template = json.load(f)

    lens_entity = template["lensing_entities"][0]
    assert [p["type"] for p in lens_entity["light_model"]] == ["PixelatedRegularGrid"]


def test__to_coolest__fit_galaxy_count_mismatch_raises(tmp_path):
    fit = _mge_delaunay_fit()

    with pytest.raises(ValueError):
        interop_coolest.to_coolest(
            galaxies=lens_model_galaxies()[:1],
            file_path=str(tmp_path / "coolest"),
            fit=fit,
        )


def test__to_coolest__linear_basis_without_solved_intensities_is_still_skipped(
    tmp_path,
):
    fit = _mge_delaunay_fit()

    # `fit.tracer` still holds the linear Gaussians, which have no intensity.
    file_path = interop_coolest.to_coolest(
        galaxies=fit.tracer,
        file_path=str(tmp_path / "coolest"),
        fit=fit,
        on_unsupported="skip",
    )

    with open(file_path) as f:
        template = json.load(f)

    profiles = [entry["profile"] for entry in template["meta"]["skipped_profiles"]]

    assert len([p for p in profiles if p.startswith("Basis(")]) == 1
    assert "Pixelization(Delaunay)" not in profiles


def test__from_coolest__pixel_grids_are_skipped_with_a_warning(tmp_path):
    fit = _mge_delaunay_fit()

    file_path = interop_coolest.to_coolest(
        galaxies=fit.tracer_linear_light_profiles_to_light_profiles,
        file_path=str(tmp_path / "coolest"),
        fit=fit,
    )

    with pytest.warns(UserWarning, match="one-way"):
        tracer_back = interop_coolest.from_coolest(file_path=file_path)

    from autogalaxy.profiles.light.abstract import LightProfile
    from autogalaxy.profiles.mass.abstract.abstract import MassProfile

    light_profiles = []
    mass_profiles = []

    for member in tracer_back.members:
        light_profiles += member.cls_list_from(cls=LightProfile)
        mass_profiles += member.cls_list_from(cls=MassProfile)

    assert light_profiles == []

    # The fitted isothermal is circular, so it imports as an `IsothermalSph`.
    assert sorted(type(p).__name__ for p in mass_profiles) == [
        "ExternalShear",
        "IsothermalSph",
    ]


def test__to_coolest__non_square_observation_does_not_export_a_basis_grid(tmp_path):
    # COOLEST's reader rejects a non-square `PixelatedRegularGrid`, so the MGE
    # falls back to the unsupported path; the source grid is unaffected.
    fit = _mge_delaunay_fit(shape_native=(15, 21))

    with pytest.warns(UserWarning, match="not square"):
        file_path = interop_coolest.to_coolest(
            galaxies=fit.tracer_linear_light_profiles_to_light_profiles,
            file_path=str(tmp_path / "coolest"),
            fit=fit,
            on_unsupported="skip",
        )

    with open(file_path) as f:
        template = json.load(f)

    profiles = [entry["profile"] for entry in template["meta"]["skipped_profiles"]]
    assert len([p for p in profiles if p.startswith("Basis(")]) == 1

    lens_entity, source_entity = [
        entity for entity in template["lensing_entities"] if entity["type"] == "Galaxy"
    ]
    assert lens_entity["light_model"] == []
    assert [p["type"] for p in source_entity["light_model"]] == ["IrregularGrid"]


def test__attach_fits__coolest_missing__raises_with_install_instructions(monkeypatch):
    # `None` in `sys.modules` makes the import raise, as it does without coolest.
    monkeypatch.setitem(sys.modules, "coolest.template.classes.fits_file", None)

    with pytest.raises(ImportError, match=r"pip install autolens\[coolest\]"):
        interop_coolest._attach_fits(grid_parameter=None, fits_name="grid.fits")
