"""
Which models of the source and the lens the four potential correction fits support, and the errors for those they do
not.
"""

import importlib.util
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import autoarray as aa
import autolens as al

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="apply_sparse_operator requires the optional JAX dependency",
)

FITS = [
    "imaging",
    "imaging_iterative",
    "interferometer",
    pytest.param("interferometer_iterative", marks=requires_jax),
]

# With both routes of the one-shot fit of visibilities.
FITS_ALL_ROUTES = [
    *FITS,
    pytest.param("interferometer_sparse", marks=requires_jax),
]


class Datasets:
    def __init__(self, imaging, interferometer):
        self.imaging = imaging
        self.interferometer = interferometer

    def adapt_image_from(self, kind):
        """
        An image which is brighter towards the top, so it is not the same as no adapt image.
        """
        mask = (
            self.imaging.mask
            if kind.startswith("imaging")
            else self.interferometer.real_space_mask
        )
        return al.Array2D(
            values=np.arange(mask.pixels_in_mask, 0.0, -1.0), mask=mask
        )


@pytest.fixture(name="datasets")
def make_datasets(masked_imaging_7x7, interferometer_7):
    return Datasets(imaging=masked_imaging_7x7, interferometer=interferometer_7)


def lens_from(redshift=0.5, **kwargs):
    """
    A lens off the centre of the small image, whose pixels it would otherwise trace onto each other.
    """
    return al.Galaxy(
        redshift=redshift,
        mass=al.mp.IsothermalSph(centre=(0.2, 0.1), einstein_radius=0.6),
        **kwargs,
    )


def fit_from(kind, datasets, lens=None, mesh=None, regularization=None, **kwargs):
    kwargs = dict(
        lens_start=lens if lens is not None else lens_from(),
        dpsi_pixelization=al.pc.DpsiPixelization(
            mesh=al.pc.RegularDpsiMesh(factor=1),
            regularization=aa.reg.CurvatureMask(coefficient=1.0),
        ),
        src_pixelization=al.Pixelization(
            mesh=mesh or al.mesh.RectangularUniform(shape=(3, 3)),
            regularization=regularization or al.reg.Constant(coefficient=1.0),
        ),
        **kwargs,
    )
    source_start = al.pc.AnalyticSrcFactory(
        source_galaxy=al.Galaxy(redshift=1.0, bulge=al.lp.SersicSph())
    )

    if kind == "imaging":
        return al.pc.FitDpsiSrcImaging(
            masked_imaging=datasets.imaging, source_start=source_start, **kwargs
        )
    if kind == "imaging_iterative":
        return al.pc.IterFitDpsiSrcImaging(
            masked_imaging=datasets.imaging, **{"n_iter": 1, **kwargs}
        )
    if kind in ("interferometer", "interferometer_sparse"):
        return al.pc.FitDpsiSrcInterferometer(
            dataset=dataset_from(kind, datasets),
            source_start=source_start,
            use_sparse_operator=kind == "interferometer_sparse",
            **kwargs,
        )
    return al.pc.IterFitDpsiSrcInterferometer(
        dataset=datasets.interferometer.apply_sparse_operator(),
        **{"n_iter": 1, **kwargs},
    )


def log_evidence_from(fit):
    if hasattr(fit, "solve_joint_optimization"):
        fit.solve_joint_optimization()
        return fit.log_evidence()
    return fit.log_evidence


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("adapts", ["regularization", "mesh", "image_mesh"])
def test__source_adapts_to_the_adapt_image(kind, adapts, datasets):
    """
    The adapt image reaches the source, whichever of its parts adapts to it: another image gives another evidence.
    """
    kwargs = {
        "regularization": dict(
            regularization=al.reg.Adapt(
                inner_coefficient=0.01, outer_coefficient=1.0, signal_scale=1.0
            )
        ),
        "mesh": dict(mesh=al.mesh.RectangularRTUAdaptImage(shape=(5, 5))),
        "image_mesh": dict(
            mesh=al.mesh.Delaunay(pixels=6),
            regularization=al.reg.AdaptSplit(
                inner_coefficient=0.01, outer_coefficient=1.0, signal_scale=1.0
            ),
            src_image_mesh=al.image_mesh.Hilbert(
                pixels=6, weight_floor=0.0, weight_power=1.0
            ),
        ),
    }[adapts]

    adapt_image = datasets.adapt_image_from(kind=kind)

    log_evidence_list = [
        log_evidence_from(fit_from(kind, datasets, adapt_image=image, **kwargs))
        for image in (adapt_image, al.Array2D(adapt_image[::-1], adapt_image.mask))
    ]

    assert np.isfinite(log_evidence_list).all()
    assert log_evidence_list[0] != pytest.approx(log_evidence_list[1], rel=1.0e-6)


def test__adapt_image__source_blocks_are_those_of_an_ordinary_fit(datasets):
    fit = fit_from(
        "imaging",
        datasets,
        regularization=al.reg.Adapt(
            inner_coefficient=0.01, outer_coefficient=1.0, signal_scale=1.0
        ),
        adapt_image=datasets.adapt_image_from(kind="imaging"),
    )

    source = al.Galaxy(redshift=1.0, pixelization=fit.src_pixelization)
    ordinary_fit = al.FitImaging(
        dataset=fit.masked_imaging,
        tracer=al.Tracer(galaxies=[fit.lens_start, source]),
        adapt_images=al.AdaptImages(galaxy_image_dict={source: fit.adapt_image}),
        settings=fit.settings_inversion,
    )

    np.testing.assert_allclose(
        fit.src_regularization_matrix, ordinary_fit.inversion.regularization_matrix
    )


LIGHT = {
    "sersic": dict(bulge=al.lp.Sersic(centre=(0.1, 0.2), intensity=0.3)),
    "light_and_mass": dict(
        bulge=al.lmp.Sersic(centre=(0.1, 0.2), intensity=0.3, mass_to_light_ratio=0.5)
    ),
    "basis": dict(
        bulge=al.lp_basis.Basis(
            profile_list=[
                al.lp.Gaussian(centre=(0.1, 0.2), intensity=0.3, sigma=sigma)
                for sigma in (0.5, 2.0)
            ]
        )
    ),
    "operated_and_ordinary": dict(
        point=al.lp_operated.Gaussian(centre=(0.1, 0.2), intensity=0.3, sigma=0.5),
        bulge=al.lp.Sersic(centre=(0.1, 0.2), intensity=0.3),
    ),
}


def dataset_from(kind, datasets):
    if kind.startswith("imaging"):
        return datasets.imaging
    if kind == "interferometer":
        return datasets.interferometer
    return datasets.interferometer.apply_sparse_operator()


def ordinary_fit_from(
    kind, datasets, lens, src_pixelization, settings, source_redshift=1.0
):
    """
    The fit of the same source and lens without corrections to the potential.
    """
    dataset = dataset_from(kind, datasets)
    cls = al.FitInterferometer

    if kind.startswith("imaging"):
        # The potential correction fits of an image set the over sampling of the source, but not of the lens light.
        dataset = dataset.apply_over_sampling(over_sample_size_pixelization=4)
        cls = al.FitImaging

    return cls(
        dataset=dataset,
        tracer=al.Tracer(
            galaxies=[
                lens,
                al.Galaxy(redshift=source_redshift, pixelization=src_pixelization),
            ]
        ),
        settings=settings,
    )


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("light", LIGHT)
def test__ordinary_lens_light__without_corrections_is_the_ordinary_fit(
    kind, light, datasets
):
    """
    Without a response of the image to them the corrections are zero, and only the ordinary fit is left.
    """
    lens = lens_from(**LIGHT[light])
    settings = al.Settings(use_positive_only_solver=False, use_border_relocator=True)
    dpsi_gradient_matrix = fit_from(kind, datasets).dpsi_gradient_matrix

    fit = fit_from(
        kind,
        datasets,
        lens=lens,
        settings_inversion=settings,
        preloads={"dpsi_grad_mat": 0.0 * dpsi_gradient_matrix},
        **({"n_iter": 30} if kind.endswith("iterative") else {}),
    )
    ordinary_fit = ordinary_fit_from(
        kind, datasets, lens, fit.src_pixelization, settings
    )

    assert log_evidence_from(fit) == pytest.approx(
        ordinary_fit.log_evidence, rel=1.0e-8
    )


@pytest.mark.parametrize("kind", FITS)
def test__ordinary_lens_light__is_subtracted_from_the_data(kind, datasets):
    """
    A fit with the light of the lens is that without it to the data from which the light was subtracted before.
    """
    lens = lens_from(**LIGHT["sersic"])
    fit = fit_from(kind, datasets, lens=lens)
    log_evidence = log_evidence_from(fit)

    assert log_evidence != pytest.approx(
        log_evidence_from(fit_from(kind, datasets)), rel=1.0e-4
    )

    tracer = al.Tracer(galaxies=[lens])
    imaging, interferometer = datasets.imaging, datasets.interferometer

    subtracted_datasets = Datasets(
        imaging=al.Imaging(
            data=al.FitImaging(imaging, tracer).profile_subtracted_image,
            noise_map=imaging.noise_map,
            psf=imaging.psf,
        ),
        interferometer=al.Interferometer(
            data=al.FitInterferometer(
                interferometer, tracer
            ).profile_subtracted_visibilities,
            noise_map=interferometer.noise_map,
            uv_wavelengths=interferometer.uv_wavelengths,
            real_space_mask=interferometer.real_space_mask,
            transformer_class=type(interferometer.transformer),
        ),
    )

    assert log_evidence == pytest.approx(
        log_evidence_from(fit_from(kind, subtracted_datasets)), rel=1.0e-8
    )


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("has_light", [False, True])
def test__several_lens_galaxies__same_as_one_with_all_their_profiles(
    kind, has_light, datasets
):
    mass = al.mp.IsothermalSph(centre=(0.5, 0.4), einstein_radius=0.2)
    light = LIGHT["sersic"] if has_light else {}
    satellite_light = (
        dict(disk=al.lp.Gaussian(centre=(0.5, 0.4), intensity=0.2, sigma=0.3))
        if has_light
        else {}
    )
    satellite = al.Galaxy(redshift=0.5, satellite=mass, **satellite_light)

    log_evidence_list = [
        log_evidence_from(fit_from(kind, datasets, lens=lens))
        for lens in (
            al.Galaxies([lens_from(**light), satellite]),
            lens_from(satellite=mass, **light, **satellite_light),
        )
    ]

    assert log_evidence_list[0] == pytest.approx(log_evidence_list[1], rel=1.0e-10)


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("redshift", [1.0, 1.2])
def test__source_is_behind_the_lens__without_corrections_is_the_ordinary_fit(
    kind, redshift, datasets
):
    """
    The ordinary fit does not depend on how far behind the lens its source is, and is not that without a lens.
    """
    lens = lens_from(redshift=redshift)
    settings = al.Settings(use_positive_only_solver=False, use_border_relocator=True)

    fit = fit_from(
        kind,
        datasets,
        lens=lens,
        settings_inversion=settings,
        preloads={
            "dpsi_grad_mat": 0.0 * fit_from(kind, datasets).dpsi_gradient_matrix
        },
        **({"n_iter": 30} if kind.endswith("iterative") else {}),
    )
    log_evidence = log_evidence_from(fit)

    for source_redshift in (redshift + 0.01, 3.0, 1000.0):
        ordinary_fit = ordinary_fit_from(
            kind, datasets, lens, fit.src_pixelization, settings, source_redshift
        )
        assert log_evidence == pytest.approx(ordinary_fit.log_evidence, rel=1.0e-8)

    unlensed_fit = ordinary_fit_from(
        kind, datasets, al.Galaxy(redshift=0.5), fit.src_pixelization, settings
    )
    assert log_evidence != pytest.approx(unlensed_fit.log_evidence, rel=1.0e-4)


@pytest.mark.parametrize("kind", FITS)
@pytest.mark.parametrize("redshift", [1.0, 1.2, 1100.0])
@pytest.mark.parametrize("has_satellite", [False, True])
def test__source_is_behind_the_lens__same_fit_whatever_the_redshift_of_the_lens(
    kind, redshift, has_satellite, datasets
):
    def lens_at(redshift):
        lens = lens_from(redshift=redshift)
        if not has_satellite:
            return lens
        return al.Galaxies([lens, al.Galaxy(redshift=redshift, **SATELLITE_MASS)])

    log_evidence, log_evidence_nearby = [
        log_evidence_from(fit_from(kind, datasets, lens=lens_at(z)))
        for z in (redshift, 0.5)
    ]

    assert log_evidence == pytest.approx(log_evidence_nearby, rel=1.0e-10)


@pytest.mark.parametrize("kind", FITS_ALL_ROUTES)
@pytest.mark.parametrize("is_first", [False, True])
def test__source_is_behind_the_lens__galaxy_without_profiles_further_than_the_lens(
    kind, is_first, datasets
):
    galaxies = [lens_from(), al.Galaxy(redshift=1.2)]
    lens = al.Galaxies(galaxies[::-1] if is_first else galaxies)

    assert log_evidence_from(fit_from(kind, datasets, lens=lens)) == pytest.approx(
        log_evidence_from(fit_from(kind, datasets)), rel=1.0e-10
    )


SATELLITE_LIGHT = dict(bulge=al.lp.Sersic(centre=(0.5, 0.4), intensity=0.3))
SATELLITE_MASS = dict(mass=al.mp.IsothermalSph(centre=(0.5, 0.4), einstein_radius=0.2))
SATELLITE_ZERO_MASS = dict(
    mass=al.mp.IsothermalSph(centre=(0.5, 0.4), einstein_radius=0.0)
)


def satellite_basis_from(profile=None):
    """
    A `Basis` is a mass profile by its class, whatever is in it. With a `profile` it has another `Basis` in it.
    """
    basis = al.lp_basis.Basis(
        profile_list=[
            al.lp.Gaussian(centre=(0.5, 0.4), intensity=0.2, sigma=sigma)
            for sigma in (0.3, 0.8)
        ]
    )
    if profile is not None:
        basis = al.lp_basis.Basis(
            profile_list=[basis, al.lp_basis.Basis(profile_list=[profile])]
        )
    return dict(bulge=basis)


SATELLITE_LIGHT_AND_MASS = al.lmp.Sersic(
    centre=(0.5, 0.4), intensity=0.3, mass_to_light_ratio=0.5
)


@pytest.mark.parametrize("kind", FITS_ALL_ROUTES)
@pytest.mark.parametrize("is_first", [False, True])
@pytest.mark.parametrize(
    "redshift, profiles",
    [
        (0.3, SATELLITE_LIGHT),
        (0.3, satellite_basis_from()),
        (0.3, satellite_basis_from(al.lp.SersicSph(centre=(0.5, 0.4)))),
        (0.3, {}),
        (0.7, {}),
        # A mass profile of zero strength is no mass, with or without light in its galaxy.
        (0.3, SATELLITE_ZERO_MASS),
        (0.7, SATELLITE_ZERO_MASS),
        (0.3, {**SATELLITE_LIGHT, **SATELLITE_ZERO_MASS}),
        (0.3, satellite_basis_from(SATELLITE_ZERO_MASS["mass"])),
        # The redshift of the lens apart from rounding, where 0.1 + 0.7 - 0.3 is not 0.5.
        (0.1 + 0.7 - 0.3, SATELLITE_MASS),
    ],
)
def test__several_lens_galaxies__redshifts_which_do_not_matter(
    kind, redshift, profiles, is_first, datasets
):
    """
    The lens has the redshift 0.5. Light in front of all mass is not lensed, like light in the plane of the lens.
    """

    def lens_at(satellite_redshift):
        galaxies = [lens_from(), al.Galaxy(redshift=satellite_redshift, **profiles)]
        return al.Galaxies(galaxies[::-1] if is_first else galaxies)

    log_evidence, log_evidence_one_redshift = [
        log_evidence_from(fit_from(kind, datasets, lens=lens_at(satellite_redshift)))
        for satellite_redshift in (redshift, 0.5)
    ]

    assert log_evidence == pytest.approx(log_evidence_one_redshift, rel=1.0e-10)


def test__several_lens_galaxies__imaging_fit_with_a_regularized_basis_in_front(
    datasets,
):
    log_evidence_list = [
        fit_from(
            "imaging",
            datasets,
            lens=al.Galaxies(
                [
                    lens_from(),
                    al.Galaxy(
                        redshift=redshift,
                        bulge=lens_with_regularized_basis_from().bulge,
                    ),
                ]
            ),
        ).log_evidence
        for redshift in (0.3, 0.5)
    ]

    assert log_evidence_list[0] == pytest.approx(log_evidence_list[1], rel=1.0e-10)


@pytest.mark.parametrize("kind", FITS_ALL_ROUTES)
@pytest.mark.parametrize(
    "redshift, profiles",
    [
        (0.3, SATELLITE_MASS),
        (0.7, SATELLITE_MASS),
        (0.7, SATELLITE_LIGHT),
        (0.3, satellite_basis_from(SATELLITE_MASS["mass"])),
        (0.3, satellite_basis_from(SATELLITE_LIGHT_AND_MASS)),
        (0.3, dict(bulge=SATELLITE_LIGHT_AND_MASS)),
        (0.7, satellite_basis_from()),
        (0.7, {**SATELLITE_LIGHT, **SATELLITE_ZERO_MASS}),
        (0.3, dict(**SATELLITE_ZERO_MASS, shear=al.mp.ExternalShear(gamma_1=0.01))),
    ],
)
def test__several_lens_galaxies__refuse_more_than_one_lens_plane(
    kind, redshift, profiles, datasets
):
    lens = al.Galaxies([lens_from(), al.Galaxy(redshift=redshift, **profiles)])

    with pytest.raises(ValueError, match="one lens plane"):
        log_evidence_from(fit_from(kind, datasets, lens=lens))


def test__several_lens_galaxies__one_shot_imaging_fit_with_a_pixelization(datasets):
    """
    A pixelization is light: it can be in front of the mass, but one behind it needs a second lens plane. The other
    fits do not support a lens with a pixelization.
    """

    def fit_at(redshift):
        satellite = al.Galaxy(
            redshift=redshift,
            pixelization=al.Pixelization(
                mesh=al.mesh.RectangularUniform(shape=(3, 3)),
                regularization=al.reg.MaternKernel(coefficient=1.0, scale=1.0, nu=2.5),
            ),
        )
        return fit_from(
            "imaging", datasets, lens=al.Galaxies([lens_from(), satellite])
        )

    assert fit_at(redshift=0.3).log_evidence == pytest.approx(
        fit_at(redshift=0.5).log_evidence, rel=1.0e-10
    )

    with pytest.raises(ValueError, match="one lens plane"):
        fit_at(redshift=0.7).log_evidence


@pytest.mark.parametrize(
    "cls",
    [
        al.pc.DpsiSrcInvInterferometerAnalysis,
        al.pc.IterDpsiSrcInvInterferometerAnalysis,
    ],
)
def test__interferometer_analysis__pickled_before_it_had_a_dpsi_mask(cls, datasets):
    """
    The checkpoint of a search holds the pickled analysis, so a search which was started before the attribute was added
    resumes with an analysis without it.
    """
    kwargs = (
        dict(source_start=None) if cls is al.pc.DpsiSrcInvInterferometerAnalysis else {}
    )
    analysis = cls(dataset=datasets.interferometer, lens_start=lens_from(), **kwargs)
    del analysis.__dict__["dpsi_mask"]

    assert pickle.loads(pickle.dumps(analysis)).dpsi_mask is None


@requires_jax
@pytest.mark.parametrize("kind", ["interferometer", "interferometer_iterative"])
def test__interferometer_analysis__dpsi_mask(kind, datasets):
    interferometer = datasets.interferometer
    dpsi_mask = np.array(interferometer.real_space_mask)

    # A real-space mask which is larger than that of the corrections.
    datasets.interferometer = al.Interferometer(
        data=interferometer.data,
        noise_map=interferometer.noise_map,
        uv_wavelengths=interferometer.uv_wavelengths,
        real_space_mask=al.Mask2D.circular(
            shape_native=(7, 7), pixel_scales=1.0, radius=2.5
        ),
        transformer_class=type(interferometer.transformer),
    )
    dataset = datasets.interferometer.apply_sparse_operator()

    fit = fit_from(kind, datasets, dpsi_mask=dpsi_mask)
    kwargs = dict(dataset=dataset, lens_start=fit.lens_start, dpsi_mask=dpsi_mask)

    if kind == "interferometer":
        analysis = al.pc.DpsiSrcInvInterferometerAnalysis(
            source_start=fit.source_start, use_sparse_operator=False, **kwargs
        )
    else:
        analysis = al.pc.IterDpsiSrcInvInterferometerAnalysis(
            n_iter=1, gauge_constraints=False, **kwargs
        )

    instance = al.pc.DpsiSrcPixelization(
        dpsi_pixelization=fit.dpsi_pixelization, src_pixelization=fit.src_pixelization
    )
    log_likelihood = analysis.log_likelihood_function(instance=instance)

    assert log_likelihood == pytest.approx(log_evidence_from(fit), rel=1.0e-8)
    assert log_likelihood != pytest.approx(
        log_evidence_from(fit_from(kind, datasets)), rel=1.0e-6
    )


@requires_jax
def test__ordinary_lens_light__sparse_route_of_the_interferometer_fit(datasets):
    lens = lens_from(**LIGHT["sersic"])

    fit = fit_from("interferometer", datasets, lens=lens)
    datasets.interferometer = datasets.interferometer.apply_sparse_operator()
    sparse_fit = fit_from("interferometer", datasets, lens=lens)
    sparse_fit.use_sparse_operator = True

    assert sparse_fit.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


@requires_jax
def test__ordinary_lens_light__iterative_imaging_fit_with_jax(datasets):
    import jax.numpy as jnp

    lens = lens_from(**LIGHT["sersic"])
    fit = fit_from("imaging_iterative", datasets, lens=lens)
    fit_jax = fit_from("imaging_iterative", datasets, lens=lens)
    fit_jax.solve_joint_optimization(xp=jnp)

    assert fit_jax.log_evidence(xp=jnp) == pytest.approx(
        log_evidence_from(fit), rel=1.0e-8
    )


def test__ordinary_lens_light__with_a_regularized_basis(datasets):
    # The linear light profiles use the over sampling of the fit.
    datasets.imaging = datasets.imaging.apply_over_sampling(over_sample_size_lp=4)
    lens = lens_with_regularized_basis_from(disk=al.lp.Sersic(intensity=0.3))
    settings = al.Settings(use_positive_only_solver=False, use_border_relocator=True)
    fit = fit_from("imaging", datasets, lens=lens)
    fit = fit_from(
        "imaging",
        datasets,
        lens=lens,
        settings_inversion=settings,
        preloads={"dpsi_grad_mat": 0.0 * fit.dpsi_gradient_matrix},
    )
    ordinary_fit = ordinary_fit_from(
        "imaging", datasets, lens, fit.src_pixelization, settings
    )

    assert fit.log_evidence == pytest.approx(ordinary_fit.log_evidence, rel=1.0e-8)


@pytest.mark.parametrize("kind", ["imaging", "imaging_iterative", "interferometer"])
def test__ordinary_lens_light__is_in_the_model_data(
    kind, datasets, monkeypatch, tmp_path
):
    """
    The model data and the figures compare the data to the source and the light of the lens.
    """
    lens = lens_from(**LIGHT["sersic"])
    fit = fit_from(kind, datasets, lens=lens)
    log_evidence_from(fit)
    dataset = dataset_from(kind, datasets)

    if kind == "interferometer":
        light = al.FitInterferometer(dataset, al.Tracer(galaxies=[lens])).model_data
        source = dataset.transformer.visibilities_from(
            image=al.Array2D(
                fit.real_space_mapping_matrix @ fit.src_dpsi_slim,
                mask=dataset.real_space_mask,
            )
        )
        np.testing.assert_allclose(fit.model_visibilities, light + source, rtol=1.0e-8)
        return

    panels = []
    monkeypatch.setattr(
        al.pc.visualize,
        "imshow_masked_data",
        lambda data_1d, *args, **kwargs: panels.append(np.array(data_1d)),
    )

    if kind == "imaging":
        al.pc.visualize.show_fit_dpsi_src(fit, output=str(tmp_path / "fit.png"))
        source = fit.mapping_matrix @ fit.src_dpsi_slim
    else:
        fit.visualize_output_dir = str(tmp_path)
        fit.show(fit.src_map_mat, fit.s_opt, fit.dpsi_opt, output="fit.png")
        source = fit.src_map_mat @ fit.s_opt

    light = al.FitImaging(dataset, al.Tracer(galaxies=[lens])).model_data

    np.testing.assert_allclose(panels[0], dataset.data)
    np.testing.assert_allclose(panels[3], source + light)
    np.testing.assert_allclose(panels[4], dataset.data - source - light)


@pytest.mark.parametrize("kind", FITS)
def test__linear_light_profile__clear_error(kind, datasets):
    lens = lens_from(bulge=al.lp_linear.Sersic())

    with pytest.raises(aa.exc.PixelizationException, match="linear light profiles"):
        log_evidence_from(fit_from(kind, datasets, lens=lens))


def lens_with_regularized_basis_from(**kwargs):
    return lens_from(
        bulge=al.lp_basis.Basis(
            profile_list=[al.lp_linear.Gaussian(sigma=sigma) for sigma in (0.5, 2.0)],
            regularization=al.reg.ConstantZeroth(
                coefficient_neighbor=1.0, coefficient_zeroth=1.0
            ),
        ),
        **kwargs,
    )


def test__basis_with_a_regularization__imaging_fit_includes_its_intensities(datasets):
    lens = lens_with_regularized_basis_from()
    fit = fit_from("imaging", datasets, lens=lens)

    assert fit.log_evidence == pytest.approx(-13.68955275523858, rel=1.0e-10)

    # Without a response of the image to them the corrections are zero, and only the ordinary fit is left.
    settings = al.Settings(use_positive_only_solver=False, use_border_relocator=True)
    n_data, n_dpsi = fit.dpsi_mapping_matrix.shape
    fit = fit_from(
        "imaging",
        datasets,
        lens=lens,
        settings_inversion=settings,
        preloads={"dpsi_map_mat": np.zeros((n_data, n_dpsi))},
    )
    ordinary_fit = al.FitImaging(
        dataset=fit.masked_imaging,
        tracer=al.Tracer(
            galaxies=[lens, al.Galaxy(redshift=1.0, pixelization=fit.src_pixelization)]
        ),
        settings=settings,
    )

    assert fit.log_evidence == pytest.approx(ordinary_fit.log_evidence, rel=1.0e-10)
    assert np.all(fit.src_dpsi_slim[-n_dpsi:] == 0.0)


@pytest.mark.parametrize("kind", FITS[1:])
def test__basis_with_a_regularization__clear_error_of_the_other_fits(kind, datasets):
    fit = fit_from(kind, datasets, lens=lens_with_regularized_basis_from())

    with pytest.raises(aa.exc.PixelizationException, match="linear light profiles"):
        log_evidence_from(fit)


def test__iterative_imaging_analysis__default_settings(datasets):
    fit = fit_from("imaging_iterative", datasets)
    analysis = al.pc.IterDpsiSrcInvAnalysis(
        masked_imaging=datasets.imaging, lens_start=fit.lens_start, n_iter=1
    )
    instance = al.pc.DpsiSrcPixelization(
        dpsi_pixelization=fit.dpsi_pixelization, src_pixelization=fit.src_pixelization
    )

    assert np.isfinite(analysis.log_likelihood_function(instance=instance))


def test__iterative_imaging_analysis__can_be_pickled(datasets):
    """
    The checkpoint of a search pickles the analysis.
    """
    analysis = al.pc.IterDpsiSrcInvAnalysis(
        masked_imaging=datasets.imaging, lens_start=lens_from(), n_iter=1
    )
    unpickled = pickle.loads(pickle.dumps(analysis))

    assert unpickled.xp is np
    assert unpickled.n_iter == 1


def test__iterative_imaging_analysis__source_mesh_from_an_image_mesh(
    datasets, tmp_path
):
    kwargs = dict(
        adapt_image=datasets.adapt_image_from(kind="imaging"),
        src_image_mesh=al.image_mesh.Hilbert(
            pixels=6, weight_floor=0.0, weight_power=1.0
        ),
    )
    fit = fit_from(
        "imaging_iterative",
        datasets,
        mesh=al.mesh.Delaunay(pixels=6),
        regularization=al.reg.AdaptSplit(
            inner_coefficient=0.01, outer_coefficient=1.0, signal_scale=1.0
        ),
        gauge_constraints=True,
        **kwargs,
    )
    analysis = al.pc.IterDpsiSrcInvAnalysis(
        masked_imaging=datasets.imaging, lens_start=fit.lens_start, n_iter=1, **kwargs
    )
    instance = al.pc.DpsiSrcPixelization(
        dpsi_pixelization=fit.dpsi_pixelization, src_pixelization=fit.src_pixelization
    )

    assert analysis.log_likelihood_function(instance=instance) == pytest.approx(
        log_evidence_from(fit), rel=1.0e-10
    )

    analysis.visualize(paths=SimpleNamespace(image_path=tmp_path), instance=instance)

    assert (tmp_path / "final.png").exists()


@pytest.mark.parametrize("kind", FITS)
def test__lens_pixelization_with_a_constrained_level(kind, datasets):
    """
    The joint fit of an image includes the pixels of the lens in its system. The other fits map the solution to the mesh
    of the source alone.
    """
    lens = lens_from(
        pixelization=al.Pixelization(
            mesh=al.mesh.RectangularUniform(shape=(3, 3)),
            regularization=al.reg.MaternKernel(coefficient=1.0, scale=1.0, nu=2.5),
        )
    )
    fit = fit_from(kind, datasets, lens=lens)

    if kind == "imaging":
        assert np.isfinite(log_evidence_from(fit))
        return

    with pytest.raises(aa.exc.PixelizationException, match="2 pixelizations"):
        log_evidence_from(fit)


def test__plots__source_mesh_without_an_image_plane_mesh_grid(datasets, tmp_path):
    fit = fit_from("imaging", datasets)
    fit.log_evidence
    al.pc.visualize.show_fit_dpsi_src(fit, output=str(tmp_path / "fit.png"))

    assert (tmp_path / "fit.png").exists()

    fit = fit_from("imaging_iterative", datasets, visualize_output_dir=str(tmp_path))
    s, dpsi = fit.solve_joint_optimization()
    fit.show(fit.src_map_mat, s, dpsi, output="iterative.png", show_src_grid=True)

    assert (tmp_path / "iterative.png").exists()
