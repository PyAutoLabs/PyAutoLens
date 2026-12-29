"""
Which models of the source and the lens the four potential correction fits support, and the errors for those they do
not.
"""

import importlib.util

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


def lens_from(**kwargs):
    """
    A lens off the centre of the small image, whose pixels it would otherwise trace onto each other.
    """
    return al.Galaxy(
        redshift=0.5,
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
            masked_imaging=datasets.imaging, n_iter=1, **kwargs
        )
    if kind == "interferometer":
        return al.pc.FitDpsiSrcInterferometer(
            dataset=datasets.interferometer,
            source_start=source_start,
            use_sparse_operator=False,
            **kwargs,
        )
    return al.pc.IterFitDpsiSrcInterferometer(
        dataset=datasets.interferometer.apply_sparse_operator(), n_iter=1, **kwargs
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


@pytest.mark.parametrize("kind", FITS)
def test__linear_light_profile__clear_error(kind, datasets):
    lens = lens_from(bulge=al.lp_linear.Sersic())

    with pytest.raises(aa.exc.PixelizationException, match="linear light profiles"):
        log_evidence_from(fit_from(kind, datasets, lens=lens))


def lens_with_regularized_basis_from():
    return lens_from(
        bulge=al.lp_basis.Basis(
            profile_list=[al.lp_linear.Gaussian(sigma=sigma) for sigma in (0.5, 2.0)],
            regularization=al.reg.ConstantZeroth(
                coefficient_neighbor=1.0, coefficient_zeroth=1.0
            ),
        )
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
