import importlib.util

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import autoarray as aa
import autolens as al
from autolens.potential_correction.fit_interferometer import (
    FitDpsiSrcInterferometer,
)

# `apply_sparse_operator` is a JAX-only code path: `InterferometerSparseOperator`
# builds its FFT kernel with `jax.numpy` and projects with `jax.ops.segment_sum`
# / `jax.lax`, with no NumPy equivalent. Skip the sparse-route case when the
# optional JAX dependency is not installed. The dense route stays NumPy-only.
requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="apply_sparse_operator requires the optional JAX dependency",
)


def lens_from(**kwargs):
    return al.Galaxy(
        redshift=0.5,
        mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
        **kwargs,
    )


def fit_from(dataset, use_sparse_operator, lens=None, **kwargs):
    source_galaxy = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.GaussianSph(centre=(0.0, 0.0), intensity=1.0, sigma=0.5),
    )
    return FitDpsiSrcInterferometer(
        dataset=dataset,
        lens_start=lens or lens_from(),
        source_start=al.pc.AnalyticSrcFactory(source_galaxy=source_galaxy),
        dpsi_pixelization=al.pc.DpsiPixelization(
            mesh=al.pc.RegularDpsiMesh(factor=1),
            regularization=aa.reg.CurvatureMask(coefficient=1.0),
        ),
        src_pixelization=al.Pixelization(
            mesh=al.mesh.RectangularUniform(shape=(3, 3)),
            regularization=al.reg.Constant(coefficient=1.0),
        ),
        use_sparse_operator=use_sparse_operator,
        **kwargs,
    )


def test__dense_route__end_to_end_evidence_is_finite(interferometer_7):
    fit = fit_from(interferometer_7, use_sparse_operator=False)

    evidence = fit.log_evidence

    assert np.isfinite(evidence)

    n_src = fit.src_regularization_matrix.shape[0]
    n_dpsi = np.count_nonzero(~fit.pair_dpsi_data_obj.mask_dpsi)
    assert fit.best_fit_source.shape == (n_src,)
    assert fit.best_fit_dpsi.shape == (n_dpsi,)
    assert fit.operated_mapping_matrix.shape == (
        2 * np.asarray(interferometer_7.data).shape[0],
        n_src + n_dpsi,
    )


@requires_jax
def test__sparse_route__matches_dense_route(interferometer_7):
    dataset_sparse = interferometer_7.apply_sparse_operator()

    fit_dense = fit_from(interferometer_7, use_sparse_operator=False)
    fit_sparse = fit_from(dataset_sparse, use_sparse_operator=True)

    curvature_dense = np.asarray(fit_dense.curvature_matrix)
    curvature_sparse = np.asarray(fit_sparse.curvature_matrix)
    assert curvature_sparse == pytest.approx(curvature_dense, rel=1e-4, abs=1e-6)

    data_vector_dense = np.asarray(fit_dense.data_vector)
    data_vector_sparse = np.asarray(fit_sparse.data_vector)
    assert data_vector_sparse == pytest.approx(data_vector_dense, rel=1e-4, abs=1e-6)

    evidence_dense = fit_dense.log_evidence
    evidence_sparse = fit_sparse.log_evidence
    assert evidence_sparse == pytest.approx(evidence_dense, rel=1e-4)


@requires_jax
@pytest.mark.parametrize(
    "light", [{}, {"bulge": al.lp.GaussianSph(intensity=0.5, sigma=0.8)}]
)
def test__primary_beam__sparse_route_matches_dense_route(interferometer_beamed, light):
    """
    Both routes model the visibilities of the sky times the primary beam. Without a response to the corrections they
    are the `FitInterferometer` of the same dataset, which is the independent check of the two.
    """
    dataset = interferometer_beamed.apply_sparse_operator()
    lens = lens_from(**light)

    fit_dense = fit_from(dataset, use_sparse_operator=False, lens=lens)
    fit_sparse = fit_from(dataset, use_sparse_operator=True, lens=lens)

    np.testing.assert_allclose(
        fit_sparse.curvature_matrix, fit_dense.curvature_matrix, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        fit_sparse.data_vector, fit_dense.data_vector, rtol=1e-6, atol=1e-8
    )
    assert fit_sparse.log_evidence == pytest.approx(fit_dense.log_evidence, rel=1e-6)

    settings = al.Settings(use_positive_only_solver=False, use_border_relocator=True)
    ordinary_fit = al.FitInterferometer(
        dataset=interferometer_beamed,
        tracer=al.Tracer(
            galaxies=[
                lens,
                al.Galaxy(redshift=1.0, pixelization=fit_dense.src_pixelization),
            ]
        ),
        settings=settings,
    )

    for use_sparse_operator in (False, True):
        fit = fit_from(
            dataset,
            use_sparse_operator=use_sparse_operator,
            lens=lens,
            settings_inversion=settings,
            preloads={"dpsi_grad_mat": 0.0 * fit_dense.dpsi_gradient_matrix},
        )

        assert fit.log_evidence == pytest.approx(ordinary_fit.log_evidence, rel=1e-6)


def test__sparse_route__requires_sparse_operator(interferometer_7):
    with pytest.raises(aa.exc.InversionException):
        fit_from(interferometer_7, use_sparse_operator=True)


def test__evidence_terms__match_hand_computed_dense_formulation(interferometer_7):
    fit = fit_from(interferometer_7, use_sparse_operator=False)
    evidence = fit.log_evidence

    noise = np.asarray(interferometer_7.noise_map)
    data = np.asarray(interferometer_7.data)

    operated = fit.operated_mapping_matrix
    inv_var = fit._stacked_inverse_variance
    reg = fit.regularization_matrix
    curve_reg = operated.T @ (operated * inv_var[:, None]) + reg
    solution = np.linalg.solve(
        curve_reg, operated.T @ (inv_var * fit._stacked_data)
    )

    residual = data - fit.model_visibilities
    chi2 = -0.5 * float(
        np.sum((residual.real / noise.real) ** 2)
        + np.sum((residual.imag / noise.imag) ** 2)
    )

    assert fit.src_dpsi_slim == pytest.approx(solution, rel=1e-8)
    assert fit.chi2_term == pytest.approx(chi2, rel=1e-8)
    assert fit.noise_term == pytest.approx(
        -0.5 * float(aa.util.fit.noise_normalization_complex_from(noise_map=noise)),
        rel=1e-10,
    )
    assert np.isfinite(evidence)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test__regularization_matrix__dense_block_diagonal(interferometer_7):
    fit = fit_from(interferometer_7, use_sparse_operator=False)

    matrix = fit.regularization_matrix
    src, dpsi = fit.src_regularization_matrix, fit.dpsi_regularization_matrix
    n = src.shape[0]

    assert type(matrix) is np.ndarray
    assert matrix.shape == (n + dpsi.shape[0],) * 2
    np.testing.assert_array_equal(matrix[:n, :n], src)
    np.testing.assert_array_equal(matrix[n:, n:], dpsi)
    assert not matrix[:n, n:].any() and not matrix[n:, :n].any()


@pytest.mark.parametrize("name", ["src_reg_mat", "dpsi_reg_mat"])
def test__regularization_matrix__sparse_block(interferometer_7, name):
    fit_dense = fit_from(interferometer_7, use_sparse_operator=False)
    evidence = fit_dense.log_evidence

    fit = fit_from(interferometer_7, use_sparse_operator=False)
    fit.do_source_inversion()
    setattr(fit, name, csr_matrix(getattr(fit_dense, name)))

    assert type(fit.regularization_matrix) is np.ndarray
    np.testing.assert_array_equal(
        fit.regularization_matrix, fit_dense.regularization_matrix
    )
    assert fit.log_evidence == pytest.approx(evidence, rel=1.0e-10)


def test__evidence__source_log_det_is_that_of_an_ordinary_fit(interferometer_7):
    fit = fit_from(interferometer_7, use_sparse_operator=False)
    fit.log_evidence

    assert 2.0 * fit.log_det_reg_term_src == pytest.approx(
        fit.src_fit.inversion.log_det_regularization_matrix_term, abs=1.0e-8
    )
