import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import block_diag as scipy_block_diag
from scipy.sparse import csr_matrix

from autoarray.inversion.regularization.adapt import (
    weighted_regularization_matrix_from,
)
from autoarray.inversion.regularization.constant import (
    constant_regularization_matrix_from,
)

from autolens.potential_correction import dense_util
from autolens.potential_correction import util as pc_util


def test__as_dense__handles_sparse_and_dense():
    dense = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert dense_util.as_dense(dense) == pytest.approx(dense)
    assert dense_util.as_dense(csr_matrix(dense)) == pytest.approx(dense)


def test__dense_block_diag_from__matches_scipy():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[5.0]])
    c = np.eye(3) * 7.0

    result = dense_util.dense_block_diag_from(a, b, c)

    assert result == pytest.approx(scipy_block_diag(a, b, c))


def test__source_gradient_matrix_dense_from__matches_sparse_version():
    rng = np.random.default_rng(0)
    source_gradient = rng.normal(size=(5, 2))

    dense = dense_util.source_gradient_matrix_dense_from(source_gradient)
    sparse = pc_util.source_gradient_matrix_from(source_gradient).toarray()

    assert dense == pytest.approx(sparse)


def test__dpsi_gradient_matrix_dense_from__matches_sparse_version():
    rng = np.random.default_rng(1)
    itp = csr_matrix(rng.normal(size=(6, 4)))
    Hx = csr_matrix(rng.normal(size=(4, 4)))
    Hy = csr_matrix(rng.normal(size=(4, 4)))

    dense = dense_util.dpsi_gradient_matrix_dense_from(itp, Hx, Hy)
    sparse = pc_util.dpsi_gradient_matrix_from(itp, Hx, Hy).toarray()

    assert dense == pytest.approx(sparse)


def test__dpsi_mapping_matrix_from__is_minus_psf_srcgrad_dpsigrad():
    rng = np.random.default_rng(2)
    psf = rng.normal(size=(4, 4))
    src_grad = rng.normal(size=(4, 8))
    dpsi_grad = rng.normal(size=(8, 3))

    result = dense_util.dpsi_mapping_matrix_from(psf, src_grad, dpsi_grad)

    assert result == pytest.approx(-1.0 * psf @ src_grad @ dpsi_grad)


def joint_problem(n_data=6, n_src=3, n_dpsi=2, seed=3):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=n_data)
    noise = rng.uniform(0.5, 1.5, size=n_data)
    mapping = rng.normal(size=(n_data, n_src + n_dpsi))
    A = rng.normal(size=(n_src, n_src))
    src_reg = A @ A.T + n_src * np.eye(n_src)
    B = rng.normal(size=(n_dpsi, n_dpsi))
    dpsi_reg = B @ B.T + n_dpsi * np.eye(n_dpsi)
    return data, noise, mapping, src_reg, dpsi_reg


def reference_joint_evidence(data, noise, mapping, src_reg, dpsi_reg):
    """The phase-3 numpy evidence formulation, computed directly."""
    reg = scipy_block_diag(src_reg, dpsi_reg)
    inv_cov = np.diag(1.0 / noise**2)
    curve_reg = mapping.T @ inv_cov @ mapping + reg
    d_vec = mapping.T @ inv_cov @ data
    solution = np.linalg.solve(curve_reg, d_vec)
    model = mapping @ solution

    noise_term = -0.5 * np.sum(np.log(2 * np.pi * noise**2))
    logdet_curve = -0.5 * np.linalg.slogdet(curve_reg)[1]
    logdet_reg = 0.5 * (
        np.linalg.slogdet(src_reg)[1] + np.linalg.slogdet(dpsi_reg)[1]
    )
    reg_cov = -0.5 * float(solution @ reg @ solution)
    chi2 = -0.5 * float(np.sum(((data - model) / noise) ** 2))
    return noise_term + logdet_curve + logdet_reg + reg_cov + chi2, solution


def test__log_evidence_joint_dense_from__matches_reference_formulation():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()

    result = dense_util.log_evidence_joint_dense_from(
        data, noise, mapping, src_reg, dpsi_reg
    )

    expected, solution = reference_joint_evidence(
        data, noise, mapping, src_reg, dpsi_reg
    )
    assert bool(result["valid"])
    assert float(result["evidence"]) == pytest.approx(expected, rel=1.0e-10)
    assert result["solution"] == pytest.approx(solution, rel=1.0e-10)


def test__log_evidence_from_fixed_curvature__matches_joint_dense():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()

    full = dense_util.log_evidence_joint_dense_from(
        data, noise, mapping, src_reg, dpsi_reg
    )

    inv_var = 1.0 / noise**2
    curvature = mapping.T @ (mapping * inv_var[:, None])
    data_vector = mapping.T @ (inv_var * data)
    noise_term = -0.5 * np.sum(np.log(2 * np.pi * noise**2))

    fast = dense_util.log_evidence_from_fixed_curvature(
        curvature_matrix=curvature,
        data_vector=data_vector,
        data_slim=data,
        mapping_matrix=mapping,
        inv_var=inv_var,
        noise_term=noise_term,
        src_reg_matrix=src_reg,
        dpsi_reg_matrix=dpsi_reg,
    )

    assert bool(fast["valid"])
    assert float(fast["evidence"]) == pytest.approx(
        float(full["evidence"]), rel=1.0e-10
    )
    assert fast["solution"] == pytest.approx(np.asarray(full["solution"]), rel=1.0e-8)


def test__log_evidence_from_fixed_curvature__invalid_on_non_pd_regularization():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()

    result = dense_util.log_evidence_from_fixed_curvature(
        curvature_matrix=mapping.T @ mapping,
        data_vector=mapping.T @ data,
        data_slim=data,
        mapping_matrix=mapping,
        inv_var=1.0 / noise**2,
        noise_term=0.0,
        src_reg_matrix=-1.0 * src_reg,  # not positive definite
        dpsi_reg_matrix=dpsi_reg,
    )

    assert not bool(result["valid"])


def test__log_evidence_dpsi_dense_from__matches_reference_formulation():
    rng = np.random.default_rng(4)
    n_data, n_dpsi = 5, 3
    data = rng.normal(size=n_data)
    noise = rng.uniform(0.5, 1.5, size=n_data)
    mapping = rng.normal(size=(n_data, n_dpsi))
    reg = np.diag(rng.uniform(0.5, 2.0, size=n_dpsi))

    result = dense_util.log_evidence_dpsi_dense_from(data, noise, mapping, reg)

    inv_cov = np.diag(1.0 / noise**2)
    curve_reg = mapping.T @ inv_cov @ mapping + reg
    solution = np.linalg.solve(curve_reg, mapping.T @ inv_cov @ data)
    model = mapping @ solution
    expected = (
        -0.5 * np.sum(np.log(2 * np.pi * noise**2))
        - 0.5 * np.linalg.slogdet(curve_reg)[1]
        + 0.5 * np.linalg.slogdet(reg)[1]
        - 0.5 * float(solution @ reg @ solution)
        - 0.5 * float(np.sum(((data - model) / noise) ** 2))
    )

    assert bool(result["valid"])
    assert float(result["evidence"]) == pytest.approx(expected, rel=1.0e-10)


def test__lm_cost_and_hessian__hand_computed():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()
    n_src = src_reg.shape[0]
    inv_var = 1.0 / noise**2
    L = mapping[:, :n_src]
    J_dpsi = mapping[:, n_src:]

    rng = np.random.default_rng(5)
    x = rng.normal(size=mapping.shape[1])
    s, dpsi = x[:n_src], x[n_src:]

    cost, chi2, reg_s, reg_dpsi = dense_util.lm_cost_from(
        data, inv_var, s, dpsi, L, src_reg, dpsi_reg
    )
    residual = data - L @ s
    assert float(chi2) == pytest.approx(0.5 * np.sum(inv_var * residual**2))
    assert float(reg_s) == pytest.approx(0.5 * s @ src_reg @ s)
    assert float(cost) == pytest.approx(float(chi2) + float(reg_s) + float(reg_dpsi))

    H, minus_gradient, res, chi2_h, _, _, cost_h = (
        dense_util.lm_hessian_and_gradient_from(
            data, inv_var, x, L, J_dpsi, src_reg, dpsi_reg
        )
    )
    J = np.hstack([L, J_dpsi])
    R = scipy_block_diag(src_reg, dpsi_reg)
    assert H == pytest.approx(J.T @ (J * inv_var[:, None]) + R)
    assert minus_gradient == pytest.approx(J.T @ (inv_var * residual) - R @ x)
    assert float(cost_h) == pytest.approx(float(cost))


def test__solve_lm_step_from__unconstrained_and_constrained():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()
    n_src = src_reg.shape[0]
    inv_var = 1.0 / noise**2
    x = np.zeros(mapping.shape[1])

    H, minus_gradient, *_ = dense_util.lm_hessian_and_gradient_from(
        data, inv_var, x, mapping[:, :n_src], mapping[:, n_src:], src_reg, dpsi_reg
    )

    mu = 0.7
    step = dense_util.solve_lm_step_from(H, minus_gradient, mu)
    diag = np.clip(np.diag(H), 1e-12 * np.mean(np.abs(np.diag(H))), None)
    assert (H + mu * np.diag(diag)) @ step == pytest.approx(
        minus_gradient, rel=1.0e-8
    )

    # a single constraint: the dpsi block sums to zero after the step
    C = np.zeros((1, mapping.shape[1]))
    C[0, n_src:] = 1.0
    step_c = dense_util.solve_lm_step_from(
        H, minus_gradient, mu, constraint_matrix=C, x=x
    )
    assert float((C @ (x + step_c))[0]) == pytest.approx(0.0, abs=1.0e-8)


def test__solve_lm_step_from__identity_damping():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()
    n_src = src_reg.shape[0]
    inv_var = 1.0 / noise**2
    x = np.zeros(mapping.shape[1])

    H, minus_gradient, *_ = dense_util.lm_hessian_and_gradient_from(
        data, inv_var, x, mapping[:, :n_src], mapping[:, n_src:], src_reg, dpsi_reg
    )

    mu = 0.7
    step = dense_util.solve_lm_step_from(H, minus_gradient, mu, damping="identity")
    assert (H + mu * np.eye(H.shape[0])) @ step == pytest.approx(
        minus_gradient, rel=1.0e-8
    )

    # the two damping forms genuinely differ once diag(H) is not ~1
    step_m = dense_util.solve_lm_step_from(H, minus_gradient, mu, damping="marquardt")
    assert not np.allclose(step, step_m)

    # constrained identity step stays on the constraint surface
    C = np.zeros((1, mapping.shape[1]))
    C[0, n_src:] = 1.0
    step_c = dense_util.solve_lm_step_from(
        H, minus_gradient, mu, constraint_matrix=C, x=x, damping="identity"
    )
    assert float((C @ (x + step_c))[0]) == pytest.approx(0.0, abs=1.0e-8)

    with pytest.raises(ValueError):
        dense_util.solve_lm_step_from(H, minus_gradient, mu, damping="not-a-mode")


def test__log_evidence_lm_from__matches_hand_computed():
    data, noise, mapping, src_reg, dpsi_reg = joint_problem()
    n_src = src_reg.shape[0]
    L = mapping[:, :n_src]
    J_dpsi = mapping[:, n_src:]

    rng = np.random.default_rng(6)
    s = rng.normal(size=n_src)
    dpsi = rng.normal(size=dpsi_reg.shape[0])

    result = dense_util.log_evidence_lm_from(
        data, noise, s, dpsi, L, L, J_dpsi, src_reg, dpsi_reg
    )

    inv_var = 1.0 / noise**2
    residual = data - L @ s
    chi2 = np.sum(inv_var * residual**2)
    reg_val = s @ src_reg @ s + dpsi @ dpsi_reg @ dpsi
    J = np.hstack([L, J_dpsi])
    R = scipy_block_diag(src_reg, dpsi_reg)
    H = J.T @ (J * inv_var[:, None]) + R
    expected = 0.5 * (
        np.linalg.slogdet(src_reg)[1]
        + np.linalg.slogdet(dpsi_reg)[1]
        - np.linalg.slogdet(H)[1]
        - chi2
        - reg_val
    )

    assert float(result) == pytest.approx(expected, rel=1.0e-10)


def smooth_src_reg_from(scheme, coefficient, shape=(3, 4)):
    """
    The regularization matrix of a rectangular source with a `Constant` or `Adapt` scheme, whose rows sum to zero.
    """
    index = np.arange(shape[0] * shape[1]).reshape(shape)
    neighbors = -1 * np.ones((index.size, 4), dtype=int)
    neighbors_sizes = np.zeros(index.size, dtype=int)

    for y, x in np.ndindex(*shape):
        for y_new, x_new in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)):
            if 0 <= y_new < shape[0] and 0 <= x_new < shape[1]:
                i = index[y, x]
                neighbors[i, neighbors_sizes[i]] = index[y_new, x_new]
                neighbors_sizes[i] += 1

    if scheme == "constant":
        return constant_regularization_matrix_from(
            coefficient=coefficient,
            neighbors=neighbors,
            neighbors_sizes=neighbors_sizes,
            jitter=0.0,
        )

    return weighted_regularization_matrix_from(
        regularization_weights=coefficient * np.linspace(1.0, 3.0, index.size) ** 2,
        neighbors=neighbors,
        jitter=0.0,
    )


def smooth_problem(scheme, coefficient):
    src_reg = smooth_src_reg_from(scheme=scheme, coefficient=coefficient)
    n_src = src_reg.shape[0]

    data, noise, mapping, _, dpsi_reg = joint_problem(
        n_data=20, n_src=n_src, n_dpsi=2
    )
    mapping[:, :n_src] = np.abs(mapping[:, :n_src])

    return data, noise, mapping, src_reg, dpsi_reg


def exact_log_det_and_solution(matrix, vector=None):
    """
    The log determinant of a positive-definite matrix of fractions and the solution of its linear system.
    """
    matrix = [list(row) for row in matrix]
    total = len(matrix)
    vector = [Fraction(0)] * total if vector is None else list(vector)
    log_det = 0.0

    for k in range(total):
        assert matrix[k][k] > 0
        # The logs of the numerator and denominator cannot overflow, as their ratio as a float may.
        log_det += math.log(matrix[k][k].numerator) - math.log(matrix[k][k].denominator)
        for i in range(k + 1, total):
            factor = matrix[i][k] / matrix[k][k]
            for j in range(k, total):
                matrix[i][j] -= factor * matrix[k][j]
            vector[i] -= factor * vector[k]

    solution = [Fraction(0)] * total
    for k in reversed(range(total)):
        rest = sum(matrix[k][j] * solution[j] for j in range(k + 1, total))
        solution[k] = (vector[k] - rest) / matrix[k][k]

    return log_det, solution


def exact_smooth_evidence(data, noise, mapping, src_reg, dpsi_reg):
    """
    The evidence for a source regularization matrix whose rows sum to zero, in exact rational arithmetic.

    The pseudo-determinant of the matrix is its number of pixels times the determinant without its first row and column.
    """

    def fractions(values):
        return np.vectorize(Fraction, otypes=[object])(np.asarray(values, dtype=float))

    n_src = src_reg.shape[0]

    src = fractions(src_reg)
    for i in range(n_src):
        src[i, i] = Fraction(0)
        src[i, i] = -sum(src[i])

    dpsi = fractions((dpsi_reg + dpsi_reg.T) / 2.0)
    reg = fractions(np.zeros((mapping.shape[1],) * 2))
    reg[:n_src, :n_src] = src
    reg[n_src:, n_src:] = dpsi

    mapping, data, noise = fractions(mapping), fractions(data), fractions(noise)
    weighted_mapping = mapping / (noise**2)[:, None]

    log_det_curve, solution = exact_log_det_and_solution(
        weighted_mapping.T @ mapping + reg, weighted_mapping.T @ data
    )
    log_det_src = math.log(n_src) + exact_log_det_and_solution(src[1:, 1:])[0]
    log_det_dpsi = exact_log_det_and_solution(dpsi)[0]

    solution = np.array(solution, dtype=object)
    chi2 = float(sum(((data - mapping @ solution) / noise) ** 2))
    noise_term = float(np.sum(np.log(2.0 * np.pi * noise.astype(float) ** 2)))

    return 0.5 * (
        log_det_src
        + log_det_dpsi
        - log_det_curve
        - float(solution @ reg @ solution)
        - chi2
        - noise_term
    )


def smooth_evidences_from(data, noise, mapping, src_reg, dpsi_reg, xp=np):
    """
    The evidence of the same problem from each of the three functions which compute it.
    """
    n_src = src_reg.shape[0]
    inv_var = 1.0 / noise**2
    noise_term = -0.5 * np.sum(np.log(2 * np.pi * noise**2))

    joint = dense_util.log_evidence_joint_dense_from(
        data, noise, mapping, src_reg, dpsi_reg, xp=xp
    )
    fixed = dense_util.log_evidence_from_fixed_curvature(
        curvature_matrix=mapping.T @ (mapping * inv_var[:, None]),
        data_vector=mapping.T @ (inv_var * data),
        data_slim=data,
        mapping_matrix=mapping,
        inv_var=inv_var,
        noise_term=noise_term,
        src_reg_matrix=src_reg,
        dpsi_reg_matrix=dpsi_reg,
        xp=xp,
    )

    # With the residual of the joint solution, the Laplace evidence is the evidence of the linear problem.
    solution = joint["solution"]
    lm = dense_util.log_evidence_lm_from(
        data - mapping[:, n_src:] @ solution[n_src:],
        noise,
        solution[:n_src],
        solution[n_src:],
        mapping[:, :n_src],
        mapping[:, :n_src],
        mapping[:, n_src:],
        src_reg,
        dpsi_reg,
        xp=xp,
    )

    return {
        "evidences": xp.stack(
            [joint["evidence"], fixed["evidence"], lm + noise_term]
        ),
        "valid": joint["valid"] & fixed["valid"],
    }


@pytest.mark.parametrize("scheme", ["constant", "adapt"])
@pytest.mark.parametrize("coefficient", [1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e8])
def test__evidence_of_smoothness_regularized_source__matches_exact_arithmetic(
    scheme, coefficient
):
    """
    A smoothness scheme leaves the level of the source free, so its matrix is singular: the evidence uses its
    pseudo-determinant, as an ordinary fit does. At the largest coefficient the rounding error of the matrix exceeds the
    constraint of the data on the level.
    """
    problem = smooth_problem(scheme=scheme, coefficient=coefficient)

    result = smooth_evidences_from(*problem)

    assert bool(result["valid"])
    assert result["evidences"] == pytest.approx(
        exact_smooth_evidence(*problem), abs=1.0e-6
    )


@pytest.mark.parametrize("scheme", ["constant", "adapt"])
@pytest.mark.parametrize("coefficient", [1.0e-6, 1.0, 1.0e8])
def test__evidence_of_smoothness_regularized_source__jax_matches_exact_arithmetic(
    scheme, coefficient
):
    jax = pytest.importorskip("jax")

    data, noise, mapping, src_reg, dpsi_reg = smooth_problem(
        scheme=scheme, coefficient=coefficient
    )
    exact = exact_smooth_evidence(data, noise, mapping, src_reg, dpsi_reg)

    def evidences_from(src_reg, dpsi_reg):
        return smooth_evidences_from(
            data, noise, mapping, src_reg, dpsi_reg, xp=jax.numpy
        )

    for func in (evidences_from, jax.jit(evidences_from)):
        result = func(src_reg, dpsi_reg)

        assert bool(result["valid"])
        assert np.asarray(result["evidences"]) == pytest.approx(exact, abs=1.0e-6)


def test__source_constant_mode_from():
    smooth = smooth_src_reg_from(scheme="adapt", coefficient=0.7)
    pixels = smooth.shape[0]

    assert dense_util.source_constant_mode_from(smooth).all()

    # The jitter of earlier versions, a zeroth-order term and one held pixel all constrain the level.
    held = np.zeros(pixels)
    held[3] = 0.1

    for diagonal in (1.0e-8 * np.ones(pixels), 0.2 * np.ones(pixels), held):
        matrix = smooth + np.diag(diagonal)
        assert not dense_util.source_constant_mode_from(matrix).any()

    # A pixel without neighbors is penalized on its own.
    with_lone_pixel = scipy_block_diag(smooth, 5.0)
    assert dense_util.source_constant_mode_from(with_lone_pixel).tolist() == (
        [True] * pixels + [False]
    )


def test__source_log_det_matrix_from():
    smooth = smooth_src_reg_from(scheme="adapt", coefficient=0.7)

    def log_det_from(matrix, **kwargs):
        matrix, log_pixels = dense_util.source_log_det_matrix_from(matrix, **kwargs)
        return np.linalg.slogdet(matrix)[1] + log_pixels

    eigenvalues = np.linalg.eigvalsh(smooth)[1:]
    log_pseudo_det = np.sum(np.log(eigenvalues))

    assert log_det_from(smooth) == pytest.approx(log_pseudo_det, abs=1.0e-9)
    assert log_det_from(scipy_block_diag(smooth, 500.0)) == pytest.approx(
        log_pseudo_det + np.log(500.0), abs=1.0e-9
    )

    # A positive-definite matrix is not changed, also if the scheme states that a mode which looks free is not.
    positive_definite = joint_problem()[3]
    matrix, log_pixels = dense_util.source_log_det_matrix_from(positive_definite)
    assert (matrix == positive_definite).all()
    assert log_pixels == 0.0

    matrix, log_pixels = dense_util.source_log_det_matrix_from(
        smooth, src_constant_mode=np.zeros(smooth.shape[0], dtype=bool)
    )
    assert (matrix == smooth).all()
    assert log_pixels == 0.0

    # Parameters without a regularization are not a free level, and still give a singular matrix.
    unregularized = scipy_block_diag(smooth, 0.0)
    matrix, _ = dense_util.source_log_det_matrix_from(unregularized)
    assert np.linalg.slogdet(matrix)[0] == 0.0


def test__source_level_from():
    _, noise, mapping, src_reg, dpsi_reg = smooth_problem("adapt", coefficient=0.7)
    curvature_matrix = mapping.T @ (mapping / (noise**2)[:, None])
    reg_matrix = scipy_block_diag(src_reg, dpsi_reg)
    curvature_reg_matrix = curvature_matrix + reg_matrix
    data_vector = np.arange(1.0, reg_matrix.shape[0] + 1.0)

    source_level = dense_util.source_level_from(
        curvature_matrix, reg_matrix, dense_util.source_constant_mode_from(src_reg)
    )

    assert np.linalg.slogdet(source_level.matrix)[1] == pytest.approx(
        np.linalg.slogdet(curvature_reg_matrix)[1], abs=1.0e-9
    )

    solution = source_level.solution_from(
        np.linalg.solve(source_level.matrix, source_level.data_vector_from(data_vector))
    )
    assert solution == pytest.approx(
        np.linalg.solve(curvature_reg_matrix, data_vector), rel=1.0e-8
    )

    covariance = source_level.solution_from(np.linalg.inv(source_level.matrix))
    covariance = source_level.solution_from(covariance.T).T
    assert covariance == pytest.approx(
        np.linalg.inv(curvature_reg_matrix), rel=1.0e-8, abs=1.0e-12
    )

    assert source_level.regularization_term_from(
        solution, reg_matrix
    ) == pytest.approx(solution @ reg_matrix @ solution, rel=1.0e-8)

    # Without a free level the matrix, data vector and solution are those of the ordinary system.
    source_level = dense_util.source_level_from(
        curvature_matrix, reg_matrix, np.zeros(src_reg.shape[0], dtype=bool)
    )
    assert (source_level.matrix == curvature_reg_matrix).all()
    assert (source_level.data_vector_from(data_vector) == data_vector).all()
    assert (source_level.solution_from(solution) == solution).all()
