"""
Dense linear-algebra kernels of the gravitational-imaging (potential
correction) technique, written once against the PyAuto ``xp`` API: every
function takes ``xp=np`` and runs identically under numpy (the default) or
``jax.numpy`` (pass ``xp=jnp`` for JIT-able, accelerator-ready execution).
Sparse-matrix inputs are densified on entry; no scipy.sparse arithmetic
happens inside the kernels.

These kernels replace the scipy.sparse + numpy paths of ``fit.py`` in the
performance-critical settings of the iterative solver (``iterative.py``) and
evidence-based hyper-parameter sampling.

Ported from the ``potential_correction`` package of Cao et al. 2025
(https://github.com/caoxiaoyue/lensing_potential_correction), refactored from
its ``jax_ops`` module onto the ecosystem ``xp`` convention. If you use this
functionality in your research, please cite Cao et al. 2025; citation
materials are provided at
https://github.com/caoxiaoyue/potential_correction_paper.
"""

from typing import NamedTuple

import numpy as np

from autoarray.inversion.inversion import constant_mode

ROW_SUM_ROUNDING_MAX = 16.0
"""
The largest sum of a row of a source regularization matrix, relative to the machine precision times the sum of the
absolute values of the row, which is taken to be zero (`source_constant_mode_from`).

The `Constant` and `Adapt` schemes and their split and power variants leave rounding errors of up to about 2.
"""


def as_dense(matrix, xp=np):
    """
    Converts a numpy / scipy-sparse / jax array to a dense 2D ``xp`` array.
    """
    toarray = getattr(matrix, "toarray", None)
    if toarray is not None:
        matrix = toarray()
    return xp.asarray(matrix)


def dense_block_diag_from(*blocks, xp=np):
    """
    A dense block-diagonal matrix from two or more dense square blocks.
    """
    blocks = tuple(as_dense(b, xp=xp) for b in blocks)
    sizes = [b.shape[0] for b in blocks]
    total = sum(sizes)
    rows = []
    offset = 0
    for b, size in zip(blocks, sizes):
        left = xp.zeros((size, offset), dtype=b.dtype)
        right = xp.zeros((size, total - offset - size), dtype=b.dtype)
        rows.append(xp.concatenate([left, b, right], axis=1))
        offset += size
    return xp.concatenate(rows, axis=0)


def inverse_noise_variance_from(noise_slim, xp=np):
    """
    The diagonal of the inverse noise covariance as a 1D vector, 1/sigma^2.
    """
    noise = xp.asarray(noise_slim)
    return 1.0 / (noise * noise)


def source_gradient_matrix_dense_from(source_gradient, xp=np):
    """
    The dense source-gradient matrix D_s of shape [n_data, 2 * n_data]:
    column 2i holds the x-derivative and column 2i+1 the y-derivative of the
    source at data pixel i (the dense form of
    ``util.source_gradient_matrix_from``).
    """
    sg = xp.asarray(source_gradient)
    n_data = sg.shape[0]
    rows = xp.arange(n_data)
    matrix = xp.zeros((n_data, 2 * n_data), dtype=sg.dtype)
    if xp is np:
        matrix[rows, 2 * rows] = sg[:, 1]
        matrix[rows, 2 * rows + 1] = sg[:, 0]
    else:
        matrix = matrix.at[rows, 2 * rows].set(sg[:, 1])
        matrix = matrix.at[rows, 2 * rows + 1].set(sg[:, 0])
    return matrix


def dpsi_gradient_matrix_dense_from(itp_mat, Hx, Hy, xp=np):
    """
    The dense dpsi-gradient operator D_psi of shape [2 * n_data, n_dpsi],
    interleaving the x and y gradient rows per data pixel (the dense form of
    ``util.dpsi_gradient_matrix_from``).
    """
    itp = as_dense(itp_mat, xp=xp)
    Hx_d = as_dense(Hx, xp=xp)
    Hy_d = as_dense(Hy, xp=xp)
    Hx_itp = itp @ Hx_d
    Hy_itp = itp @ Hy_d
    return xp.stack((Hx_itp, Hy_itp), axis=1).reshape(
        2 * itp.shape[0], Hx_d.shape[1]
    )


def dpsi_mapping_matrix_from(psf_mat, src_grad_mat, dpsi_grad_mat, xp=np):
    """
    The dpsi mapping matrix -B D_s D_psi of shape [n_data, n_dpsi].
    """
    psf = as_dense(psf_mat, xp=xp)
    sg = as_dense(src_grad_mat, xp=xp)
    dg = as_dense(dpsi_grad_mat, xp=xp)
    return -1.0 * psf @ sg @ dg


def source_constant_mode_from(src_reg_matrix, xp=np):
    """
    Whether each source parameter is in the constant mode which a source regularization matrix leaves free: the uniform
    source, for the ``Constant`` and ``Adapt`` schemes and their split and power variants.

    These schemes penalize only differences between pixels, so the rows of their matrix sum to zero. All values are
    ``False`` for a matrix without such a mode, for example that of a kernel scheme or of one with a zeroth-order term.

    The mode is found from the matrix, up to its rounding error. A constraint on the level which is about 1e-15 of the
    other entries or less can therefore not be seen. A fit knows the mode from its regularization scheme instead (see
    ``util.source_constant_mode_from``).
    """
    matrix = 1.0 * as_dense(src_reg_matrix, xp=xp)

    row_scales = xp.sum(xp.abs(matrix), axis=1)
    tolerances = ROW_SUM_ROUNDING_MAX * np.finfo(matrix.dtype).eps * row_scales

    in_mode = (row_scales > 0.0) & (xp.abs(xp.sum(matrix, axis=1)) <= tolerances)

    # If only some rows sum to zero, and their pixels are linked to others, no mode is free.
    is_free = xp.all(xp.abs(matrix @ in_mode.astype(matrix.dtype)) <= tolerances)

    return in_mode & is_free


def source_log_det_matrix_from(src_reg_matrix, src_constant_mode=None, xp=np):
    """
    The matrix whose ordinary log determinant, added to the number returned with it, is the log determinant of the
    source regularization matrix R_s used by the evidence.

    If R_s leaves the level of the source free it is singular, and the prior is flat in that one direction. The evidence
    then uses the pseudo-determinant, the product of the non-zero eigenvalues, as the inversion of an ordinary fit does
    (``autoarray.inversion.inversion.constant_mode``). For a constant mode of P pixels it is P times the determinant of
    R_s with the row and column of one of these pixels deleted.

    The level itself is constrained by the data, so the ordinary determinant of the curvature matrix plus R_s is used
    (see ``source_level_from``).

    A positive-definite R_s is returned as it is, with zero.

    Parameters
    ----------
    src_reg_matrix
        The source regularization matrix R_s.
    src_constant_mode
        Whether each source parameter is in the constant mode which R_s leaves free. If ``None`` it is found from R_s
        (see ``source_constant_mode_from``).
    """
    matrix = as_dense(src_reg_matrix, xp=xp)

    if src_constant_mode is None:
        src_constant_mode = source_constant_mode_from(matrix, xp=xp)

    in_mode = xp.asarray(src_constant_mode)
    is_free = xp.any(in_mode)

    if xp is np and not is_free:
        return matrix, 0.0

    index = xp.argmax(xp.where(in_mode, xp.diagonal(matrix), -xp.inf))
    grounded_matrix = constant_mode.grounded_matrix_from(matrix, (index,), xp=xp)

    return (
        xp.where(is_free, grounded_matrix, matrix),
        xp.log(xp.where(is_free, xp.sum(in_mode), 1.0)),
    )


class SourceLevel(NamedTuple):
    """
    The change of variables which makes the level of the source a variable of its own (see ``source_level_from``).

    The variables u give the source and dpsi x = T u, where T is the identity except for the column of the source pixel
    ``index``, which is ``level``: one for every pixel of the constant mode. Its determinant is one.
    """

    matrix: np.ndarray
    level: np.ndarray
    index: int
    constant_mode: np.ndarray

    def data_vector_from(self, data_vector, xp=np):
        """
        T^T D, the data vector of the variables u.
        """
        is_index = xp.arange(self.level.shape[0]) == self.index
        return xp.where(is_index, self.level @ data_vector, data_vector)

    def solution_from(self, variables, xp=np):
        """
        T u, the source and dpsi of the variables u, or of every column of a matrix of them.
        """
        is_index = xp.arange(self.level.shape[0]) == self.index
        others = xp.where(is_index, 0.0, self.level)
        value = variables[self.index]

        if variables.ndim == 2:
            return variables + others[:, None] * value[None, :]
        return variables + others * value

    def regularization_term_from(self, solution, reg_matrix):
        """
        x^T R x. A level which R leaves free is subtracted first, as it would only multiply the rounding error of R.
        """
        shape = solution - self.constant_mode * solution[self.index]
        return shape @ (reg_matrix @ shape)


def source_level_from(
    curvature_matrix, reg_matrix, src_constant_mode, xp=np
) -> SourceLevel:
    """
    The matrix T^T (F + R) T of the joint source and dpsi inversion, in which the level of the source is a variable of
    its own. It has the same determinant as F + R.

    If the source regularization leaves the level free, the data constrain it (F). The entries of R can be so large that
    their rounding error exceeds this constraint, and the solution and log determinant of the computed F + R are then
    wrong. In T^T (F + R) T the row and column of the level are sums of F alone, so no large number enters them. An
    ordinary fit does the same (``autoarray.inversion.inversion.constant_mode``).

    If no level is free, T is the identity.

    Parameters
    ----------
    curvature_matrix
        The curvature matrix F of the source and dpsi.
    reg_matrix
        The block diagonal regularization matrix R of the source and dpsi.
    src_constant_mode
        Whether each source parameter is in the constant mode which its regularization leaves free (see
        ``source_constant_mode_from``).
    """
    in_mode = xp.asarray(src_constant_mode)
    is_free = xp.any(in_mode)
    in_mode = xp.concatenate(
        [in_mode, xp.zeros(reg_matrix.shape[0] - in_mode.shape[0], dtype=bool)]
    )
    mode = in_mode.astype(reg_matrix.dtype)

    index = constant_mode.data_level_index_from(
        curvature_matrix=curvature_matrix * mode[:, None] * mode[None, :],
        regularization_diagonal=xp.where(in_mode, xp.diagonal(reg_matrix), -xp.inf),
        xp=xp,
    )
    is_index = xp.arange(mode.shape[0]) == index
    level = xp.where(is_free, mode, is_index)

    column = curvature_matrix @ level + xp.where(is_free, 0.0, reg_matrix[:, index])
    row = level @ curvature_matrix + xp.where(is_free, 0.0, reg_matrix[index])

    matrix = curvature_matrix + reg_matrix
    matrix = xp.where(is_index[:, None], row[None, :], matrix)
    matrix = xp.where(is_index[None, :], column[:, None], matrix)
    matrix = xp.where(
        is_index[:, None] & is_index[None, :], level @ column, matrix
    )

    return SourceLevel(matrix=matrix, level=level, index=index, constant_mode=mode)


def log_evidence_joint_dense_from(
    data_slim,
    noise_slim,
    mapping_matrix,
    src_reg_matrix,
    dpsi_reg_matrix,
    xp=np,
    src_constant_mode=None,
):
    """
    The Bayesian evidence of the joint source+dpsi inversion, decomposed into
    its terms, from dense inputs.

    Returns
    -------
    A dict with keys ``evidence``, ``valid`` (positive determinant signs),
    ``solution``, ``model_image``, ``curvature_reg_matrix``, ``noise_term``,
    ``logdet_curve``, ``logdet_src``, ``logdet_dpsi``, ``chi2`` and
    ``reg_cov``. Under ``xp=jax.numpy`` invalid decompositions surface as
    ``valid=False`` rather than raising (JIT-compatible); callers must check
    it.

    ``logdet_src`` is the log pseudo-determinant if ``src_reg_matrix`` leaves
    the level of the source free (see ``source_log_det_matrix_from``, also for
    ``src_constant_mode``).
    """
    data = xp.asarray(data_slim)
    noise = xp.asarray(noise_slim)
    mapping = as_dense(mapping_matrix, xp=xp)
    src_reg = as_dense(src_reg_matrix, xp=xp)
    dpsi_reg = as_dense(dpsi_reg_matrix, xp=xp)

    reg_matrix = dense_block_diag_from(src_reg, dpsi_reg, xp=xp)
    inv_var = inverse_noise_variance_from(noise, xp=xp)

    weighted_mapping = mapping * inv_var[:, None]
    curvature_matrix = mapping.T @ weighted_mapping
    data_vector = mapping.T @ (inv_var * data)

    if src_constant_mode is None:
        src_constant_mode = source_constant_mode_from(src_reg, xp=xp)

    curvature_reg_matrix = curvature_matrix + reg_matrix
    source_level = source_level_from(
        curvature_matrix, reg_matrix, src_constant_mode, xp=xp
    )
    solution = source_level.solution_from(
        xp.linalg.solve(
            source_level.matrix, source_level.data_vector_from(data_vector, xp=xp)
        ),
        xp=xp,
    )
    model_image = mapping @ solution

    sign_curve, logdet_curve = xp.linalg.slogdet(source_level.matrix)
    log_det_matrix, log_pixels = source_log_det_matrix_from(
        src_reg, src_constant_mode=src_constant_mode, xp=xp
    )
    sign_src, logdet_src = xp.linalg.slogdet(log_det_matrix)
    logdet_src = logdet_src + log_pixels
    sign_dpsi, logdet_dpsi = xp.linalg.slogdet(dpsi_reg)

    residual = data - model_image
    reg_cov = source_level.regularization_term_from(solution, reg_matrix)
    chi2 = xp.sum((residual / noise) ** 2.0)
    noise_term = -0.5 * xp.sum(xp.log(2.0 * xp.pi * noise * noise))

    evidence = (
        noise_term
        - 0.5 * logdet_curve
        + 0.5 * (logdet_src + logdet_dpsi)
        - 0.5 * reg_cov
        - 0.5 * chi2
    )

    valid = (sign_curve > 0) & (sign_src > 0) & (sign_dpsi > 0)

    return {
        "evidence": evidence,
        "valid": valid,
        "solution": solution,
        "model_image": model_image,
        "curvature_reg_matrix": curvature_reg_matrix,
        "noise_term": noise_term,
        "logdet_curve": logdet_curve,
        "logdet_src": logdet_src,
        "logdet_dpsi": logdet_dpsi,
        "chi2": chi2,
        "reg_cov": reg_cov,
    }


def log_evidence_from_fixed_curvature(
    curvature_matrix,
    data_vector,
    data_slim,
    mapping_matrix,
    inv_var,
    noise_term,
    src_reg_matrix,
    dpsi_reg_matrix,
    xp=np,
    src_constant_mode=None,
):
    """
    The joint evidence with the curvature matrix M^T C^-1 M and data vector
    precomputed — the fast path when only the regularization matrices change
    between hyper-parameter samples. Log-determinants come from Cholesky
    factors (one O(n^3) each); a failed factorization surfaces as
    ``valid=False``.

    Returns the same dict as ``log_evidence_joint_dense_from`` (without
    ``curvature_reg_matrix``).
    """
    if xp is np:
        from scipy.linalg import cho_solve
    else:
        from jax.scipy.linalg import cho_solve

    F = as_dense(curvature_matrix, xp=xp)
    d_vec = xp.asarray(data_vector)
    data = xp.asarray(data_slim)
    mapping = as_dense(mapping_matrix, xp=xp)
    iv = xp.asarray(inv_var)
    src_reg = as_dense(src_reg_matrix, xp=xp)
    dpsi_reg = as_dense(dpsi_reg_matrix, xp=xp)

    reg_matrix = dense_block_diag_from(src_reg, dpsi_reg, xp=xp)
    if src_constant_mode is None:
        src_constant_mode = source_constant_mode_from(src_reg, xp=xp)

    source_level = source_level_from(F, reg_matrix, src_constant_mode, xp=xp)
    curve_reg = source_level.matrix
    log_det_matrix, log_pixels = source_log_det_matrix_from(
        src_reg, src_constant_mode=src_constant_mode, xp=xp
    )

    if xp is np:
        try:
            L_cr = np.linalg.cholesky(curve_reg)
            L_src = np.linalg.cholesky(log_det_matrix)
            L_dpsi = np.linalg.cholesky(dpsi_reg)
        except np.linalg.LinAlgError:
            return {"evidence": -np.inf, "valid": False}
    else:
        L_cr = xp.linalg.cholesky(curve_reg)
        L_src = xp.linalg.cholesky(log_det_matrix)
        L_dpsi = xp.linalg.cholesky(dpsi_reg)

    solution = source_level.solution_from(
        cho_solve((L_cr, True), source_level.data_vector_from(d_vec, xp=xp)), xp=xp
    )
    logdet_curve = 2.0 * xp.sum(xp.log(xp.diag(L_cr)))
    logdet_src = 2.0 * xp.sum(xp.log(xp.diag(L_src))) + log_pixels
    logdet_dpsi = 2.0 * xp.sum(xp.log(xp.diag(L_dpsi)))

    model_image = mapping @ solution
    residual = data - model_image
    chi2 = xp.sum(iv * residual * residual)
    reg_cov = source_level.regularization_term_from(solution, reg_matrix)

    evidence = (
        noise_term
        - 0.5 * logdet_curve
        + 0.5 * (logdet_src + logdet_dpsi)
        - 0.5 * reg_cov
        - 0.5 * chi2
    )

    if xp is np:
        valid = bool(
            np.all(np.diag(L_cr) > 0)
            & np.all(np.diag(L_src) > 0)
            & np.all(np.diag(L_dpsi) > 0)
        )
    else:
        valid = (
            xp.all(xp.diag(L_cr) > 0)
            & xp.all(xp.diag(L_src) > 0)
            & xp.all(xp.diag(L_dpsi) > 0)
        )

    return {
        "evidence": evidence,
        "valid": valid,
        "solution": solution,
        "model_image": model_image,
        "noise_term": noise_term,
        "logdet_curve": logdet_curve,
        "logdet_src": logdet_src,
        "logdet_dpsi": logdet_dpsi,
        "chi2": chi2,
        "reg_cov": reg_cov,
    }


def log_evidence_dpsi_dense_from(
    data_slim, noise_slim, mapping_matrix, reg_matrix, xp=np
):
    """
    The evidence of the dpsi-only inversion of an image residual, from dense
    inputs.

    Returns a dict with ``evidence``, ``valid``, ``solution``,
    ``model_image`` and ``curvature_reg_matrix``.
    """
    data = xp.asarray(data_slim)
    noise = xp.asarray(noise_slim)
    mapping = as_dense(mapping_matrix, xp=xp)
    reg = as_dense(reg_matrix, xp=xp)

    inv_var = inverse_noise_variance_from(noise, xp=xp)
    weighted_mapping = mapping * inv_var[:, None]
    curvature_matrix = mapping.T @ weighted_mapping
    data_vector = mapping.T @ (inv_var * data)

    curvature_reg_matrix = curvature_matrix + reg
    solution = xp.linalg.solve(curvature_reg_matrix, data_vector)
    model_image = mapping @ solution

    sign_curve, logdet_curve = xp.linalg.slogdet(curvature_reg_matrix)
    sign_reg, logdet_reg = xp.linalg.slogdet(reg)

    residual = data - model_image
    reg_cov = solution @ (reg @ solution)
    chi2 = xp.sum((residual / noise) ** 2.0)
    noise_term = -0.5 * xp.sum(xp.log(2.0 * xp.pi * noise * noise))

    evidence = (
        noise_term
        - 0.5 * logdet_curve
        + 0.5 * logdet_reg
        - 0.5 * reg_cov
        - 0.5 * chi2
    )

    return {
        "evidence": evidence,
        "valid": (sign_curve > 0) & (sign_reg > 0),
        "solution": solution,
        "model_image": model_image,
        "curvature_reg_matrix": curvature_reg_matrix,
    }


def lm_cost_from(data_slim, inv_var, s, dpsi, L, src_reg_matrix, dpsi_reg_matrix, xp=np):
    """
    The Levenberg-Marquardt cost of a candidate (s, dpsi):
    0.5 chi^2 + 0.5 s^T R_s s + 0.5 dpsi^T R_dpsi dpsi.

    Returns (cost, chi2, reg_s, reg_dpsi).
    """
    data = xp.asarray(data_slim)
    iv = xp.asarray(inv_var)
    s_arr = xp.asarray(s)
    dpsi_arr = xp.asarray(dpsi)
    L_d = as_dense(L, xp=xp)
    src_reg = as_dense(src_reg_matrix, xp=xp)
    dpsi_reg = as_dense(dpsi_reg_matrix, xp=xp)

    residual = data - L_d @ s_arr
    chi2 = 0.5 * xp.sum(iv * residual * residual)
    reg_s = 0.5 * (s_arr @ (src_reg @ s_arr))
    reg_dpsi = 0.5 * (dpsi_arr @ (dpsi_reg @ dpsi_arr))
    cost = chi2 + reg_s + reg_dpsi

    return cost, chi2, reg_s, reg_dpsi


def lm_hessian_and_gradient_from(
    data_slim, inv_var, x, L, J_dpsi, src_reg_matrix, dpsi_reg_matrix, xp=np
):
    """
    The LM Hessian H = J^T C^-1 J + R, the negated gradient
    J^T C^-1 r - R x, and the current residual/cost terms, for the combined
    state x = [s | dpsi].

    Returns (H, minus_gradient, residual, chi2, reg_s, reg_dpsi, cost).
    """
    data = xp.asarray(data_slim)
    iv = xp.asarray(inv_var)
    x_arr = xp.asarray(x)
    L_d = as_dense(L, xp=xp)
    J_d = as_dense(J_dpsi, xp=xp)
    src_reg = as_dense(src_reg_matrix, xp=xp)
    dpsi_reg = as_dense(dpsi_reg_matrix, xp=xp)

    n_s = src_reg.shape[0]
    s = x_arr[:n_s]
    dpsi = x_arr[n_s:]

    J_combined = xp.concatenate([L_d, J_d], axis=1)
    R = dense_block_diag_from(src_reg, dpsi_reg, xp=xp)

    residual = data - L_d @ s
    weighted_J = J_combined * iv[:, None]
    H = J_combined.T @ weighted_J + R
    minus_gradient = J_combined.T @ (iv * residual) - R @ x_arr

    chi2 = 0.5 * xp.sum(iv * residual * residual)
    reg_s = 0.5 * (s @ (src_reg @ s))
    reg_dpsi = 0.5 * (dpsi @ (dpsi_reg @ dpsi))
    cost = chi2 + reg_s + reg_dpsi

    return H, minus_gradient, residual, chi2, reg_s, reg_dpsi, cost


def solve_lm_step_from(
    H, minus_gradient, mu, constraint_matrix=None, x=None, xp=np, damping="marquardt"
):
    """
    The damped LM step delta_x solving (H + mu D) dx = -g.

    ``damping="identity"`` uses D = I — the damping of the reference
    implementation (Cao et al. 2025): at moderate mu it barely perturbs
    high-curvature directions, so early steps are near full Gauss-Newton and
    the imaging problem converges in a few iterations from a cold start.
    ``damping="marquardt"`` uses the scale-invariant D = diag(diag(H))
    (clipped below at the mean diagonal times 1e-12 so zero diagonal entries
    stay damped), required when H's magnitude varies over many orders between
    datasets (e.g. visibility-weighted interferometer curvatures ~1e11 vs
    imaging ~1e4); its steps are far more conservative at the same mu, so a
    small iteration budget under-converges relative to identity damping.
    When a ``constraint_matrix`` C is given, the equality-constrained step
    solves the KKT system enforcing C (x + dx) = 0.
    """
    H_d = as_dense(H, xp=xp)
    g = xp.asarray(minus_gradient)
    n_x = H_d.shape[0]
    if damping == "identity":
        H_lm = H_d + mu * xp.eye(n_x, dtype=H_d.dtype)
    elif damping == "marquardt":
        diag = xp.diag(H_d)
        diag = xp.clip(diag, 1e-12 * xp.mean(xp.abs(diag)), None)
        H_lm = H_d + mu * xp.diag(diag)
    else:
        raise ValueError(
            f"damping must be 'identity' or 'marquardt', got {damping!r}"
        )

    if constraint_matrix is None:
        return xp.linalg.solve(H_lm, g)

    C = xp.asarray(constraint_matrix)
    x_arr = xp.asarray(x)
    n_c = C.shape[0]
    top = xp.concatenate([H_lm, C.T], axis=1)
    bottom = xp.concatenate(
        [C, xp.zeros((n_c, n_c), dtype=H_d.dtype)], axis=1
    )
    H_kkt = xp.concatenate([top, bottom], axis=0)
    rhs = xp.concatenate([g, -(C @ x_arr)])
    solution = xp.linalg.solve(H_kkt, rhs)
    return solution[:n_x]


def log_evidence_lm_from(
    data_slim,
    noise_slim,
    s,
    dpsi,
    L,
    J_s,
    J_dpsi,
    src_reg_matrix,
    dpsi_reg_matrix,
    xp=np,
    src_constant_mode=None,
):
    """
    The Laplace-approximation log evidence at an LM solution (s, dpsi),
    without the noise-normalization term (add it separately):
    0.5 [ logdet R_s + logdet R_dpsi - logdet H - chi^2 - s^T R_s s
    - dpsi^T R_dpsi dpsi ].

    logdet R_s is the log pseudo-determinant if ``src_reg_matrix`` leaves the
    level of the source free (see ``source_log_det_matrix_from``, also for
    ``src_constant_mode``).
    """
    data = xp.asarray(data_slim)
    noise = xp.asarray(noise_slim)
    s_arr = xp.asarray(s)
    dpsi_arr = xp.asarray(dpsi)
    L_d = as_dense(L, xp=xp)
    J_s_d = as_dense(J_s, xp=xp)
    J_dpsi_d = as_dense(J_dpsi, xp=xp)
    src_reg = as_dense(src_reg_matrix, xp=xp)
    dpsi_reg = as_dense(dpsi_reg_matrix, xp=xp)

    inv_var = inverse_noise_variance_from(noise, xp=xp)

    residual = data - L_d @ s_arr
    chi2 = xp.sum(inv_var * residual * residual)

    if src_constant_mode is None:
        src_constant_mode = source_constant_mode_from(src_reg, xp=xp)

    J_combined = xp.concatenate([J_s_d, J_dpsi_d], axis=1)
    R = dense_block_diag_from(src_reg, dpsi_reg, xp=xp)
    source_level = source_level_from(
        J_combined.T @ (J_combined * inv_var[:, None]), R, src_constant_mode, xp=xp
    )

    reg_val = source_level.regularization_term_from(
        xp.concatenate([s_arr, dpsi_arr]), R
    )

    _, logdet_H = xp.linalg.slogdet(source_level.matrix)
    log_det_matrix, log_pixels = source_log_det_matrix_from(
        src_reg, src_constant_mode=src_constant_mode, xp=xp
    )
    _, logdet_Rs = xp.linalg.slogdet(log_det_matrix)
    logdet_Rs = logdet_Rs + log_pixels
    _, logdet_Rd = xp.linalg.slogdet(dpsi_reg)

    return 0.5 * ((logdet_Rs + logdet_Rd) - logdet_H - chi2 - reg_val)
