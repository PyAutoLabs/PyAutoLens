"""
Regression problems of the certified point solver against oracle truth.

Four models from the research project (point_solver_robust), with committed inputs under ``files/`` (each file
records which project files it came from): a galaxy-scale SIE + shear, a 12-member spherical dPIE + NFW cluster, a
47-profile elliptical dPIE cluster and an elliptical NFW + elliptical dPIE cluster. For every source: every oracle image
with |mu| > 0.1 inside the field box is returned within 1e-6" (one to one), no other image is returned, and the flag
equals the project's frozen run, which had no local refinement (``refine_levels=0``). The one flagged source
(nfwe_cluster m09/s1) is re-solved with ``fallback()``, whose flag must be the project's recorded one, and with the
local refinement, which must certify the oracle's images on its own.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import autolens as al

from test_autolens.point.solver.certified.helpers import (
    load_problem,
    match_one_to_one,
    tracer_from_record,
)

TOL = 1e-6  # arcsec
PROBLEMS = [
    "galaxy_sie_shear",
    "viz_cluster_dpie_nfw",
    "ell_wild_smacs_m03",
    "nfwe_cluster_m09",
]


def _solver(record, refine_levels=0):
    return al.CertifiedPointSolver.for_limits_and_scale(
        scale=record["scale"], refine_levels=refine_levels, **record["field"]
    )


def _solve_all(solver, tracer, record):
    return [
        solver.solve_result(
            tracer=tracer,
            source_plane_coordinate=tuple(src["beta"]),
            plane_redshift=src["redshift"],
        )
        for src in record["sources"]
    ]


@pytest.fixture(name="solved", scope="module", params=PROBLEMS)
def make_solved(request):
    record = load_problem(request.param)
    tracer = tracer_from_record(record)
    solver = _solver(record)
    return record, tracer, solver, _solve_all(solver, tracer, record)


def _check_images(src, result):
    mask = np.asarray(result.image_mask)
    returned = np.asarray(result.positions)[mask]
    mu = np.asarray(result.magnifications)[mask]
    expected = np.array([im["position"] for im in src["oracle_images"]]).reshape(-1, 2)
    expected_mu = np.array([im["magnification"] for im in src["oracle_images"]])

    pairs, missing, extra = match_one_to_one(expected, returned, TOL)

    assert (
        missing == []
    ), f"{src['label']}: oracle images not returned: {expected[missing].tolist()}"
    assert (
        extra == []
    ), f"{src['label']}: extra images returned: {returned[extra].tolist()}"
    for i, j, _d in pairs:
        assert np.sign(mu[j]) == np.sign(expected_mu[i])
        assert abs(mu[j] - expected_mu[i]) <= 1e-4 * abs(expected_mu[i])
    assert np.all(np.isinf(np.asarray(result.positions)[~mask]))


def test__every_oracle_image_returned_and_flag_matches_the_frozen_run(solved):
    record, _tracer, _solver_, results = solved

    assert len(results) == len(record["sources"])
    n_multiple = 0
    for src, result in zip(record["sources"], results):
        assert bool(result.refused) is False
        assert bool(result.flag) is src["frozen_flag"], src["label"]
        assert int(np.asarray(result.image_mask).sum()) == src["frozen_n_images"], src[
            "label"
        ]
        _check_images(src, result)
        n_multiple += len(src["oracle_images"]) > 1
        if not src["frozen_flag"]:
            assert result.causes() == ()

    assert n_multiple >= 1


def test__solve_returns_the_images_of_solve_result(solved):
    record, tracer, solver, results = solved
    src, result = next(
        (s, r) for s, r in zip(record["sources"], results) if not s["frozen_flag"]
    )

    positions = solver.solve(
        tracer=tracer,
        source_plane_coordinate=tuple(src["beta"]),
        plane_redshift=src["redshift"],
    )

    assert isinstance(positions, al.Grid2DIrregular)
    expected = np.asarray(result.positions)[np.asarray(result.image_mask)]
    assert np.array_equal(np.asarray(positions), expected)


def test__fallback_clears_the_flagged_source_as_the_project_recorded():
    record = load_problem("nfwe_cluster_m09")
    flagged = [s for s in record["sources"] if s["frozen_flag"]]
    assert len(flagged) == 1 and "fallback_flag" in flagged[0]
    src = flagged[0]
    tracer = tracer_from_record(record)

    result = (
        _solver(record)
        .fallback()
        .solve_result(
            tracer=tracer,
            source_plane_coordinate=tuple(src["beta"]),
            plane_redshift=src["redshift"],
        )
    )

    assert bool(result.flag) is src["fallback_flag"]
    _check_images(src, result)


def test__local_refinement_certifies_the_flagged_source():
    record = load_problem("nfwe_cluster_m09")
    src = next(s for s in record["sources"] if s["frozen_flag"])

    result = _solver(record, refine_levels=16).solve_result(
        tracer=tracer_from_record(record),
        source_plane_coordinate=tuple(src["beta"]),
        plane_redshift=src["redshift"],
    )

    assert not bool(result.flag) and result.causes() == ()
    assert int(result.n_refined) > 0 and int(result.refine_levels) > 0
    np.testing.assert_array_equal(
        np.asarray(result.certified), np.asarray(result.image_mask)
    )
    _check_images(src, result)
