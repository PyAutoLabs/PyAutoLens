"""
The packaged bound tables of the certified point solver: integrity against ``MANIFEST.json``, presence of every key the
solver reads, and the process cache.
"""

import numpy as np
import pytest

from autolens.point.solver.certified import tables as T

# Every key the solver reads (bounds.Bounds, PieBounds, NfweBounds, LamMin).
REQUIRED = {
    T.CERTIFIED_FILE: [
        f"{prefix}_{name}"
        for prefix in ("nfw", "d0")
        for name in ("M_up", "L_up", "A_up", "A_dn", "A_max", "safety", "x_sing")
    ]
    + ["pie_M_max", "pie_x_star_hi", "sie_q", "sie_CM", "sie_CL", "sie_CA"],
    T.PIE_FILE: ["pie_m", "pie_l", "pie_q"],
    T.NFWE_FILE: ["nfwe_m", "nfwe_l", "nfwe_a_up", "nfwe_a_dn", "nfwe_q"],
    T.LAMMIN_FILE: ["g", "q"],
}

LOADERS = {
    T.CERTIFIED_FILE: T.certified_tables,
    T.PIE_FILE: T.pie_tables,
    T.NFWE_FILE: T.nfwe_tables,
    T.LAMMIN_FILE: T.lammin_tables,
}


def test__manifest_lists_the_four_packaged_files():
    files = T.manifest()["files"]

    assert set(files) == set(LOADERS)
    for name in files:
        assert (T.DATA_DIR / name).is_file()


@pytest.mark.parametrize("name", sorted(LOADERS))
def test__every_packaged_array_matches_its_manifest_sha256(name):
    entry = T.manifest()["files"][name]["arrays"]

    with np.load(T.DATA_DIR / name) as data:
        assert sorted(data.files) == sorted(entry)
        for key in data.files:
            array = data[key]
            assert list(array.shape) == entry[key]["shape"], key
            assert str(array.dtype) == entry[key]["dtype"], key
            assert T.array_sha256(array) == entry[key]["array_sha256"], key


@pytest.mark.parametrize("name", sorted(LOADERS))
def test__every_key_the_solver_reads_is_present_and_finite(name):
    tab = LOADERS[name]()

    for key in REQUIRED[name]:
        assert key in tab, key
        assert np.all(np.isfinite(np.asarray(tab[key], float))), key


def test__array_sha256_depends_on_dtype_shape_and_bytes():
    a = np.arange(6, dtype=np.float64)

    assert T.array_sha256(a) == T.array_sha256(a.copy())
    assert T.array_sha256(a) != T.array_sha256(a.reshape(2, 3))
    assert T.array_sha256(a) != T.array_sha256(a.astype(np.float32))
    assert T.array_sha256(a) != T.array_sha256(a + 1.0)


def test__loading_is_cached_for_the_process():
    first = T.certified_tables()
    hits = T._load.cache_info().hits

    assert T.certified_tables() is first
    assert T._load.cache_info().hits == hits + 1


def test__bound_objects_read_every_required_key_and_are_cached():
    pytest.importorskip("jax")
    from autolens.point.solver.certified import solver as S

    S._TABLE_OBJECTS.clear()
    bounds, lammin = S._bound_objects()

    assert S._bound_objects() == (bounds, lammin)
    assert bounds.pie is not None and bounds.nfwe is not None
