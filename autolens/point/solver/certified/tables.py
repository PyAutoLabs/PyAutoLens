"""
The packaged bound tables of the certified point solver (NumPy only).

The four files in ``data/`` are copies, bit for bit, of the tables the research project built
(``table_builders`` rebuilds them); ``data/MANIFEST.json`` records their source, the sha256 of every array and,
where the project recorded it, the PyAutoGalaxy commit they were built at.

Nothing here runs when ``autolens`` is imported: a table is read on first use and cached for the process.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

CERTIFIED_FILE = "certified_jax_tables.npz"
PIE_FILE = "elliptical_tables.npz"
NFWE_FILE = "nfw_tables.npz"
LAMMIN_FILE = "pie_lammin_table.npz"


def array_sha256(array: np.ndarray) -> str:
    """
    The sha256 of an array as recorded in ``MANIFEST.json``: dtype, shape and C-order bytes.
    """
    array = np.ascontiguousarray(array)
    return hashlib.sha256(
        str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()
    ).hexdigest()


def manifest() -> dict:
    return json.loads((DATA_DIR / "MANIFEST.json").read_text())


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    with np.load(DATA_DIR / name) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def certified_tables() -> dict:
    """
    Radial tables of the spherical NFW and zero-core dPIE, cored-isothermal constants and the SIE angular
    constants against axis ratio.
    """
    return _load(CERTIFIED_FILE)


def pie_tables() -> dict:
    """
    Tables m(q, t), l(q, t) of the unit cored isothermal ellipsoid (elliptical dPIE pieces).
    """
    return _load(PIE_FILE)


def nfwe_tables() -> dict:
    """
    Tables m, l, a_up, a_dn (q, t) of the unit elliptical NFW.
    """
    return _load(NFWE_FILE)


def lammin_tables() -> dict:
    """
    Lower bound g(q, t) on the smallest eigenvalue of the unit cored isothermal ellipsoid's Jacobian.
    """
    return _load(LAMMIN_FILE)
