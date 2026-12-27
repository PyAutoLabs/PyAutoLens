"""
Small helpers shared by the ``al.twins`` modules: an immutability guard, library
versions and commits for provenance, SHA-256 hashing and the FITS read/write recipe
used for masks and arrays.
"""

import functools
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

import autoarray as aa
from autoarray.mask.mask_2d import Mask2DKeys
from autonerves.dictable import to_dict
from autonerves.fitsable import ndarray_via_hdu_from, output_to_fits

VERSIONED_DISTRIBUTIONS = (
    "autonerves",
    "autofit",
    "autoarray",
    "autogalaxy",
    "autolens",
    "numpy",
)

# The libraries whose source ``library_sources`` records, and what it records of each.
SOURCED_DISTRIBUTIONS = tuple(
    name for name in VERSIONED_DISTRIBUTIONS if name != "numpy"
)
SOURCE_KEYS = ("distribution", "commit", "dirty")

# Seconds allowed for each git command.
GIT_TIMEOUT = 5.0

GIT_REPO_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)


class Frozen:
    """
    Mixin making instances immutable after ``__init__``: attribute assignment and
    deletion raise ``AttributeError``. ``__init__`` sets attributes through
    ``self._freeze_set``.
    """

    def _freeze_set(self, name, value):
        object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot set attribute '{name}'. "
            f"Build a modified copy instead."
        )

    def __delattr__(self, name):
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot delete attribute '{name}'."
        )


def _module_from(name: str):
    """The imported library ``name``, or ``None`` if it cannot be imported."""
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def library_versions() -> Dict[str, Optional[str]]:
    """
    The ``__version__`` of each library of the PyAuto stack and of NumPy, as imported by
    this process, plus the Python version. A library that cannot be imported (or has no
    ``__version__``) is recorded as ``None`` rather than raising.

    This is never the version of the package metadata, which for a source checkout is a
    development stamp (``9999.0.0.dev0``) and not the version of the code. The metadata
    version is in ``library_sources``, with the commit that identifies a checkout.
    """
    versions = {}
    for name in VERSIONED_DISTRIBUTIONS:
        version = getattr(_module_from(name), "__version__", None)
        versions[name] = None if version is None else str(version)
    versions["python"] = platform.python_version()
    return versions


def library_sources() -> Dict[str, Dict[str, Union[str, bool, None]]]:
    """
    Where the imported code of each library of the PyAuto stack came from, which its
    ``__version__`` alone does not say (a source checkout keeps the ``__version__`` of
    the last release whatever its commit):

    - ``distribution``: the version of the installed package metadata. A ``.dev`` stamp
      (``9999.0.0.dev0``) marks an install from source and is not a release version.
    - ``commit``: the git commit of the checkout the library is imported from.
    - ``dirty``: whether files of the package differ from that commit, or are untracked.

    Anything unknown is ``None``: ``commit`` and ``dirty`` for an installed wheel or when
    git is unavailable, all three for a missing library. No path, remote or branch is
    recorded. Git is asked once per process, at the first call: a checkout that changes
    later does not change the record.
    """
    sources = {}
    for name in SOURCED_DISTRIBUTIONS:
        source = dict.fromkeys(SOURCE_KEYS)
        module = _module_from(name)
        if module is not None:
            try:
                source["distribution"] = importlib.metadata.version(name)
            except Exception:
                pass
            package_file = getattr(module, "__file__", None)
            if package_file is not None:
                source["commit"], source["dirty"] = _commit_and_dirty_from(package_file)
        sources[name] = source
    return sources


@functools.lru_cache(maxsize=None)
def _commit_and_dirty_from(
    package_file: str,
) -> Tuple[Optional[str], Optional[bool]]:
    """
    The commit of the git checkout that tracks ``package_file`` (a package's
    ``__init__.py``) and whether the package's directory differs from it; ``None`` for
    whatever git cannot tell. Cached, so that writing many twins runs git once.

    A file that is inside a repository without being tracked by it (a wheel in a virtual
    environment that is itself inside a checkout) has no commit.
    """
    try:
        path = Path(package_file).resolve()
    except (OSError, RuntimeError):
        return None, None

    tracked = _git_output_from(
        path.parent, "ls-files", "--error-unmatch", "--", path.name
    )
    if tracked is None:
        return None, None

    commit = _git_output_from(path.parent, "rev-parse", "--verify", "HEAD")
    if not commit:
        return None, None

    status = _git_output_from(
        path.parent,
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--no-renames",
        "--",
        ".",
    )
    return commit, None if status is None else bool(status)


def _git_output_from(directory: Path, *args: str) -> Optional[str]:
    """
    The output of a read-only git command run in ``directory``, or ``None`` if it fails
    in any way (no git, not a repository, an error, a timeout).

    The optional index lock and the file-system monitor are off, so nothing is written
    to the repository. The variables that point git at a particular repository are
    dropped, as they are set to another one when running inside a git hook.
    """
    env = {key: value for key, value in os.environ.items() if key not in GIT_REPO_VARS}
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
            cwd=directory,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_TIMEOUT,
        ).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def utc_now_iso() -> str:
    """The current time as an ISO-8601 UTC string (seconds precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_of_file(file_path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_object(obj) -> str:
    """
    SHA-256 of the canonical (key-sorted) JSON of an object's ``autonerves.dictable``
    dictionary. Used when there is no file on disk to hash (e.g. ``from_result``).
    """
    payload = json.dumps(to_dict(obj), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def json_without_sky_frames(obj) -> str:
    """
    The canonical (key-sorted) JSON of an object's ``autonerves.dictable`` dictionary without
    the sky frames it records, to compare the contents of two setups. The frame changes no
    pixel, and a setup saved before setups kept it has a mask of unknown frame.
    """

    def without(value):
        if isinstance(value, dict):
            return {k: without(v) for k, v in value.items() if k != "sky_frame"}
        if isinstance(value, (list, tuple)):
            return [without(v) for v in value]
        return value

    return json.dumps(without(to_dict(obj)), sort_keys=True)


def sha256_of_arrays(*arrays) -> str:
    """SHA-256 over the raw bytes (and shapes) of several arrays."""
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(np.asarray(array, dtype="float64"))
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def native_values_from(array) -> np.ndarray:
    """The native 2D NumPy values of an ``aa.Array2D`` (masked entries are zero)."""
    return np.asarray(array.native.array)


def sky_frame_in(array, frame: str) -> str:
    """
    The sky frame an array of an observation in ``frame`` is written with: its own, or
    ``"unknown"`` when the observation's is, as a noise map or PSF cannot establish it.
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_UNKNOWN,
        sky_frame_from,
    )

    return SKY_FRAME_UNKNOWN if frame == SKY_FRAME_UNKNOWN else sky_frame_from(array)


def mask_from_hdu(hdu) -> aa.Mask2D:
    """
    Rebuild a ``Mask2D`` from a FITS HDU whose header carries the pixel scales and
    origin, as written by ``Mask2D.header_dict``.

    Replicates ``autogalaxy.aggregator.agg_util.mask_header_from`` (PyAutoGalaxy
    ``autogalaxy/aggregator/agg_util.py``, function ``mask_header_from``): a file
    written without a ``PIXSCAX`` card is assumed to have square pixels. Kept as a
    copy so ``al.twins`` does not depend on the aggregator's ``af.Fit`` interface;
    if that function changes, change this one too.
    """
    header = hdu.header
    pixel_scales_y = header[Mask2DKeys.PIXSCAY.value]
    pixel_scales = (
        pixel_scales_y,
        header.get(Mask2DKeys.PIXSCAX.value, pixel_scales_y),
    )
    origin = (
        header[Mask2DKeys.ORIGINY.value],
        header[Mask2DKeys.ORIGINX.value],
    )
    mask = aa.Mask2D(
        mask=ndarray_via_hdu_from(hdu),
        pixel_scales=pixel_scales,
        origin=origin,
    )
    # The HDU's own row-order (``PYROWS``) and sky-frame (``PYFRAME``) cards, as the aggregator reads them.
    mask_header = aa.Header.from_row_card(hdu_header=header, restore_sky_frame=True)
    mask.rows_native = mask_header.rows_native
    mask.sky_frame = mask_header.sky_frame
    return mask


def _header_dict_from(mask: aa.Mask2D, sky_frame: str) -> dict:
    """
    The pixel scales and origin of ``mask``, and the ``PYFRAME`` card of a known ``sky_frame``, which
    ``mask_from_hdu`` and the aggregator restore. An unknown frame has no card.
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_HEADER_KEY,
        sky_frame_header_value_from,
    )

    header_dict = dict(mask.header_dict)
    value = sky_frame_header_value_from(sky_frame)
    if value is not None:
        header_dict[SKY_FRAME_HEADER_KEY] = value
    return header_dict


def output_mask_to_fits(mask: aa.Mask2D, file_path: Union[str, Path]):
    """
    Write a mask, declaring its row order (``PYROWS``) and sky frame (``PYFRAME``) from
    its provenance (``Mask2D.rows_native``, ``Mask2D.sky_frame``).
    """
    output_to_fits(
        values=np.asarray(mask).astype("float"),
        file_path=file_path,
        overwrite=True,
        header_dict=_header_dict_from(mask, sky_frame=mask.sky_frame),
        ext_name="mask",
        rows_native=mask.rows_native,
    )


def output_array_to_fits(
    values: np.ndarray,
    mask: aa.Mask2D,
    file_path: Union[str, Path],
    ext_name: str,
    rows_native: bool = True,
    sky_frame: str = "unknown",
):
    """
    Write native values without the visualisation zoom (``native_for_fits``), so a
    reload is bit-identical and shaped like the mask.

    ``values`` is a plain array, so the caller passes its row order (``rows_native``,
    read with ``rows_native_from`` before conversion): ``False`` writes no ``PYROWS``
    card. A known ``sky_frame`` is written as the ``PYFRAME`` card.
    """
    output_to_fits(
        values=np.asarray(values, dtype="float64"),
        file_path=file_path,
        overwrite=True,
        header_dict=_header_dict_from(mask, sky_frame=sky_frame),
        ext_name=ext_name,
        rows_native=rows_native,
    )


def ndarray_from_fits(file_path: Union[str, Path], hdu: int = 0) -> np.ndarray:
    from astropy.io import fits

    with fits.open(file_path) as hdu_list:
        return ndarray_via_hdu_from(hdu_list[hdu])


def mask_from_fits(file_path: Union[str, Path], hdu: int = 0) -> aa.Mask2D:
    from astropy.io import fits

    with fits.open(file_path) as hdu_list:
        return mask_from_hdu(hdu_list[hdu])
