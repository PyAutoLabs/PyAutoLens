"""
``ObservationSetup``: everything about *how* a lens is observed, separate from
*what* is observed (the tracer).

A setup holds the mask, the PSF (an ``al.Convolver``), the observed noise map,
the pixel scales and origin, the light-profile and pixelization over-sampling,
an optional cosmology and, for the Poisson noise route only, an exposure time and
a background sky level. It is a value: ``with_(...)`` returns a modified copy and
nothing here mutates a setup in place.

Serialisation: ``aa.Mask2D``, ``aa.Array2D``, ``aa.Convolver``, the cosmology
objects and plain ints/floats/tuples round-trip through ``autonerves.dictable``
natively, *except* that an array loaded from FITS carries an ``aa.Header`` which
does not. The constructor therefore stores copies of the mask, PSF, noise map and
over-sample arrays (``_copy``) whose header keeps only the row provenance
(``aa.Header.row_provenance_only``, a plain ``dict`` that round-trips), and
``ObservationSetup`` then uses the default constructor-argument contract, so
``al.to_dict`` / ``al.from_dict`` work unchanged.

Row order (PyAutoArray#742): a setup records the row order of its observation's
pixel grid (``rows_native``, that of the data it was taken from), and its noise
map and PSF keep their own. The FITS writers declare it (``PYROWS``), so an
observation loaded with ``orientation="native"`` from another tool's file is
re-exported (setup, twins) without the card, exactly like the original.

Sky frame: a setup is in the frame of its mask (``sky_frame``), which is that of the
data it was taken from. A twin simulated on a north-up setup is north-up and its FITS
files declare it (``PYFRAME``), like the ``dataset.fits`` of a fit. An unknown frame
stays unknown.

A setup in a known frame refuses a noise map or PSF whose rows were never resolved (loaded
with ``orientation="native"`` from another tool's file), as it does data and masks: it may
be upside down. One without an orientation (a plain array, or one the library built or
wrote) is accepted as it is, with a warning where the user passes it. Neither applies to an
array which is the same upside down, such as a round PSF or a constant noise map.

A setup whose own rows were never resolved accepts one in a known frame, with a warning,
because one of the two may be upside down compared to the other.

A setup, reference or twin which was saved with such a noise map or PSF, before they were
refused, can still be opened (``ReadingSavedFiles``). It gives a warning instead.
"""

import contextlib
import os
import sys
import warnings
from contextvars import ContextVar
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

import autoarray as aa
from autoarray.dataset.imaging.dataset import _mask_in_data_frame_from
from autonerves.dictable import from_dict, to_dict

from autolens.twins import _util

_FIELDS = (
    "mask",
    "psf",
    "noise_map",
    "pixel_scales",
    "origin",
    "over_sample_size_lp",
    "over_sample_size_pixelization",
    "cosmology",
    "exposure_time",
    "background_sky_level",
    "rows_native",
)

_LIBRARIES = ("autonerves", "autofit", "autoarray", "autogalaxy", "autolens")


def _clean_mask(mask: aa.Mask2D) -> aa.Mask2D:
    return aa.Mask2D(
        mask=np.array(mask, dtype=bool),
        pixel_scales=tuple(mask.pixel_scales),
        origin=tuple(mask.origin),
        sky_frame=mask.sky_frame,
    )


def _clean_array(array: aa.Array2D) -> aa.Array2D:
    return aa.Array2D(
        values=np.array(array.native.array),
        mask=_clean_mask(array.mask),
        # Only the row provenance survives (a plain dict, so the copy still serialises).
        header=aa.Header.row_provenance_only_from(getattr(array, "header", None)),
    )


def _copy(obj):
    """
    A fresh copy of a mask, array or ``Convolver``, in the same sky frame, whose header
    keeps only the row provenance.

    Arrays loaded from FITS carry an ``aa.Header`` (astropy cards) that does not
    round-trip through ``autonerves.dictable``; ``Mask2D``, ``Array2D`` and
    ``Convolver`` built from plain values, with a provenance-only header, do. Every
    array a setup holds goes through this, so a setup always serialises and never
    shares (or has normalised in place by ``aa.Imaging``) an array with a dataset.
    """
    if obj is None or isinstance(obj, (bool, int, float, np.integer, np.floating)):
        return obj
    if isinstance(obj, aa.Convolver):
        return aa.Convolver(
            kernel=_clean_array(obj.kernel),
            use_fft=obj._use_fft,
            convolve_over_sample_size=obj.convolve_over_sample_size,
        )
    if isinstance(obj, aa.Mask2D):
        return _clean_mask(obj)
    if isinstance(obj, aa.Array2D):
        return _clean_array(obj)
    return from_dict(to_dict(obj))


def _is_changed_by_flip(name: str, array, mask: np.ndarray) -> bool:
    """
    Whether a noise map or PSF kernel (by its ``name``; an ``aa.Array2D`` or native ndarray) would be different
    upside down. A constant noise map and a round PSF are the same (to a relative ``1e-6``).

    The pixels of a noise map which are not masked are compared one by one, because a few of them may be scaled to
    huge values (``1e8``, ``inf``). Those of a PSF are compared to its peak, because its faint wings are only known
    to rounding.
    """
    is_psf = name == "PSF"

    values = _util.native_values_from(array) if isinstance(array, aa.Array2D) else array
    values = np.asarray(values, dtype="float64")
    inside = np.ones(values.shape, dtype=bool)
    if not is_psf and np.shape(mask) == values.shape:
        inside = ~np.asarray(mask, dtype=bool)

    flipped = values[::-1][inside]
    values = values[inside]

    if values.size == 0:
        return False

    atol = 1.0e-6 * np.max(np.abs(values)) if is_psf else 0.0

    return not any(
        np.allclose(values, other, rtol=1.0e-6, atol=atol, equal_nan=not is_psf)
        for other in (values[0], flipped)
    )


def _calling_package(depth: int) -> Optional[str]:
    """
    The package with the line which called the function ``depth - 1`` levels above the caller of this one, or
    ``None`` if there is none (the function is what a thread runs) or its module has no name.
    """
    try:
        name = sys._getframe(depth + 1).f_globals.get("__name__")
    except ValueError:
        return None

    return name.split(".")[0] if isinstance(name, str) else None


# The names of the noise map and PSF with unresolved rows which were accepted since saved files began to be read,
# or `None` if none are being read, in which case they are refused.
_ACCEPTED: ContextVar = ContextVar("accepted_companions", default=None)


class _AcceptingUnresolvedRows:
    """
    A block in which a noise map or PSF with unresolved rows is accepted. ``names`` are those which were.
    """

    def __enter__(self):
        self.names = {}
        self._token = _ACCEPTED.set(self.names)
        return self

    def __exit__(self, *exception):
        _ACCEPTED.reset(self._token)


class ReadingSavedFiles:
    """
    A block in which a saved setup, reference or twin is read: a noise map or PSF whose rows were never resolved is
    accepted.

    An earlier version could save one, and the work done with it should stay available. There is one warning, at
    the line outside the PyAuto libraries which reads the files. The outermost block gives it.
    """

    def __enter__(self):
        self._block = None
        if _ACCEPTED.get() is None:
            self._block = _AcceptingUnresolvedRows().__enter__()
        return self

    def __exit__(self, exception_type, exception, traceback):
        if self._block is None:
            return

        self._block.__exit__()
        names = self._block.names
        if exception_type is not None or len(names) == 0:
            return

        was, it = ("was", "it") if len(names) == 1 else ("were", "they")
        warnings.warn(
            f"This saved setup, reference or twin is in sky frame 'north_up', but its {' and '.join(names)} "
            f"{was} loaded with orientation='native' from a file whose row order was never resolved, so "
            f"{it} may be upside down. It is opened as it was saved. A new setup with the same arrays is "
            f"refused: if the first row of the file is the south, load it with orientation='north_up' and "
            f"make the setup and its twins again.",
            skip_file_prefixes=_library_paths(),
        )


def _library_paths() -> Tuple[str, ...]:
    """The folders of the PyAuto libraries which are imported."""
    files = [getattr(sys.modules.get(name), "__file__", None) for name in _LIBRARIES]
    return tuple(str(Path(file).parent) + os.sep for file in files if file)


def _check_companion_rows(companions: Dict[str, object], mask: aa.Mask2D):
    """
    Raise an ``OrientationException`` if the rows of a noise map or PSF kernel were never
    resolved and the observation (its ``mask``) is in a known sky frame, as
    ``Imaging.apply_mask`` does for a mask: they may run the other way.

    An array which is the same upside down is accepted, and so is every array while saved
    files are read (``ReadingSavedFiles``).
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_UNKNOWN,
        rows_native_from,
    )

    accepted = _ACCEPTED.get()

    if mask.sky_frame == SKY_FRAME_UNKNOWN:
        return

    for name, array in companions.items():
        if array is None or rows_native_from(array):
            continue

        if not _is_changed_by_flip(name, array, mask=mask):
            continue

        if accepted is not None:
            accepted[name] = True
            continue

        plain = "al.Array2D(values=noise_map.native.array, mask=<mask of the setup>)"
        if name == "PSF":
            plain = (
                "al.Convolver(kernel=al.Array2D.no_mask("
                "values=psf.kernel.native.array, pixel_scales=...))"
            )

        raise aa.exc.OrientationException(
            f"The setup is in sky frame {mask.sky_frame!r}, but the {name} was loaded with "
            f"orientation='native' from a file whose row order was never resolved, so it "
            f"may be upside down.\n\n"
            f"If its first row is the south, load it with orientation='north_up' instead, and "
            f"run any model fit which used it again. If you know that its first row is the "
            f"north, pass a copy without this record: {plain}.\n\n"
            f"To do so for a model fit on disk, take the arrays from "
            f"al.twins.ObservationSetup.dataset_from_fit_directory(path) and pass them to "
            f"al.twins.ObservationSetup(...)."
        )


def _names_without_orientation(companions: Dict[str, object], mask: aa.Mask2D) -> list:
    """
    The names of every noise map or PSF kernel of ``companions`` which does not say how it is
    oriented, if the observation (its ``mask``) is in a known sky frame.

    An array which is the same upside down is not among them.
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_UNKNOWN,
        sky_frame_from,
    )

    if mask.sky_frame == SKY_FRAME_UNKNOWN:
        return []

    names = []

    for name, array in companions.items():
        if array is None or sky_frame_from(array) != SKY_FRAME_UNKNOWN:
            continue

        if _is_changed_by_flip(name, array, mask=mask):
            names.append(name)

    return names


def _names_of_known_orientation(companions: Dict[str, object], mask: aa.Mask2D) -> list:
    """
    The names of every noise map or PSF kernel of ``companions`` which is in a known sky frame
    and is not the same upside down.
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_UNKNOWN,
        sky_frame_from,
    )

    return [
        name
        for name, array in companions.items()
        if sky_frame_from(array) != SKY_FRAME_UNKNOWN
        and _is_changed_by_flip(name, array, mask=mask)
    ]


def _warn_companion_orientation(
    companions: Dict[str, object], mask: aa.Mask2D, rows_native: bool
):
    """
    Give one warning about a noise map or PSF kernel which may run the other way than the
    setup, at the line which called the method that calls this function. There are two cases:

    - The setup is in a known sky frame, and the array does not say how it is oriented
      (``_names_without_orientation``).
    - The rows of the setup were never resolved (``rows_native`` is ``False``), and the array is
      in a known sky frame (``_names_of_known_orientation``).

    There is no warning if that line is in a PyAuto library: a saved setup, fit or twin is then
    read, or the twins made the array themselves, and nobody paired it with the setup there.
    """
    if _calling_package(depth=2) in _LIBRARIES:
        return

    if not rows_native:
        names = _names_of_known_orientation(companions, mask=mask)
        if len(names) > 0:
            is_, it = ("is", "it") if len(names) == 1 else ("are", "they")
            warnings.warn(
                f"The rows of the setup were never resolved (its data or mask was loaded with "
                f"orientation='native' from a file which does not say how they are oriented), but the "
                f"{' and '.join(names)} {is_} in a known sky frame, so {it} may be upside down "
                f"compared to the setup. Load the data, mask, noise map and PSF with the same "
                f"orientation: orientation='north_up' if the first row of the files is the south.",
                stacklevel=3,
            )
        return

    names = _names_without_orientation(companions, mask=mask)
    if len(names) == 0:
        return

    does, it, was, itself = (
        ("does", "it is", "it was", "It is")
        if len(names) == 1
        else ("do", "they are", "they were", "They are")
    )
    warnings.warn(
        f"The setup is in sky frame {mask.sky_frame!r}, but the {' and '.join(names)} {does} not "
        f"say how {it} oriented, so nothing can check it. {itself} used as given, with the "
        f"first row at the north. If {was} read from a FITS file whose first row is the south, "
        f"{it} upside down: load the file with orientation='north_up' instead (e.g. with "
        f"al.Array2D.from_fits).",
        stacklevel=3,
    )


class ObservationSetup:
    def __init__(
        self,
        mask: aa.Mask2D,
        psf: Optional[aa.Convolver],
        noise_map: aa.Array2D,
        pixel_scales: Optional[Tuple[float, float]] = None,
        origin: Optional[Tuple[float, float]] = None,
        over_sample_size_lp: Union[int, aa.Array2D] = 4,
        over_sample_size_pixelization: Union[int, aa.Array2D] = 4,
        cosmology=None,
        exposure_time: Optional[float] = None,
        background_sky_level: Optional[float] = None,
        rows_native: bool = True,
    ):
        """
        How a lens is observed: mask, PSF, observed noise map and sampling.

        Parameters
        ----------
        mask
            The mask of the observation; twins are simulated and stored on it. Its sky
            frame (``Mask2D.sky_frame``) is that of the setup and of every twin.
        psf
            The PSF as an ``al.Convolver`` (already normalised, as held by the dataset).
        noise_map
            The observed noise map (standard deviation per pixel) on ``mask``. It is
            the default noise of every twin (ruling R2). If ``mask`` is in a known sky
            frame, a noise map or PSF whose rows were never resolved raises an
            ``OrientationException``, and one without an orientation gives a warning,
            unless it is the same upside down. A saved setup which holds one can be opened,
            with a warning. If instead the rows of the observation were never resolved, one in a
            known sky frame gives a warning.
        pixel_scales, origin
            Default to the mask's values.
        over_sample_size_lp, over_sample_size_pixelization
            Over-sampling of the light-profile and pixelization grids (an int or an
            ``aa.Array2D`` on ``mask``), as used by the fit.
        cosmology
            The cosmology the twin is interpreted in; ``None`` means the tracer's own.
        exposure_time, background_sky_level
            Only used by the ``"poisson"`` noise route, which requires both.
        rows_native
            The row order of the observation's pixel grid (``aa.Header.rows_native``
            of the data the setup was taken from). ``False`` for data loaded with
            ``orientation="native"`` from another tool's file. The mask and every
            twin simulated on the grid share it, and the FITS writers write the
            ``PYROWS`` card only where it is ``True``. Defaults to ``True`` (a setup
            saved before it existed).
        """
        self.rows_native = bool(rows_native)
        is_mask_unresolved = not mask.rows_native and not np.array_equal(
            np.asarray(mask), np.asarray(mask)[::-1]
        )
        mask = _copy(mask)
        if not self.rows_native and mask.sky_frame != "unknown":
            raise aa.exc.OrientationException(
                f"The mask is in sky frame {mask.sky_frame!r}, but the rows of the "
                f"observation were never resolved (rows_native=False), so they may run "
                f"the other way. Load the data and the mask with the same orientation."
            )
        # The mask is on the observation's grid, so it shares its row order.
        mask.rows_native = self.rows_native
        self.mask = mask

        companions = {"noise map": noise_map, "PSF": getattr(psf, "kernel", None)}
        # `al.from_dict` and `al.from_json` call this from these packages.
        is_read = _calling_package(depth=1) in ("autonerves", "autofit")
        with ReadingSavedFiles() if is_read else contextlib.nullcontext():
            _check_companion_rows(companions, mask=mask)
        _warn_companion_orientation(
            companions,
            mask=mask,
            rows_native=self.rows_native and not is_mask_unresolved,
        )

        self.psf = _copy(psf)
        self.noise_map = _copy(noise_map)
        self.pixel_scales = tuple(
            mask.pixel_scales if pixel_scales is None else pixel_scales
        )
        self.origin = tuple(mask.origin if origin is None else origin)
        self.over_sample_size_lp = _copy(over_sample_size_lp)
        self.over_sample_size_pixelization = _copy(over_sample_size_pixelization)
        self.cosmology = cosmology
        self.exposure_time = exposure_time
        self.background_sky_level = background_sky_level

    def __repr__(self):
        return (
            f"ObservationSetup(shape_native={self.mask.shape_native}, "
            f"pixels_in_mask={self.mask.pixels_in_mask}, "
            f"pixel_scales={self.pixel_scales}, "
            f"exposure_time={self.exposure_time}, "
            f"background_sky_level={self.background_sky_level})"
        )

    @property
    def fields(self) -> dict:
        """The constructor arguments of this setup, by name."""
        return {name: getattr(self, name) for name in _FIELDS}

    @property
    def sky_frame(self) -> str:
        """The sky frame of the observation, ``"north_up"`` or ``"unknown"``: that of its mask."""
        return self.mask.sky_frame

    @classmethod
    def from_dataset(
        cls,
        dataset: aa.Imaging,
        cosmology=None,
        exposure_time: Optional[float] = None,
        background_sky_level: Optional[float] = None,
    ) -> "ObservationSetup":
        """
        The setup of a masked ``al.Imaging`` dataset: its mask (with its sky frame), PSF,
        noise map and over-sampling. The PSF and noise map are copied so later changes to the
        dataset do not leak into the setup.
        """
        from autoarray.structures.arrays.orientation import rows_native_from

        setup = cls(
            mask=dataset.mask,
            psf=dataset.psf,
            noise_map=dataset.noise_map,
            over_sample_size_lp=dataset.grids.lp.over_sample_size,
            over_sample_size_pixelization=dataset.grids.pixelization.over_sample_size,
            cosmology=cosmology,
            exposure_time=exposure_time,
            background_sky_level=background_sky_level,
            rows_native=rows_native_from(dataset.data),
        )
        _warn_companion_orientation(
            {
                "noise map": dataset.noise_map,
                "PSF": getattr(dataset.psf, "kernel", None),
            },
            mask=setup.mask,
            rows_native=setup.rows_native,
        )
        return setup

    @staticmethod
    def dataset_from_fit_directory(path: Union[str, Path]) -> aa.Imaging:
        """
        Rebuild the masked, over-sampled ``Imaging`` a model-fit used from its
        ``image/dataset.fits`` (HDUs: 0 mask, 1 data, 2 noise map, 3 PSF,
        4 light-profile over-sampling, 5 pixelization over-sampling), as written by
        ``AnalysisImaging.save_attributes`` (``autolens/imaging/model/analysis.py``).

        This replicates PyAutoGalaxy's aggregator reload ``_imaging_from``
        (``autogalaxy/aggregator/imaging/imaging.py``) and
        ``agg_util.mask_header_from`` line for line, for a single (non-summed)
        analysis, without needing an ``af.Fit``. If that recipe changes, change this.
        """
        from astropy.io import fits

        dataset_path = Path(path) / "image" / "dataset.fits"

        with fits.open(dataset_path) as hdu_list:
            mask = _util.mask_from_hdu(hdu_list[0])
            header_sci_obj = hdu_list[0].header

            def values_from(hdu: int):
                return aa.Array2D.no_mask(
                    values=_util.ndarray_via_hdu_from(hdu_list[hdu]),
                    pixel_scales=mask.pixel_scales,
                    # Each extension's own row-order (``PYROWS``) and sky-frame (``PYFRAME``) cards, as the
                    # aggregator reads them.
                    header=aa.Header.from_row_card(
                        hdu_header=hdu_list[hdu].header,
                        header_sci_obj=header_sci_obj,
                        restore_sky_frame=True,
                    ),
                    origin=mask.origin,
                )

            data = values_from(hdu=1)
            noise_map = values_from(hdu=2)

            try:
                # The PSF HDU of a dataset without a PSF has no data.
                if hdu_list[3].data is None:
                    psf = None
                else:
                    psf = aa.Convolver(kernel=values_from(hdu=3))
            except (TypeError, IndexError):
                psf = None

            dataset = aa.Imaging(
                data=data,
                noise_map=noise_map,
                psf=psf,
                check_noise_map=False,
            )

            dataset = dataset.apply_mask(mask=mask)

            try:
                over_sample_size_lp = values_from(hdu=4).native
                over_sample_size_lp = over_sample_size_lp.apply_mask(mask=mask)
            except (TypeError, IndexError):
                over_sample_size_lp = 1

            try:
                over_sample_size_pixelization = values_from(hdu=5).native
                over_sample_size_pixelization = (
                    over_sample_size_pixelization.apply_mask(mask=mask)
                )
            except (TypeError, IndexError):
                over_sample_size_pixelization = 1

        return dataset.apply_over_sampling(
            over_sample_size_lp=over_sample_size_lp,
            over_sample_size_pixelization=over_sample_size_pixelization,
        )

    @classmethod
    def from_fit_directory(
        cls,
        path: Union[str, Path],
        cosmology=None,
        exposure_time: Optional[float] = None,
        background_sky_level: Optional[float] = None,
    ) -> "ObservationSetup":
        """
        The setup of a model-fit output directory (the folder holding ``image/`` and
        ``files/``), read from ``image/dataset.fits`` exactly as the aggregator does
        (see ``dataset_from_fit_directory``).
        """
        return cls.from_dataset(
            dataset=cls.dataset_from_fit_directory(path),
            cosmology=cosmology,
            exposure_time=exposure_time,
            background_sky_level=background_sky_level,
        )

    def with_(self, **overrides) -> "ObservationSetup":
        """
        A copy of this setup with the given fields replaced, e.g.
        ``setup.with_(exposure_time=2000.0, background_sky_level=1.0)``.

        Fields that depend on the mask (noise map, array over-sampling) are not
        re-derived: replacing the mask requires replacing them too.

        A new mask must be in the sky frame of the setup, as ``Imaging.apply_mask``
        requires: one built by the library (e.g. ``Mask2D.circular``) takes the frame, and
        one of another frame, or whose rows were never resolved, raises an
        ``OrientationException``. Only if the noise map and PSF are replaced with it does the
        setup become that of another observation, in the frame of the new mask.

        A new noise map or PSF is checked against that frame as in the constructor. Those the
        setup holds already are not checked again, unless a new mask includes other pixels of
        the noise map.
        """
        unknown = set(overrides) - set(_FIELDS)
        if unknown:
            raise TypeError(
                f"ObservationSetup.with_ got unknown field(s) {sorted(unknown)}; "
                f"valid fields are {list(_FIELDS)}."
            )
        fields = self.fields
        if "mask" in overrides:
            fields.pop("pixel_scales")
            fields.pop("origin")
            mask = overrides["mask"]
            if "noise_map" in overrides and ("psf" in overrides or self.psf is None):
                if mask.sky_frame != "unknown" or not mask.rows_native:
                    fields["rows_native"] = mask.rows_native
            else:
                overrides["mask"] = _mask_in_data_frame_from(
                    mask=mask, data_frame=self.sky_frame
                )
        fields.update(overrides)
        with _AcceptingUnresolvedRows():
            setup = ObservationSetup(**fields)
        companions = {
            "noise map": overrides.get("noise_map"),
            "PSF": getattr(overrides.get("psf"), "kernel", None),
        }
        _check_companion_rows(companions, mask=setup.mask)
        _warn_companion_orientation(
            companions, mask=setup.mask, rows_native=setup.rows_native
        )

        if (
            "mask" in overrides
            and "noise_map" not in overrides
            and not _is_changed_by_flip("noise map", self.noise_map, mask=self.mask)
        ):
            # A noise map which was the same upside down in the old mask may not be in the new one.
            _check_companion_rows({"noise map": self.noise_map}, mask=setup.mask)
        return setup

    @property
    def grid(self) -> aa.Grid2D:
        """The masked lens-plane grid, over-sampled with ``over_sample_size_lp``."""
        return aa.Grid2D.from_mask(
            mask=self.mask, over_sample_size=self.over_sample_size_lp
        )

    def _array_2d_from(
        self,
        values,
        rows_native: Optional[bool] = None,
        sky_frame: Optional[str] = None,
    ) -> aa.Array2D:
        """
        Unmasked native values on the setup's pixel grid (masked entries zero).

        The result carries the row provenance of ``values`` when it is an
        ``aa.Array2D`` and ``rows_native`` is not given, otherwise ``rows_native``
        (default: the setup's grid, ``self.rows_native``).

        Its sky frame is ``sky_frame``, by default that of ``values`` when it is an
        ``aa.Array2D`` and the setup is in a known frame, otherwise ``self.sky_frame``.
        """
        from autoarray.structures.arrays.orientation import (
            SKY_FRAME_UNKNOWN,
            rows_native_from,
        )

        if sky_frame is None:
            sky_frame = (
                _util.sky_frame_in(values, frame=self.sky_frame)
                if isinstance(values, aa.Array2D)
                else self.sky_frame
            )

        if rows_native is None:
            rows_native = (
                rows_native_from(values)
                if isinstance(values, aa.Array2D)
                else self.rows_native
            )

        if isinstance(values, aa.Array2D):
            native = _util.native_values_from(values)
        else:
            native = self._native_from(values)
        if native.shape != self.mask.shape_native:
            raise ValueError(
                f"Array of native shape {native.shape} does not match the setup mask "
                f"shape {self.mask.shape_native}."
            )
        native = np.where(np.asarray(self.mask), 0.0, native)

        header = None
        if not rows_native:
            header = aa.Header(header_hdu_obj={})
        elif sky_frame != SKY_FRAME_UNKNOWN:
            header = aa.Header(sky_frame=sky_frame)

        return aa.Array2D.no_mask(
            values=native,
            pixel_scales=self.mask.pixel_scales,
            origin=self.mask.origin,
            header=header,
        )

    def _native_from(self, values) -> np.ndarray:
        """The native values of an ndarray which is native or slim on the setup's mask."""
        values = np.asarray(values, dtype="float64")
        if values.shape == self.mask.shape_native:
            return values
        return _util.native_values_from(aa.Array2D(values=values, mask=self.mask))

    def _check_data_frame(self, data):
        """
        Raise an ``OrientationException`` if the rows of ``data`` and of the setup may run in
        opposite directions: one is in a known sky frame and the other was never resolved.
        """
        from autoarray.structures.arrays.orientation import (
            check_mask_frame_for,
            sky_frame_from,
        )

        if not isinstance(data, aa.Array2D):
            return

        check_mask_frame_for(array=data, mask=self.mask)

        if not self.rows_native and sky_frame_from(data) != "unknown":
            raise aa.exc.OrientationException(
                f"The data is in sky frame {sky_frame_from(data)!r}, but the rows of the "
                f"setup were never resolved (rows_native=False). Load the data with the "
                f"same orientation as the observation the setup was taken from."
            )

    def dataset_from(self, data, noise_map=None) -> aa.Imaging:
        """
        An ``al.Imaging`` of ``data`` observed with this setup: masked with the setup
        mask and over-sampled with its over-sample sizes, following the aggregator's
        reload order (build unmasked, ``apply_mask`` once, ``apply_over_sampling``).

        Parameters
        ----------
        data
            An ``aa.Array2D`` (masked or native) or an ndarray (native or slim). An
            ``aa.Array2D`` loaded from a file must be in the sky frame of the setup if
            that is known (e.g. both loaded with ``orientation="north_up"``), because its
            rows may run the other way otherwise; it raises an ``OrientationException``.
        noise_map
            Defaults to the setup's observed noise map. If the setup is in a known sky frame,
            one whose rows were never resolved raises an ``OrientationException``, and one
            without an orientation (e.g. an ndarray) gives a warning. If the rows of the setup
            were never resolved, one in a known sky frame gives a warning.
        """
        if noise_map is not None and noise_map is not self.noise_map:
            if not isinstance(noise_map, aa.Array2D):
                noise_map = self._native_from(noise_map)
            _check_companion_rows({"noise map": noise_map}, mask=self.mask)
            _warn_companion_orientation(
                {"noise map": noise_map}, mask=self.mask, rows_native=self.rows_native
            )

        self._check_data_frame(data)
        noise_map = self.noise_map if noise_map is None else noise_map
        dataset = aa.Imaging(
            # The data (e.g. a twin simulated on the setup's grid) follows the grid's row order and sky frame.
            data=self._array_2d_from(
                data, rows_native=self.rows_native, sky_frame=self.sky_frame
            ),
            noise_map=self._array_2d_from(noise_map),
            psf=_copy(self.psf),
            check_noise_map=False,
            use_normalized_psf=False,
        )
        dataset = dataset.apply_mask(mask=self.mask)
        return dataset.apply_over_sampling(
            over_sample_size_lp=_copy(self.over_sample_size_lp),
            over_sample_size_pixelization=_copy(self.over_sample_size_pixelization),
        )
