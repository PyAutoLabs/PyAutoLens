"""
The dataset's sky frame feeds the lens fit identifier (north-up phase 2b, PyAutoGalaxy#851).

``AnalysisImaging`` inherits PyAutoGalaxy's ``AnalysisDataset.identifier_tag``: a fit to north-up-loaded imaging is
tagged ``"sky_frame=north_up"``; a fit to default-loaded data keeps the identifier it had on main. Its own
``dataset.fits`` writer records the frame per HDU (``PYFRAME``), so the aggregator's ``FitImaging`` rebuild is in
the recorded frame and refits to the same identifier.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autolens as al
from autofit import exc as af_exc
from autofit.aggregator.search_output import SearchOutput
from autoarray.structures.arrays.orientation import sky_frame_from

from autolens.aggregator.fit_imaging import _fit_imaging_from


@pytest.fixture(autouse=True)
def sky_frame_in_identifier(monkeypatch):
    """
    These tests cover the per-frame identifier, which is off by default (``SKY_FRAME_IN_IDENTIFIER``, human ruling
    2026-12-14) and kept for later: switch it on here. The default is tested in ``test_sky_frame_identifier_off.py``.
    """
    monkeypatch.setattr(
        "autogalaxy.analysis.analysis.dataset.SKY_FRAME_IN_IDENTIFIER", True
    )

PINNED_DEFAULT_IDENTIFIER = "379bbc458ed97d4a33ec47e5e92f4faa"
"""
The identifier of ``_fit`` on default-loaded data, computed on origin/main (PyAutoLens 16d9ac020, PyAutoGalaxy
bc42f2a8, PyAutoFit ef0e9b2c7) before the sky frame existed.
"""

SHAPE = (9, 11)
PIXEL_SCALE = 0.1


@pytest.fixture(name="files")
def make_files(tmp_path):
    """Data, noise-map and PSF as another tool writes them (no PYROWS card), in standard disk order."""
    path = tmp_path / "files"
    path.mkdir()
    fits.PrimaryHDU(1.0 + 0.01 * np.arange(99.0).reshape(SHAPE)).writeto(path / "data.fits")
    fits.PrimaryHDU(np.ones(SHAPE)).writeto(path / "noise_map.fits")
    psf = np.full((3, 3), 0.01)
    psf[1, 1] = 1.0
    fits.PrimaryHDU(psf).writeto(path / "psf.fits")
    return path


def _imaging(path, orientation="native"):
    dataset = al.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
    )
    return dataset.apply_mask(
        mask=al.Mask2D.circular(shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=0.3)
    )


def _model():
    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.Isothermal),
            source=af.Model(al.Galaxy, redshift=1.0, bulge=al.lp.Sersic),
        )
    )


def _fit(dataset, path_prefix, adapt_images=None, **paths_kwargs):
    search = al.m.MockSearch(name="sky_frame_pin")
    search.paths = af.DirectoryPaths(
        name="sky_frame_pin", path_prefix=str(path_prefix), **paths_kwargs
    )
    search.fit(
        model=_model(),
        analysis=al.AnalysisImaging(
            dataset=dataset, adapt_images=adapt_images, use_jax=False
        ),
    )
    return search


def _pyframes(search):
    with fits.open(Path(search.paths.image_path) / "dataset.fits") as hdu_list:
        return [hdu.header.get("PYFRAME") for hdu in hdu_list]


def test__default_loaded_fit__identifier_and_output_unchanged(files, tmp_path):
    dataset = _imaging(files)
    assert al.AnalysisImaging(dataset=dataset).identifier_tag() is None

    search = _fit(dataset, tmp_path)

    assert search.paths.identifier == PINNED_DEFAULT_IDENTIFIER
    assert not (Path(search.paths.output_path) / "files" / "analysis_tag.json").exists()
    assert _pyframes(search) == [None] * 6


def test__north_up_fit__distinct_identifier_records_tag_and_frame(files, tmp_path):
    dataset = _imaging(files, orientation="north_up")
    assert al.AnalysisImaging(dataset=dataset).identifier_tag() == "sky_frame=north_up"

    search = _fit(dataset, tmp_path)

    assert search.paths.identifier != PINNED_DEFAULT_IDENTIFIER
    record = Path(search.paths.output_path) / "files" / "analysis_tag.json"
    assert json.loads(record.read_text()) == {"analysis_tag": "sky_frame=north_up"}
    assert _pyframes(search) == ["NORTH_UP"] * 6


def test__resume_native_on_north_up_output__raises(files, tmp_path):
    _fit(_imaging(files, orientation="north_up"), tmp_path, is_identifier_in_paths=False)

    with pytest.raises(af_exc.AnalysisTagMismatch):
        _fit(_imaging(files), tmp_path, is_identifier_in_paths=False)


def test__aggregator_fit_imaging__restores_frame_and_refits_to_same_identifier(
    files, tmp_path
):
    search = _fit(_imaging(files, orientation="north_up"), tmp_path)

    output = SearchOutput(Path(search.paths.output_path))
    (fit,) = _fit_imaging_from(
        fit=output, instance=_model().instance_from_prior_medians()
    )

    assert fit.dataset.sky_frame == "north_up"
    assert fit.dataset.mask.sky_frame == "north_up"

    assert _fit(fit.dataset, tmp_path).paths.identifier == search.paths.identifier


def test__adapt_images_in_another_frame__raise_before_fit(files, tmp_path):
    native = _imaging(files)
    adapt_images = al.AdaptImages(
        galaxy_name_image_dict={"('galaxies', 'source')": native.data}
    )
    assert sky_frame_from(native.data) == "unknown"

    with pytest.raises(al.exc.AnalysisException, match="sky frame"):
        _fit(
            _imaging(files, orientation="north_up"),
            tmp_path,
            adapt_images=adapt_images,
        )


def test__aggregator_fit_imaging__dataset_not_in_the_recorded_frame__raises(
    files, tmp_path
):
    import shutil

    native = _fit(_imaging(files), tmp_path / "native")
    north_up = _fit(_imaging(files, orientation="north_up"), tmp_path / "north_up")

    shutil.copy(
        Path(native.paths.image_path) / "dataset.fits",
        Path(north_up.paths.image_path) / "dataset.fits",
    )

    with pytest.raises(al.exc.AnalysisException, match="recorded analysis tag"):
        _fit_imaging_from(
            fit=SearchOutput(Path(north_up.paths.output_path)),
            instance=_model().instance_from_prior_medians(),
        )


def test__aggregator_fit_imaging__stale_adapt_images_in_another_frame__raise(
    files, tmp_path
):
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    north_up = _fit(_imaging(files, orientation="north_up"), tmp_path)

    fits_adapt_images(
        adapt_images=al.AdaptImages(
            galaxy_name_image_dict={"('galaxies', 'source')": _imaging(files).data}
        ),
        output_path=north_up.paths.image_path,
    )

    with pytest.raises(al.exc.AnalysisException, match="sky frame"):
        _fit_imaging_from(
            fit=SearchOutput(Path(north_up.paths.output_path)),
            instance=_model().instance_from_prior_medians(),
        )
