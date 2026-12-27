"""
Typed row-order writers (PyAutoArray#742) in PyAutoLens: ``AnalysisImaging.save_attributes`` and the twins declare
the row order of every array they write, and the twins persist it, so an observation loaded with
``orientation="native"`` from another tool's file (no ``PYROWS`` card) is re-exported without the card. A
library-built observation keeps it.
"""

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autolens as al

from autoarray.structures.arrays.orientation import rows_native_from

ROWS_KEY = "PYROWS"


def _cards(file_path):
    with fits.open(file_path) as hdu_list:
        return [ROWS_KEY in hdu.header for hdu in hdu_list]


def _fit_paths_from(dataset, tracer, path):
    model = af.Collection(
        galaxies=af.Collection(lens=al.Galaxy(redshift=0.5), source=al.Galaxy(redshift=1.0))
    )
    paths = af.DirectoryPaths(name="fit", path_prefix=str(path))
    analysis = al.AnalysisImaging(dataset=dataset, use_jax=False)
    analysis.save_attributes(paths=paths)
    analysis.save_results(
        paths=paths,
        result=al.m.MockResult(max_log_likelihood_tracer=tracer, model=model),
    )
    return paths


@pytest.fixture(name="external_dataset")
def make_external_dataset(tmp_path, imaging_7x7, mask_2d_7x7):
    """The 7x7 imaging fixture, written as another tool writes it (no card) and loaded "native"."""
    path = tmp_path / "external"
    path.mkdir()

    for name, values in (
        ("data", imaging_7x7.data.native.array),
        ("noise_map", imaging_7x7.noise_map.native.array),
        ("psf", imaging_7x7.psf.kernel.native.array),
        ("mask", np.asarray(mask_2d_7x7).astype("float")),
    ):
        fits.PrimaryHDU(np.asarray(values, dtype=float)).writeto(path / f"{name}.fits")

    dataset = al.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=mask_2d_7x7.pixel_scales,
        orientation="native",
    )
    mask = al.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=mask_2d_7x7.pixel_scales, orientation="native")

    return dataset.apply_mask(mask=mask)


def test__external_observation__twins_and_dataset_fits_are_card_less(
    external_dataset, tracer_x2_plane_7x7, tmp_path
):
    paths = _fit_paths_from(external_dataset, tracer_x2_plane_7x7, tmp_path / "fits")

    assert _cards(paths.image_path / "dataset.fits") == [False] * 6

    reference = al.twins.ReferenceModel.from_fit_directory(
        paths.output_path, lens_id="external_7x7"
    )

    # The rebuilt setup keeps the provenance of each extension.
    setup = reference.setup
    assert setup.rows_native is False
    assert setup.mask.rows_native is False
    assert rows_native_from(setup.noise_map) is False
    assert rows_native_from(setup.psf.kernel) is False

    # It survives serialisation.
    reloaded_setup = al.from_dict(al.to_dict(setup))
    assert reloaded_setup.rows_native is False
    assert reloaded_setup.mask.rows_native is False
    assert rows_native_from(reloaded_setup.noise_map) is False
    assert rows_native_from(reloaded_setup.psf.kernel) is False

    reference.output_to(tmp_path / "reference")
    for name in ("mask", "noise_map", "psf"):
        assert _cards(tmp_path / "reference" / "setup" / f"{name}.fits") == [False]

    # A twin simulated on the external grid, and its re-export after a reload, carry no card.
    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    simulated.output_to(tmp_path / "twin")
    for name in ("data", "noise_map", "psf", "mask"):
        assert _cards(tmp_path / "twin" / f"{name}.fits") == [False]

    reloaded = al.twins.SimulatedTwin.from_directory(tmp_path / "twin")
    assert rows_native_from(reloaded.dataset.data) is False
    assert rows_native_from(reloaded.dataset.noise_map) is False

    reloaded.output_to(tmp_path / "twin_again")
    for name in ("data", "noise_map", "psf", "mask"):
        assert _cards(tmp_path / "twin_again" / f"{name}.fits") == [False]

    # The twin's files reload "north_up" exactly as the observation would: data and mask flip together.
    north_up = al.Array2D.from_fits(
        file_path=tmp_path / "twin" / "data.fits",
        pixel_scales=setup.pixel_scales,
        orientation="north_up",
    )
    north_up_mask = al.Mask2D.from_fits(
        file_path=tmp_path / "twin" / "mask.fits",
        pixel_scales=setup.pixel_scales,
        orientation="north_up",
    )
    assert np.asarray(north_up.native.array) == pytest.approx(
        np.asarray(simulated.dataset.data.native.array)[::-1]
    )
    assert (np.asarray(north_up_mask) == np.asarray(simulated.dataset.mask)[::-1]).all()


def test__library_observation__twins_and_dataset_fits_keep_the_card(
    masked_imaging_7x7, tracer_x2_plane_7x7, tmp_path
):
    paths = _fit_paths_from(masked_imaging_7x7, tracer_x2_plane_7x7, tmp_path / "fits")

    assert _cards(paths.image_path / "dataset.fits") == [True] * 6

    reference = al.twins.ReferenceModel.from_fit_directory(
        paths.output_path, lens_id="library_7x7"
    )
    assert reference.setup.rows_native is True

    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    simulated.output_to(tmp_path / "twin")
    for name in ("data", "noise_map", "psf", "mask"):
        assert _cards(tmp_path / "twin" / f"{name}.fits") == [True]


def _frames(file_path):
    with fits.open(file_path) as hdu_list:
        return [hdu.header.get("PYFRAME") for hdu in hdu_list]


@pytest.fixture(name="north_up_dataset")
def make_north_up_dataset(external_dataset, tmp_path):
    """The external observation, loaded in the frame north up."""
    path = tmp_path / "external"
    kwargs = dict(
        pixel_scales=external_dataset.mask.pixel_scales, orientation="north_up"
    )
    return al.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        **kwargs,
    ).apply_mask(mask=al.Mask2D.from_fits(file_path=path / "mask.fits", **kwargs))


def test__north_up_observation__twins_read_the_sky_frame_as_the_aggregator_does(
    north_up_dataset, tracer_x2_plane_7x7, tmp_path
):
    """A fit to data loaded ``"north_up"`` records its frame (``PYFRAME``), which both readers restore."""
    from types import SimpleNamespace

    from autogalaxy.aggregator.agg_util import mask_header_from
    from autoarray.structures.arrays.orientation import sky_frame_from
    from autolens.twins import _util

    paths = _fit_paths_from(north_up_dataset, tracer_x2_plane_7x7, tmp_path / "fits")

    with fits.open(paths.image_path / "dataset.fits") as hdu_list:
        aggregator_mask, _ = mask_header_from(
            fit=SimpleNamespace(value=lambda name: hdu_list)
        )
        twins_mask = _util.mask_from_hdu(hdu_list[0])

    assert aggregator_mask.sky_frame == "north_up"
    assert twins_mask.sky_frame == "north_up"

    rebuilt = al.twins.ObservationSetup.dataset_from_fit_directory(paths.output_path)

    for obj in (rebuilt.data, rebuilt.noise_map, rebuilt.psf.kernel, rebuilt.mask):
        assert sky_frame_from(obj) == "north_up"


@pytest.mark.parametrize("noise", ["observed", "poisson"])
def test__north_up_observation__twins_are_north_up(
    north_up_dataset, tracer_x2_plane_7x7, noise, tmp_path
):
    """The frame of the observation reaches a simulated twin, its files and what is reloaded from them."""
    from autoarray.structures.arrays.orientation import sky_frame_from

    def assert_north_up(dataset):
        assert dataset.sky_frame == "north_up"
        for obj in (dataset.data, dataset.noise_map, dataset.psf.kernel, dataset.mask):
            assert sky_frame_from(obj) == "north_up"

    paths = _fit_paths_from(north_up_dataset, tracer_x2_plane_7x7, tmp_path / "fits")
    reference = al.twins.ReferenceModel.from_fit_directory(
        paths.output_path, lens_id="north_up_7x7"
    )
    assert reference.setup.sky_frame == "north_up"
    assert al.from_dict(al.to_dict(reference.setup)).sky_frame == "north_up"

    twin = al.twins.Twin.baseline(reference)
    twin = twin.with_setup(
        twin.setup.with_(exposure_time=1000.0, background_sky_level=1.0)
    )
    assert sky_frame_from(twin.noise_free_image_2d()) == "north_up"

    simulated = twin.simulate(seed=1, noise=noise)
    assert_north_up(simulated.dataset)
    assert_north_up(al.from_dict(simulated.dict()).dataset)

    simulated.output_to(tmp_path / "twin")
    reference.output_to(tmp_path / "reference")
    for name in ("data", "noise_map", "psf", "mask"):
        assert _cards(tmp_path / "twin" / f"{name}.fits") == [True]
        assert _frames(tmp_path / "twin" / f"{name}.fits") == ["NORTH_UP"]
    for name in ("noise_map", "psf", "mask"):
        assert _frames(tmp_path / "reference" / "setup" / f"{name}.fits") == ["NORTH_UP"]

    reloaded = al.twins.SimulatedTwin.from_directory(tmp_path / "twin")
    assert_north_up(reloaded.dataset)
    assert np.array_equal(reloaded.dataset.data.array, simulated.dataset.data.array)

    reloaded_reference = al.twins.ReferenceModel.from_directory(tmp_path / "reference")
    assert reloaded_reference.setup.sky_frame == "north_up"


@pytest.mark.parametrize("name", ["external_dataset", "masked_imaging_7x7"])
def test__observation_of_unknown_frame__twins_stay_unknown(
    name, request, tracer_x2_plane_7x7, tmp_path
):
    dataset = request.getfixturevalue(name)
    paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")
    reference = al.twins.ReferenceModel.from_fit_directory(
        paths.output_path, lens_id="unknown_7x7"
    )
    assert reference.setup.mask.sky_frame == "unknown"
    assert "sky_frame" not in al.to_dict(reference.setup.mask)["arguments"]

    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    assert simulated.dataset.sky_frame == "unknown"

    simulated.output_to(tmp_path / "twin")
    for name in ("data", "noise_map", "psf", "mask"):
        assert _frames(tmp_path / "twin" / f"{name}.fits") == [None]
    assert (
        al.twins.SimulatedTwin.from_directory(tmp_path / "twin").dataset.sky_frame
        == "unknown"
    )


def test__setup_json_without_rows_native_reloads_native():
    # A setup saved before the field existed reloads as native (stamped), the safe direction.
    mask = al.Mask2D.circular(shape_native=(7, 7), pixel_scales=0.1, radius=0.3)
    setup = al.twins.ObservationSetup(
        mask=mask,
        psf=None,
        noise_map=al.Array2D.full(fill_value=1.0, shape_native=(7, 7), pixel_scales=0.1).apply_mask(mask=mask),
    )
    setup_dict = al.to_dict(setup)
    setup_dict["arguments"].pop("rows_native")

    assert al.from_dict(setup_dict).rows_native is True
