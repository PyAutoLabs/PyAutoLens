"""
Typed row-order writers (PyAutoArray#742) in PyAutoLens: ``AnalysisImaging.save_attributes`` and the twins declare
the row order of every array they write, and the twins persist it, so an observation loaded with
``orientation="native"`` from another tool's file (no ``PYROWS`` card) is re-exported without the card. A
library-built observation keeps it.
"""

import warnings

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autoarray as aa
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


def _setup_from(dataset):
    return al.twins.ObservationSetup.from_dataset(dataset)


def test__dataset_from__data_and_setup_whose_rows_may_be_mirrored__raises(
    external_dataset, north_up_dataset
):
    # The same file: loaded "native" its rows are as stored, and loaded "north_up" they are reversed.
    assert np.array_equal(
        external_dataset.noise_map.native.array[::-1],
        north_up_dataset.noise_map.native.array,
    )

    with pytest.raises(al.exc.OrientationException):
        _setup_from(north_up_dataset).dataset_from(data=external_dataset.data)

    with pytest.raises(al.exc.OrientationException):
        _setup_from(external_dataset).dataset_from(data=north_up_dataset.data)

    for dataset in (external_dataset, north_up_dataset):
        rebuilt = _setup_from(dataset).dataset_from(data=dataset.data)
        assert rebuilt.sky_frame == dataset.sky_frame
        assert rows_native_from(rebuilt.data) is rows_native_from(dataset.data)
        assert np.array_equal(rebuilt.data.array, dataset.data.array)


def test__with_mask__frame_must_be_that_of_the_setup(
    external_dataset, north_up_dataset, masked_imaging_7x7
):
    external, north_up, library = [
        _setup_from(dataset)
        for dataset in (external_dataset, north_up_dataset, masked_imaging_7x7)
    ]

    # A north-up mask does not make an observation of unknown frame north-up.
    for setup in (external, library):
        with pytest.raises(al.exc.OrientationException):
            setup.with_(mask=north_up.mask)
        with pytest.raises(al.exc.OrientationException):
            setup.with_(mask=north_up.mask, noise_map=north_up.noise_map)

    # The rows of a mask that were never resolved may run the other way.
    with pytest.raises(al.exc.OrientationException):
        north_up.with_(mask=external.mask)

    # A mask built by the library follows the setup.
    assert north_up.with_(mask=library.mask).sky_frame == "north_up"
    assert library.mask.sky_frame == "unknown"
    assert external.with_(mask=library.mask).rows_native is False

    # Replaced with the noise map and PSF, it is the setup of another observation.
    for setup, other in ((external, north_up), (library, north_up), (north_up, external)):
        replaced = setup.with_(mask=other.mask, noise_map=other.noise_map, psf=other.psf)
        assert replaced.sky_frame == other.sky_frame
        assert replaced.rows_native is other.rows_native
        dataset = replaced.dataset_from(data=np.ones(other.mask.shape_native))
        assert dataset.sky_frame == other.sky_frame
        assert rows_native_from(dataset.data) is other.rows_native

    with pytest.raises(al.exc.OrientationException):
        north_up.with_(rows_native=False)


def test__twin_saved_before_setups_kept_the_frame__reloads_without_overrides(
    north_up_dataset, tracer_x2_plane_7x7, tmp_path
):
    import json

    paths = _fit_paths_from(north_up_dataset, tracer_x2_plane_7x7, tmp_path / "fits")
    reference = al.twins.ReferenceModel.from_fit_directory(
        paths.output_path, lens_id="north_up_7x7"
    )
    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    simulated.output_to(tmp_path / "twin")

    # As it was saved: the masks have no frame, and nor do the FITS files.
    def without_frames(value):
        if isinstance(value, dict):
            if value.get("class_path", "").endswith("Mask2D"):
                value["arguments"].pop("sky_frame", None)
            return {key: without_frames(item) for key, item in value.items()}
        return value

    setup_path = tmp_path / "twin" / "setup.json"
    setup_dict = without_frames(json.loads(setup_path.read_text()))
    setup_path.write_text(json.dumps(setup_dict))
    for name in ("data", "noise_map", "psf", "mask"):
        with fits.open(tmp_path / "twin" / f"{name}.fits", mode="update") as hdu_list:
            del hdu_list[0].header["PYFRAME"]

    reloaded = al.twins.SimulatedTwin.from_directory(tmp_path / "twin")
    assert reloaded.dataset.sky_frame == "unknown"
    assert reloaded.twin.reference.setup.sky_frame == "north_up"
    assert np.array_equal(reloaded.dataset.data.array, simulated.dataset.data.array)

    assert reloaded.twin.setup_overrides() == {}
    reloaded.output_to(tmp_path / "again")
    assert json.loads((tmp_path / "again" / "twin.json").read_text())["setup_overrides"] == {}
    assert not (tmp_path / "again" / "reference_setup.json").exists()
    for name in ("data", "noise_map", "psf", "mask"):
        assert _frames(tmp_path / "again" / f"{name}.fits") == [None]

    # A real override is reported.
    twin = reloaded.twin.with_setup(reloaded.twin.setup.with_(exposure_time=10.0))
    assert twin.setup_overrides() == {"exposure_time": 10.0}


@pytest.fixture(name="companions")
def make_companions(north_up_dataset, tmp_path):
    """
    A noise map and PSF which are not the same upside down, by how they say they are oriented.
    """
    mask = north_up_dataset.mask
    rng = np.random.default_rng(1)
    noise_map = rng.uniform(1.0, 2.0, mask.shape_native)
    kernel = rng.uniform(1.0, 2.0, (3, 3))
    kernel /= np.sum(kernel)

    kwargs = dict(pixel_scales=mask.pixel_scales)

    # As another tool writes them, with the first row at the south.
    fits.PrimaryHDU(noise_map[::-1]).writeto(tmp_path / "noise_map.fits")
    fits.PrimaryHDU(kernel[::-1]).writeto(tmp_path / "psf.fits")

    def loaded(orientation):
        return {
            "noise_map": al.Array2D.from_fits(
                file_path=tmp_path / "noise_map.fits", orientation=orientation, **kwargs
            ),
            "psf": al.Convolver(
                kernel=al.Array2D.from_fits(
                    file_path=tmp_path / "psf.fits", orientation=orientation, **kwargs
                )
            ),
        }

    return {
        "native": loaded("native"),
        "north_up": loaded("north_up"),
        "plain": {
            "noise_map": al.Array2D.no_mask(noise_map, **kwargs),
            "psf": al.Convolver(kernel=al.Array2D.no_mask(kernel, **kwargs)),
        },
    }


def _values_from(setup, name):
    return setup.psf.kernel.native.array if name == "psf" else setup.noise_map.native.array


@pytest.mark.parametrize("name", ["noise_map", "psf"])
def test__north_up_setup__noise_map_or_psf_with_unresolved_rows__raises(
    north_up_dataset, external_dataset, companions, name, recwarn
):
    setup = _setup_from(north_up_dataset)
    new = {name: companions["native"][name]}

    calls = [lambda: setup.with_(**new)]
    calls.append(lambda: al.twins.ObservationSetup(**{**setup.fields, **new}))
    if name == "noise_map":
        calls.append(lambda: setup.dataset_from(data=north_up_dataset.data, **new))

    for call in calls:
        with pytest.raises(al.exc.OrientationException, match="may be upside down"):
            call()

    # `Imaging` accepts them, so a dataset can hold one.
    arrays = {"noise_map": north_up_dataset.noise_map, "psf": north_up_dataset.psf, **new}
    dataset = al.Imaging(
        data=north_up_dataset.data.native,
        noise_map=arrays["noise_map"].native,
        psf=arrays["psf"],
        check_noise_map=False,
    ).apply_mask(north_up_dataset.mask)
    with pytest.raises(al.exc.OrientationException, match="may be upside down"):
        _setup_from(dataset)

    assert not [w for w in recwarn if "oriented" in str(w.message)]

    # An observation whose own rows were never resolved has them the same way.
    replaced = _setup_from(external_dataset).with_(**new)
    assert replaced.sky_frame == "unknown"


@pytest.mark.parametrize("name", ["noise_map", "psf"])
def test__north_up_setup__noise_map_or_psf_resolved__no_warning(
    north_up_dataset, companions, name, recwarn
):
    setup = _setup_from(north_up_dataset)
    new = companions["north_up"][name]

    replaced = setup.with_(**{name: new})
    assert replaced.sky_frame == "north_up"

    expected = companions["plain"][name]
    expected = expected.kernel if name == "psf" else expected
    assert _values_from(replaced, name) == pytest.approx(expected.native.array)

    if name == "noise_map":
        dataset = setup.dataset_from(data=north_up_dataset.data, noise_map=new)
        inside = ~np.asarray(setup.mask)
        assert dataset.noise_map.array == pytest.approx(expected.native.array[inside])

    assert not [w for w in recwarn if "oriented" in str(w.message)]


def _orientation_warnings_from(call):
    import warnings

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = call()

    record = [w for w in record if "oriented" in str(w.message)]
    # The warning is shown at the line of the caller.
    assert all(w.filename == __file__ for w in record)
    return [str(w.message) for w in record], result


def test__north_up_setup__arrays_without_an_orientation__accepted_with_one_warning(
    north_up_dataset, masked_imaging_7x7, companions, tracer_x2_plane_7x7
):
    setup = _setup_from(north_up_dataset)
    plain = companions["plain"]
    data = north_up_dataset.data

    # One warning for a call, which names what it is about.
    messages, replaced = _orientation_warnings_from(lambda: setup.with_(**plain))
    assert len(messages) == 1
    assert "noise map and PSF do not say" in messages[0]
    for name in ("noise_map", "psf"):
        expected = plain["psf"].kernel if name == "psf" else plain["noise_map"]
        assert np.array_equal(_values_from(replaced, name), expected.native.array)

    (message,), _ = _orientation_warnings_from(lambda: setup.with_(psf=plain["psf"]))
    assert "the PSF does not say" in message
    messages, _ = _orientation_warnings_from(
        lambda: al.twins.ObservationSetup(**{**setup.fields, **plain})
    )
    assert len(messages) == 1

    native = plain["noise_map"].native.array
    for noise_map in (plain["noise_map"], native, native[~np.asarray(setup.mask)]):
        (message,), dataset = _orientation_warnings_from(
            lambda: setup.dataset_from(data=data, noise_map=noise_map)
        )
        assert "the noise map does not say" in message
        assert np.array_equal(dataset.noise_map.native.array, np.where(setup.mask, 0.0, native))

    # The arrays of a dataset are passed with it.
    dataset = al.Imaging(
        data=data.native,
        noise_map=north_up_dataset.noise_map.native,
        psf=plain["psf"],
        check_noise_map=False,
    ).apply_mask(north_up_dataset.mask)
    (message,), _ = _orientation_warnings_from(
        lambda: al.twins.ObservationSetup.from_dataset(dataset)
    )
    assert "the PSF does not say" in message

    # None once they are part of the setup.
    on_mask = plain["noise_map"].apply_mask(masked_imaging_7x7.mask)
    messages, replaced = _orientation_warnings_from(
        lambda: setup.with_(noise_map=on_mask, psf=plain["psf"])
    )
    assert len(messages) == 1

    def use_of_the_setup():
        simulated = al.twins.Twin.baseline(
            al.twins.ReferenceModel(tracer=tracer_x2_plane_7x7, setup=replaced, provenance={})
        )
        simulated = simulated.with_setup(
            simulated.setup.with_(exposure_time=1000.0, background_sky_level=1.0)
        )
        simulated.simulate(seed=1, noise="poisson")
        al.from_dict(simulated.simulate(seed=1).dict())
        al.from_dict(al.to_dict(replaced)).dataset_from(data=data)

    assert _orientation_warnings_from(use_of_the_setup)[0] == []

    # None if they are the same upside down, whatever is masked.
    kwargs = dict(shape_native=(3, 3), pixel_scales=setup.pixel_scales)
    symmetric = {
        "noise_map": al.Array2D.no_mask(np.full((7, 7), 2.0), pixel_scales=setup.pixel_scales),
        "psf": al.Convolver.from_gaussian(sigma=1.0, normalize=True, **kwargs),
    }
    assert _orientation_warnings_from(lambda: setup.with_(**symmetric))[0] == []

    # None if the frame of the setup is not known.
    assert _setup_from(masked_imaging_7x7).sky_frame == "unknown"
    assert (
        _orientation_warnings_from(lambda: _setup_from(masked_imaging_7x7).with_(**plain))[0]
        == []
    )


def test__setup_of_unresolved_rows__noise_map_or_psf_of_known_orientation__accepted_with_one_warning(
    external_dataset, companions, tracer_x2_plane_7x7
):
    setup = _setup_from(external_dataset)
    assert setup.rows_native is False
    new = companions["north_up"]
    data = external_dataset.data

    messages, replaced = _orientation_warnings_from(lambda: setup.with_(**new))
    (message,) = messages
    assert "rows of the setup were never resolved" in message
    assert "noise map and PSF are in a known sky frame, so they may be upside down" in message
    for name in ("noise_map", "psf"):
        expected = new["psf"].kernel if name == "psf" else new["noise_map"]
        assert np.array_equal(_values_from(replaced, name), expected.native.array)

    for call in (
        lambda: setup.with_(noise_map=new["noise_map"]),
        lambda: setup.dataset_from(data=data, noise_map=new["noise_map"]),
        lambda: al.twins.ObservationSetup(
            **{**setup.fields, "noise_map": new["noise_map"]}
        ),
    ):
        (message,), _ = _orientation_warnings_from(call)
        assert "the noise map is in a known sky frame, so it may be upside down" in message

    # The mask alone can have such rows, if the setup is made from its parts.
    mask = np.asarray(setup.mask).copy()
    mask[2, 2] = True
    mask = al.Mask2D(mask=mask, pixel_scales=setup.pixel_scales)
    parts = dict(mask=mask, psf=None, noise_map=new["noise_map"])
    assert _orientation_warnings_from(lambda: al.twins.ObservationSetup(**parts))[0] == []
    mask.rows_native = False
    assert len(_orientation_warnings_from(lambda: al.twins.ObservationSetup(**parts))[0]) == 1

    # None once the noise map is part of the setup. (`Imaging` refuses the PSF, whose rows were reversed on load.)
    on_mask = new["noise_map"].apply_mask(external_dataset.mask)
    messages, replaced = _orientation_warnings_from(lambda: setup.with_(noise_map=on_mask))
    assert len(messages) == 1

    def use_of_the_setup():
        simulated = al.twins.Twin.baseline(
            al.twins.ReferenceModel(tracer=tracer_x2_plane_7x7, setup=replaced, provenance={})
        )
        al.from_dict(simulated.simulate(seed=1).dict())
        al.from_dict(al.to_dict(replaced)).dataset_from(data=data)

    assert _orientation_warnings_from(use_of_the_setup)[0] == []

    # None for plain arrays, for arrays as unresolved as the setup, and for those which are the same upside down.
    symmetric = {
        "noise_map": al.Array2D(
            values=np.full((7, 7), 2.0),
            mask=new["noise_map"].mask,
            header=aa.Header(sky_frame="north_up"),
        ),
        "psf": al.Convolver(
            kernel=al.Array2D.no_mask(
                np.ones((3, 3)) / 9.0,
                pixel_scales=setup.pixel_scales,
                header=aa.Header(sky_frame="north_up"),
            )
        ),
    }
    for arrays in (companions["plain"], companions["native"], symmetric):
        assert _orientation_warnings_from(lambda: setup.with_(**arrays))[0] == []


def test__north_up_fit_with_a_psf_without_an_orientation__read_without_a_warning(
    north_up_dataset, companions, tracer_x2_plane_7x7, tmp_path
):
    """
    The files of a fit say how the rows of its PSF run, but not in which sky frame it is. It is
    that of the fit, so the user cannot have paired it wrongly with the setup.
    """
    dataset = al.Imaging(
        data=north_up_dataset.data.native,
        noise_map=north_up_dataset.noise_map.native,
        psf=companions["plain"]["psf"],
        check_noise_map=False,
    ).apply_mask(north_up_dataset.mask)
    paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")

    def read_and_simulate():
        reference = al.twins.ReferenceModel.from_fit_directory(
            paths.output_path, lens_id="north_up_7x7"
        )
        assert reference.setup.sky_frame == "north_up"
        reference.output_to(tmp_path / "reference")
        al.twins.ReferenceModel.from_directory(tmp_path / "reference")
        al.twins.Twin.baseline(reference).simulate(seed=1).output_to(tmp_path / "twin")
        al.twins.SimulatedTwin.from_directory(tmp_path / "twin")

    assert _orientation_warnings_from(read_and_simulate)[0] == []


def _dataset_with_native_companions_from(dataset, directory, noise_map, kernel):
    """
    `dataset` with a noise map and PSF loaded with `orientation="native"` from files of another tool.
    """
    directory.mkdir()
    fits.PrimaryHDU(noise_map).writeto(directory / "noise_map.fits")
    fits.PrimaryHDU(kernel).writeto(directory / "psf.fits")
    kwargs = dict(orientation="native", pixel_scales=dataset.pixel_scales)

    return al.Imaging(
        data=dataset.data.native,
        noise_map=al.Array2D.from_fits(file_path=directory / "noise_map.fits", **kwargs),
        psf=al.Convolver(
            kernel=al.Array2D.from_fits(file_path=directory / "psf.fits", **kwargs)
        ),
        check_noise_map=False,
    ).apply_mask(dataset.mask)


def test__north_up_observation__unresolved_rows_which_are_the_same_upside_down__accepted(
    north_up_dataset, tracer_x2_plane_7x7, tmp_path
):
    """
    A round PSF without a WCS can only be loaded with an explicit orientation, and none of them can be wrong.
    """
    y, x = np.mgrid[-1:2, -1:2]
    kernel = np.exp(-(x**2 + y**2) / 3.0)
    kernel /= np.sum(kernel)
    # Computed or normalized numerically, it differs in the last digits.
    kernel[0] *= 1.0 + 1.0e-12

    dataset = _dataset_with_native_companions_from(
        north_up_dataset, tmp_path / "files", noise_map=np.full((7, 7), 2.0), kernel=kernel
    )

    def use_of_the_dataset():
        setup = _setup_from(dataset)
        assert setup.sky_frame == "north_up"
        assert setup.with_(psf=dataset.psf).psf.kernel.native.array == pytest.approx(kernel)
        setup.dataset_from(data=dataset.data, noise_map=dataset.noise_map)
        al.from_dict(al.to_dict(setup))

        paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")
        reference = al.twins.ReferenceModel.from_fit_directory(
            paths.output_path, lens_id="round_psf"
        )
        reference.output_to(tmp_path / "reference")
        al.twins.ReferenceModel.from_directory(tmp_path / "reference")
        al.twins.Twin.baseline(reference).simulate(seed=1).output_to(tmp_path / "twin")
        al.twins.SimulatedTwin.from_directory(tmp_path / "twin")

    assert _orientation_warnings_from(use_of_the_dataset)[0] == []


def test__north_up_fit_with_unresolved_companions__opened_as_the_message_says(
    north_up_dataset, companions, tracer_x2_plane_7x7, tmp_path
):
    plain = companions["plain"]
    dataset = _dataset_with_native_companions_from(
        north_up_dataset,
        tmp_path / "files",
        noise_map=plain["noise_map"].native.array,
        kernel=plain["psf"].kernel.native.array,
    )
    paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")

    with pytest.raises(al.exc.OrientationException, match="dataset_from_fit_directory"):
        al.twins.ReferenceModel.from_fit_directory(paths.output_path, lens_id="lens")

    dataset = al.twins.ObservationSetup.dataset_from_fit_directory(paths.output_path)
    noise_map, psf = dataset.noise_map, dataset.psf
    pixel_scales = dataset.pixel_scales

    messages, setup = _orientation_warnings_from(
        lambda: al.twins.ObservationSetup(
            mask=dataset.mask,
            noise_map=al.Array2D(values=noise_map.native.array, mask=dataset.mask),
            psf=al.Convolver(
                kernel=al.Array2D.no_mask(
                    values=psf.kernel.native.array, pixel_scales=pixel_scales
                )
            ),
            over_sample_size_lp=dataset.grids.lp.over_sample_size,
            over_sample_size_pixelization=dataset.grids.pixelization.over_sample_size,
        )
    )
    assert len(messages) == 1

    reference = al.twins.ReferenceModel(
        tracer=tracer_x2_plane_7x7, setup=setup, provenance={"lens_id": "lens"}
    )
    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    simulated.output_to(tmp_path / "twin")
    reloaded = al.twins.SimulatedTwin.from_directory(tmp_path / "twin")

    assert np.array_equal(reloaded.dataset.data.array, simulated.dataset.data.array)
    assert np.array_equal(reloaded.dataset.noise_map.array, dataset.noise_map.array)
    assert np.array_equal(
        reloaded.dataset.psf.kernel.native.array, dataset.psf.kernel.native.array
    )


def _saved_file_warnings_from(call):
    messages = []
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = call()
    for warning in record:
        if "orient" in str(warning.message):
            # Shown at the line of the caller.
            assert warning.filename == __file__
            messages.append(str(warning.message))
    return messages, result


@pytest.mark.parametrize("fit_exists", [True, False])
def test__saved_with_unresolved_companions__opened_with_one_warning(
    north_up_dataset, companions, tracer_x2_plane_7x7, tmp_path, monkeypatch, fit_exists
):
    """
    A setup, reference or twin which was saved before a noise map or PSF with unresolved rows was refused can be
    opened and used. New setups with the same arrays are refused.
    """
    import shutil

    from autolens.twins import setup as setup_module

    plain = companions["plain"]
    dataset = _dataset_with_native_companions_from(
        north_up_dataset,
        tmp_path / "files",
        noise_map=plain["noise_map"].native.array,
        kernel=plain["psf"].kernel.native.array,
    )
    paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")

    # As an earlier version saved them.
    with monkeypatch.context() as earlier:
        earlier.setattr(setup_module, "_check_companion_rows", lambda *args, **kwargs: None)
        reference = al.twins.ReferenceModel.from_fit_directory(paths.output_path, lens_id="lens")
        simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
        reference.output_to(tmp_path / "reference")
        simulated.output_to(tmp_path / "twin")
        al.output_to_json(reference.setup, tmp_path / "setup.json")
        twin_dict = simulated.dict()

    if not fit_exists:
        shutil.rmtree(paths.output_path)

    def assert_opened(call):
        messages, result = _saved_file_warnings_from(call)
        assert len(messages) == 1
        assert "its noise map and PSF were loaded with orientation='native'" in messages[0]
        return result

    setup = assert_opened(lambda: al.from_json(tmp_path / "setup.json"))
    assert_opened(lambda: al.twins.ReferenceModel.from_directory(tmp_path / "reference"))
    reloaded = assert_opened(lambda: al.twins.SimulatedTwin.from_directory(tmp_path / "twin"))

    assert np.array_equal(reloaded.dataset.data.array, simulated.dataset.data.array)
    assert np.array_equal(reloaded.dataset.noise_map.array, simulated.dataset.noise_map.array)
    for name in ("noise_map", "psf"):
        assert np.array_equal(
            _values_from(reloaded.twin.setup, name), _values_from(simulated.twin.setup, name)
        )
    assert reloaded.twin.setup_overrides() == {}

    messages, from_dict = _saved_file_warnings_from(lambda: al.from_dict(twin_dict))
    assert len(messages) >= 1
    assert np.array_equal(from_dict.dataset.data.array, simulated.dataset.data.array)

    # What was opened can be used, without another warning.
    def use():
        twin = reloaded.twin.with_setup(
            reloaded.twin.setup.with_(exposure_time=1000.0, background_sky_level=1.0)
        )
        twin.simulate(seed=1, noise="poisson")
        return twin.simulate(seed=1)

    messages, again = _saved_file_warnings_from(use)
    assert messages == []
    assert np.array_equal(again.dataset.data.array, simulated.dataset.data.array)

    # New ones are refused as before, also after the files were read.
    for call in (
        lambda: al.twins.ObservationSetup.from_dataset(dataset),
        lambda: al.twins.ObservationSetup(**setup.fields),
        lambda: _setup_from(north_up_dataset).with_(psf=dataset.psf),
        lambda: setup.with_(psf=dataset.psf),
        lambda: setup.dataset_from(data=north_up_dataset.data, noise_map=dataset.noise_map),
    ):
        with pytest.raises(al.exc.OrientationException, match="may be upside down"):
            call()


def test__with_mask__noise_map_not_the_same_upside_down_in_the_new_mask__raises(
    north_up_dataset, tmp_path
):
    # Only the middle row is the same upside down.
    values = np.arange(1.0, 50.0).reshape(7, 7)
    values[3] = 2.0
    fits.PrimaryHDU(values).writeto(tmp_path / "noise_map.fits")

    setup = _setup_from(north_up_dataset)
    kwargs = dict(pixel_scales=setup.pixel_scales)
    noise_map = al.Array2D.from_fits(
        file_path=tmp_path / "noise_map.fits", orientation="native", **kwargs
    )

    def mask_from(rows):
        mask = np.full((7, 7), True)
        mask[rows, 2:5] = False
        return al.Mask2D(mask=mask, sky_frame="north_up", **kwargs)

    setup = al.twins.ObservationSetup(
        mask=mask_from(slice(3, 4)), noise_map=noise_map, psf=setup.psf
    )
    assert setup.with_(mask=mask_from(slice(3, 4))).sky_frame == "north_up"

    with pytest.raises(al.exc.OrientationException, match="may be upside down"):
        setup.with_(mask=mask_from(slice(2, 5)))


@pytest.mark.parametrize("scaled", [1.0e8, np.inf])
def test__north_up_setup__noise_map_with_a_scaled_pixel__other_pixels_are_compared(
    north_up_dataset, companions, tracer_x2_plane_7x7, scaled, tmp_path
):
    """
    `apply_noise_scaling` gives pixels a noise of 1e8, and other tools use inf. Neither may hide that the noise in the
    other pixels is upside down.
    """
    noise_map = np.array(companions["plain"]["noise_map"].native.array)
    noise_map[3, 3] = scaled
    kernel = np.full((3, 3), 1.0 / 9.0)

    setup = _setup_from(north_up_dataset)
    assert not setup.mask[3, 3]
    data = north_up_dataset.data

    dataset = _dataset_with_native_companions_from(
        north_up_dataset, tmp_path / "files", noise_map=noise_map, kernel=kernel
    )
    paths = _fit_paths_from(dataset, tracer_x2_plane_7x7, tmp_path / "fits")
    unresolved = dataset.noise_map

    for call in (
        lambda: _setup_from(dataset),
        lambda: setup.with_(noise_map=unresolved),
        lambda: al.twins.ObservationSetup(**{**setup.fields, "noise_map": unresolved}),
        lambda: setup.dataset_from(data=data, noise_map=unresolved),
        lambda: al.twins.ReferenceModel.from_fit_directory(paths.output_path, lens_id="lens"),
    ):
        with pytest.raises(al.exc.OrientationException, match="noise map was loaded"):
            call()

    for call in (
        lambda: setup.with_(noise_map=al.Array2D.no_mask(noise_map, pixel_scales=0.1)),
        lambda: setup.dataset_from(data=data, noise_map=noise_map),
    ):
        (message,), _ = _orientation_warnings_from(call)
        assert "the noise map does not say" in message

    # The same upside down, with the scaled pixel.
    symmetric = np.maximum(noise_map, noise_map[::-1])
    dataset = _dataset_with_native_companions_from(
        north_up_dataset, tmp_path / "symmetric", noise_map=symmetric, kernel=kernel
    )

    def use_of_the_dataset():
        _setup_from(dataset)
        setup.dataset_from(data=data, noise_map=dataset.noise_map)
        return setup.dataset_from(data=data, noise_map=symmetric)

    messages, used = _orientation_warnings_from(use_of_the_dataset)
    assert messages == []
    assert used.noise_map.native[3, 3] == scaled


@pytest.mark.parametrize("module_name", [None, 3, "missing"])
def test__north_up_setup__warning__caller_without_a_module_name(
    north_up_dataset, companions, module_name
):
    """The inspection of the caller is only for the warning, so it cannot stop a call."""
    code = "replaced = setup.with_(noise_map=noise_map)"
    names = {
        "setup": _setup_from(north_up_dataset),
        "noise_map": companions["plain"]["noise_map"],
        "__name__": module_name,
    }
    if module_name == "missing":
        del names["__name__"]

    messages, _ = _orientation_warnings_from(
        lambda: exec(compile(code, __file__, "exec"), names)
    )

    # Python itself shows no warning at a line of a module whose name is None.
    assert len(messages) == (0 if module_name is None else 1)
    assert names["replaced"].sky_frame == "north_up"


def test__north_up_setup__warning__call_without_a_caller(
    north_up_dataset, companions, monkeypatch
):
    """A thread which runs the method itself has no line which called it."""
    import sys
    import _thread
    import time
    import warnings

    setup = _setup_from(north_up_dataset)
    errors = []
    monkeypatch.setattr(sys, "unraisablehook", lambda args: errors.append(args.exc_value))

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _thread.start_new_thread(
            setup.with_, (), {"noise_map": companions["plain"]["noise_map"]}
        )
        end = time.monotonic() + 30.0
        while not record and not errors and time.monotonic() < end:
            time.sleep(0.01)

    assert errors == []
    assert "the noise map does not say" in str(record[0].message)
