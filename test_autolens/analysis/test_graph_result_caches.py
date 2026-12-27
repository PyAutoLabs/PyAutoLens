"""
The adapt images and multiple image positions each dataset of a multi-dataset (`FactorGraphModel`) fit passes to the
next search are cached per dataset. Every dataset's result has the same `paths`, and both caches were one file in the
fit's `files/`, so every dataset received the values of whichever was computed first.

Each case runs a real graph fit with real output, then compares every dataset's cached values with values computed
from the same result without paths (never cached).

The identifier of the output folder does not include the data, so a folder may hold the caches of other data, e.g. the
same exposures in another order. A cache file therefore stores a digest of what its values depend on.
"""
import json
import pickle
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from autonerves import conf

import autofit as af
import autoarray as aa
import autolens as al

SOURCE = "('galaxies', 'source')"

POSITIONS_FILE = "multiple_image_positions_v2.json"
IMAGES_FILE = "galaxy_images_snr.fits"


@pytest.fixture(autouse=True)
def no_figures(monkeypatch):
    """The fits write all their files but draw no figures, which is most of their run time."""
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")


def _tracer(source_centre, intensity):
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.Isothermal(centre=(0.05, 0.0), einstein_radius=1.0, ell_comps=(0.1, 0.0)),
            ),
            al.Galaxy(
                redshift=1.0,
                bulge=al.lp.Gaussian(centre=source_centre, intensity=intensity, sigma=0.3),
            ),
        ]
    )


def _imaging(
    pixel_scale=0.2, radius=1.9, intensity=1.0, noise=0.05, offset=(0.0, 0.0), angle=0.0, seed=1, centre=(0.05, 0.1)
):
    """
    A lensed source seen by one exposure: its own pixel scale, mask, flux, noise and dither (offset and rotation).
    """
    mask = al.Mask2D.circular(shape_native=(21, 21), pixel_scales=pixel_scale, radius=radius)
    dataset_model = al.DatasetModel(grid_offset=offset, grid_rotation_angle=angle)
    grid = dataset_model.transformed_grid_from(al.Grid2D.from_mask(mask))

    image = np.asarray(_tracer(centre, intensity).image_2d_from(grid=grid).array)
    image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)

    dataset = al.Imaging(
        data=al.Array2D(values=image, mask=mask),
        noise_map=al.Array2D(values=np.full(image.shape, noise), mask=mask),
        psf=al.Convolver.from_gaussian(shape_native=(3, 3), pixel_scales=pixel_scale, sigma=0.5 * pixel_scale),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    )
    return dataset, dict(offset=offset, angle=angle, intensity=intensity, centre=centre)


def _interferometer(intensity=1.0, noise=0.5, centre=(0.05, 0.1)):
    real_space_mask = al.Mask2D.circular(shape_native=(21, 21), pixel_scales=0.2, radius=1.9)
    uv_wavelengths = np.random.default_rng(3).normal(0.0, 1.0e5, (40, 2))
    transformer = al.TransformerDFT(uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask)
    image = _tracer(centre, intensity).image_2d_from(grid=al.Grid2D.from_mask(real_space_mask))

    dataset = al.Interferometer(
        data=transformer.visibilities_from(image=image),
        noise_map=al.VisibilitiesNoiseMap.full(fill_value=noise, shape_slim=(40,)),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=real_space_mask,
        transformer_class=al.TransformerDFT,
    )
    return dataset, dict(offset=(0.0, 0.0), angle=0.0, intensity=intensity, centre=centre)


def _datasets(case):
    if case == "bands_same_mask":
        return [
            _imaging(intensity=1.0),
            _imaging(intensity=5.0, seed=2, centre=(-0.05, 0.05)),
        ]
    if case == "bands_different_pixel_scales":
        return [
            _imaging(intensity=1.0),
            _imaging(intensity=5.0, seed=2, pixel_scale=0.3, radius=2.5, centre=(-0.05, 0.05)),
        ]
    if case == "dithered_exposures":
        return [
            _imaging(),
            _imaging(seed=2, noise=0.1, offset=(0.07, -0.05), angle=20.0),
            _imaging(seed=3, noise=0.02, offset=(-0.1, 0.03), angle=-35.0),
        ]
    if case == "bands_and_exposures":
        return [
            _imaging(),
            _imaging(seed=2, noise=0.1, offset=(0.07, -0.05), angle=20.0),
            _imaging(intensity=5.0, seed=3, pixel_scale=0.3, radius=2.5, centre=(-0.05, 0.05)),
            _imaging(
                intensity=5.0, seed=4, pixel_scale=0.3, radius=2.5, centre=(-0.05, 0.05),
                noise=0.1, offset=(0.07, 0.11), angle=10.0,
            ),
        ]
    if case == "imaging_and_interferometer":
        # The same mask, so nothing but the location separates their caches.
        return [_imaging(), _interferometer(intensity=3.0, centre=(-0.05, 0.05))]
    raise ValueError(case)


CASES = [
    "bands_same_mask",
    "bands_different_pixel_scales",
    "dithered_exposures",
    "bands_and_exposures",
    "imaging_and_interferometer",
]


def _analysis(dataset, **kwargs):
    cls = al.AnalysisInterferometer if isinstance(dataset, al.Interferometer) else al.AnalysisImaging
    return cls(dataset=dataset, use_jax=False, **kwargs)


def _dataset_model(info):
    return af.Model(al.DatasetModel, grid_offset=info["offset"], grid_rotation_angle=info["angle"])


def _graph(datasets, hierarchical=False):
    """
    One shared mass model, with each dataset's own source flux and centre and its fixed dither.
    """
    mass = af.Model(al.mp.Isothermal)
    mass.centre = (0.05, 0.0)
    mass.ell_comps = (0.1, 0.0)
    mass.einstein_radius = af.UniformPrior(lower_limit=0.95, upper_limit=1.05)

    factors, intensities = [], []
    for dataset, info in datasets:
        bulge = af.Model(al.lp.Gaussian)
        bulge.centre = info["centre"]
        bulge.ell_comps = (0.0, 0.0)
        bulge.sigma = 0.3
        bulge.intensity = af.UniformPrior(
            lower_limit=0.95 * info["intensity"], upper_limit=1.05 * info["intensity"]
        )
        intensities.append(bulge.intensity)
        model = af.Collection(
            galaxies=af.Collection(
                lens=af.Model(al.Galaxy, redshift=0.5, mass=mass),
                source=af.Model(al.Galaxy, redshift=1.0, bulge=bulge),
            ),
            dataset_model=_dataset_model(info),
        )
        factors.append(af.AnalysisFactor(prior_model=model, analysis=_analysis(dataset)))

    if hierarchical:
        parent = af.HierarchicalFactor(
            af.GaussianPrior,
            mean=af.GaussianPrior(mean=2.0, sigma=1.0),
            sigma=af.GaussianPrior(mean=5.0, sigma=0.1),
        )
        for intensity in intensities:
            parent.add_drawn_variable(intensity)
        # First, so its generated factors take the leading indexes.
        factors.insert(0, parent)

    return af.FactorGraphModel(*factors)


def _fit(name, datasets, remove_files=False, hierarchical=False, search=None):
    graph = _graph(datasets, hierarchical=hierarchical)
    if search is None:
        search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
    search.paths.remove_files = remove_files
    return search.fit(model=graph.global_prior_model, analysis=graph)


def _clear(name):
    shutil.rmtree(Path(conf.instance.output_path) / "graph_result_caches" / name, ignore_errors=True)


def _uncached(child):
    """The same result with no paths, which computes everything and caches nothing."""
    return type(child)(samples_summary=child.samples_summary, paths=None, analysis=child.analysis)


def _images_and_positions(child):
    return (
        al.galaxy_name_image_dict_via_result_from(result=child),
        al.galaxy_name_image_dict_via_result_from(result=child, use_model_images=True),
        np.asarray(child._cached_multiple_image_positions_from().array),
        np.asarray(child._cached_multiple_image_positions_from(plane_redshift=1.0).array),
    )


def _assert_same(values, expected, mask):
    for images, images_expected in zip(values[:2], expected[:2]):
        assert list(images) == list(images_expected) and SOURCE in images
        for key, image in images.items():
            assert image.mask.pixel_scales == mask.pixel_scales
            assert image.mask.origin == mask.origin
            assert np.array_equal(np.asarray(image.mask), np.asarray(mask))
            assert np.asarray(image.array) == pytest.approx(
                np.asarray(images_expected[key].array), rel=1.0e-10, abs=1.0e-12
            )
    for positions, positions_expected in zip(values[2:], expected[2:]):
        assert positions == pytest.approx(positions_expected, abs=1.0e-10)


def _assert_no_recompute(monkeypatch, children):
    """From here on, computing a dataset's images or positions raises: they must come from its caches."""

    def _raise(*args, **kwargs):
        raise AssertionError("computed again: the cache was not read")

    for cls in {type(child) for child in children}:
        monkeypatch.setattr(cls, "image_plane_multiple_image_positions", _raise)
        monkeypatch.setattr(cls, "path_galaxy_tuples", property(_raise))


def _assert_next_search_uses_own_images(child, dataset, info):
    """
    The next search's analysis of this dataset, a pixelized source adapted to `child`: the image that reaches the
    inversion, and the mesh drawn from it, are this dataset's.
    """
    image_mesh = al.image_mesh.HilbertSNR(pixels=30, edge_pixels=10)
    adapt_images = al.AdaptImages.from_result(result=child, image_mesh={"source": image_mesh})
    expected = al.AdaptImages.from_result(result=_uncached(child), image_mesh={"source": image_mesh})

    pixelization = al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=image_mesh.pixels, zeroed_pixels=image_mesh.edge_pixels),
        regularization=al.reg.Adapt(),
    )
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                mass=al.mp.Isothermal(centre=(0.05, 0.0), einstein_radius=1.0, ell_comps=(0.1, 0.0)),
            ),
            source=af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization),
        ),
        dataset_model=_dataset_model(info),
    )
    instance = model.instance_from_prior_medians()
    fit = _analysis(dataset, adapt_images=adapt_images).fit_from(instance=instance)
    fit_expected = _analysis(dataset, adapt_images=expected).fit_from(instance=instance)

    assert np.isfinite(fit.figure_of_merit)
    assert fit.figure_of_merit == pytest.approx(fit_expected.figure_of_merit, rel=1.0e-10)

    (mapper,) = fit.inversion.cls_list_from(cls=aa.Mapper)

    own_mask = dataset.real_space_mask if isinstance(dataset, al.Interferometer) else dataset.mask
    assert np.array_equal(np.asarray(mapper.adapt_data.mask), np.asarray(own_mask))
    assert mapper.adapt_data.mask.pixel_scales == own_mask.pixel_scales
    assert np.asarray(mapper.adapt_data.array) == pytest.approx(
        np.asarray(expected.galaxy_name_image_dict[SOURCE].array), rel=1.0e-10, abs=1.0e-12
    )
    assert np.asarray(
        adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE].array
    ) == pytest.approx(
        np.asarray(expected.galaxy_name_image_plane_mesh_grid_dict[SOURCE].array), abs=1.0e-10
    )


@pytest.mark.parametrize("remove_files", [False, True])
@pytest.mark.parametrize("case", CASES)
def test__every_dataset_gets_its_own_images_and_positions(case, remove_files, monkeypatch):
    name = f"{case}_{remove_files}"
    _clear(name)
    datasets = _datasets(case)
    masks = [
        getattr(dataset, "real_space_mask", None) if isinstance(dataset, al.Interferometer) else dataset.mask
        for dataset, _ in datasets
    ]

    result = _fit(name, datasets, remove_files=remove_files)
    expected = [_images_and_positions(_uncached(child)) for child in result]

    # The datasets' values differ, so a dataset given another's cannot pass.
    first = np.asarray(expected[0][0][SOURCE].array)
    for other in expected[1:]:
        image = np.asarray(other[0][SOURCE].array)
        assert image.shape != first.shape or np.max(np.abs(image - first)) > 0.1 * np.max(first)

    # The first call, which computes and caches, and the second, which reads.
    for _ in range(2):
        for child, values, mask in zip(result, expected, masks):
            _assert_same(_images_and_positions(child), values, mask)

    # Resuming the finished fit.
    resumed = _fit(name, datasets, remove_files=remove_files)
    for child, values, mask in zip(resumed, expected, masks):
        _assert_same(_images_and_positions(child), values, mask)

    for child, (dataset, info) in zip(resumed, datasets):
        _assert_next_search_uses_own_images(child, dataset, info)

    zip_path = Path(resumed.paths._zip_path)
    assert Path(resumed.paths.output_path).exists() is not remove_files
    with zipfile.ZipFile(zip_path) as f:
        names = f.namelist()
    for index in range(len(datasets)):
        assert names.count(f"analyses/analysis_{index}/files/{IMAGES_FILE}") == 1
        assert names.count(f"analyses/analysis_{index}/files/{POSITIONS_FILE}") == 1
    assert f"files/{IMAGES_FILE}" not in names
    assert f"files/{POSITIONS_FILE}" not in names

    # The values are read, from the zip when `remove_files` leaves nothing else, and reading extracts nothing.
    _assert_no_recompute(monkeypatch, list(resumed))
    for child, values, mask in zip(resumed, expected, masks):
        _assert_same(_images_and_positions(child), values, mask)
    assert Path(resumed.paths.output_path).exists() is not remove_files


def test__shared_files_of_an_earlier_version_are_not_read():
    name = "old_shared_files"
    _clear(name)
    datasets = _datasets("bands_same_mask")
    result = _fit(name, datasets)
    expected = [_images_and_positions(_uncached(child)) for child in result]

    # What an earlier version left: dataset 1's values in the fit's own `files/`.
    _images_and_positions(result[1])
    files = Path(result.paths.output_path) / "files"
    own = Path(result.paths.output_path) / "analyses" / "analysis_1" / "files"
    for path in list(own.glob("galaxy_images_*.fits")) + list(own.glob("multiple_image_positions*.json")):
        shutil.move(path, files / path.name)
    assert (files / IMAGES_FILE).exists() and (files / POSITIONS_FILE).exists()

    resumed = _fit(name, datasets)
    for child, values, (dataset, _) in zip(resumed, expected, datasets):
        _assert_same(_images_and_positions(child), values, dataset.mask)

    # The whole fit's result reads as its first dataset's, so it must not read the old file either.
    combined = al.galaxy_name_image_dict_via_result_from(result=resumed)
    assert np.array_equal(combined[SOURCE].array, _images_and_positions(resumed[0])[0][SOURCE].array)


def test__hierarchical_factors_shift_every_index_alike():
    """
    A hierarchical factor adds one factor per drawn variable, before or after the datasets', so a dataset's position in
    the graph is not its position in the user's list. Its caches go where its other output does.
    """
    name = "hierarchical"
    _clear(name)
    datasets = _datasets("bands_same_mask")

    for _ in range(2):
        result = _fit(name, datasets, hierarchical=True)
        assert len(result) == 4
        for index, (dataset, _info) in zip((2, 3), datasets):
            child = result[index]
            assert child.sub_analysis_name == f"analyses/analysis_{index}"
            _assert_same(
                _images_and_positions(child), _images_and_positions(_uncached(child)), dataset.mask
            )
            assert (child.cache_files_path / IMAGES_FILE).exists()
            assert (child.cache_files_path / "dataset.fits").exists() or list(
                child.cache_files_path.parent.rglob("*.fits")
            )


@pytest.mark.parametrize("remove_files", [False, True])
def test__single_dataset_reads_its_cache(remove_files, monkeypatch):
    name = f"single_reads_{remove_files}"
    _clear(name)
    dataset, info = _datasets("bands_same_mask")[0]
    model = _graph([(dataset, info)]).model_factors[0].prior_model

    def _single():
        search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
        search.paths.remove_files = remove_files
        return search.fit(model=model, analysis=_analysis(dataset))

    result = _single()
    expected = _images_and_positions(_uncached(result))
    _assert_same(_images_and_positions(result), expected, dataset.mask)

    resumed = _single()
    _assert_no_recompute(monkeypatch, [resumed])
    _assert_same(_images_and_positions(resumed), expected, dataset.mask)


def _own_model(info, einstein_radius=1.0):
    """A model of one dataset, as each dataset of `_graph` has."""
    model = _graph([(None, info)]).model_factors[0].prior_model
    model.galaxies.lens.mass.einstein_radius = af.UniformPrior(
        lower_limit=0.95 * einstein_radius, upper_limit=1.05 * einstein_radius
    )
    return model


def _own_fit(name, dataset, info, remove_files=False, search=None, **kwargs):
    if search is None:
        search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
    search.paths.remove_files = remove_files
    return search.fit(model=_own_model(info, **kwargs), analysis=_analysis(dataset))


@pytest.mark.parametrize("remove_files", [False, True])
def test__files_that_do_not_say_what_they_belong_to_are_not_read(remove_files):
    """
    A cache of an earlier version may be another dataset's, so its values are computed once more: positions are kept
    under a new name, and images without a digest are replaced.
    """
    name = f"unlabelled_{remove_files}"
    _clear(name)
    dataset, info = _imaging()
    result = _own_fit(name, dataset, info, remove_files=remove_files)
    expected = _images_and_positions(_uncached(result))
    _images_and_positions(result)

    old_images = _images_and_positions(_own_fit(f"{name}_other", *_imaging(seed=5), remove_files=False))[0]
    with fits.open(BytesIO(result.cache_files.read(IMAGES_FILE))) as hdu_list:
        del hdu_list[0].header["CACHEDIG"]
        hdu_list[SOURCE].data = np.array(old_images[SOURCE].native.array)
        data = BytesIO()
        hdu_list.writeto(data)
    result.cache_files.write(IMAGES_FILE, data.getvalue())
    result.cache_files.write("multiple_image_positions.json", b"[[1.0, 2.0], [3.0, 4.0]]")

    for contents in (b"[[1.0, 2.0], [3.0, 4.0]]", b"[[1.0, 2.0", b'{"positions": [[1.0, 2.0]]}'):
        result.cache_files.write(POSITIONS_FILE, contents)
        _assert_same(_images_and_positions(result), expected, dataset.mask)

    with fits.open(BytesIO(result.cache_files.read(IMAGES_FILE))) as hdu_list:
        assert len(hdu_list[0].header["CACHEDIG"]) == 64
    assert set(json.loads(result.cache_files.read(POSITIONS_FILE))) == {"digest", "positions"}

    files = Path(result.paths.output_path) / "files"
    assert result.cache_files_path == files
    assert (files / IMAGES_FILE).exists() is not remove_files


def _refits(case):
    """
    The datasets of two fits with the same model, and so the same output folder: a reordered fit, one exposure
    re-reduced, new data, or another mask and pixel scale.
    """
    exposure, other = _imaging(seed=1), _imaging(seed=2, noise=0.1)
    if case == "reordered":
        return [exposure, other], [other, exposure]
    if case == "one_replaced":
        return [exposure, other], [_imaging(seed=9), other]
    if case == "new_data_same_mask":
        return [exposure], [other]
    if case == "new_noise_map":
        dataset, info = exposure
        noisier = al.Imaging(
            data=dataset.data,
            noise_map=al.Array2D(values=2.0 * np.asarray(dataset.noise_map.array), mask=dataset.mask),
            psf=dataset.psf,
            over_sample_size_lp=1,
            over_sample_size_pixelization=1,
        )
        return [exposure], [(noisier, info)]
    if case == "new_pixel_scale":
        return [exposure], [_imaging(seed=3, pixel_scale=0.3, radius=2.5)]
    if case == "same_mask_new_pixel_scales":
        # The masks are the same array, and only the pixel scales differ.
        return (
            [exposure, _imaging(seed=3, pixel_scale=0.3, radius=2.85)],
            [_imaging(seed=3, pixel_scale=0.3, radius=2.85), exposure],
        )
    raise ValueError(case)


@pytest.mark.parametrize("remove_files", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "reordered",
        "one_replaced",
        "new_data_same_mask",
        "new_noise_map",
        "new_pixel_scale",
        "same_mask_new_pixel_scales",
    ],
)
def test__a_folder_fitted_to_other_data_before(case, remove_files, monkeypatch):
    name = f"refit_{case}_{remove_files}"
    _clear(name)
    before, after = _refits(case)

    def _run(datasets):
        if len(datasets) == 1:
            result = _own_fit(name, *datasets[0], remove_files=remove_files)
            return result, [result]
        # Fixed fluxes, so exposures of one source have one model.
        graph = af.FactorGraphModel(
            *[
                af.AnalysisFactor(prior_model=model, analysis=_analysis(dataset))
                for (dataset, info), model in zip(datasets, [_own_model(datasets[0][1])] * len(datasets))
            ]
        )
        search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
        search.paths.remove_files = remove_files
        result = search.fit(model=graph.global_prior_model, analysis=graph)
        return result, list(result)

    first, children = _run(before)
    for child in children:
        _images_and_positions(child)

    second, children = _run(after)
    assert Path(second.paths.output_path) == Path(first.paths.output_path)

    for _ in range(2):
        for child, (dataset, info) in zip(children, after):
            _assert_same(_images_and_positions(child), _images_and_positions(_uncached(child)), dataset.mask)
    for child, (dataset, info) in zip(children, after):
        _assert_next_search_uses_own_images(child, dataset, info)

    # The caches now belong to the new data, and the fit resumed with it reads them.
    expected = [_images_and_positions(_uncached(child)) for child in children]
    _, children = _run(after)
    _assert_no_recompute(monkeypatch, children)
    for child, values, (dataset, _) in zip(children, expected, after):
        _assert_same(_images_and_positions(child), values, dataset.mask)


@pytest.mark.parametrize("remove_files", [False, True])
def test__one_search_used_for_two_fits(remove_files, monkeypatch):
    """
    The search's `paths` move to the second fit, and the first result read and wrote the second one's caches.
    """
    name = f"one_search_{remove_files}"
    _clear(name)
    search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
    datasets = [_imaging(seed=1), _imaging(seed=2, intensity=3.0, centre=(-0.05, 0.05))]

    results = [
        _own_fit(name, *datasets[0], remove_files=remove_files, search=search),
        _own_fit(name, *datasets[1], remove_files=remove_files, search=search, einstein_radius=0.8),
    ]
    assert results[0].cache_files_path != results[1].cache_files_path
    expected = [_images_and_positions(_uncached(result)) for result in results]

    # The second first, so that its caches are there for the first result to find.
    for index in (1, 0, 1, 0):
        _assert_same(_images_and_positions(results[index]), expected[index], datasets[index][0].mask)

    results = pickle.loads(pickle.dumps(results))
    _assert_no_recompute(monkeypatch, results)
    for index in (0, 1):
        _assert_same(_images_and_positions(results[index]), expected[index], datasets[index][0].mask)


@pytest.mark.parametrize("remove_files", [False, True])
def test__a_dataset_loaded_again_reads_its_cache(tmp_path, remove_files, monkeypatch):
    """
    A pipeline that is run again loads its data again: a new dataset object, from FITS, with the same values.
    """
    name = f"reloaded_{remove_files}"
    _clear(name)
    dataset, info = _imaging()
    paths = {key: tmp_path / f"{key}.fits" for key in ("data", "noise_map", "psf")}
    fits.writeto(paths["data"], np.array(dataset.data.native.array)[::-1])
    fits.writeto(paths["noise_map"], np.array(dataset.noise_map.native.array)[::-1])
    fits.writeto(paths["psf"], np.array(dataset.psf.kernel.native.array)[::-1])

    def _loaded(dtype):
        load = lambda key: fits.getdata(paths[key])[::-1].astype(dtype)
        return al.Imaging(
            data=al.Array2D(values=load("data"), mask=dataset.mask),
            noise_map=al.Array2D(values=load("noise_map"), mask=dataset.mask),
            psf=al.Convolver(kernel=al.Array2D.no_mask(values=load("psf"), pixel_scales=0.2)),
            over_sample_size_lp=1,
            over_sample_size_pixelization=1,
        )

    result = _own_fit(name, dataset, info, remove_files=remove_files)
    expected = _images_and_positions(result)

    for dtype in (">f8", "<f8", ">f4"):
        resumed = _own_fit(name, _loaded(dtype), info, remove_files=remove_files)
        with monkeypatch.context() as context:
            _assert_no_recompute(context, [resumed])
            _assert_same(_images_and_positions(resumed), expected, dataset.mask)


@pytest.mark.parametrize("remove_files", [False, True])
def test__joint_fit_with_another_reference_dataset(remove_files):
    """
    The positions of a joint fit are those of its reference dataset, which its identifier leaves out.
    """
    name = f"joint_{remove_files}"
    _clear(name)
    datasets = [_imaging(), _imaging(seed=5, pixel_scale=0.3, radius=2.5, centre=(-0.05, 0.05))]
    models = [_own_model(info) for _, info in datasets]
    models[1].galaxies.lens = models[0].galaxies.lens

    folders = set()
    for reference_index in (0, 1, 0):
        search = af.Drawer(name=name, path_prefix="graph_result_caches", total_draws=3)
        search.paths.remove_files = remove_files
        result = search.fit(
            model=af.Collection(datasets=af.Collection(*models)),
            analysis=al.AnalysisImagingJoint(
                dataset_list=[dataset for dataset, _ in datasets],
                band_list=["g", "r"],
                reference_index=reference_index,
                use_jax=False,
            ),
        )
        folders.add(result.cache_files_path)
        for _ in range(2):
            positions = np.asarray(result._cached_multiple_image_positions_from().array)
            expected = np.asarray(_uncached(result)._cached_multiple_image_positions_from().array)
            assert positions.shape == expected.shape
            assert positions == pytest.approx(expected, abs=1.0e-10)
    assert len(folders) == 1


def test__fit_without_output_does_not_cache():
    """
    Two unnamed searches of the same model have the same output path, whatever they were fitted to, so a cache there
    gave the second dataset the first one's images.
    """
    (first, info), (second, _) = _datasets("bands_same_mask")
    model = _graph([(first, info)]).model_factors[0].prior_model

    images = []
    for dataset in (first, second):
        result = af.Drawer(total_draws=1).fit(model=model, analysis=_analysis(dataset))
        assert result.cache_files_path is None
        # An earlier run's files, if any.
        shutil.rmtree(result.paths.output_path, ignore_errors=True)
        images.append(al.galaxy_name_image_dict_via_result_from(result=result)[SOURCE].array)
        assert not Path(result.paths.output_path).exists()

    assert np.max(np.abs(images[0] - images[1])) > 1.0
