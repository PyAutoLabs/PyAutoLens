"""
The image-plane mesh of a pixelization is made in the dataset's own frame, so a fit with a `DatasetModel` must move it
with the data. This holds however the fit finds its mesh: keyed by the galaxy (a fit made by an `Analysis`), or by the
galaxy's path when the galaxies are new objects (a fit reloaded by the aggregator, or returned by `jax.jit`).
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autogalaxy as ag
import autolens as al

from autogalaxy.analysis.analysis.dataset import AnalysisDataset
from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

from autolens.aggregator.fit_imaging import _fit_imaging_from
from autolens.aggregator.fit_interferometer import _fit_interferometer_from

SOURCE = "('galaxies', 'source')"

DATASET_MODELS = {
    "offset_and_rotation": al.DatasetModel(
        grid_offset=(0.13, -0.08), grid_rotation_angle=20.0
    ),
    "linear_map": al.DatasetModel(
        grid_offset=(0.13, -0.08), grid_linear_map=((1.0, 0.1), (-0.05, -0.9))
    ),
}


def _imaging():
    y, x = np.mgrid[-1.6:1.61:0.2, -1.6:1.61:0.2]
    data = np.exp(-((y - 0.3) ** 2 + (x + 0.2) ** 2) / 0.3)

    return al.Imaging(
        data=al.Array2D.no_mask(values=data, pixel_scales=0.2),
        noise_map=al.Array2D.full(
            fill_value=0.05, shape_native=data.shape, pixel_scales=0.2
        ),
        psf=al.Convolver.from_gaussian(
            shape_native=(3, 3), sigma=0.2, pixel_scales=0.2, normalize=True
        ),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    ).apply_mask(
        mask=al.Mask2D.circular(shape_native=data.shape, pixel_scales=0.2, radius=1.4)
    )


def _adapt_images(image):
    mesh_grid = al.image_mesh.append_with_circle_edge_points(
        image_plane_mesh_grid=al.image_mesh.Overlay(shape=(6, 6)).image_plane_mesh_grid_from(
            mask=image.mask
        ),
        centre=(0.0, 0.0),
        radius=1.45,
        n_points=10,
    )

    return al.AdaptImages(
        galaxy_name_image_dict={SOURCE: image},
        galaxy_name_image_plane_mesh_grid_dict={SOURCE: mesh_grid},
    )


def _model(adapt_images, dataset_model):
    pixels = len(adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE])

    pixelization = al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=pixels - 10, zeroed_pixels=10),
        regularization=al.reg.ConstantSplit(coefficient=1.0),
    )

    lens = af.Model(
        al.Galaxy,
        redshift=0.5,
        mass=af.Model(
            al.mp.Isothermal,
            centre=(0.05, -0.03),
            ell_comps=(0.1, -0.05),
            einstein_radius=af.UniformPrior(lower_limit=0.6, upper_limit=1.0),
        ),
    )
    source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)

    return af.Collection(
        galaxies=af.Collection(lens=lens, source=source), dataset_model=dataset_model
    )


def _mesh_grid(fit):
    grid = fit.tracer_to_inversion.image_plane_mesh_grid_pg_list[-1][0]

    return np.asarray(grid.array)


def _imaging_fit_from(dataset_model):
    """An imaging fit as a search makes it, with the model and adapt images it was made from."""
    dataset = _imaging()
    adapt_images = _adapt_images(image=dataset.data)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)

    fit = al.AnalysisImaging(
        dataset=dataset, adapt_images=adapt_images, use_jax=False
    ).fit_from(instance=model.instance_from_prior_medians())

    return fit, model, adapt_images


def _saved_fit_from(model, adapt_images, output_path, **values):
    """A `Fit` stand-in which loads the adapt image files a search writes, and the `values` input."""
    fits_adapt_images(adapt_images=adapt_images, output_path=output_path)

    for name in ("adapt_images", "adapt_image_plane_mesh_grids"):
        values[name] = fits.open(output_path / f"{name}.fits")

    return SimpleNamespace(
        children=[],
        model=model,
        instance=model.instance_from_prior_medians(),
        value=lambda name: values.get(name),
    )


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__imaging__mesh_moved_with_the_data__live_and_reloaded(
    name, monkeypatch, tmp_path
):
    dataset_model = DATASET_MODELS[name]

    fit, model, adapt_images = _imaging_fit_from(dataset_model=dataset_model)

    mesh_grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
    expected = np.asarray(dataset_model.transformed_grid_from(mesh_grid).array)

    assert np.abs(expected - np.asarray(mesh_grid.array)).max() > 0.1
    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)

    hdu_lists = []

    monkeypatch.setattr(
        AnalysisDataset,
        "_save_dataset_fits",
        staticmethod(lambda paths, hdu_list: hdu_lists.append(hdu_list)),
    )
    ag.AnalysisImaging(dataset=_imaging(), use_jax=False).save_attributes(
        paths=SimpleNamespace(save_json=lambda **kwargs: None)
    )

    fit_reloaded = _fit_imaging_from(
        fit=_saved_fit_from(model, adapt_images, tmp_path, dataset=hdu_lists[0])
    )[0]

    assert _mesh_grid(fit_reloaded) == pytest.approx(expected, abs=1.0e-12)
    assert fit_reloaded.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__interferometer__mesh_moved_with_the_data__galaxies_are_new_objects(
    name, interferometer_7
):
    dataset_model = DATASET_MODELS[name]

    image = al.Array2D.ones(
        shape_native=interferometer_7.real_space_mask.shape_native,
        pixel_scales=interferometer_7.real_space_mask.pixel_scales,
    ).apply_mask(mask=interferometer_7.real_space_mask)

    adapt_images = _adapt_images(image=image)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)
    instance = model.instance_from_prior_medians()
    new_instance = model.instance_from_prior_medians()
    tracer = al.Tracer(galaxies=list(instance.galaxies))
    adapt_images = adapt_images.updated_via_instance_from(
        instance=instance, dataset_model=dataset_model, galaxies=tracer.galaxies
    )

    fit = al.FitInterferometer(
        dataset=interferometer_7,
        tracer=tracer,
        dataset_model=dataset_model,
        adapt_images=adapt_images,
    )
    fit_new_galaxies = al.FitInterferometer(
        dataset=interferometer_7,
        tracer=al.Tracer(galaxies=list(new_instance.galaxies)),
        dataset_model=dataset_model,
        adapt_images=adapt_images,
    )

    expected = np.asarray(
        dataset_model.transformed_grid_from(
            adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
        ).array
    )

    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)
    assert _mesh_grid(fit_new_galaxies) == pytest.approx(expected, abs=1.0e-12)
    assert fit_new_galaxies.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__interferometer__live_fit_equals_direct_and_reloaded(
    name, interferometer_7, monkeypatch, tmp_path
):
    dataset_model = DATASET_MODELS[name]

    image = al.Array2D.ones(
        shape_native=interferometer_7.real_space_mask.shape_native,
        pixel_scales=interferometer_7.real_space_mask.pixel_scales,
    ).apply_mask(mask=interferometer_7.real_space_mask)

    adapt_images = _adapt_images(image=image)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)
    analysis = al.AnalysisInterferometer(
        dataset=interferometer_7, adapt_images=adapt_images, use_jax=False
    )

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    expected = np.asarray(
        dataset_model.transformed_grid_from(
            adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
        ).array
    )

    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)

    new_instance = model.instance_from_prior_medians()
    galaxies = list(new_instance.galaxies)

    fit_direct = al.FitInterferometer(
        dataset=interferometer_7,
        tracer=al.Tracer(galaxies=galaxies),
        dataset_model=dataset_model,
        adapt_images=adapt_images.updated_via_instance_from(
            instance=new_instance, dataset_model=dataset_model, galaxies=galaxies
        ),
    )

    assert fit.log_evidence == pytest.approx(fit_direct.log_evidence, rel=1.0e-8)

    hdu_lists = []

    monkeypatch.setattr(
        AnalysisDataset,
        "_save_dataset_fits",
        staticmethod(lambda paths, hdu_list: hdu_lists.append(hdu_list)),
    )
    ag.AnalysisInterferometer(dataset=interferometer_7, use_jax=False).save_attributes(
        paths=SimpleNamespace(save_json=lambda *args, **kwargs: None)
    )

    fit_reloaded = _fit_interferometer_from(
        fit=_saved_fit_from(
            model,
            adapt_images,
            tmp_path,
            dataset=hdu_lists[0],
            transformer_class=al.TransformerDFT,
        )
    )[0]

    assert _mesh_grid(fit_reloaded) == pytest.approx(expected, abs=1.0e-12)
    assert fit_reloaded.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


def test__jax__jitted_fits_equal_numpy():
    """
    Run in a subprocess: `register_model` registers `Galaxy` and the profiles as pytrees, which JAX cannot undo and
    which breaks the `PointSolver` tests run after it (see `test_analysis_point_gradient_mode.py`).
    """
    pytest.importorskip("jax")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys, pytest; sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', "
            f"{__file__ + '::test__jax__in_this_process'!r}]))",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYAUTO_TEST_ADAPT_MESH_JAX": "1"},
    )

    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "2 passed" in result.stdout


@pytest.mark.skipif(
    "PYAUTO_TEST_ADAPT_MESH_JAX" not in os.environ,
    reason="run in a subprocess by test__jax__jitted_fits_equal_numpy",
)
@pytest.mark.parametrize("free_offset", [False, True])
def test__jax__in_this_process(free_offset):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from autofit.jax import register_model

    if free_offset:
        dataset_model = af.Model(al.DatasetModel, grid_rotation_angle=20.0)
        dataset_model.grid_offset.grid_offset_0 = af.UniformPrior(0.0, 0.26)
        dataset_model.grid_offset.grid_offset_1 = af.UniformPrior(-0.16, 0.0)
    else:
        dataset_model = af.Model(
            al.DatasetModel, grid_offset=(0.13, -0.08), grid_rotation_angle=20.0
        )

    fit, model, adapt_images = _imaging_fit_from(dataset_model=dataset_model)

    register_model(model)

    analysis = al.AnalysisImaging(
        dataset=_imaging(), adapt_images=adapt_images, use_jax=True
    )
    vector = jnp.array(model.physical_values_from_prior_medians)

    fit_jitted = jax.jit(analysis.fit_from)(
        model.instance_from_vector(vector=vector, xp=jnp)
    )

    assert _mesh_grid(fit_jitted) == pytest.approx(_mesh_grid(fit), abs=1.0e-10)
    assert float(fit_jitted.log_evidence) == pytest.approx(
        float(fit.log_evidence), rel=1.0e-8
    )
