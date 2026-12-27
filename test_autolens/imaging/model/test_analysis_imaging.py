from pathlib import Path

import numpy as np
import pytest

import autofit as af

import autolens as al

from autolens.imaging.model.result import ResultImaging

from autolens import exc


directory = Path(__file__).resolve().parent


def test__make_result__result_imaging_is_returned(masked_imaging_7x7):

    model = af.Collection(galaxies=af.Collection(galaxy_0=al.Galaxy(redshift=0.5)))

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    search = al.m.MockSearch(name="test_search")

    result = search.fit(model=model, analysis=analysis)

    assert isinstance(result, ResultImaging)


def test__figure_of_merit__matches_correct_fit_given_galaxy_profiles(
    masked_imaging_7x7,
):
    lens = al.Galaxy(redshift=0.5, light=al.lp.Sersic(intensity=0.1))

    model = af.Collection(galaxies=af.Collection(lens=lens))

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    instance = model.instance_from_unit_vector([])
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.log_likelihood == analysis_log_likelihood


def test__log_likelihood_function__returns_figure_of_merit_for_pixelization(
    masked_imaging_7x7,
):
    pixelization = al.Pixelization(
        mesh=al.mesh.RectangularUniform(shape=(3, 3)),
        regularization=al.reg.Constant(coefficient=1.0),
    )

    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.IsothermalSph(einstein_radius=1.0),
    )
    source = al.Galaxy(redshift=1.0, pixelization=pixelization)

    model = af.Collection(galaxies=af.Collection(lens=lens, source=source))
    instance = model.instance_from_unit_vector([])

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert analysis_log_likelihood == pytest.approx(fit.figure_of_merit)
    assert fit.figure_of_merit != pytest.approx(fit.log_likelihood, rel=1e-6)


def test__positions__likelihood_overwrites__changes_likelihood(masked_imaging_7x7):
    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(centre=(0.05, 0.05)))
    source = al.Galaxy(redshift=1.0, light=al.lp.SersicSph(centre=(0.05, 0.05)))

    model = af.Collection(galaxies=af.Collection(lens=lens, source=source))

    instance = model.instance_from_unit_vector([])

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    tracer = analysis.tracer_via_instance_from(instance=instance)

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer)

    assert fit.log_likelihood == pytest.approx(analysis_log_likelihood, 1.0e-4)
    assert analysis_log_likelihood == pytest.approx(-14.79034680979, 1.0e-4)

    positions_likelihood = al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 100.0), (200.0, 2.0)]), threshold=0.01
    )

    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7, positions_likelihood_list=[positions_likelihood], use_jax=False
    )
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    analysis_log_likelihood_penalty = analysis.log_likelihood_penalty_from(instance=instance)
    positions_log_likelihood_penalty = positions_likelihood.log_likelihood_penalty_from(
        instance=instance, analysis=analysis
    )

    assert analysis_log_likelihood_penalty == pytest.approx(positions_log_likelihood_penalty, 1.0e-8)
    assert analysis_log_likelihood == pytest.approx(-22048644768.175858, 1.0e-4)


def test__positions__likelihood_overwrites__changes_likelihood__double_source_plane_example(masked_imaging_7x7):

    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(centre=(0.05, 0.05)))
    source_0 = al.Galaxy(redshift=1.0, light=al.lp.SersicSph(centre=(0.05, 0.05)))
    source_1 = al.Galaxy(redshift=2.0, light=al.lp.SersicSph(centre=(0.05, 0.05)))

    model = af.Collection(galaxies=af.Collection(lens=lens, source_0=source_0, source_1=source_1))

    instance = model.instance_from_unit_vector([])

    positions_likelihood_0 = al.PositionsLH(
        plane_redshift=1.0, positions=al.Grid2DIrregular([(1.0, 100.0), (200.0, 2.0)]), threshold=0.01
    )
    positions_likelihood_1 = al.PositionsLH(
        plane_redshift=2.0, positions=al.Grid2DIrregular([(1.0, 100.0), (200.0, 2.0)]), threshold=0.01
    )

    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7, positions_likelihood_list=[positions_likelihood_0, positions_likelihood_1], use_jax=False
    )
    analysis_log_likelihood = analysis.log_likelihood_function(instance=instance)

    analysis_log_likelihood_penalty = analysis.log_likelihood_penalty_from(instance=instance)
    positions_log_likelihood_penalty_0 = positions_likelihood_0.log_likelihood_penalty_from(
        instance=instance, analysis=analysis
    )
    positions_log_likelihood_penalty_1 = positions_likelihood_1.log_likelihood_penalty_from(
        instance=instance, analysis=analysis
    )

    # The analysis penalty is the SUM of every entry in `positions_likelihood_list` -- a regression
    # test against the historical bug where the loop returned 2x the last entry's penalty and
    # discarded all earlier entries.
    assert analysis_log_likelihood_penalty == pytest.approx(
        positions_log_likelihood_penalty_0 + positions_log_likelihood_penalty_1, 1.0e-8
    )
    assert positions_log_likelihood_penalty_0 != pytest.approx(positions_log_likelihood_penalty_1, 1.0e-4)
    assert analysis_log_likelihood == pytest.approx(-44140499627.74848, 1.0e-4)



def _shared_mesh_analysis(masked_imaging_7x7, shared_preloads):
    """
    An `AnalysisImaging` with an image-mesh (`Overlay`) + `Delaunay` pixelization, the regime the
    multi-exposure shared-state path applies to (the source-plane mesh is traced from image-plane
    mesh centres, so it can be shared across exposures).
    """
    import autoarray as aa

    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0),
    )

    pixelization = al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=9, zeroed_pixels=0),
        regularization=al.reg.Constant(coefficient=0.01),
    )

    source = al.Galaxy(redshift=1.0, pixelization=pixelization)

    image_mesh = al.image_mesh.Overlay(shape=(3, 3))
    image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(
        mask=masked_imaging_7x7.mask,
    )

    adapt_images = al.AdaptImages(
        galaxy_name_image_dict={
            str(("galaxies", "source")): masked_imaging_7x7.data,
        },
        galaxy_name_image_plane_mesh_grid_dict={
            str(("galaxies", "source")): image_plane_mesh_grid,
        },
    )

    model = af.Collection(galaxies=af.Collection(lens=lens, source=source))

    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7,
        adapt_images=adapt_images,
        use_jax=False,
        shared_preloads=shared_preloads,
        raise_inversion_positions_likelihood_exception=False,
    )

    return model, analysis


def test__shared_state_from__mesh_reused__figure_of_merit_unchanged(
    masked_imaging_7x7,
):
    import autoarray as aa

    model, analysis = _shared_mesh_analysis(masked_imaging_7x7, shared_preloads=True)
    instance = model.instance_from_unit_vector([])

    # `shared_state_from` builds a `PreloadsImaging` carrying the source-plane mesh geometry (the
    # exposure-invariant quantity) — NOT the mapper / curvature matrix / regularization matrix,
    # which are per-exposure for imaging (PSFs, offsets, adaptive regularization).
    shared = analysis.shared_state_from(instance=instance)
    assert isinstance(shared, aa.PreloadsImaging)
    assert shared.source_plane_mesh_grid is not None
    assert shared.image_plane_mesh_grid is not None
    assert shared.curvature_matrix is None
    assert shared.mapper_galaxy_dict is None

    # The preloaded mesh is reused by the fit (identity) and leaves the figure of merit unchanged.
    fit_unshared = analysis.fit_from(instance=instance)
    fom_unshared = fit_unshared.figure_of_merit

    fit_shared = analysis.fit_from(instance=instance, preloads=shared)

    assert (
        fit_shared.tracer_to_inversion.traced_mesh_grid_pg_list
        is shared.source_plane_mesh_grid
    )
    assert fit_shared.figure_of_merit == pytest.approx(fom_unshared)

    # The full `log_likelihood_function` with the shared object matches the unshared call.
    assert analysis.log_likelihood_function(
        instance=instance, shared=shared
    ) == pytest.approx(analysis.log_likelihood_function(instance=instance))


def _mapper_of(fit):
    import autoarray as aa

    return fit.inversion.cls_list_from(cls=aa.Mapper)[0]


def _relocated_mesh_fits(masked_imaging_7x7, mesh):
    """
    The fits of a lead exposure and of one offset from it which uses the lead's shared mesh, two points of whose
    image-plane mesh trace beyond the border, and the fit of the lead alone.
    """
    source_path = str(("galaxies", "source"))

    mesh_grid = al.image_mesh.Overlay(shape=(3, 3)).image_plane_mesh_grid_from(
        mask=masked_imaging_7x7.mask
    )
    mesh_grid = al.Grid2DIrregular([*mesh_grid.in_list, (2.9, 0.3), (-0.4, -3.1)])

    lens = al.Galaxy(
        redshift=0.5, mass=al.mp.Isothermal(centre=(0.1, 0.1), einstein_radius=1.0)
    )
    source = al.Galaxy(
        redshift=1.0,
        pixelization=al.Pixelization(
            mesh=mesh, regularization=al.reg.Constant(coefficient=0.01)
        ),
    )

    instance_list = [
        af.Collection(
            galaxies=af.Collection(lens=lens, source=source),
            dataset_model=al.DatasetModel(grid_offset=grid_offset),
        ).instance_from_unit_vector([])
        for grid_offset in [(0.0, 0.0), (0.3, -0.2)]
    ]

    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7,
        adapt_images=al.AdaptImages(
            galaxy_name_image_dict={source_path: masked_imaging_7x7.data},
            galaxy_name_image_plane_mesh_grid_dict={source_path: mesh_grid},
        ),
        settings=al.Settings(use_border_relocator=True),
        use_jax=False,
        shared_preloads=True,
        raise_inversion_positions_likelihood_exception=False,
    )

    shared = analysis.shared_state_from(instance=instance_list[0])

    fit_list = [
        analysis.fit_from(instance=instance, preloads=shared)
        for instance in instance_list
    ]

    return shared, fit_list, analysis.fit_from(instance=instance_list[0])


def test__shared_state_from__mesh_relocated_once__non_lead_vertices_equal_the_leads(
    masked_imaging_7x7,
):
    shared, (fit_lead, fit_non_lead), fit_alone = _relocated_mesh_fits(
        masked_imaging_7x7, mesh=al.mesh.Delaunay(pixels=11, zeroed_pixels=0)
    )

    assert shared.source_plane_mesh_grid_relocated

    vertices = _mapper_of(fit_lead).source_plane_mesh_grid.array

    # The non-lead exposure has another traced border, against which it no longer relocates the mesh.
    assert (_mapper_of(fit_non_lead).source_plane_mesh_grid.array == vertices).all()

    # The lead is unchanged: the mesh is relocated exactly as it relocates its own, which moves (at
    # least) the two vertices beyond its border.
    assert (_mapper_of(fit_alone).source_plane_mesh_grid.array == vertices).all()
    assert fit_lead.figure_of_merit == pytest.approx(
        fit_alone.figure_of_merit, rel=1.0e-12
    )

    traced = fit_alone.tracer_to_inversion.traced_mesh_grid_pg_list[1][0].array
    assert (abs(traced - vertices).max(axis=1)[-2:] > 1.0).all()


@pytest.mark.parametrize(
    "name",
    [
        "RectangularUniform",
        "RectangularBilinearAdaptDensity",
        "RectangularBilinearAdaptImage",
        "RectangularRTUAdaptDensity",
        "RectangularRTUAdaptImage",
    ],
)
def test__shared_state_from__rectangular_mesh__non_lead_pixels_equal_the_leads(
    masked_imaging_7x7, name
):
    _, (fit_lead, fit_non_lead), fit_alone = _relocated_mesh_fits(
        masked_imaging_7x7, mesh=getattr(al.mesh, name)(shape=(5, 5))
    )

    edges = _mapper_of(fit_alone).mesh_geometry.edges_transformed

    assert np.array_equal(_mapper_of(fit_lead).mesh_geometry.edges_transformed, edges)
    assert np.array_equal(
        _mapper_of(fit_non_lead).mesh_geometry.edges_transformed, edges
    )

    # The two exposures trace to different positions, which the non-lead maps onto the lead's pixels.
    assert not np.allclose(
        _mapper_of(fit_non_lead).mapping_matrix, _mapper_of(fit_lead).mapping_matrix
    )

    # The lead is unchanged.
    assert fit_lead.figure_of_merit == pytest.approx(
        fit_alone.figure_of_merit, rel=1.0e-12
    )
    assert np.isfinite(fit_non_lead.figure_of_merit)


def test__shared_state_from__returns_none_when_not_opted_in(masked_imaging_7x7):
    model, analysis = _shared_mesh_analysis(masked_imaging_7x7, shared_preloads=False)
    instance = model.instance_from_unit_vector([])

    assert analysis.shared_state_from(instance=instance) is None


def test__shared_state_from__returns_none_when_no_inversion(masked_imaging_7x7):
    lens = al.Galaxy(redshift=0.5, light=al.lp.Sersic(intensity=0.1))

    model = af.Collection(galaxies=af.Collection(lens=lens))
    instance = model.instance_from_unit_vector([])

    analysis = al.AnalysisImaging(
        dataset=masked_imaging_7x7, use_jax=False, shared_preloads=True
    )

    assert analysis.shared_state_from(instance=instance) is None


def _factor_graph_log_likelihood(masked_imaging_7x7, shared_preloads):
    factors = []
    model = None
    for _ in range(2):
        model, analysis = _shared_mesh_analysis(masked_imaging_7x7, shared_preloads)
        factors.append(af.AnalysisFactor(prior_model=model.copy(), analysis=analysis))

    factor_graph = af.FactorGraphModel(*factors)
    instance = factor_graph.global_prior_model.instance_from_unit_vector([])
    return factor_graph.log_likelihood_function(instance)


def test__factor_graph__shared_vs_unshared_equal(masked_imaging_7x7):
    ll_unshared = _factor_graph_log_likelihood(masked_imaging_7x7, shared_preloads=False)
    ll_shared = _factor_graph_log_likelihood(masked_imaging_7x7, shared_preloads=True)

    print(f"\nunshared={ll_unshared} shared={ll_shared}")
    assert ll_shared == pytest.approx(ll_unshared, rel=1e-10)


def test__factor_graph__shared_state_computed_once(masked_imaging_7x7, monkeypatch):
    calls = {"n": 0}

    original = al.AnalysisImaging.shared_state_from

    def counting(self, instance):
        result = original(self, instance)
        if result is not None:
            calls["n"] += 1
        return result

    monkeypatch.setattr(al.AnalysisImaging, "shared_state_from", counting)

    _factor_graph_log_likelihood(masked_imaging_7x7, shared_preloads=True)

    assert calls["n"] == 1


def test__preloads_scoped__cross_type_preloads_reduced_to_mesh_view(masked_imaging_7x7):
    import autoarray as aa

    lens = al.Galaxy(redshift=0.5, light=al.lp.Sersic(intensity=0.1))
    tracer = al.Tracer(galaxies=[lens])

    # Cross-dataset-type preloads (e.g. from an interferometer lead factor in a joint graph):
    # the mapper / curvature matrix embed the other dataset's grids and must NOT be consumed
    # by an imaging fit — only the mesh-geometry view survives the scoping.
    cross_type = aa.PreloadsInterferometer(
        curvature_matrix="other-datasets-F",
        mapper_galaxy_dict="other-datasets-mapper",
        source_plane_mesh_grid=[["mesh"]],
        image_plane_mesh_grid=[["image-mesh"]],
    )

    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer, preloads=cross_type)

    scoped = fit._preloads_scoped
    assert isinstance(scoped, aa.PreloadsImaging)
    assert scoped.source_plane_mesh_grid == [["mesh"]]
    assert scoped.image_plane_mesh_grid == [["image-mesh"]]
    assert scoped.curvature_matrix is None
    assert scoped.mapper_galaxy_dict is None

    # Same-type preloads pass through untouched.
    same_type = aa.PreloadsImaging(source_plane_mesh_grid=[["mesh"]])
    fit = al.FitImaging(dataset=masked_imaging_7x7, tracer=tracer, preloads=same_type)
    assert fit._preloads_scoped is same_type


def test__save_attributes__registers_dataset_fits_in_database(masked_imaging_7x7, tmp_path):
    import numpy as np

    from autofit.aggregator.search_output import SearchOutput
    from autofit.database import Fit, Fits, open_database
    from autogalaxy.aggregator import agg_util
    from autolens.aggregator import _imaging_from

    analysis = al.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    directory_paths = af.DirectoryPaths(
        name="directory", path_prefix=str(tmp_path), is_identifier_in_paths=False
    )
    analysis.save_attributes(paths=directory_paths)
    directory_fit = SearchOutput(directory_paths.output_path)
    (directory_dataset,) = _imaging_from(fit=directory_fit)

    with open_database(str(tmp_path / "fits.sqlite")) as session:
        database_paths = af.DatabasePaths(
            session=session,
            name="database",
            path_prefix=str(tmp_path),
            is_identifier_in_paths=False,
        )
        analysis.save_attributes(paths=database_paths)
        fit_id = database_paths.fit.id
        session.commit()
        session.expunge_all()
        resumed_paths = af.DatabasePaths(
            session=session,
            name="database",
            path_prefix=str(tmp_path),
            is_identifier_in_paths=False,
        )
        analysis.save_attributes(paths=resumed_paths)
        session.commit()
        assert session.query(Fits).count() == 1
        database_fit = session.get(Fit, fit_id)

        with (
            database_fit.value("dataset") as database_hdus,
            directory_fit.value("dataset") as directory_hdus,
        ):
            assert [hdu.name for hdu in database_hdus] == [
                hdu.name for hdu in directory_hdus
            ]
            for database_hdu, directory_hdu in zip(database_hdus, directory_hdus):
                np.testing.assert_array_equal(database_hdu.data, directory_hdu.data)

        mask, _ = agg_util.mask_header_from(fit=database_fit)
        directory_mask, _ = agg_util.mask_header_from(fit=directory_fit)
        np.testing.assert_array_equal(mask.array, directory_mask.array)
        assert mask.pixel_scales == directory_mask.pixel_scales
        assert mask.origin == directory_mask.origin

        (database_dataset,) = _imaging_from(fit=database_fit)

    np.testing.assert_array_equal(
        database_dataset.data.array, directory_dataset.data.array
    )
    np.testing.assert_array_equal(
        database_dataset.noise_map.array, directory_dataset.noise_map.array
    )
    np.testing.assert_array_equal(
        database_dataset.psf.kernel.array, directory_dataset.psf.kernel.array
    )


def test__dataset_without_psf__save_attributes_and_visualize(
    imaging_7x7, tmp_path, plot_patch
):
    from autofit.aggregator.search_output import SearchOutput
    from autolens.aggregator import _imaging_from

    masked_imaging = al.Imaging(
        data=imaging_7x7.data, noise_map=imaging_7x7.noise_map
    ).apply_mask(
        mask=al.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.5)
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=al.Galaxy(
                redshift=0.5,
                bulge=al.lp_operated.Sersic(intensity=0.1),
                mass=al.mp.IsothermalSph(einstein_radius=1.0),
            ),
            source=al.Galaxy(redshift=1.0, bulge=al.lp.Sersic(intensity=0.1)),
        )
    )

    analysis = al.AnalysisImaging(dataset=masked_imaging, use_jax=False)

    paths = af.DirectoryPaths(
        name="fit", path_prefix=str(tmp_path), is_identifier_in_paths=False
    )

    analysis.save_attributes(paths=paths)

    (dataset,) = _imaging_from(fit=SearchOutput(paths.output_path))

    assert dataset.psf is None
    assert np.array_equal(dataset.data.array, masked_imaging.data.array)
    assert np.array_equal(
        dataset.grids.pixelization.over_sample_size.array,
        masked_imaging.grids.pixelization.over_sample_size.array,
    )

    analysis.visualize_before_fit(paths=paths, model=model)
    analysis.visualize(
        paths=paths,
        instance=model.instance_from_prior_medians(),
        during_analysis=False,
    )

    assert str(paths.image_path / "dataset.png") in plot_patch.paths
    assert str(paths.image_path / "fit.png") in plot_patch.paths


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        lambda: {"bulge": al.lp_linear.Sersic},
        lambda: {"bulge": al.lmp_linear.Sersic},
        lambda: {
            "bulge": af.Model(
                al.lp_basis.Basis, profile_list=[af.Model(al.lp_linear.Gaussian)]
            )
        },
        lambda: {
            "pixelization": af.Model(
                al.Pixelization,
                mesh=al.mesh.RectangularUniform(shape=(3, 3)),
                regularization=al.reg.Constant,
            )
        },
    ],
)
def test__modify_before_fit__no_psf__linear_model_raises(imaging_7x7, source, use_jax):
    if use_jax:
        pytest.importorskip("jax")

    dataset = al.Imaging(data=imaging_7x7.data, noise_map=imaging_7x7.noise_map)

    def modify_before_fit(**kwargs):
        model = af.Collection(
            galaxies=af.Collection(
                lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.IsothermalSph),
                source=af.Model(al.Galaxy, redshift=1.0, **kwargs),
            )
        )
        al.AnalysisImaging(
            dataset=dataset,
            use_jax=use_jax,
            raise_inversion_positions_likelihood_exception=False,
        ).modify_before_fit(paths=af.DirectoryPaths(), model=model)

    # The likelihood would raise a `FitException` for every sample, so a search would never end.
    with pytest.raises(exc.AnalysisException, match="without a PSF") as error:
        modify_before_fit(**source())

    assert not isinstance(error.value, af.exc.FitException)

    modify_before_fit(bulge=al.lp.Sersic, operated=al.lp_operated.Gaussian)
