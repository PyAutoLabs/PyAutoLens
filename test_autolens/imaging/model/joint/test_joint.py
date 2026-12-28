"""
Joint fits of a lens model to several imaging datasets (`FitImagingJoint`, `AnalysisImagingJoint`).

The witnesses:

- one dataset: the joint analysis returns the figure of merit of `AnalysisImaging` (numpy and JAX);
- three exposures with offsets and roll: the joint fit equals one inversion of the stacked mapping matrices;
- a mass, shear or redshift which is not shared (R5.2), a free reference offset (R5.1) and mismatched meshes raise;
- a joint analysis leading a factor graph gives its mesh to an interferometer factor.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
import autoarray as aa
import autolens as al

from autoarray.fit import fit_util
from autoarray.inversion.inversion.imaging.mapping import InversionImagingMapping
from autolens.imaging.model.joint import joint_model_check

PIXEL_SCALE = 0.2
SHAPE = (17, 17)

# The mapping formalism (no lazily built sparse operator), so children can be compared with a stacked mapping matrix,
# and border relocation on, so the mesh is relocated once against the reference's traced border.
SETTINGS = al.Settings(lazy_sparse_operator="off", use_border_relocator=True)

# (grid_offset, grid_rotation_angle) of every exposure; the first is the reference.
TRANSFORMS = [((0.0, 0.0), 0.0), ((0.03, -0.05), 20.0), ((-0.07, 0.02), -7.0)]

SOURCE_PATH = str(("galaxies", "source"))


RECTANGULAR_FAMILY = [
    "RectangularUniform",
    "RectangularBilinearAdaptDensity",
    "RectangularBilinearAdaptImage",
    "RectangularRTUAdaptDensity",
    "RectangularRTUAdaptImage",
]


# ===================================================================
# Datasets and models
# ===================================================================


def _imaging(seed=0, sigma=0.15, noise=0.1):
    """
    A small imaging dataset of a ring whose data, noise map and PSF differ from one `seed` / input to the next.
    """
    rng = np.random.default_rng(seed)

    grid = aa.Grid2D.uniform(shape_native=SHAPE, pixel_scales=PIXEL_SCALE)
    y, x = np.asarray(grid.array).T

    image = (
        3.0
        * np.exp(-0.5 * (np.sqrt(y**2 + x**2) - 0.8) ** 2 / 0.2**2)
        * (1.0 + 0.5 * np.sign(x))
    )
    noise_map = noise * rng.uniform(0.8, 1.2, size=image.size)

    dataset = al.Imaging(
        data=al.Array2D.no_mask(
            values=image + rng.normal(0.0, noise_map),
            shape_native=SHAPE,
            pixel_scales=PIXEL_SCALE,
        ),
        noise_map=al.Array2D.no_mask(
            values=noise_map, shape_native=SHAPE, pixel_scales=PIXEL_SCALE
        ),
        psf=al.Convolver.from_gaussian(
            shape_native=(3, 3), pixel_scales=PIXEL_SCALE, sigma=sigma, normalize=True
        ),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    )

    return dataset.apply_mask(
        mask=al.Mask2D.circular(
            shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=1.4
        )
    )


def _dataset_list():
    return [
        _imaging(seed=0, sigma=0.15, noise=0.1),
        _imaging(seed=1, sigma=0.2, noise=0.15),
        _imaging(seed=2, sigma=0.25, noise=0.12),
    ]


def _mesh_grid(dataset):
    """
    An overlaid mesh and two points outside the mask, which trace beyond the border so are relocated to it.
    """
    mesh_grid = al.image_mesh.Overlay(shape=(6, 6)).image_plane_mesh_grid_from(
        mask=dataset.mask
    )
    return al.Grid2DIrregular([*mesh_grid.in_list, (1.7, 0.2), (-0.5, -1.75)])


PIXELS = len(_mesh_grid(_imaging()))


def _adapt_images(dataset):
    return al.AdaptImages(
        galaxy_name_image_dict={SOURCE_PATH: dataset.data},
        galaxy_name_image_plane_mesh_grid_dict={SOURCE_PATH: _mesh_grid(dataset)},
    )


def _base_model(kind="pixelized", mesh=None, regularization=al.reg.Constant):
    """
    The model of one dataset: a lens with a free mass, shear and linear bulge, and a source which is pixelized, a
    linear light profile or an ordinary light profile.
    """
    if kind == "pixelized":
        source = {
            "pixelization": af.Model(
                al.Pixelization,
                mesh=mesh if mesh is not None else al.mesh.Delaunay(pixels=PIXELS),
                regularization=regularization,
            )
        }
    else:
        source = {
            "bulge": af.Model(al.lp_linear.Sersic if kind == "linear" else al.lp.Sersic)
        }

    mass = af.Model(al.mp.Isothermal)
    mass.centre = (0.03, -0.02)
    mass.einstein_radius = af.UniformPrior(lower_limit=0.6, upper_limit=1.0)

    # The source is listed first, so the plane order of the inversion is not the model order.
    return af.Collection(
        galaxies=af.Collection(
            source=af.Model(al.Galaxy, redshift=1.0, **source),
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                bulge=af.Model(
                    al.lp.Sersic if kind == "parametric" else al.lp_linear.Sersic
                ),
                mass=mass,
                shear=af.Model(al.mp.ExternalShear),
            ),
        ),
        dataset_model=af.Model(al.DatasetModel),
    )


def _mesh(name):
    if name == "Delaunay":
        return al.mesh.Delaunay(pixels=PIXELS)

    return getattr(al.mesh, name)(shape=(5, 5))


def _joint_model(base, total):
    per_dataset = [base.copy() for _ in range(total)]

    for index in range(1, total):
        offset, angle = TRANSFORMS[index]
        per_dataset[index].dataset_model.grid_offset = offset
        per_dataset[index].dataset_model.grid_rotation_angle = angle

    return af.Collection(datasets=af.Collection(*per_dataset))


def _light_and_mass_base_model(**kwargs):
    """
    A model whose lens bulge is a linear light and mass profile, so its light is solved for by the inversion of every
    dataset and its mass is part of the lens model they share.
    """
    base = _base_model(**kwargs)

    base.galaxies.lens.bulge = af.Model(
        al.lmp_linear.Sersic,
        centre=(0.02, 0.01),
        effective_radius=0.5,
        sersic_index=2.0,
        mass_to_light_ratio=af.UniformPrior(lower_limit=0.0, upper_limit=0.2),
    )

    return base


def _colour_model():
    """
    A free colour regularization between two bands.
    """
    return af.Collection(
        source=af.Model(
            al.reg.ColourDifference,
            flux_scale_list=[1.0, af.UniformPrior(lower_limit=0.5, upper_limit=2.0)],
        )
    )


def _joint_analysis(dataset_list, adapt=True, use_jax=False, **kwargs):
    return al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        adapt_images_list=(
            [_adapt_images(dataset_list[0])] + [None] * (len(dataset_list) - 1)
            if adapt
            else None
        ),
        settings=SETTINGS,
        use_jax=use_jax,
        raise_inversion_positions_likelihood_exception=False,
        **kwargs,
    )


def _rel(value, expected):
    value, expected = np.asarray(value), np.asarray(expected)
    return float(np.max(np.abs(value - expected)) / np.max(np.abs(expected)))


def _mapper(fit):
    return fit.inversion.cls_list_from(cls=aa.Mapper)[0]


# ===================================================================
# 1. One dataset equals `AnalysisImaging`
# ===================================================================


def _positions_likelihood():
    # The threshold is small enough that the penalty applies.
    return al.PositionsLH(
        positions=al.Grid2DIrregular([(1.0, 0.1), (-0.4, 0.5)]), threshold=1.0e-3
    )


@pytest.mark.parametrize("kind", ["pixelized", "linear", "parametric"])
def test__one_dataset__equals_analysis_imaging(kind):
    dataset = _imaging()
    adapt = kind == "pixelized"

    model = _joint_model(_base_model(kind=kind), total=1)
    positions_likelihood_list = [_positions_likelihood()]

    single = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=_adapt_images(dataset) if adapt else None,
        positions_likelihood_list=positions_likelihood_list,
        settings=SETTINGS,
        use_jax=False,
    )
    joint = _joint_analysis(
        [dataset], adapt=adapt, positions_likelihood_list=positions_likelihood_list
    )
    joint.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()

    expected = single.log_likelihood_function(instance=instance.datasets[0])
    value = joint.log_likelihood_function(instance=instance)

    assert single.log_likelihood_penalty_from(instance=instance.datasets[0]) > 1.0
    assert _rel(value, expected) <= 1.0e-10


def test__positions_likelihood__subhalo_is_the_same_in_every_dataset():
    base = _base_model(kind="linear")
    base.galaxies.subhalo = af.Model(
        al.Galaxy,
        redshift=0.7,
        mass=af.Model(al.mp.IsothermalSph, centre=(0.4, 0.3), einstein_radius=0.01),
    )
    model = _joint_model(base, total=2)

    centre_list = []

    for positions_likelihood_list in (None, [_positions_likelihood()]):
        analysis = _joint_analysis(
            _dataset_list()[:2],
            adapt=False,
            positions_likelihood_list=positions_likelihood_list,
        )
        analysis.modify_before_fit(paths=None, model=model)

        instance = model.instance_from_prior_medians()

        # The penalty makes a tracer of the reference dataset's instance before the fit does.
        analysis.log_likelihood_penalty_from(instance=instance.datasets[0])

        fit = analysis.fit_from(instance=instance)

        centre_list += [
            galaxy.mass.centre
            for tracer in fit.tracer_list
            for galaxy in tracer.galaxies
            if galaxy.redshift == 0.7
        ]

    # Its centre is ray-traced to its redshift, once, with or without the penalty.
    assert len(centre_list) == 4
    assert centre_list[0] != (0.4, 0.3)
    assert all(centre == centre_list[0] for centre in centre_list)


def test__one_dataset__jax__equals_analysis_imaging():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset = _imaging()

    # `Constant` builds Delaunay neighbours with scipy, which JAX cannot trace; the split scheme can.
    model = _joint_model(_base_model(regularization=al.reg.ConstantSplit), total=1)
    single_model = model.datasets[0]

    single = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=_adapt_images(dataset),
        settings=SETTINGS,
        use_jax=True,
    )
    joint = _joint_analysis([dataset], use_jax=True)
    joint.modify_before_fit(paths=None, model=model)

    vector = jnp.asarray(model.physical_values_from_prior_medians)

    expected = jax.jit(
        lambda v: single.log_likelihood_function(
            single_model.instance_from_vector(vector=v, xp=jnp)
        )
    )(vector)
    value = jax.jit(
        lambda v: joint.log_likelihood_function(
            model.instance_from_vector(vector=v, xp=jnp)
        )
    )(vector)

    assert np.isfinite(expected)
    assert _rel(value, expected) <= 1.0e-8


JAX_KINDS = [
    "one_band",
    "colour",
    "rectangular",
    "rectangular_colour",
    "light_and_mass_bands",
]


@pytest.fixture(name="jax_subprocess", scope="module")
def make_jax_subprocess():
    """
    Every kind of `test__jax__three_exposures__in_this_process`, run by one subprocess: starting it costs as much as the
    checks of a kind.

    They need a subprocess because `register_model` registers `Galaxy` and the profiles as pytrees, which JAX cannot
    undo and which breaks the `PointSolver` tests run after it (see `test_analysis_point_gradient_mode.py`).
    """
    pytest.importorskip("jax")

    return subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys, pytest; sys.exit(pytest.main(['-q', '-rA', '-p', 'no:cacheprovider', "
            f"{__file__ + '::test__jax__three_exposures__in_this_process'!r}]))",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYAUTO_TEST_JOINT_JAX": "1"},
    )


@pytest.mark.parametrize("kind", JAX_KINDS)
def test__jax__three_exposures__equal_numpy_and_do_not_retrace(kind, jax_subprocess):
    passed = [
        line
        for line in jax_subprocess.stdout.splitlines()
        if line.startswith("PASSED ") and line.endswith(f"[{kind}]")
    ]

    assert len(passed) == 1, (
        jax_subprocess.stdout[-4000:] + jax_subprocess.stderr[-4000:]
    )


@pytest.mark.skipif(
    "PYAUTO_TEST_JOINT_JAX" not in os.environ,
    reason="run in a subprocess by test__jax__three_exposures__equal_numpy_and_do_not_retrace",
)
@pytest.mark.parametrize("kind", JAX_KINDS)
def test__jax__three_exposures__in_this_process(kind):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from autofit.jax.pytrees import enable_pytrees, register_model

    if "rectangular" in kind:
        base = _base_model(
            mesh=al.mesh.RectangularRTUAdaptImage(shape=(5, 5)),
            regularization=al.reg.ConstantZeroth,
        )
    elif "light_and_mass" in kind:
        base = _light_and_mass_base_model(regularization=al.reg.ConstantSplit)
    else:
        base = _base_model(regularization=al.reg.ConstantSplit)

    model = _joint_model(base, total=3)
    band_list = ["g", "r", "r"] if "bands" in kind else None

    if "colour" in kind:
        band_list = ["g", "r", "r"]
        model.cross_regularization = _colour_model()

    enable_pytrees()
    register_model(model)

    analysis_np = _joint_analysis(_dataset_list(), band_list=band_list)
    analysis_np.modify_before_fit(paths=None, model=model)

    analysis = _joint_analysis(_dataset_list(), use_jax=True, band_list=band_list)
    analysis.modify_before_fit(paths=None, model=model)

    traces = []

    def fit_and_value_from(vector):
        traces.append(1)
        instance = model.instance_from_vector(vector=vector, xp=jnp)
        return (
            analysis.fit_from(instance),
            analysis.log_likelihood_function(instance),
        )

    # One program for both, whose calculations are the same, takes half as long to compile as one for each.
    jitted = jax.jit(fit_and_value_from)

    vector = np.asarray(model.physical_values_from_prior_medians)

    # The whole fit crosses the `jax.jit` boundary, then is evaluated outside of it.
    fit, value = jitted(jnp.asarray(vector))
    jitted(jnp.asarray(vector * 1.01))

    assert len(traces) == 1
    assert isinstance(fit, al.FitImagingJoint)

    expected = analysis_np.log_likelihood_function(
        model.instance_from_vector(vector=vector)
    )

    assert _rel(value, expected) <= 1.0e-6
    assert _rel(fit.log_evidence, expected) <= 1.0e-6


@pytest.mark.parametrize("name", ["Delaunay", "RectangularBilinearAdaptDensity"])
def test__colour__couples_the_source_of_every_band(name):
    model = _joint_model(
        _base_model(mesh=_mesh(name), regularization=al.reg.ConstantZeroth(1.0, 0.5)),
        total=3,
    )

    def fit_from(coefficient):
        if coefficient is not None:
            model.cross_regularization = af.Collection(
                source=al.reg.ColourDifference(coefficient, [1.0, 1.5])
            )

        analysis = _joint_analysis(_dataset_list(), band_list=["g", "r", "r"])
        analysis.modify_before_fit(paths=None, model=model)

        return analysis.fit_from(model.instance_from_prior_medians())

    independent = fit_from(None)
    zero = fit_from(0.0)
    large = fit_from(1.0e10)

    assert [route.name for route in zero.solve_plan.route_list] == ["coupled_dense"]
    assert _rel(zero.log_evidence, independent.log_evidence) <= 1.0e-8

    source_dict = large.source_reconstruction_dict

    assert np.max(source_dict["g"]) > 0.1
    assert _rel(source_dict["r"], 1.5 * source_dict["g"]) <= 1.0e-6


# ===================================================================
# 2. Three exposures equal the stacked mapping matrix
# ===================================================================


class _Stacked(InversionImagingMapping):
    """
    One mapping inversion of the data of many: their operated mapping matrices stacked row-wise.
    """

    def __init__(self, inversion_list, settings):
        def stacked(name):
            values = np.concatenate(
                [np.asarray(getattr(inv, name).array) for inv in inversion_list]
            )
            return aa.Array2D.no_mask(
                values=values, shape_native=(len(values), 1), pixel_scales=1.0
            )

        super().__init__(
            dataset=aa.DatasetInterface(
                data=stacked("data"), noise_map=stacked("noise_map")
            ),
            linear_obj_list=inversion_list[0].linear_obj_list,
            settings=settings,
        )

        self._operated_mapping_matrix_list = [
            np.vstack(matrices)
            for matrices in zip(
                *[inv.operated_mapping_matrix_list for inv in inversion_list]
            )
        ]

    @property
    def operated_mapping_matrix_list(self):
        return self._operated_mapping_matrix_list


@pytest.mark.parametrize("name", ["Delaunay", *RECTANGULAR_FAMILY])
def test__three_exposures__offsets_and_roll__equal_stacked_mapping_matrix(name):
    model = _joint_model(_base_model(mesh=_mesh(name)), total=3)

    analysis = _joint_analysis(_dataset_list())
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()
    fit = analysis.fit_from(instance=instance)

    assert fit.solve_plan is analysis.solve_plan
    assert [route.name for route in fit.solve_plan.route_list] == ["summed"]

    inversion_list = fit.inversion.inversion_list

    for inversion in inversion_list:
        assert type(inversion) is InversionImagingMapping

    # Every dataset maps onto the one mesh, the reference's, which its border relocates.
    mesh_list = [
        inversion.cls_list_from(cls=aa.Mapper)[0].source_plane_mesh_grid
        for inversion in inversion_list
    ]
    assert all(mesh is mesh_list[0] for mesh in mesh_list)

    single = al.AnalysisImaging(
        dataset=analysis.dataset_list[0],
        adapt_images=analysis.adapt_images_list[0],
        settings=SETTINGS,
        use_jax=False,
    ).fit_from(instance=instance.datasets[0])

    assert np.array_equal(
        mesh_list[0].array, _mapper(single).source_plane_mesh_grid.array
    )

    if name == "Delaunay":
        assert not np.allclose(
            mesh_list[0].array,
            single.tracer_to_inversion.traced_mesh_grid_pg_list[1][0],
        )

    stacked = _Stacked(inversion_list=inversion_list, settings=SETTINGS)

    mapped = stacked.operated_mapping_matrix @ stacked.reconstruction
    noise_map = np.asarray(stacked.noise_map.array)

    expected = fit_util.log_evidence_from(
        chi_squared=np.sum(
            ((np.asarray(stacked.data.array) - mapped) / noise_map) ** 2
        ),
        regularization_term=stacked.regularization_term,
        log_curvature_regularization_term=stacked.log_det_curvature_reg_matrix_term,
        log_regularization_term=stacked.log_det_regularization_matrix_term,
        noise_normalization=np.sum(np.log(2.0 * np.pi * noise_map**2)),
    )

    assert _rel(fit.inversion.reconstruction, stacked.reconstruction) <= 1.0e-10
    assert _rel(fit.log_evidence, expected) <= 1.0e-10

    # Each dataset's fit uses the joint solution, and its own log evidence points to the joint fit's.
    for single_fit, view in zip(fit.fit_list, fit.inversion.inversion_view_list):
        assert single_fit.inversion is view

    with pytest.raises(aa.exc.InversionException, match="FitImagingJoint.log_evidence"):
        fit.fit_list[1].log_evidence


def test__keys_follow_each_inversion__plane_by_plane():
    """
    The keys of the plan follow the order of every dataset's `linear_obj_list`, which is by plane, not model order.
    """
    basis = af.Model(
        al.lp_basis.Basis,
        profile_list=[
            al.lp_linear.Gaussian(sigma=0.3),
            al.lp_linear.Gaussian(sigma=0.6),
        ],
    )
    base = _base_model()
    base.galaxies.source.bulge = af.Model(al.lp_linear.Sersic)
    base.galaxies.satellite = af.Model(al.Galaxy, redshift=0.5, bulge=basis)

    model = _joint_model(base, total=2)

    analysis = _joint_analysis(_dataset_list()[:2])
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()
    fit = analysis.fit_from(instance=instance)

    assert [key[1:] for key in analysis.solve_plan.key_list_list[0]] == [
        (("galaxies", "lens"), 0),
        (("galaxies", "satellite"), 0),
        (("galaxies", "source"), 0),
        (("galaxies", "source"), 1),
    ]

    for key_list, single_fit, dataset_instance in zip(
        analysis.solve_plan.key_list_list, fit.fit_list, instance.datasets
    ):
        view = single_fit.inversion

        assert len(key_list) == len(view.linear_obj_list)

        for key, linear_obj in zip(key_list, view.linear_obj_list):
            galaxy = view.linear_obj_galaxy_dict[linear_obj]
            assert galaxy is getattr(dataset_instance.galaxies, key[1][1])

    assert np.isfinite(fit.figure_of_merit)


def test__free_redshift__plan_follows_the_plane_order_of_the_instance():
    base = _base_model(kind="linear")
    base.galaxies.satellite = af.Model(
        al.Galaxy,
        redshift=af.UniformPrior(lower_limit=0.1, upper_limit=0.7),
        bulge=af.Model(al.lp_linear.Exponential),
    )
    model = _joint_model(base, total=2)

    analysis = _joint_analysis(_dataset_list()[:2], adapt=False)
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()

    # The satellite is in front of the lens at the prior medians, and behind it here.
    for dataset_instance in instance.datasets:
        dataset_instance.galaxies.satellite.redshift = 0.6

    fit = analysis.fit_from(instance=instance)

    assert [key[1][1] for key in analysis.solve_plan.key_list_list[0]] == [
        "satellite",
        "lens",
        "source",
    ]
    assert [key[1][1] for key in fit.solve_plan.key_list_list[0]] == [
        "lens",
        "satellite",
        "source",
    ]


def test__two_bands__equal_separate_fits_on_the_shared_mesh():
    base = _base_model()
    model = _joint_model(base, total=2)

    coefficient = af.LogUniformPrior(lower_limit=1.0e-2, upper_limit=1.0e3)
    model.datasets[1].galaxies.source.pixelization.regularization.coefficient = (
        coefficient
    )

    analysis = _joint_analysis(_dataset_list()[:2], band_list=["g", "r"])
    analysis.modify_before_fit(paths=None, model=model)

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    expected = sum(
        al.FitImaging(
            dataset=fit.dataset_list[index],
            tracer=fit.tracer_list[index],
            dataset_model=fit.dataset_model_list[index],
            settings=SETTINGS,
            preloads=fit.reference_preloads,
        ).log_evidence
        for index in range(2)
    )

    assert _rel(fit.log_evidence, expected) <= 1.0e-10
    assert set(fit.source_reconstruction_dict) == {"g", "r"}


@pytest.mark.parametrize("kind", ["linear", "pixelized"])
def test__linear_light_and_mass_profile__one_mass_and_an_intensity_per_band(kind):
    """
    Every linear light profile object has its own `pytree_token`, which is not a parameter so must not be compared
    between datasets.
    """
    model = _joint_model(_light_and_mass_base_model(kind=kind), total=3)

    band_list = ["g", "r", "r"]
    joint_model_check(model=model, band_list=band_list)

    dataset_list = _dataset_list()

    analysis = _joint_analysis(
        dataset_list, adapt=kind == "pixelized", band_list=band_list
    )
    analysis.modify_before_fit(paths=None, model=model)
    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    grid = al.Grid2DIrregular([(1.0, 0.2), (-0.4, 0.9)])
    deflections = [
        tracer.deflections_yx_2d_from(grid=grid).array for tracer in fit.tracer_list
    ]
    assert (deflections[0] == deflections[1]).all()
    assert (deflections[0] == deflections[2]).all()

    bulge_list = [tracer.galaxies[1].bulge for tracer in fit.tracer_list]
    assert np.all(bulge_list[0].deflections_yx_2d_from(grid=grid).array != 0.0)

    intensity_list = [
        dataset_fit.linear_light_profile_intensity_dict[bulge]
        for dataset_fit, bulge in zip(fit.fit_list, bulge_list)
    ]
    # The tracer of the result has the solved intensities and the mass that was fitted.
    for dataset_fit, tracer, intensity in zip(
        fit.fit_list, fit.tracer_list, intensity_list
    ):
        result_tracer = dataset_fit.tracer_linear_light_profiles_to_light_profiles

        assert result_tracer.galaxies[1].bulge.intensity == intensity
        assert (
            result_tracer.deflections_yx_2d_from(grid=grid).array
            == tracer.deflections_yx_2d_from(grid=grid).array
        ).all()

    assert np.isfinite(fit.figure_of_merit)
    assert np.all(np.abs(intensity_list) > 1.0e-3)
    assert intensity_list[0] != pytest.approx(intensity_list[1], rel=1.0e-3)
    assert intensity_list[1] == intensity_list[2]


def test__linear_light_and_mass_profile__unshared_mass_to_light_ratio_raises():
    model = _joint_model(_light_and_mass_base_model(kind="linear"), total=2)
    model.datasets[1].galaxies.lens.bulge.mass_to_light_ratio = af.UniformPrior(
        lower_limit=0.0, upper_limit=2.0
    )

    with pytest.raises(al.exc.AnalysisException) as error:
        joint_model_check(model=model, band_list=[0, 1])

    assert "galaxies.lens.bulge.mass_to_light_ratio differs" in str(error.value)


# ===================================================================
# 3. Errors
# ===================================================================


@pytest.mark.parametrize(
    "path, prior",
    [
        (("mass", "einstein_radius"), (0.5, 1.2)),
        (("shear", "gamma_1"), (-0.1, 0.1)),
        (("redshift",), (0.3, 0.6)),
    ],
)
@pytest.mark.parametrize("band_list", [None, [0, 1]])
def test__r5_2__unshared_lens_model_raises_within_and_across_bands(
    path, prior, band_list
):
    model = _joint_model(_base_model(), total=2)

    joint_model_check(model=model, band_list=band_list)

    lens = model.datasets[1].galaxies.lens
    parent = getattr(lens, path[0]) if len(path) > 1 else lens
    setattr(parent, path[-1], af.UniformPrior(*prior))

    with pytest.raises(al.exc.AnalysisException) as error:
        _joint_analysis(_dataset_list()[:2], band_list=band_list).modify_before_fit(
            paths=None, model=model
        )

    assert ".".join(("galaxies", "lens", *path)) in str(error.value)
    assert "datasets 0 and 1" in str(error.value)
    assert "R5.2" in str(error.value)


def test__r5_2__fixed_lens_values_which_differ_raise():
    model = _joint_model(_base_model(), total=2)
    model.datasets[1].galaxies.source.redshift = 2.0

    with pytest.raises(al.exc.AnalysisException, match="galaxies.source.redshift"):
        joint_model_check(model=model, band_list=[0, 1])

    base = _base_model()
    base.galaxies.lens.mass = al.mp.Isothermal(einstein_radius=0.8)
    model = _joint_model(base, total=2)
    model.datasets[1].galaxies.lens.mass = al.mp.Isothermal(einstein_radius=0.9)

    with pytest.raises(al.exc.AnalysisException, match="mass.einstein_radius"):
        joint_model_check(model=model)


@pytest.mark.parametrize("in_collection", [False, True])
def test__r5_2__shared_mass_field(in_collection):
    """
    A shear held in a `MassField` gives the same fit as one held in the lens galaxy, and must also be shared.
    """

    def field_from(gamma_1):
        return al.MassField(
            redshift=0.5, shear=al.mp.ExternalShear(gamma_1=gamma_1, gamma_2=-0.02)
        )

    def fields_from(field):
        return af.Collection(field=field) if in_collection else field

    dataset_list = _dataset_list()[:2]

    base = _base_model()
    base.galaxies.lens.shear = al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02)

    model = _joint_model(base, total=2)
    analysis = _joint_analysis(dataset_list).modify_before_fit(paths=None, model=model)
    expected = analysis.log_likelihood_function(model.instance_from_prior_medians())

    base = _base_model()
    del base.galaxies.lens.shear
    base.fields = fields_from(
        af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear))
    )

    model = _joint_model(base, total=2)
    joint_model_check(model=model)

    model.datasets[1].fields = fields_from(
        af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear))
    )

    with pytest.raises(al.exc.AnalysisException, match="shear.gamma_1"):
        joint_model_check(model=model)

    base.fields = fields_from(field_from(gamma_1=0.03))
    model = _joint_model(base, total=2)
    analysis = _joint_analysis(dataset_list).modify_before_fit(paths=None, model=model)

    assert analysis.log_likelihood_function(
        model.instance_from_prior_medians()
    ) == pytest.approx(expected, rel=1.0e-10)

    model.datasets[1].fields = fields_from(field_from(gamma_1=0.04))

    with pytest.raises(al.exc.AnalysisException, match="shear.gamma_1"):
        joint_model_check(model=model)


def _cosmology_model(cosmology_0, cosmology_1):
    """
    A joint model of two datasets, each with its own cosmology (`None` for a model without one).
    """
    model = _joint_model(_base_model(), total=2)

    for dataset_model, cosmology in zip(model.datasets, (cosmology_0, cosmology_1)):
        if cosmology is not None:
            dataset_model.cosmology = cosmology

    return model


class _ScaledCosmology(al.cosmo.FlatLambdaCDM):
    """
    A cosmology with the parameters of `FlatLambdaCDM` but other distances.
    """

    def angular_diameter_distance_kpc_z1z2(self, z1, z2, n_steps=8193, xp=np):
        return 2.0 * super().angular_diameter_distance_kpc_z1z2(z1, z2, n_steps, xp)


@pytest.mark.parametrize(
    "cosmology_0, cosmology_1, name, value_0, value_1",
    [
        (
            al.cosmo.FlatLambdaCDM(Om0=0.3),
            al.cosmo.FlatLambdaCDM(Om0=0.5),
            "Om0",
            "0.3",
            "0.5",
        ),
        # A model without a cosmology is fitted with that of the analysis, by default `Planck18`.
        (None, al.cosmo.FlatLambdaCDM(H0=70.0), "H0", "67.66", "70.0"),
        (al.cosmo.FlatLambdaCDM(H0=70.0), None, "H0", "70.0", "67.66"),
        (
            al.cosmo.FlatLambdaCDM(),
            _ScaledCosmology(),
            "__class__",
            "FlatLambdaCDM",
            "_ScaledCosmology",
        ),
    ],
)
@pytest.mark.parametrize("band_list", [None, [0, 1]])
def test__r5_2__fixed_cosmologies_which_differ_raise(
    cosmology_0, cosmology_1, name, value_0, value_1, band_list
):
    model = _cosmology_model(cosmology_0, cosmology_1)

    with pytest.raises(al.exc.AnalysisException) as error:
        joint_model_check(model=model, band_list=band_list)

    message = str(error.value)

    assert f"cosmology.{name} differs between datasets 0 and 1" in message
    assert value_0 in message.split(f"datasets.0.cosmology.{name} is ")[1]
    assert value_1 in message.split(f"datasets.1.cosmology.{name} is ")[1]
    assert "R5.2" in message


def test__r5_2__fixed_cosmologies_which_are_the_same_pass():
    planck = al.cosmo.Planck18()
    planck_parameters = al.cosmo.FlatLambdaCDM(
        H0=67.66,
        Om0=np.float64(0.30966),
        Tcmb0=np.array(2.7255),
        Neff=3.046,
        m_nu=np.array(0.06),
        Ob0=0.04897,
    )

    # A cosmology which has computed distances is still the same one.
    used = al.cosmo.Planck18()
    used.kpc_per_arcsec_from(redshift=0.5)

    for cosmology_0, cosmology_1 in [
        (planck, planck),
        (planck, al.cosmo.Planck18()),
        (planck, used),
        (planck, None),
        (None, al.cosmo.Planck18),
        (al.cosmo.Planck18, planck),
        (planck, planck_parameters),
        (al.cosmo.FlatLambdaCDM(Om0=0.5), al.cosmo.FlatLambdaCDM(Om0=0.5)),
        (_ScaledCosmology(), _ScaledCosmology()),
    ]:
        joint_model_check(model=_cosmology_model(cosmology_0, cosmology_1))


def test__r5_2__model_without_cosmology_has_that_of_the_analysis():
    """
    The analysis passes its cosmology to the check, so a dataset whose model has none is compared with that.
    """
    cosmology = al.cosmo.FlatLambdaCDM(Om0=0.5)

    model = _cosmology_model(None, al.cosmo.FlatLambdaCDM(Om0=0.5))
    joint_model_check(model=model, cosmology=cosmology)

    analysis = _joint_analysis(_dataset_list()[:2], cosmology=cosmology)
    analysis.modify_before_fit(paths=None, model=model)

    with pytest.raises(al.exc.AnalysisException, match="cosmology.H0"):
        analysis.modify_before_fit(
            paths=None, model=_cosmology_model(None, al.cosmo.Planck15())
        )


@pytest.mark.parametrize(
    "mass_0, mass_1",
    [
        (al.mp.NFW, al.mp.gNFW),
        (
            lambda: al.lp_basis.Basis([al.mp.NFW()]),
            lambda: al.lp_basis.Basis([al.mp.gNFW()]),
        ),
    ],
)
def test__r5_2__fixed_mass_profiles_of_different_classes_raise(mass_0, mass_1):
    """
    An `NFW` and a `gNFW` hold the same parameters.
    """
    base = _base_model()
    base.galaxies.lens.mass = mass_0()
    model = _joint_model(base, total=2)

    joint_model_check(model=model)

    model.datasets[1].galaxies.lens.mass = mass_1()

    with pytest.raises(al.exc.AnalysisException) as error:
        joint_model_check(model=model, band_list=[0, 1])

    assert "galaxies.lens.mass" in str(error.value)
    assert "__class__ differs between datasets 0 and 1" in str(error.value)
    assert "nfw.NFW'" in str(error.value)
    assert "gnfw.gNFW'" in str(error.value)


@pytest.mark.parametrize(
    "mass_0, mass_1",
    [
        (al.mp.Isothermal(einstein_radius=0.8), al.mp.Isothermal(einstein_radius=0.8)),
        (al.mp.NFWMCRLudlowSph(), al.mp.NFWMCRLudlowSph()),
        # A subclass which fixes a parameter, and a profile whose light may differ between bands.
        (al.mp.Exponential(), al.mp.Sersic(sersic_index=1.0)),
        (al.lmp.Sersic(), al.mp.Sersic()),
        (
            af.Model(
                al.mp.Isothermal,
                centre=(0.0, 0.0),
                ell_comps=(0.0, 0.0),
                einstein_radius=np.float64(0.8),
            ),
            al.mp.Isothermal(einstein_radius=0.8),
        ),
    ],
)
def test__r5_2__fixed_mass_profiles_which_are_the_same_pass(mass_0, mass_1):
    model = _joint_model(_base_model(), total=2)
    model.datasets[0].galaxies.lens.mass = mass_0
    model.datasets[1].galaxies.lens.mass = mass_1

    joint_model_check(model=model, band_list=[0, 1])


def test__r5_2__light_may_differ_between_bands_but_not_within_one():
    base = _base_model()
    base.galaxies.lens.bulge = af.Model(
        al.lp_basis.Basis, profile_list=[af.Model(al.lp_linear.Gaussian)]
    )
    model = _joint_model(base, total=2)
    model.datasets[1].galaxies.lens.bulge.profile_list[0].sigma = af.UniformPrior(
        lower_limit=0.1, upper_limit=2.0
    )

    # A `Basis` is a mass profile by inheritance, but this one holds only light.
    joint_model_check(model=model, band_list=["g", "r"])

    with pytest.raises(al.exc.AnalysisException, match="R5.2"):
        joint_model_check(model=model)


def test__r5_1__free_reference_offset_raises():
    model = _joint_model(_base_model(), total=2)
    model.datasets[0].dataset_model.grid_offset.grid_offset_1 = af.UniformPrior(
        lower_limit=-0.1, upper_limit=0.1
    )

    with pytest.raises(al.exc.AnalysisException, match="R5.1"):
        _joint_analysis(_dataset_list()[:2]).modify_before_fit(paths=None, model=model)


def test__mismatched_meshes_and_planes_raise():
    dataset_list = _dataset_list()[:2]
    instance = _joint_model(_base_model(), total=2).instance_from_prior_medians()

    analysis = _joint_analysis(dataset_list)
    fit = analysis.fit_from(instance=instance)

    # Each dataset traces the mesh and relocates it against its own border, as separate `FitImaging` objects do.
    inversion_list = [
        al.FitImaging(
            dataset=dataset,
            tracer=tracer,
            dataset_model=dataset_model,
            adapt_images=fit.adapt_images_list[0].updated_via_instance_from(
                instance=dataset_instance
            ),
            settings=SETTINGS,
        ).inversion
        for dataset, tracer, dataset_model, dataset_instance in zip(
            dataset_list, fit.tracer_list, fit.dataset_model_list, instance.datasets
        )
    ]

    with pytest.raises(aa.exc.InversionException, match="same source-plane mesh"):
        aa.JointInversion(inversion_list=inversion_list, plan=fit.solve_plan)

    tracer = fit.tracer_list[1]

    with pytest.raises(aa.exc.InversionException, match="different planes"):
        al.FitImagingJoint(
            dataset_list=dataset_list,
            tracer_list=[
                tracer,
                al.Tracer(galaxies=[*tracer.galaxies, al.Galaxy(redshift=0.7)]),
            ],
            settings=SETTINGS,
        )


def test__pixelized_source_without_positions_raises(monkeypatch):
    from autonerves import conf

    monkeypatch.setitem(
        conf.instance["general"]["test"], "disable_positions_lh_inversion_check", False
    )

    analysis = al.AnalysisImagingJoint(
        dataset_list=_dataset_list()[:2], settings=SETTINGS, use_jax=False
    )
    analysis.raise_inversion_positions_likelihood_exception = True

    with pytest.raises(al.exc.AnalysisException, match="positions_likelihood_list"):
        analysis.modify_before_fit(
            paths=None, model=_joint_model(_base_model(), total=2)
        )


# ===================================================================
# 4. Factor graphs
# ===================================================================


def _interferometer():
    rng = np.random.default_rng(5)
    uv_wavelengths = rng.uniform(-1.0e5, 1.0e5, size=(20, 2))

    return al.Interferometer(
        data=al.Visibilities(rng.normal(size=20) + 1j * rng.normal(size=20)),
        noise_map=al.VisibilitiesNoiseMap(np.full(20, 1.0 + 1.0j)),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=al.Mask2D.circular(
            shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=1.2
        ),
        transformer_class=al.TransformerDFT,
    )


@pytest.mark.parametrize(
    "name, joint_leads",
    [("Delaunay", True), ("Delaunay", False), ("RectangularUniform", True)],
)
def test__factor_graph__interferometer_and_joint_share_one_mesh(
    name, joint_leads, monkeypatch
):
    base = _base_model(mesh=_mesh(name))
    base.galaxies.lens.bulge = None
    model = _joint_model(base, total=2)

    joint = _joint_analysis(_dataset_list()[:2])

    interferometer = al.AnalysisInterferometer(
        dataset=_interferometer(),
        adapt_images=_adapt_images(_imaging()),
        settings=SETTINGS,
        use_jax=False,
        shared_preloads=not joint_leads,
        raise_inversion_positions_likelihood_exception=False,
    )

    factor_list = [
        af.AnalysisFactor(prior_model=model, analysis=joint),
        af.AnalysisFactor(prior_model=base.copy(), analysis=interferometer),
    ]

    if not joint_leads:
        factor_list.reverse()

    factor_graph = af.FactorGraphModel(*factor_list, use_jax=False)

    fit_dict = {}

    for cls in (al.AnalysisImagingJoint, al.AnalysisInterferometer):

        def fit_from(self, instance, preloads=None, original=cls.fit_from):
            fit = original(self, instance=instance, preloads=preloads)
            fit_dict[type(self)] = (fit, preloads)
            return fit

        monkeypatch.setattr(cls, "fit_from", fit_from)

    log_likelihood = factor_graph.log_likelihood_function(
        factor_graph.global_prior_model.instance_from_prior_medians()
    )

    fit_joint, preloads_joint = fit_dict[al.AnalysisImagingJoint]
    fit_interferometer, preloads = fit_dict[al.AnalysisInterferometer]

    assert preloads is preloads_joint is not None
    assert log_likelihood == pytest.approx(
        fit_joint.log_evidence + fit_interferometer.log_evidence, rel=1.0e-12
    )

    joint_mesh_list = [
        _mapper(fit).source_plane_mesh_grid.array for fit in fit_joint.fit_list
    ]
    assert np.array_equal(joint_mesh_list[0], joint_mesh_list[1])

    if joint_leads:
        # The interferometer maps onto exactly the exported mesh, which it does not relocate again.
        assert preloads.source_plane_mesh_grid_relocated
        assert np.array_equal(
            _mapper(fit_interferometer).source_plane_mesh_grid.array,
            joint_mesh_list[0],
        )
    else:
        # The interferometer's traced mesh, relocated once against the joint reference's border.
        assert not preloads.source_plane_mesh_grid_relocated
        assert fit_joint.reference_preloads.source_plane_mesh_grid_relocated
        assert fit_joint.reference_preloads.mapper_galaxy_dict is None


# ===================================================================
# 5. Result and visualization
# ===================================================================


def test__result__lists_and_reconstruction_by_band():
    model = _joint_model(_base_model(), total=2)

    analysis = _joint_analysis(_dataset_list()[:2])
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()
    fit = analysis.fit_from(instance=instance)

    result = al.ResultImagingJoint(
        samples_summary=SimpleNamespace(instance=instance),
        paths=None,
        analysis=analysis,
    )

    assert isinstance(result.max_log_likelihood_fit, al.FitImagingJoint)
    assert result.max_log_likelihood_fit.log_evidence == pytest.approx(
        fit.log_evidence, rel=1.0e-10
    )
    assert len(result.fit_list) == 2

    tracer_list = result.max_log_likelihood_tracer_list

    assert len(tracer_list) == 2
    assert all(isinstance(tracer, al.Tracer) for tracer in tracer_list)

    # The linear light profiles have the joint solution's intensity, in every dataset.
    intensity_list = [
        tracer.galaxies[1].bulge.intensity
        for tracer in [*tracer_list, result.max_log_likelihood_tracer]
    ]
    assert intensity_list == pytest.approx(
        [float(fit.inversion.reconstruction[0])] * 3, rel=1.0e-8
    )

    assert result.source_reconstruction_dict[0] == pytest.approx(
        np.asarray(fit.source_reconstruction_dict[0]), 1.0e-8
    )

    assert len(result.adapt_images_list) == 2
    for adapt_images in result.adapt_images_list:
        assert SOURCE_PATH in adapt_images.galaxy_name_image_dict

    brightest = np.argmax(fit.source_reconstruction_dict[0])

    assert result.source_plane_centre_from().in_list[0] == pytest.approx(
        _mapper(fit.fit_list[0]).source_plane_mesh_grid.array[brightest], 1.0e-8
    )

    # Properties of one dataset are the reference's, e.g. what a pipeline uses to set up the next search.
    positions = al.Grid2DIrregular([(1.0, 0.1), (-0.4, 0.5)])

    assert result.positions_threshold_from(positions=positions) > 0.0


def test__visualizer__writes_the_joint_figures(tmp_path, monkeypatch):
    import autoarray.plot.utils

    monkeypatch.setattr(autoarray.plot.utils, "_FAST_PLOTS", False)
    monkeypatch.delenv("PYAUTO_OUTPUT_MODE", raising=False)

    model = _joint_model(_base_model(), total=2)

    analysis = _joint_analysis(
        _dataset_list()[:2], positions_likelihood_list=[_positions_likelihood()]
    )
    analysis.modify_before_fit(paths=None, model=model)

    paths = SimpleNamespace(image_path=tmp_path / "image", output_path=tmp_path)

    al.VisualizerImagingJoint.visualize_before_fit(
        analysis=analysis, paths=paths, model=model
    )
    al.VisualizerImagingJoint.visualize(
        analysis=analysis,
        paths=paths,
        instance=model.instance_from_prior_medians(),
        during_analysis=False,
    )

    written = {
        str(path.relative_to(tmp_path / "image").with_suffix(""))
        for path in (tmp_path / "image").rglob("*")
        if path.is_file()
    }

    assert {
        "dataset_0/fit",
        "dataset_1/fit",
        "fit_combined",
        "fit_stack",
        "footprints",
        "inversion_joint",
    } <= written

    # The source is drawn once, in `fit_combined`.
    assert "joint_source" not in written


def _panels_of(monkeypatch, plot):
    """
    The panels of the figures `plot()` saves with the joint visualizer: `{filename: axes}`, without colour bars.
    """
    from autogalaxy.imaging.model.joint import visualizer

    axes_dict = {}

    def save(fig, output_path, filename, output_format=None):
        axes_dict[filename] = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]

    monkeypatch.setattr(visualizer, "_save_subplot", save)
    plot()

    return axes_dict


def _assert_combined(axes, columns, source_title):
    """
    One row per dataset, named in its legend; one colour scale for every residual map; one source, at the top right.
    """
    rows = len(axes) // len(columns)
    titles = np.array([ax.get_title() for ax in axes]).reshape(rows, len(columns))
    axes = np.array(axes, dtype=object).reshape(titles.shape)

    assert titles[0].tolist() == columns
    for row in range(1, rows):
        assert titles[row].tolist() == columns[:-1] + [""]
        assert not axes[row, -1].axison

    assert [ax.get_legend().get_texts()[0].get_text() for ax in axes[:, 0]] == [
        "dataset 0 (reference)",
        *[f"dataset {row}" for row in range(1, rows)],
    ]

    def limits(title):
        return [ax.images[0].get_clim() for ax in axes[:, columns.index(title)]]

    vmin, vmax = limits("Normalized Residual Map")[0]

    assert vmin == -vmax < 0.0
    assert set(limits("Normalized Residual Map")) == {(vmin, vmax)}
    assert set(limits("Chi-Squared Map")) == {(0.0, vmax**2)}

    if source_title:
        assert axes[0, -1].get_legend().get_texts()[0].get_text() == (
            f"joint, {rows} datasets"
        )
        assert axes[0, -1].collections or axes[0, -1].images


def _assert_stack(axes, columns, source_title):
    """
    One row, named as the stack in its legend, with the panels and the source of `fit_combined`.
    """
    assert [ax.get_title() for ax in axes] == columns + [source_title]
    assert axes[0].get_legend().get_texts()[0].get_text() == "stack of 3 datasets"

    vmin, vmax = axes[-3].images[0].get_clim()

    assert vmin == -vmax < 0.0
    assert axes[-2].images[0].get_clim() == (0.0, vmax**2)

    # Without a pixelization there is no source to draw.
    if source_title:
        assert axes[-1].get_legend().get_texts()[0].get_text() == "joint, 3 datasets"
        assert axes[-1].collections or axes[-1].images
    else:
        assert not axes[-1].axison


@pytest.mark.parametrize("kind", ["pixelized", "parametric"])
def test__fit_combined_and_stack__rows_and_one_source(kind, tmp_path, monkeypatch):
    pixelized = kind == "pixelized"

    model = _joint_model(_base_model(kind=kind), total=3)
    analysis = _joint_analysis(_dataset_list(), adapt=pixelized)
    analysis.modify_before_fit(paths=None, model=model)

    axes_dict = _panels_of(
        monkeypatch,
        lambda: al.VisualizerImagingJoint.visualize(
            analysis=analysis,
            paths=SimpleNamespace(image_path=tmp_path, output_path=tmp_path),
            instance=model.instance_from_prior_medians(),
            during_analysis=False,
        ),
    )

    columns = [
        "Data",
        "Subtracted Image",
        "Lens Model Image",
        "Source Model Image",
        "Normalized Residual Map",
        "Chi-Squared Map",
    ]

    _assert_combined(
        axes_dict["fit_combined"],
        columns=columns + ["Source Plane 1"],
        source_title="Source Plane 1",
    )
    _assert_stack(
        axes_dict["fit_stack"], columns=columns, source_title="Source Plane 1"
    )


# ===================================================================
# 6. Aggregator
# ===================================================================


def _search_output(tmp_path, monkeypatch, analysis, model):
    """
    The output folder of a real (three draws) search of a joint model, without its figures, and its result.
    """
    from autofit.aggregator.aggregator import Aggregator
    from autonerves import conf

    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
    monkeypatch.setattr(conf.instance, "output_path", str(tmp_path))
    monkeypatch.setattr(al.AnalysisImagingJoint, "Visualizer", af.Visualizer)

    search = af.Drawer(name="joint", total_draws=3)
    result = search.fit(model=model, analysis=analysis)

    return result, Aggregator.from_directory(str(tmp_path))


@pytest.mark.parametrize(
    "band_list, reference_index, colour",
    [(None, 0, False), (["g", "r", "r"], 1, False), (["g", "r", "r"], 0, True)],
)
def test__aggregator__rebuilds_the_max_likelihood_joint_fit(
    band_list, reference_index, colour, tmp_path, monkeypatch
):
    model = _joint_model(_base_model(), total=3)

    if colour:
        model.cross_regularization = _colour_model()

    if reference_index == 1:
        # The reference dataset's grid is the frame, so the first two datasets swap transforms.
        first, second = model.datasets[0], model.datasets[1]
        first.dataset_model, second.dataset_model = (
            second.dataset_model,
            first.dataset_model,
        )

    dataset_list = _dataset_list()

    analysis = al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=band_list,
        reference_index=reference_index,
        adapt_images_list=[_adapt_images(dataset) for dataset in dataset_list],
        settings=SETTINGS,
        use_jax=False,
        raise_inversion_positions_likelihood_exception=False,
    )

    result, aggregator = _search_output(tmp_path, monkeypatch, analysis, model)

    ((fit,),) = al.agg.FitImagingJointAgg(
        aggregator=aggregator
    ).max_log_likelihood_gen_from()

    expected = result.max_log_likelihood_fit

    assert isinstance(fit, al.FitImagingJoint)
    assert fit.reference_index == reference_index
    assert fit.solve_plan.key_list_list == expected.solve_plan.key_list_list
    assert len(fit.cross_regularization_list) == (1 if colour else 0)

    assert _rel(fit.log_evidence, expected.log_evidence) <= 1.0e-10
    assert fit.log_evidence == pytest.approx(result.log_likelihood, rel=1.0e-8)

    for band, reconstruction in expected.source_reconstruction_dict.items():
        assert _rel(fit.source_reconstruction_dict[band], reconstruction) <= 1.0e-8


def test__aggregator__dataset_without_psf(tmp_path, monkeypatch):
    model = _joint_model(_base_model(kind="parametric"), total=2)

    dataset = _imaging()
    without_psf = al.Imaging(data=dataset.data, noise_map=dataset.noise_map)

    analysis = _joint_analysis([dataset, without_psf], adapt=False)

    result, aggregator = _search_output(tmp_path, monkeypatch, analysis, model)

    ((fit,),) = al.agg.FitImagingJointAgg(
        aggregator=aggregator
    ).max_log_likelihood_gen_from()

    assert fit.dataset_list[0].psf is not None
    assert fit.dataset_list[1].psf is None
    assert fit.log_likelihood == pytest.approx(
        result.max_log_likelihood_fit.log_likelihood, rel=1.0e-8
    )


@pytest.mark.parametrize("kind", ["pixelized", "linear", "parametric"])
def test__modify_before_fit__dataset_without_psf__linear_model_raises(kind):
    model = _joint_model(_base_model(kind=kind), total=2)

    dataset = _imaging()
    without_psf = al.Imaging(data=dataset.data, noise_map=dataset.noise_map)

    _joint_analysis([dataset, dataset]).modify_before_fit(paths=None, model=model)

    analysis = _joint_analysis([dataset, without_psf])

    if kind == "parametric":
        analysis.modify_before_fit(paths=None, model=model)
        return

    with pytest.raises(al.exc.AnalysisException, match="dataset 1.*without a PSF"):
        analysis.modify_before_fit(paths=None, model=model)


def test__aggregator__fit_which_is_not_joint_raises():
    fit = SimpleNamespace(
        children=[], instance=af.ModelInstance(), value=lambda name: None
    )

    with pytest.raises(al.exc.AnalysisException, match="FitImagingAgg"):
        al.agg._fit_imaging_joint_from(fit=fit)


# ===================================================================
# Adapt images of the next fit
# ===================================================================


# In the source plane, away from the centre of the source every band sees.
CLUMP = (0.25, 0.2)

IMAGE_MESH = al.image_mesh.HilbertSNR(pixels=60, edge_pixels=10)


def _result_with_clump(kind="pixelized"):
    """
    The result of a joint fit of the exposures of `TRANSFORMS`, in two bands. The datasets are images of a lensed
    source, which in the second band (the shifted and rolled datasets) also has a clump at `CLUMP`.
    """
    model = _joint_model(_base_model(kind), total=3)
    instance = model.instance_from_prior_medians()

    dataset_list = []

    for index, dataset in enumerate(_dataset_list()):
        light = {"bulge": al.lp.Gaussian(centre=(0.0, 0.0), intensity=3.0, sigma=0.1)}

        if index > 0:
            light["clump"] = al.lp.Gaussian(centre=CLUMP, intensity=6.0, sigma=0.08)

        lens = instance.datasets[index].galaxies.lens
        tracer = al.Tracer(
            galaxies=[
                al.Galaxy(redshift=0.5, mass=lens.mass, shear=lens.shear),
                al.Galaxy(redshift=1.0, **light),
            ]
        )
        grid = instance.datasets[index].dataset_model.transformed_grid_from(
            aa.Grid2D.from_mask(dataset.mask)
        )
        noise = np.random.default_rng(index).normal(0.0, dataset.noise_map.array)

        dataset_list.append(
            al.Imaging(
                data=al.Array2D(
                    values=np.asarray(tracer.image_2d_from(grid=grid).array) + noise,
                    mask=dataset.mask,
                ),
                noise_map=dataset.noise_map,
                psf=dataset.psf,
                over_sample_size_lp=1,
                over_sample_size_pixelization=1,
            )
        )

    analysis = _joint_analysis(dataset_list, band_list=["g", "r", "r"])
    analysis.modify_before_fit(paths=None, model=model)

    return al.ResultImagingJoint(
        samples_summary=SimpleNamespace(instance=instance),
        paths=None,
        analysis=analysis,
    )


@pytest.mark.parametrize("kind", ["pixelized", "linear", "parametric"])
def test__fit_on_dataset_from__shifted_and_rolled_band_on_the_reference_grid(kind):
    fit = _result_with_clump(kind).max_log_likelihood_fit

    for index in range(3):
        own = fit.fit_list[index].galaxy_model_image_dict
        images = fit.fit_on_dataset_from(index, index).galaxy_model_image_dict

        for galaxy, image in images.items():
            assert _rel(image.array, own[galaxy].array) <= 1.0e-10

    images = fit.fit_on_dataset_from(index=1, dataset_index=0).galaxy_model_image_dict
    source = [g for g in fit.tracer_list[1].galaxies if g.redshift == 1.0][0]

    if kind == "pixelized":
        mapper = _mapper(fit.fit_list[0])
        matrix = fit.dataset_list[0].psf.convolved_mapping_matrix_from(
            mapping_matrix=mapper.mapping_matrix, mask=fit.dataset_list[0].mask
        )
        expected = np.asarray(matrix) @ np.asarray(
            fit.source_reconstruction_dict["r"]
        )
    else:
        # The band's solved light profiles as ordinary ones, ray-traced from the reference dataset's grid.
        expected_fit = al.FitImaging(
            dataset=fit.dataset_list[0],
            tracer=fit.model_obj_linear_light_profiles_to_light_profiles_list[1],
        )
        expected = [
            image.array
            for galaxy, image in expected_fit.galaxy_model_image_dict.items()
            if galaxy.redshift == 1.0
        ][0]

    assert _rel(images[source].array, expected) <= 1.0e-8


def test__adapt_images_list_from__combine_bands__mesh_covers_light_of_another_band():
    result = _result_with_clump()

    default, combined = [
        result.adapt_images_list_from({"source": IMAGE_MESH}, combine_bands=combine)
        for combine in (False, True)
    ]

    def points_near_clump(adapt_images):
        mesh_grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE_PATH]
        traced = result.max_log_likelihood_fit.tracer_list[0].traced_grid_2d_list_from(
            grid=al.Grid2DIrregular(mesh_grid.array[: IMAGE_MESH.pixels])
        )[-1]
        distance = np.sqrt(np.sum((np.asarray(traced.array) - CLUMP) ** 2, axis=1))
        return int(np.sum(distance < 0.15))

    assert points_near_clump(combined[0]) >= 1.5 * points_near_clump(default[0])

    for index, (images, expected) in enumerate(zip(combined, default)):
        assert (images.galaxy_name_image_plane_mesh_grid_dict is None) == (index > 0)
        assert np.array_equal(
            images.galaxy_name_image_dict[SOURCE_PATH].array,
            expected.galaxy_name_image_dict[SOURCE_PATH].array,
        )


def test__adapt_images_list_from__default_equals_the_recipe_of_the_examples():
    """
    The mesh and images which `multi_dataset/features/slam/joint.py` of the workspace makes from a result.
    """
    result = _result_with_clump()

    for index, (fit, adapt_images) in enumerate(
        zip(result.fit_list, result.adapt_images_list_from({"source": IMAGE_MESH}))
    ):
        snr_map = fit.subtracted_signal_to_noise_maps_of_galaxies_dict[
            result.instance.datasets[index].galaxies.source
        ]

        assert np.array_equal(
            adapt_images.galaxy_name_image_dict[SOURCE_PATH].array,
            al.soft_snr_maps_from({SOURCE_PATH: snr_map})[SOURCE_PATH].array,
        )

        if index == 0:
            assert np.array_equal(
                adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE_PATH].array,
                IMAGE_MESH.image_plane_mesh_grid_from(
                    mask=fit.dataset.mask, adapt_data=snr_map
                ).array,
            )


def test__aggregator__rebuilds_a_fit_on_the_combined_mesh(tmp_path, monkeypatch):
    previous = _result_with_clump()

    mesh = al.mesh.Delaunay(
        pixels=IMAGE_MESH.pixels, zeroed_pixels=IMAGE_MESH.edge_pixels
    )

    analysis = al.AnalysisImagingJoint(
        dataset_list=previous.analysis.dataset_list,
        band_list=["g", "r", "r"],
        adapt_images_list=previous.adapt_images_list_from(
            {"source": IMAGE_MESH}, combine_bands=True
        ),
        settings=SETTINGS,
        use_jax=False,
        raise_inversion_positions_likelihood_exception=False,
    )

    result, aggregator = _search_output(
        tmp_path,
        monkeypatch,
        analysis,
        _joint_model(
            _base_model(mesh=mesh, regularization=al.reg.AdaptSplit), total=3
        ),
    )

    ((fit,),) = al.agg.FitImagingJointAgg(
        aggregator=aggregator
    ).max_log_likelihood_gen_from()

    assert _rel(fit.log_evidence, result.max_log_likelihood_fit.log_evidence) <= 1.0e-8
