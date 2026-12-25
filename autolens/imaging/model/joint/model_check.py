"""
Checks of a joint lens model and the static solve plan of a joint inversion.

A joint model holds one model per dataset, `af.Collection(datasets=af.Collection(*per_dataset_models))`, made of
copies of one model so their priors are shared. The rules of PyAutoGalaxy's `joint_model_check` (R5.1 the reference
dataset's grid transform is fixed at the identity, R5.2 the light, mesh and regularization priors of a band are
shared) apply unchanged. A lens model adds to R5.2:

- every prior under a mass profile (including an external shear), a galaxy redshift, a `MassField` or the cosmology is
  the same prior object in *every* dataset, of every band, and every fixed one the same value. All datasets look
  through one lens and map onto one source-plane mesh, traced once, so their ray-tracing must be identical.

The solve plan differs from PyAutoGalaxy's only in the order of each dataset's keys: the inversion of a tracer lists
its linear objects plane by plane, in ascending redshift, whereas galaxies are listed in model order.
"""

from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autogalaxy.imaging.model.joint import model_check as ag_model_check

from autolens.lens import tracer_util
from autolens import exc

# The parts of a dataset's model, beside its galaxies, whose every parameter changes the ray-tracing.
LENSING_COLLECTION_NAMES = ("fields", "cosmology")

# The attributes which tell one object from another, which are not parameters: the `id` of an
# `af.ModelObject`, the `label` of an instance, or of a class, which was put in a model, and the `pytree_token` which
# counts the linear light profiles made.
BOOKKEEPING_NAMES = ("id", "label", "pytree_token")


def _is_mass_cls(cls) -> bool:
    """
    Whether a class is a mass profile. A `Basis` is one by inheritance, but usually holds light profiles only, so it
    is left out: the mass profiles it may hold are found themselves.
    """
    return (
        isinstance(cls, type)
        and issubclass(cls, ag.mp.MassProfile)
        and not issubclass(cls, ag.lp_basis.Basis)
    )


def _is_lensing_path(dataset_model: af.AbstractPriorModel, path: Tuple) -> bool:
    """
    Whether the parameter at a path of one dataset's model changes its ray-tracing: it is a redshift, or it is under
    a mass profile, a `MassField` or the cosmology.
    """
    if path[0] in LENSING_COLLECTION_NAMES or "redshift" in path:
        return True

    return any(
        _is_mass_cls(getattr(dataset_model.object_for_path(path[:index]), "cls", None))
        for index in range(1, len(path))
    )


def _lensing_path_prior_dict_from(dataset_model) -> Dict[Tuple, af.Prior]:
    """
    Every prior of one dataset's model which changes its ray-tracing, by path.
    """
    if not isinstance(dataset_model, af.AbstractPriorModel):
        return {}

    return {
        tuple(path): prior
        for path, prior in dataset_model.path_priors_tuples
        if path[0] != "dataset_model" and _is_lensing_path(dataset_model, path)
    }


def _path_value_dict_via_object_from(path: Tuple, obj) -> Dict[Tuple, Any]:
    """
    The class of a mass profile, `MassField` or cosmology and every parameter it holds, by path. Its class is part
    of its ray-tracing, because two classes may hold the same parameters (e.g. `NFW` and `gNFW`).
    """
    return {
        (*path, "__class__"): type(obj),
        **{
            (*path, name): value
            for name, value in vars(obj).items()
            if name not in BOOKKEEPING_NAMES and not name.startswith("_")
        },
    }


def _lensing_path_value_dict_from(
    dataset_instance, cosmology: Optional[ag.cosmo.LensingCosmology] = None
) -> Dict[Tuple, Any]:
    """
    The redshift of every galaxy of one dataset's instance and the class and every parameter of its mass profiles,
    fields and cosmology, by path.

    An instance without a cosmology is ray-traced with the `cosmology` of the analysis, as in
    `AnalysisLens.tracer_via_instance_from`, so that is the one compared.
    """
    value_dict = {}

    for path, galaxy in dataset_instance.path_instance_tuples_for_class(ag.Galaxy):
        value_dict[(*path, "redshift")] = galaxy.redshift

    for path, profile in dataset_instance.path_instance_tuples_for_class(
        (ag.mp.MassProfile, ag.MassField), ignore_children=False
    ):
        if isinstance(profile, ag.lp_basis.Basis):
            continue

        value_dict.update(_path_value_dict_via_object_from(path=path, obj=profile))

    # A `Tracer` given no cosmology uses that of `default_cosmology`.
    cosmology = (
        getattr(dataset_instance, "cosmology", cosmology)
        or ag.cosmo.default_cosmology()
    )
    value_dict.update(
        _path_value_dict_via_object_from(path=("cosmology",), obj=cosmology)
    )

    return value_dict


def _lensing_definition_dict_from(cls) -> Dict[str, Any]:
    """
    The methods and class attributes of a mass profile, `MassField` or cosmology class which may change its
    ray-tracing. Those of a light profile it also inherits from (e.g. `lmp.Sersic`) do not, and its constructor only
    sets the parameters, which are compared themselves.
    """
    definition_dict = {}

    for base in reversed(cls.__mro__):
        if issubclass(base, ag.LightProfile) and not issubclass(
            base, ag.mp.MassProfile
        ):
            continue

        definition_dict.update(
            {
                name: value
                for name, value in vars(base).items()
                if name not in BOOKKEEPING_NAMES
                and not name.startswith("__")
                and name != "_abc_impl"
            }
        )

    return definition_dict


def _classes_differ(cls_0, cls_1) -> bool:
    """
    Whether two classes ray-trace the same parameters differently, because one overrides a method or class attribute
    of the other. `Planck15` and `FlatLambdaCDM`, or `lmp.Sersic` and `mp.Sersic`, do not differ.
    """
    if cls_0 is cls_1:
        return False

    definition_dict_0 = _lensing_definition_dict_from(cls_0)
    definition_dict_1 = _lensing_definition_dict_from(cls_1)

    return any(
        definition_dict_0[name] is not definition_dict_1[name]
        for name in definition_dict_0.keys() & definition_dict_1.keys()
    )


def _values_differ(value_0, value_1) -> bool:
    """
    Whether two fixed parameter values, or two classes, differ. Values which are not numbers (e.g. a nested profile,
    whose own parameters are compared) are not compared.
    """
    if isinstance(value_0, type) and isinstance(value_1, type):
        return _classes_differ(value_0, value_1)

    try:
        value_0 = np.asarray(value_0, dtype=float)
        value_1 = np.asarray(value_1, dtype=float)
    except (TypeError, ValueError):
        return False

    return not np.array_equal(value_0, value_1, equal_nan=True)


def _raise_lensing_differs(path, index_0, index_1, value_0, value_1):
    path_text = ".".join(str(entry) for entry in path)

    raise exc.AnalysisException(
        f"The lens model parameter {path_text} differs between datasets {index_0} and {index_1}: "
        f"datasets.{index_0}.{path_text} is {value_0} and datasets.{index_1}.{path_text} is {value_1}. Every dataset "
        f"of a joint fit is lensed by the same mass and maps onto one source-plane mesh, so every prior under a mass "
        f"profile, shear, field, galaxy redshift or cosmology must be the same prior object in every dataset, "
        f"whatever its band, and every fixed value the same value (rule R5.2). A dataset whose model has no cosmology "
        f"uses that of the analysis. Build the per-dataset models with base.copy() and override only per-dataset "
        f"parameters such as dataset_model priors."
    )


def lensing_model_check(
    model,
    reference_index: int = 0,
    cosmology: Optional[ag.cosmo.LensingCosmology] = None,
):
    """
    Raise an `AnalysisException` if the datasets of a joint model do not share one lens model (rule R5.2 for lensing,
    see the module docstring), naming the parameter's path and the datasets which differ.

    Priors are compared by identity (their `id`, which `base.copy()` keeps). Fixed values are compared by value, so
    e.g. a redshift fixed at different values in two datasets raises too, as do mass profiles or cosmologies of
    different classes. The `cosmology` is that of the analysis, which a dataset whose model has none is fitted with.
    """
    dataset_model_list = list(model.datasets)

    prior_dict_list = [
        _lensing_path_prior_dict_from(dataset_model)
        for dataset_model in dataset_model_list
    ]

    reference_prior_dict = prior_dict_list[reference_index]

    for index, prior_dict in enumerate(prior_dict_list):
        for path in dict.fromkeys([*reference_prior_dict, *prior_dict]):
            prior_0, prior_1 = reference_prior_dict.get(path), prior_dict.get(path)

            if prior_0 != prior_1:
                _raise_lensing_differs(path, reference_index, index, prior_0, prior_1)

    instance = model.instance_from_prior_medians(ignore_assertions=True)

    value_dict_list = [
        _lensing_path_value_dict_from(dataset_instance, cosmology=cosmology)
        for dataset_instance in instance.datasets
    ]

    reference_value_dict = value_dict_list[reference_index]

    for index, value_dict in enumerate(value_dict_list):
        for path in dict.fromkeys([*reference_value_dict, *value_dict]):
            if path in reference_value_dict and path in value_dict:
                value_0, value_1 = reference_value_dict[path], value_dict[path]

                if not _values_differ(value_0, value_1):
                    continue

            elif path[-1] == "redshift":
                # A galaxy without mass may be in one dataset only (e.g. in one exposure's footprint).
                continue

            else:
                value_0 = reference_value_dict.get(path)
                value_1 = value_dict.get(path)

            _raise_lensing_differs(path, reference_index, index, value_0, value_1)


def joint_model_check(
    model,
    band_list: Optional[Sequence[Hashable]] = None,
    reference_index: int = 0,
    cosmology: Optional[ag.cosmo.LensingCosmology] = None,
):
    """
    Raise an `AnalysisException` if a joint lens model breaks the rules of a joint fit: R5.1 and R5.2 as checked by
    PyAutoGalaxy, and R5.2 for lensing, that all datasets of all bands share one lens model
    (`lensing_model_check`).

    Parameters
    ----------
    model
        The joint model, `af.Collection(datasets=af.Collection(*per_dataset_models))`.
    band_list
        The band of every dataset (e.g. its waveband). `None` puts every dataset in one band.
    reference_index
        The index of the reference dataset, whose frame the others are registered to.
    cosmology
        The cosmology of the analysis, which a dataset whose model has none is fitted with. `None` is that of
        `default_cosmology`, the default of the analysis.
    """
    if getattr(model, "datasets", None) is not None and 0 <= reference_index < len(
        list(model.datasets)
    ):
        lensing_model_check(
            model=model, reference_index=reference_index, cosmology=cosmology
        )

    ag_model_check.joint_model_check(
        model=model, band_list=band_list, reference_index=reference_index
    )


def linear_obj_key_list_from(
    galaxies: List[ag.Galaxy], galaxy_path_list: List[Hashable], band: Hashable
) -> List[Tuple[Hashable, Hashable, int]]:
    """
    The key `(band, galaxy_path, local_index)` of every linear object the inversion of a tracer of these galaxies has,
    in the order of its `linear_obj_list`.

    The order follows `TracerToInversion`: the linear light profiles and `Basis` objects of every plane, plane by
    plane in ascending redshift, then the mapper of every pixelization, plane by plane. Within a plane it is
    PyAutoGalaxy's order.

    Only Python structure and, to group galaxies into planes, their redshifts are read. A redshift traced by JAX is
    never compared (`tracer_util.planes_from`).
    """
    path_by_id = {
        id(galaxy): galaxy_path
        for galaxy, galaxy_path in zip(galaxies, galaxy_path_list)
    }

    light_key_list = []
    mapper_key_list = []

    for plane in tracer_util.planes_from(galaxies=list(galaxies)):
        plane_galaxies = list(plane)

        key_list = ag_model_check.linear_obj_key_list_from(
            galaxies=plane_galaxies,
            galaxy_path_list=[path_by_id[id(galaxy)] for galaxy in plane_galaxies],
            band=band,
        )

        # The mappers' keys are last, one for every galaxy with a pixelization.
        total_lights = len(key_list) - sum(
            galaxy.has(cls=aa.Pixelization) for galaxy in plane_galaxies
        )

        light_key_list += key_list[:total_lights]
        mapper_key_list += key_list[total_lights:]

    return light_key_list + mapper_key_list


def joint_key_list_list_from(instance, band_list: Sequence[Hashable]) -> List[List]:
    """
    The keys of every dataset's linear objects (`linear_obj_key_list_from`) from a joint instance.
    """
    key_list_list = []

    for dataset_instance, band in zip(instance.datasets, band_list):
        galaxies, galaxy_path_list = ag_model_check.galaxies_and_path_list_from(
            dataset_instance
        )
        key_list_list.append(
            linear_obj_key_list_from(
                galaxies=list(galaxies), galaxy_path_list=galaxy_path_list, band=band
            )
        )

    return key_list_list


def joint_solve_plan_via_instance_from(
    instance,
    band_list: Optional[Sequence[Hashable]] = None,
    reference_index: int = 0,
    solve_plan: Optional[aa.JointSolvePlan] = None,
) -> Optional[aa.JointSolvePlan]:
    """
    The `aa.JointSolvePlan` of a joint instance, `instance.datasets[i]` being dataset `i`'s instance.

    If a `solve_plan` built earlier (e.g. from the model, before the fit) describes the instance it is returned. It
    does not if a galaxy redshift is free and this instance orders the planes differently.
    """
    band_list = ag_model_check.band_list_from(band_list, len(list(instance.datasets)))

    key_list_list = joint_key_list_list_from(instance=instance, band_list=band_list)

    if solve_plan is not None and solve_plan.key_list_list == tuple(
        tuple(key_list) for key_list in key_list_list
    ):
        return solve_plan

    return ag_model_check.joint_solve_plan_via_key_list_list_from(
        key_list_list=key_list_list,
        band_list=band_list,
        reference_index=reference_index,
        coupling_list=ag_model_check.coupling_list_from(
            instance=instance, band_list=band_list, key_list_list=key_list_list
        ),
    )


def joint_solve_plan_from(
    model, band_list: Optional[Sequence[Hashable]] = None, reference_index: int = 0
) -> Optional[aa.JointSolvePlan]:
    """
    The static `aa.JointSolvePlan` of a joint lens model, read from the instance of its prior medians: which linear
    objects of different datasets are the same and which datasets are solved together (see
    `autogalaxy.imaging.model.joint.model_check.joint_solve_plan_from`). `None` if it has no linear objects.
    """
    return joint_solve_plan_via_instance_from(
        instance=model.instance_from_prior_medians(ignore_assertions=True),
        band_list=band_list,
        reference_index=reference_index,
    )
