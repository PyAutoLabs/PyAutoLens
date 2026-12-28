"""
Abstract base class for all point-source fit components.

``AbstractFitPoint`` provides shared functionality that is common to all point-source fit
classes (position fits, flux fits, time-delay fits):

- Solving for the image-plane positions of a source-plane coordinate using a
  ``PointSolver``.
- Computing the magnification at each image position from the tracer's mass model.
- Computing deflection angles at each image position.
- Providing the name-based pairing between a ``PointDataset`` and its ``Point`` model
  component.

Concrete subclasses implement ``figure_of_merit`` to compute the chi-squared or
log-likelihood for the specific observable (positions, fluxes, time delays) being fitted.

Magnification at a point: every point fit exposes ``signed_magnifications_at_positions``
(the Hessian magnification at each observed image position, with the image parity
preserved as its sign) and ``magnifications_at_positions`` (its absolute value, which
the flux fits and magnification weighting consume). For multi-plane tracers these use
the plane of the paired point source, not the final plane. The same accessors are
available on a finished model-fit via ``ResultPoint``. For arbitrary (y,x) coordinates
use ``ag.LensCalc.from_tracer(tracer=...).magnification_2d_via_hessian_from(grid=...)``.
"""

from abc import ABC
import functools
import sys
import types
import numpy as np
from typing import Optional, Tuple

import autoarray as aa
import autogalaxy as ag

from autolens.point.solver import PointSolver
from autolens.lens.tracer import Tracer

from autolens import exc


class _FitCache:
    """
    The per-fit memo behind `_cached_property`: every expensive step of a point fit (the solve, the solved
    source-plane centre, the magnifications) is computed once per fit instance and read back from here, so
    one likelihood solves the lens equation once however many properties read the model positions.

    JAX: the point fits are registered as pytrees that flatten their `__dict__`
    (`AnalysisPoint._register_fit_point_pytrees`). This holder is registered there as a node with no children
    and no aux data (`_register_fit_cache_pytree`), so a flattened fit never carries a memoised value: a value
    computed inside a trace cannot leave `jax.jit` as a leaked tracer, and a fit passed into `jax.jit` puts no
    array in its treedef. Unflattening gives an empty memo, which refills on demand. (`autonerves.cached_property`,
    used by the imaging fits, is not used here because `register_instance_pytree` puts every `cached_property`
    value into the pytree aux data.)

    Pickling and deep-copying a fit also give an empty memo. A shallow `copy` shares it, which is correct while
    the copy keeps the same tracer (as the visualiser's copies do).
    """

    __slots__ = ("values", "inputs_traced")

    def __init__(self):
        self.values = {}
        # Whether the fit's tracer holds JAX tracers, i.e. the fit was built inside a trace. Found on the first
        # traced value the memo is asked to store (see `_cached_property`).
        self.inputs_traced = None

    def __reduce__(self):
        return (_FitCache, ())


_fit_cache_pytree_registered = False


def _register_fit_cache_pytree() -> None:
    """
    Register `_FitCache` with JAX as a pytree node with no children and no aux data, so flattening a point fit
    drops its memo and unflattening gives an empty one (see `_FitCache`). Idempotent.
    """
    global _fit_cache_pytree_registered
    if _fit_cache_pytree_registered:
        return

    from autonerves.jax_wrapper import register_pytree_node

    register_pytree_node(
        _FitCache,
        lambda cache: ((), None),
        lambda aux_data, children: _FitCache(),
    )
    _fit_cache_pytree_registered = True


def _contains_tracer(value) -> bool:
    """
    Whether `value` (an array, an `aa` array structure, or a tuple / list of these) holds a JAX tracer. `jax` is
    looked up in `sys.modules`: nothing can be a tracer in a process that has not imported it.
    """
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    if isinstance(value, (tuple, list)):
        return any(_contains_tracer(item) for item in value)
    if hasattr(value, "array") and not isinstance(value, np.ndarray):
        value = value.array
    return isinstance(value, jax.core.Tracer)


def _fit_cache_of(fit) -> _FitCache:
    """
    The `_FitCache` of `fit`, created on first use for a fit built without `AbstractFitPoint.__init__` (e.g.
    via `__new__`).
    """
    cache = fit.__dict__.get("_fit_cache")
    if cache is None:
        cache = _FitCache()
        fit.__dict__["_fit_cache"] = cache
    return cache


def _memoised(fit, key, compute):
    """
    Returns the memoised value of `key` on `fit`, computing it with `compute()` the first time.

    A traced value is stored only when the fit itself was built inside a trace (its tracer holds tracers). A fit
    built outside a trace and first read inside one (e.g. closed over by a jitted function) recomputes on every
    read instead, as before the memo existed, so such a fit never keeps a tracer that outlives its trace.

    Limit: a fit built inside a trace must have its properties first read in that same trace. If the first read is
    inside a further transform nested in it (e.g. `jax.jit(f)`, where `f` builds the fit and then calls
    `jax.checkpoint(lambda x: x * fit.log_likelihood)`), the memo stores the inner tracer, and a later read outside
    the nested transform raises JAX's `UnexpectedTracerError`. Reading the property once before the nested transform
    avoids this. It applies whether or not the model's classes are registered with JAX. No point-fit code path does
    this.
    """
    cache = _fit_cache_of(fit)
    try:
        return cache.values[key]
    except KeyError:
        pass
    value = compute()
    if _contains_tracer(value):
        if cache.inputs_traced is None:
            cache.inputs_traced = _tracer_is_traced(fit)
        if not cache.inputs_traced:
            return value
    cache.values[key] = value
    return value


def _tracer_is_traced(fit) -> bool:
    """
    Whether the fit's tracer (its galaxies and their profiles) holds a JAX tracer, i.e. the fit was built from
    traced model parameters inside a trace.

    The model's classes are registered with JAX as pytrees by a JAX `Fitness`, but not when the likelihood is put in
    `jax.jit` directly, so instances of unregistered classes are searched too (see `_children_from`). Nothing raises
    for an object which cannot be opened: it is passed over, and at worst the steps are computed again on every read.
    """
    import jax

    pending = [getattr(fit, "tracer", None)]
    # Keyed by id, and holds the objects themselves so that no id is used again during the search.
    seen = {}
    while pending:
        value = pending.pop()
        if issubclass(type(value), jax.core.Tracer):
            return True
        if type(value) in _TYPES_WITHOUT_TRACERS or id(value) in seen:
            continue
        seen[id(value)] = value
        try:
            pending.extend(_children_from(value))
        except Exception:
            continue
    return False


_TYPES_WITHOUT_TRACERS = frozenset(
    (type(None), bool, int, float, complex, str, bytes, np.ndarray, types.ModuleType)
)


def _children_from(value) -> list:
    """
    The objects one level inside `value`: the items of a container, the children of an instance of a class registered
    with JAX as a pytree, or the attributes of any other instance.

    A dict is opened here and not by JAX, which sorts its keys and raises if they cannot be sorted (e.g. an `int` and a
    `str`).
    """
    import jax

    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, type):
        return []

    children = jax.tree_util.tree_leaves(value, is_leaf=lambda x: x is not value)

    if len(children) == 1 and children[0] is value:
        return list(getattr(value, "__dict__", {}).values())
    return children


def _cached_property(func):
    """
    A read-only property computed once per point-fit instance and memoised in its `_FitCache` (see there for
    why the memo is excluded from JAX pytrees). Keyed by the function's qualified name, so a subclass override
    and the base implementation it calls never share an entry.
    """
    key = func.__qualname__

    @functools.wraps(func)
    def fget(self):
        return _memoised(self, key, lambda: func(self))

    return property(fget)


def _seed(fit, prop, value) -> None:
    """
    Store `value` as the memoised value of the `_cached_property` `prop` on `fit` (a property object, e.g.
    `SolvedCentre._beta_hat`), or of the memo key `prop` (e.g. the `precision_tensor_components_from` key), so the
    fit reads it instead of computing it.

    The shared state of a family context (`autolens.point.model.family`) seeds every family's fit with its slice of
    quantities it computed once for all families (the back-traced positions, the precision tensor, the solve).
    It is only used on a fit built in the same trace as the seeded values.
    """
    key = prop.fget.__qualname__ if isinstance(prop, property) else prop
    _fit_cache_of(fit).values[key] = value


class AbstractFitPoint(aa.AbstractFit, ABC):
    def __init__(
        self,
        name: str,
        data: aa.Grid2DIrregular,
        noise_map: aa.ArrayIrregular,
        tracer: Tracer,
        solver: PointSolver,
        profile: Optional[ag.ps.Point] = None,
        xp=np,
    ):
        """
        Abstract class to fit a point source dataset using a `Tracer` object, including different components
        of the point source data like positions, fluxes and time delays.

        All sub-classes which fit specifc components of the point source data (e.g. positions, fluxes, time delays)
        inherit from this class, to provide them with general point-source functionality used in most
        calculations, for example the deflection angles and magnification of the point source.

        Point source fitting uses name pairing, whereby the `name` of the `Point` object is paired to the name of the
        point source dataset to ensure that point source datasets are fitted to the correct point source.

        This fit object is used in the `FitPointDataset` to perform fitting of a `PointDataset`, which may also fit
        the point dataset poisitions, fluxes and / or time delays.

        When performing a model-fit via an `AnalysisPoint` object the `figure_of_merit` of the child class
        is called and returned in the `log_likelihood_function`.

        Parameters
        ----------
        name
            The name of the point source dataset which is paired to a `Point` profile.
        data
            The positions of the point source in the image-plane which are fitted.
        noise_map
            The noise-map of the positions which are used to compute the log likelihood of the positions.
        tracer
            The tracer of galaxies whose point source profile are used to fit the positions.
        solver
            Solves the lens equation in order to determine the image-plane positions of a point source by ray-tracing
            triangles to and from the source-plane.
        profile
            Manually input the profile of the point source, which is used instead of the one extracted from the
            tracer via name pairing if that profile is not found.
        """

        self.name = name
        if xp is not np and data._xp is not xp:
            data = aa.Grid2DIrregular(values=data.array, xp=xp)
        self._data = data
        self._noise_map = noise_map
        self.tracer = tracer
        self.solver = solver

        self.profile = profile or tracer.extract_profile(profile_name=name)

        if self.profile is None:
            raise exc.PointExtractionException(
                f"For the point-source named {name} there was no matching point source profile "
                f"in the tracer (make sure your tracer's point source name is the same the dataset name."
            )

        self.use_jax = xp is not np

        # Memo of the fit's expensive steps (the solve, the solved centre, the magnifications), each computed
        # once per fit; excluded from JAX pytrees (see `_FitCache`).
        self._fit_cache = _FitCache()

    @property
    def _xp(self):
        if self.use_jax:
            import jax.numpy as jnp

            return jnp
        return np

    @property
    def data(self):
        return self._data

    @property
    def noise_map(self):
        return self._noise_map

    @_cached_property
    def signed_magnifications_at_positions(self) -> aa.ArrayIrregular:
        """
        The signed magnification of every observed position in the image-plane, computed from the tracer's
        deflection angle map via the Hessian, with the image parity preserved.

        The magnification is mu = 1 / det(A), where A is the lensing Jacobian. Its sign is the physical image
        parity observable: positive for images of positive parity (minima, and maxima such as the central image),
        negative for saddle-point images of negative parity. This accessor returns the raw signed value; the
        unsigned `magnifications_at_positions` is `abs()` of it.

        For multi-plane tracers (more than two planes) the magnification is computed with multi-plane lensing up to
        the plane containing the paired point-source profile (`plane_j`), not the final plane, so each source in a
        cluster gets the magnification appropriate to its own redshift.

        This property is JAX-traceable and returns an `aa.ArrayIrregular` on both the NumPy and JAX backends.

        To compute the magnification at arbitrary (y,x) image-plane coordinates (rather than at the observed
        positions of a dataset), use `ag.LensCalc.from_tracer(...).magnification_2d_via_hessian_from(grid=...)`.
        """
        use_multi_plane = len(self.tracer.planes) > 2
        plane_j = (
            self.tracer.extract_plane_index_of_profile(profile_name=self.name)
            if use_multi_plane
            else -1
        )
        od = ag.LensCalc.from_tracer(
            tracer=self.tracer,
            use_multi_plane=use_multi_plane,
            plane_j=plane_j,
        )
        magnifications = od.magnification_2d_via_hessian_from(
            grid=self.positions, xp=self._xp
        )
        if self.use_jax:
            magnifications = aa.ArrayIrregular(values=magnifications)
        return magnifications

    @property
    def magnifications_at_positions(self) -> aa.ArrayIrregular:
        """
        The (unsigned) magnification of every observed position in the image-plane, which is computed from the
        tracer's deflection angle map via the Hessian. This is `abs()` of `signed_magnifications_at_positions`, so the
        image parity (sign) is discarded; use `signed_magnifications_at_positions` to read the parity.

        These magnifications are used for two purposes, both of which consume |mu| by construction:

        1) For the opt-in `weighting = "magnification"` source-plane chi-squared, the residuals are multiplied by the
           magnification to approximate how the noise in the image-plane positions maps to the source-plane (the
           default `"jacobian"` weighting uses the full lensing Jacobian instead).

        2) For fitting the fluxes of point sources, the magnification is used to scale the flux of the point source
           in the source-plane to the image-plane, thus computing the model image-plane fluxes.
        """
        return abs(self.signed_magnifications_at_positions)

    @property
    def source_plane_coordinate(self) -> Tuple[float, float]:
        """
        Returns the centre of the point-source in the source-plane, which is used when computing the model
        image-plane positions from the tracer.

        This is the single funnel every position-based fit reads the source-plane centre from. By default it
        reads the `centre` of the paired point-source profile (a free model parameter on `ag.ps.Point` /
        `ag.ps.PointFlux`). The `autolens.point.fit.solved.SolvedCentre` mixin overrides this property on the
        `*Solved` fit classes (e.g. `FitPositionsSourceSolved`) to instead return a centre solved for
        analytically given the current tracer.

        Returns
        -------
        The (y,x) arc-second coordinates of the point-source in the source-plane.
        """
        if not hasattr(self.profile, "centre"):
            raise exc.PointProfileMismatchException(
                f"The point-source profile paired to dataset '{self.name}' "
                f"({self.profile.__class__.__name__}) has no `centre` attribute, so {self.__class__.__name__} "
                f"cannot read a source-plane coordinate from it. Use a `centre`-bearing profile (e.g. "
                f"`ag.ps.Point` / `ag.ps.PointFlux`), or use one of the analytically-solved fit classes (e.g. "
                f"`FitPositionsSourceSolved`, `FitPositionsImagePairAllSolved`, "
                f"`FitPositionsImagePairRepeatSolved`) which solve for the source-plane centre analytically "
                f"and require a parameter-free profile such as `ag.ps.PointSolved`."
            )
        return self.profile.centre

    @property
    def plane_index(self) -> int:
        """
        Returns the integer plane index containing the point source galaxy, which is used when computing the deflection
        angles of image-plane positions from the tracer.

        This index is used to ensure that if multi-plane tracing is used when solving the model image-plane positions,
        the correct source-plane is used to compute the model positions whilst accounting for multi-plane lensing.

        Returns
        -------
        The index of the plane containing the point-source galaxy.
        """
        return self.tracer.extract_plane_index_of_profile(profile_name=self.name)

    @property
    def plane_redshift(self) -> float:
        """
        Returns the redshift of the plane containing the point source galaxy, which is used when computing the
        deflection angles of image-plane positions from the tracer.

        This redshift is used to ensure that if multi-plane tracing is used when solving the model image-plane
        positions, the correct source-plane is used to compute the model positions whilst accounting for multi-plane
        lensing.

        Returns
        -------
        The redshift of the plane containing the point-source galaxy.
        """
        return self.tracer.planes[self.plane_index].redshift
