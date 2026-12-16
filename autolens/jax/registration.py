"""Lazy JAX pytree registration for `Tracer` and the classes it contains.

When a user wraps a PyAutoLens call in their own ``@jax.jit`` and the call
receives a ``Tracer`` as a traced argument, every concrete class reachable
from the tracer must be registered as a JAX pytree node so JAX can flatten
and unflatten across the JIT boundary.

This module is the counterpart of ``AnalysisImaging._register_fit_imaging_pytrees``
for code paths that do not go through ``Analysis`` (point-source solving,
custom forward models, hand-built simulators).

**Calling it is the user's responsibility.** Nothing in the library calls it
for you, and nothing can: JAX flattens a jitted function's arguments at trace
time, i.e. *before* entering the callee, so a ``solve()`` or
``via_tracer_from()`` that registered internally would already be too late.
``PointSolver.solve_triangles`` carries the same note at its own call site.
Register once, before the first ``@jax.jit`` invocation.

The autogalaxy counterpart is ``autogalaxy.jax.register_galaxies_classes``.

Mirrors PyAutoFit's ``autofit/jax/pytrees.py`` layout. Idempotent: re-registration
of a class is a silent no-op.
"""
from typing import Iterable


def register_tracer_classes(tracer) -> bool:
    """Register every concrete class reachable from ``tracer`` as a JAX pytree.

    Walks ``tracer.galaxies`` and then ``tracer.fields``, registering
    ``Galaxy`` and ``MassField`` plus each light / mass / point profile class
    encountered. Also registers ``Tracer`` itself with
    ``no_flatten=("cosmology",)`` so the cosmology rides as aux data across the
    JIT boundary (it is a per-fit constant).

    Returns ``True`` if registration ran (or was already complete),
    ``False`` if JAX is not installed (in which case the call is a silent
    no-op).
    """
    try:
        import jax  # noqa: F401
    except ImportError:
        return False

    from autoarray.abstract_ndarray import register_instance_pytree
    from autogalaxy.galaxy.galaxy import Galaxy
    from autogalaxy.galaxy.mass_field import MassField
    from autolens.lens.line_of_sight.fields import (
        LineOfSightField,
        LineOfSightMinimalField,
    )
    from autolens.lens.tracer import Tracer

    register_instance_pytree(Tracer, no_flatten=("cosmology",))

    # ``redshift`` rides as aux data, like the cosmology: plane bookkeeping
    # (``Tracer.plane_index_via_redshift_from``, reached by any jitted
    # ``PointSolver.solve(..., plane_redshift=...)`` on a multi-plane tracer)
    # compares redshifts to derive a static plane index, which is impossible
    # if the redshift enters the trace as a leaf. On this hand-built /
    # simulator path redshifts are per-fit constants; the model-fit path uses
    # ``autofit.jax.register_model``, whose classifier already keeps declared
    # redshifts constant.
    register_instance_pytree(Galaxy, no_flatten=("redshift",))

    # A ``MassField`` is a redshift-bearing member of the tracer exactly as a
    # ``Galaxy`` is, and its redshift is read by the same plane bookkeeping, so
    # it gets the same ``no_flatten=("redshift",)`` treatment for the same
    # reason. Its subclasses are registered by their own class, so each needs it too.
    for field_cls in (MassField, LineOfSightField, LineOfSightMinimalField):
        register_instance_pytree(field_cls, no_flatten=("redshift",))

    for galaxy in tracer.galaxies:
        _register_object_classes(galaxy)

    for field in tracer.fields:
        _register_object_classes(field)

    return True


def _register_object_classes(obj) -> None:
    """Walk an object recursively and register each non-builtin class it carries.

    Used to register ``Galaxy`` plus every concrete profile class
    (``Sersic``, ``Isothermal``, ``NFW``, ``Point``, ...) the galaxy holds.
    Skips builtin types (numbers, strings, sequences) since those are not
    user classes that JAX needs flatten/unflatten functions for.
    """
    from autoarray.abstract_ndarray import register_instance_pytree

    cls = type(obj)
    if _is_builtin(cls):
        return

    register_instance_pytree(cls)

    for value in _iter_attribute_values(obj):
        _register_object_classes(value)


def _iter_attribute_values(obj) -> Iterable:
    """Yield each attribute value of ``obj`` worth recursing into.

    Walks ``obj.__dict__`` (if present) and recurses one level into list /
    tuple / dict containers to reach profile objects held in collections.
    """
    if not hasattr(obj, "__dict__"):
        return

    for value in vars(obj).values():
        if isinstance(value, (list, tuple)):
            for item in value:
                yield item
        elif isinstance(value, dict):
            for item in value.values():
                yield item
        else:
            yield value


def _is_builtin(cls) -> bool:
    """True for primitive / container / standard-library / numerical-backend
    types that should not be registered as JAX pytrees.

    Catches the JAX tracer types (``DynamicJaxprTracer`` et al.) explicitly:
    if a walker happens to recurse into JAX-traced state (because it ran
    inside a ``jax.jit`` trace), registering ``type(tracer)`` would make every
    subsequent tracer-flatten call route into our dict-based flatten, which
    fails because tracers do not have ``__dict__``.
    """
    if cls is type(None):
        return True
    module = cls.__module__
    if module == "builtins":
        return True
    if module.startswith(("numpy", "jax", "jaxlib")):
        return True
    return False
