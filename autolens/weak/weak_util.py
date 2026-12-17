from autolens import exc


def raise_unless_true_source_plane(tracer):
    """
    Raise if a tracer's source plane is a transformation of the true one, because its weak-lensing shears are then
    wrong.

    This asks the tracer for its `has_true_source_plane`, which depends on the types of its fields and not on
    parameter values, so it is static under JAX. An input without this attribute (e.g. a mass profile) is accepted.

    Parameters
    ----------
    tracer
        The `Tracer`, or other object with deflections, whose weak-lensing shears are to be computed.
    """
    if getattr(tracer, "has_true_source_plane", True):
        return

    raise exc.LineOfSightException(
        "The weak-lensing shears of this tracer would be wrong. It has a field, such as a LineOfSightMinimalField, "
        "whose source plane is an unknown linear transformation of the true one. A strong lens model cannot tell the "
        "two apart, but the transformation changes the shears of background galaxies. Use a LineOfSightField instead. "
        "LineOfSightMinimalField.field_from(shear_ds=...) returns the equivalent one if the shear from the deflector "
        "to the source is known."
    )
