"""
``al.line_of_sight``: the tidal field of the structure along the line of sight of a strong lens.

``al.LineOfSightField`` and ``al.LineOfSightMinimalField`` are passed to ``Tracer(fields=...)``. The functions of this
package are the distortion matrices they are made of, and the shear ratios which relate the three sight lines for one
perturber of known redshift.
"""

from autolens.lens.line_of_sight.matrices import (
    convergence_shear_rotation_from,
    distortion_matrix_from,
    distortion_matrix_los_from,
    gamma_los_first_order_from,
    grid_distorted_from,
    reduced_shear_from,
    shear_ratio_ds_from,
    shear_ratio_od_from,
    source_transformation_from,
    unreduced_shear_from,
)
from autolens.lens.line_of_sight.fields import (
    AbstractLineOfSightField,
    LineOfSightField,
    LineOfSightMinimalField,
)
