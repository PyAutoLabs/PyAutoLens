r"""
Lensing quantities of a tracer whose deflections are not the gradient of a potential.

A line-of-sight field without a potential (``has_potential``) gives the lensing Jacobian an antisymmetric part
:math:`\omega`. ``ag.LensCalc`` assumes a symmetric Jacobian when it computes the eigen values which define critical
curves, caustics and the Einstein radius. In general they are

.. math::

    1 - \kappa \mp \sqrt{\gamma_1^2 + \gamma_2^2 - \omega^2}

whose product is the determinant of the Jacobian, so they are zero where the magnification diverges.
"""

import numpy as np

import autoarray as aa
import autogalaxy as ag

from autolens import exc
from autolens.lens.line_of_sight import plane


def eigen_value_from(hessian_yy, hessian_xy, hessian_yx, hessian_xx, sign, xp=np):
    """
    Returns an eigen value of the Jacobian of a deflection field which may have a curl.

    Where the eigen values are complex (omega exceeds the shear) their real part 1 - kappa is returned.

    Parameters
    ----------
    hessian_yy
        The derivatives of the deflections, as returned by `LensCalc.hessian_from`.
    sign
        -1 for the tangential and +1 for the radial eigen value.
    """
    kappa = 0.5 * (hessian_yy + hessian_xx)
    gamma_1 = 0.5 * (hessian_xx - hessian_yy)
    gamma_2 = 0.5 * (hessian_xy + hessian_yx)
    omega = 0.5 * (hessian_xy - hessian_yx)

    square = gamma_1**2 + gamma_2**2 - omega**2

    # The square root of zero has no finite gradient, so it is never evaluated there.
    is_real = square > 0.0
    root = xp.where(is_real, xp.sqrt(xp.where(is_real, square, 1.0)), 0.0)

    return 1.0 - kappa + sign * root


class LineOfSightLensCalc(ag.LensCalc):
    """An `ag.LensCalc` whose eigen values, critical curves and caustics allow for a Jacobian which is not symmetric."""

    def _eigen_value_2d_from(self, grid, sign, xp=np):
        eigen_value = eigen_value_from(
            *self.hessian_from(grid=grid, xp=xp), sign=sign, xp=xp
        )

        return (
            aa.Array2D(values=eigen_value, mask=grid.mask) if xp is np else eigen_value
        )

    def tangential_eigen_value_from(self, grid, xp=np) -> aa.Array2D:
        """Returns the tangential eigen value of the Jacobian (see `ag.LensCalc.tangential_eigen_value_from`)."""
        return self._eigen_value_2d_from(grid=grid, sign=-1.0, xp=xp)

    def radial_eigen_value_from(self, grid, xp=np) -> aa.Array2D:
        """Returns the radial eigen value of the Jacobian (see `ag.LensCalc.radial_eigen_value_from`)."""
        return self._eigen_value_2d_from(grid=grid, sign=1.0, xp=xp)

    def shear_yx_2d_via_hessian_from(self, grid, xp=np):
        """Raises an exception, because a shear alone does not describe a Jacobian which is not symmetric."""
        raise exc.LineOfSightException(
            "The shear map of a tracer whose deflections have a curl is not supported, because its Jacobian has a "
            "rotation as well as a convergence and a shear. Use hessian_from."
        )

    def _make_eigen_fn(self, kind: str, pixel_scales=(0.05, 0.05)):
        """The JAX eigen value at one position, which `ag.LensCalc` traces zero contours of."""
        import jax
        import jax.numpy as jnp
        from jax.tree_util import Partial

        deflections_yx_scalar = self.deflections_yx_scalar
        sign = -1.0 if kind == "tangential" else 1.0

        def eigen_value(position):
            # Rows are the derivatives with respect to y and x, columns the y and x deflections.
            h = jnp.stack(
                jax.jacfwd(deflections_yx_scalar, argnums=(0, 1))(
                    position[0], position[1], pixel_scales
                )
            )
            return eigen_value_from(
                h[0, 0], h[0, 1], h[1, 0], h[1, 1], sign=sign, xp=jnp
            )

        return Partial(eigen_value)


def lens_calc_cls_from(tracer):
    """
    Returns the `LensCalc` class for a tracer: `ag.LensCalc`, or `LineOfSightLensCalc` if it has no potential.

    Parameters
    ----------
    tracer
        The tracer whose critical curves, caustics or Einstein radius are computed.
    """
    return ag.LensCalc if plane.has_potential(tracer) else LineOfSightLensCalc
