"""
Mass fields which describe the shear of structure in front of and behind a strong lens, as well as in its plane.

Foreground structure changes where light crosses the lens, so its effect is not a term which can be added to the
deflections of the lens. A `Tracer` therefore evaluates a plane with such a field as a whole (see
`autolens.lens.line_of_sight.plane`). The equations are in `autolens.lens.line_of_sight.matrices`.
"""

from typing import Dict, List, Optional, Tuple, Type

import numpy as np

from autonerves.dictable import instance_as_dict

from autogalaxy.galaxy.mass_field import MassField
from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear

from autolens import exc
from autolens.lens.line_of_sight import matrices


class AbstractLineOfSightField(MassField):
    """
    Behaviour shared by `LineOfSightField` and `LineOfSightMinimalField`.

    If `is_sum_of_profiles` is `False`, the field's effect on its plane is not the sum of its shears. Listing its
    profiles then raises an exception, so that a calculation which would sum them cannot give a wrong answer.
    """

    # These depend on which arguments are `None`, never on values, so they are static under JAX.

    is_sum_of_profiles = (
        False  # Whether the field is the sum of the mass profiles it holds.
    )
    has_potential = (
        False  # Whether the deflections of its plane are the gradient of a potential.
    )
    has_true_source_plane = (
        True  # Whether source positions are the true ones, not transformed ones.
    )

    def __init__(self, redshift: float, **shears: Optional[ExternalShear]):
        super().__init__(redshift=redshift)

        for name, shear in shears.items():
            if shear is not None and not isinstance(shear, ExternalShear):
                raise exc.GalaxyException(
                    f"{type(self).__name__} received '{name}' = {type(shear).__name__}, which is not an "
                    f"ExternalShear."
                )

            setattr(self, name, shear)

    def __repr__(self):
        names = [
            name
            for name, value in self.__dict__.items()
            if name.startswith(("shear_", "omega_")) and value is not None
        ]

        return (
            f"{type(self).__name__}({', '.join([f'redshift={self.redshift}'] + names)})"
        )

    def plane_matrices_from(self, xp=np) -> Tuple:
        """The matrices (A_1, A_2, A_3) of the plane deflections theta - A_2 theta + A_3 alpha(A_1 theta)."""
        raise NotImplementedError

    def _raise_unless_sum_of_profiles(self):
        if not self.is_sum_of_profiles:
            raise exc.LineOfSightException(
                f"This calculation does not support {self!r}. It sums mass profiles, but the effect of this field is "
                f"not the sum of its shears. Use the deflections, convergence or ray-tracing of a Tracer which holds "
                f"the field."
            )

    @property
    def profile_dict(self) -> Dict:
        self._raise_unless_sum_of_profiles()

        return super().profile_dict

    def cls_list_from(self, cls: Type, cls_filtered: Optional[Type] = None) -> List:
        profiles = super().cls_list_from(cls=cls, cls_filtered=cls_filtered)

        if profiles:
            self._raise_unless_sum_of_profiles()

        return profiles

    def dict(self) -> Dict:
        return instance_as_dict(self)


class LineOfSightField(AbstractLineOfSightField):
    r"""
    The shear of the line of sight, with one shear for each of its three sight lines.

    The lens equation is (Fleury, Larena & Uzan 2021, Eq. 3.16)

    .. math::

        \beta = A_{\rm os}\,\theta - A_{\rm ds}\,\alpha(A_{\rm od}\,\theta)

    where :math:`\alpha` is the deflection of the other masses in the plane and each :math:`A` is the distortion matrix
    of one shear.

    Strong lensing alone cannot measure the three shears, so use this field when they are known or when weak lensing is
    fitted too. For strong lensing alone, ``minimal_field_from`` returns the equivalent ``LineOfSightMinimalField``,
    which can be fitted.

    - **Planes:** the tracer must have one lens plane, at the redshift of the field, and at most one source plane.
    - **Light and mass:** lens light is at observed positions and lens mass at distorted ones. Do not tie their shapes
      or centres, for example with a light and mass profile.
    - **Weak lensing:** this field predicts the shear of background galaxies, so joint fits of strong and weak lensing
      should use it. Strong lensing measures :math:`\gamma_{\rm od}` and :math:`\gamma_{\rm LOS}`, and weak lensing
      measures :math:`\gamma_{\rm os}`. Together they give :math:`\gamma_{\rm ds}`.
    - **Potential:** the deflections are not the gradient of a potential in general, so the potential is NaN and time
      delays raise an error.
    """

    def __init__(
        self,
        redshift: float,
        shear_od: Optional[ExternalShear] = None,
        shear_os: Optional[ExternalShear] = None,
        shear_ds: Optional[ExternalShear] = None,
    ):
        """
        The shear of the line of sight, with one shear for each of its three sight lines.

        Parameters
        ----------
        redshift
            The redshift of the lens plane.
        shear_od
            The shear from the observer to the deflector. `None` is no shear.
        shear_os
            The shear from the observer to the source, excluding the deflector. `None` is no shear.
        shear_ds
            The shear from the deflector to the source. `None` is no shear.
        """
        super().__init__(
            redshift=redshift, shear_od=shear_od, shear_os=shear_os, shear_ds=shear_ds
        )

    def plane_matrices_from(self, xp=np) -> Tuple:
        return tuple(
            matrices.distortion_matrix_from(shear=shear, xp=xp)
            for shear in (self.shear_od, self.shear_os, self.shear_ds)
        )

    @property
    def gamma_los(self) -> Tuple[float, float]:
        """
        The (gamma_1, gamma_2) line-of-sight shear gamma_od + gamma_os - gamma_ds, correct to first order in the shears.
        """
        od, os, ds = (
            shear or ExternalShear()
            for shear in (self.shear_od, self.shear_os, self.shear_ds)
        )

        return (
            od.gamma_1 + os.gamma_1 - ds.gamma_1,
            od.gamma_2 + os.gamma_2 - ds.gamma_2,
        )

    def source_transformation_from(self, xp=np) -> np.ndarray:
        """
        Returns the matrix M = A_od^T inv(A_ds), which maps (y,x) source positions of this field to those of the minimal
        form of its lens equation.
        """
        matrix_od, _, matrix_ds = self.plane_matrices_from(xp=xp)

        return matrix_od.T @ xp.linalg.inv(matrix_ds)

    def minimal_field_from(self, xp=np) -> "LineOfSightMinimalField":
        """
        Returns the `LineOfSightMinimalField` which is equivalent to this field after the source transformation M.

        Its shear and rotation are those of the exact A_LOS = A_od^T inv(A_ds) A_os. A minimal field has no convergence,
        so the convergence kappa_LOS of A_LOS is dropped. This moves the transformed source positions by
        kappa_LOS theta, which is of second order in the shears.
        """
        _, matrix_os, _ = self.plane_matrices_from(xp=xp)

        gamma_1, gamma_2, omega = matrices.shear_and_rotation_from(
            self.source_transformation_from(xp=xp) @ matrix_os
        )

        return LineOfSightMinimalField(
            redshift=self.redshift,
            shear_los=ExternalShear(gamma_1=gamma_1, gamma_2=gamma_2),
            shear_od=self.shear_od,
            omega_los=omega,
        )


class LineOfSightMinimalField(AbstractLineOfSightField):
    r"""
    The shear of the line of sight, with only the combinations of shears a lens model can measure.

    The lens equation is (Fleury, Larena & Uzan 2021, Eq. 3.17)

    .. math::

        \tilde\beta = A_{\rm LOS}\,\theta - A_{\rm od}^T\,\alpha(A_{\rm od}\,\theta)

    where :math:`\alpha` is the deflection of the other masses in the plane, :math:`A_{\rm LOS}` is the distortion
    matrix of ``shear_los`` and ``omega_los``, and :math:`A_{\rm od}` is that of ``shear_od``. The source position
    :math:`\tilde\beta` is a linear transformation of the true one, which an unknown source absorbs.

    There are two ways to use it:

    - **Two parameters:** with only ``shear_los``, the field is identical to an ``ExternalShear``. The other masses then
      describe the lens as distorted by the foreground, so their ellipticity includes a contribution from it.
    - **Five parameters:** with ``shear_od`` and ``omega_los`` as well, it is the minimal model of Hogg et al. 2025.

    What to know before using it:

    - **Planes:** with ``shear_od`` or ``omega_los``, the tracer must have one lens plane, at the redshift of the field,
      and at most one source plane.
    - **Light and mass:** with ``shear_od``, lens light is at observed positions and lens mass at distorted ones. Do not
      tie their shapes or centres, for example with a light and mass profile.
    - **Measured shear:** a fit measures the reduced shear :math:`\gamma / (1 - \kappa)` of the exact
      :math:`A_{\rm LOS}`, because the lens and the source absorb its convergence :math:`\kappa`.
    - **Weak lensing:** ``FitWeak`` and ``SimulatorShearYX`` raise an error, because the transformed source changes the
      shears of background galaxies. Far from the lens they are wrong by :math:`\gamma_{\rm od} - \gamma_{\rm ds}` to
      first order. Use a ``LineOfSightField``, which ``field_from`` returns if :math:`\gamma_{\rm ds}` is known. An
      ``ExternalShear`` used as :math:`\gamma_{\rm LOS}` has the same offset, but it is not checked, because the code
      cannot know what the shear represents.
    - **Potential:** with ``omega_los`` the potential is NaN. Time delays raise an error with ``shear_od`` or
      ``omega_los``.
    - **Fermat potential:** with ``shear_od`` and no ``omega_los``, ``LensCalc.fermat_potential_from`` is valid for
      :math:`\tilde\beta`: its differences between images of one source give the time delays to first order in the
      shears.
    """

    has_true_source_plane = False

    def __init__(
        self,
        redshift: float,
        shear_los: ExternalShear,
        shear_od: Optional[ExternalShear] = None,
        omega_los: Optional[float] = None,
    ):
        """
        The shear of the line of sight, with only the combinations of shears a lens model can measure.

        Parameters
        ----------
        redshift
            The redshift of the lens plane.
        shear_los
            The line-of-sight shear, gamma_od + gamma_os - gamma_ds to first order.
        shear_od
            The shear from the observer to the deflector. `None` means the other masses describe the lens as distorted
            by the foreground.
        omega_los
            The line-of-sight rotation, which is of second order in the shears. `None` is no rotation.
        """
        if shear_los is None:
            raise exc.GalaxyException(
                "LineOfSightMinimalField requires a shear_los, which must be an ExternalShear."
            )

        super().__init__(redshift=redshift, shear_los=shear_los, shear_od=shear_od)

        self.omega_los = omega_los

    @property
    def is_sum_of_profiles(self) -> bool:
        return self.shear_od is None and self.omega_los is None

    @property
    def has_potential(self) -> bool:
        # The deflections of a rotation have a curl.
        return self.omega_los is None

    def plane_matrices_from(self, xp=np) -> Tuple:
        matrix_od = matrices.distortion_matrix_from(shear=self.shear_od, xp=xp)
        matrix_los = matrices.distortion_matrix_from(
            shear=self.shear_los, omega=self.omega_los, xp=xp
        )

        return matrix_od, matrix_los, matrix_od.T

    @property
    def gamma_los(self) -> Tuple[float, float]:
        """The (gamma_1, gamma_2) components of `shear_los`."""
        return self.shear_los.gamma_1, self.shear_los.gamma_2

    def field_from(
        self, shear_ds: Optional[ExternalShear] = None, xp=np
    ) -> LineOfSightField:
        """
        Returns the `LineOfSightField` which is equivalent to this field, given the shear from the deflector to the
        source. This is the inverse of `LineOfSightField.minimal_field_from`.

        Its `shear_os` is the shear of A_os = inv(M) A_LOS, where M = A_od^T inv(A_ds). A `LineOfSightField` has no
        convergence or rotation on its sight lines, so those of A_os are dropped. They are of second order or higher in
        the shears. The shears of a field converted to its minimal form and back change only at third order.

        If `shear_od` is `None` it is taken to be zero, so the result is right only if there is no foreground shear. If
        there is one, the other masses have absorbed it, and `shear_os` is wrong by gamma_od to first order.

        Parameters
        ----------
        shear_ds
            The shear from the deflector to the source, which this field does not hold. `None` is no shear.
        """
        field = LineOfSightField(
            redshift=self.redshift, shear_od=self.shear_od, shear_ds=shear_ds
        )

        _, matrix_los, _ = self.plane_matrices_from(xp=xp)

        gamma_1, gamma_2, _ = matrices.shear_and_rotation_from(
            xp.linalg.inv(field.source_transformation_from(xp=xp)) @ matrix_los
        )

        field.shear_os = ExternalShear(gamma_1=gamma_1, gamma_2=gamma_2)

        return field
