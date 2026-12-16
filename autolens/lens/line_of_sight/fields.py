r"""
Tidal fields of the line of sight of a strong lens, which distort the deflector as well as the source.

Structure between the observer, the deflector and the source adds shear on three sight lines: observer to deflector
(``od``), observer to source (``os``) and deflector to source (``ds``). An ``ExternalShear`` in the lens plane adds one
uniform term to the deflections. It cannot describe foreground structure, which also changes where light crosses the
deflector. The two fields in this module can:

- ``LineOfSightField`` has one shear for each sight line:
  :math:`\beta = A_{\rm os}\,\theta - A_{\rm ds}\,\alpha(A_{\rm od}\,\theta)`.
- ``LineOfSightMinimalField`` has the combination a lens model can measure:
  :math:`\tilde\beta = A_{\rm LOS}\,\theta - A_{\rm od}^T\,\alpha(A_{\rm od}\,\theta)`.

Here :math:`\alpha` is the total deflection of the other masses in the plane and each :math:`A = 1 - \Gamma` is a
distortion matrix (see ``autolens.lens.line_of_sight.matrices``).

Foreground and background distortions act on the deflections of the other masses, so they are not a term which can be
summed with them. A field which does this *couples* to its plane (``couples_to_plane``). The ``Tracer`` evaluates such a
plane as a whole (see ``autolens.lens.line_of_sight.plane``), through the field's ``plane_deflections_yx_2d_from``,
``plane_convergence_2d_from`` and ``plane_potential_2d_from``. The field's own ``deflections_yx_2d_from``,
``convergence_2d_from`` and ``potential_2d_from`` raise an exception, so that summing it with other members cannot give a wrong answer.

Both fields assume one lens plane and one source plane. The distortions act on the masses of the lens plane. The light of
its galaxies is evaluated at the observed positions :math:`\theta`, so it describes their observed, distorted emission.

A light profile of the lens therefore has its observed shape and centre, while a mass profile has those before the
foreground distortion :math:`A_{\rm od}`. The two differ at first order in the foreground shear. Tying them together, with
shared parameters or a light and mass profile (``lmp``), ignores that difference, whose size is about that of ``shear_od``.

References
----------
- Fleury, Larena & Uzan 2021, arXiv:2104.08883
- Hogg et al. 2025, arXiv:2501.16292
"""

from typing import List, Optional, Tuple, Type

import numpy as np

import autoarray as aa
import autogalaxy as ag

from autogalaxy.galaxy.mass_field import MassField
from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear

from autolens import exc
from autolens.lens.line_of_sight import matrices


def _raw_array(values):
    """The raw array held by a data structure, or the input itself if it is one already."""
    return values.array if hasattr(values, "array") else values


class AbstractLineOfSightField(MassField):
    """
    Behaviour shared by `LineOfSightField` and `LineOfSightMinimalField`.

    Both evaluate the deflections of their plane as theta - A_2 theta + A_3 alpha(A_1 theta) and differ only in the
    three matrices, which a subclass returns from `_plane_matrices_from`.
    """

    def _set_shears(self, kwargs: dict, **shears):
        """
        Store the shears as attributes, raising if one is not an `ExternalShear` or if there are unknown arguments.
        """
        if kwargs:
            raise exc.GalaxyException(
                f"{type(self).__name__} received the unknown argument(s) {', '.join(map(repr, kwargs))}. Other mass "
                f"components belong on a Galaxy or a MassField."
            )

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

    @property
    def couples_to_plane(self) -> bool:
        """
        Whether the field changes the deflections of the other masses in its plane.

        This depends only on which arguments are `None`, never on their values.
        """
        raise NotImplementedError

    @property
    def has_potential(self) -> bool:
        """
        Whether the deflections of the plane which holds the field are the gradient of a potential.

        If they are not, the lensing Jacobian is not symmetric. This depends only on which arguments are `None`.
        """
        raise NotImplementedError

    @property
    def is_sum_of_profiles(self) -> bool:
        """Whether the field is fully described by the sum of the mass profiles it holds."""
        raise NotImplementedError

    def _plane_matrices_from(self, xp=np) -> Tuple:
        """The matrices (A_1, A_2, A_3) of the plane deflections theta - A_2 theta + A_3 alpha(A_1 theta)."""
        raise NotImplementedError

    @staticmethod
    def _distortion_matrix_from(shear: Optional[ExternalShear], omega=None, xp=np):
        """The distortion matrix of a shear and a rotation, either of which may be `None`."""
        return matrices.distortion_matrix_from(
            gamma_1=0.0 if shear is None else shear.gamma_1,
            gamma_2=0.0 if shear is None else shear.gamma_2,
            omega=0.0 if omega is None else omega,
            xp=xp,
        )

    def _grid_distorted_from(self, grid: aa.type.Grid2DLike, xp=np):
        """The positions A_1 theta where light from the image-plane grid crosses the plane's other masses."""
        return aa.Grid2DIrregular(
            values=matrices.grid_distorted_from(
                grid=grid, distortion_matrix=self._plane_matrices_from(xp=xp)[0]
            ),
            xp=xp,
        )

    def image_plane_positions_from(self, positions: np.ndarray) -> np.ndarray:
        """
        Returns the image-plane positions where light crosses the plane at the input positions, inv(A_1) positions.

        A mass whose centre is c in its model is observed around inv(A_1) c.

        Parameters
        ----------
        positions
            The (y,x) positions in the undistorted lens plane, as a raw array of shape [total_positions, 2].
        """
        return matrices.grid_distorted_from(
            grid=positions,
            distortion_matrix=np.linalg.inv(self._plane_matrices_from()[0]),
        )

    @staticmethod
    def _check_masses(masses: List):
        """Raise if the other masses of the plane include a line-of-sight field, which is not a mass in the plane."""
        if any(isinstance(mass, AbstractLineOfSightField) for mass in masses):
            raise exc.GalaxyException(
                "The masses of the plane include a line-of-sight field. A plane can hold only one line-of-sight "
                "field when that field changes the deflections of the other masses, and `masses` must hold only "
                "those other masses."
            )

    @aa.decorators.to_vector_yx
    def plane_deflections_yx_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> np.ndarray:
        """
        Returns the 2D deflection angles of the whole lens plane: this field and the plane's other masses together.

        Parameters
        ----------
        grid
            The 2D (y, x) image-plane coordinates where the deflection angles are evaluated.
        masses
            The other members of the plane, such as its galaxies. Must be passed by keyword.
        """
        self._check_masses(masses)

        _, matrix_uniform, matrix_out = self._plane_matrices_from(xp=xp)

        deflections = matrices.grid_distorted_from(
            grid=grid, distortion_matrix=xp.eye(2) - matrix_uniform
        )

        if not masses:
            return deflections

        grid_distorted = self._grid_distorted_from(grid=grid, xp=xp)

        return deflections + matrices.grid_distorted_from(
            grid=sum(
                _raw_array(mass.deflections_yx_2d_from(grid=grid_distorted, xp=xp))
                for mass in masses
            ),
            distortion_matrix=matrix_out,
        )

    @aa.over_sample
    @aa.decorators.to_array
    def plane_convergence_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> np.ndarray:
        """
        Returns the 2D convergence of the whole lens plane, half the divergence of `plane_deflections_yx_2d_from`.

        This needs the shear of the other masses as well as their convergence. The convergence is that of the
        masses themselves and the shear is computed from their deflections via `LensCalc.hessian_from`.

        Parameters
        ----------
        grid
            The 2D (y, x) image-plane coordinates where the convergence is evaluated.
        masses
            The other members of the plane, such as its galaxies. Must be passed by keyword.
        """
        self._check_masses(masses)

        matrix_in, matrix_uniform, matrix_out = self._plane_matrices_from(xp=xp)

        convergence = (
            0.5 * xp.trace(xp.eye(2) - matrix_uniform) * xp.ones(grid.shape[0])
        )

        if not masses:
            return convergence

        grid_distorted = self._grid_distorted_from(grid=grid, xp=xp)

        kappa = sum(
            _raw_array(mass.convergence_2d_from(grid=grid_distorted, xp=xp))
            for mass in masses
        )

        # The grid depends on the shear, so it is traced when the shear is. The JAX Hessian only accepts a traced grid
        # as a raw array.
        hessian_yy, hessian_xy, hessian_yx, hessian_xx = map(
            _raw_array,
            ag.LensCalc.from_mass_obj(ag.Galaxies(masses)).hessian_from(
                grid=grid_distorted if xp is np else grid_distorted.array, xp=xp
            ),
        )

        gamma_1 = 0.5 * (hessian_xx - hessian_yy)
        gamma_2 = 0.5 * (hessian_xy + hessian_yx)

        # 0.5 tr(A_3 H A_1) = 0.5 tr(P H), where P = A_1 A_3 and, for (y,x) vectors,
        # H = [[kappa - gamma_1, gamma_2], [gamma_2, kappa + gamma_1]].
        product = matrix_in @ matrix_out

        return convergence + 0.5 * (
            (product[0, 0] + product[1, 1]) * kappa
            + (product[1, 1] - product[0, 0]) * gamma_1
            + (product[0, 1] + product[1, 0]) * gamma_2
        )

    def plane_potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> aa.Array2D:
        """
        Returns the 2D potential of the whole lens plane, if its deflections are the gradient of one.

        Parameters
        ----------
        grid
            The 2D (y, x) image-plane coordinates where the potential is evaluated.
        masses
            The other members of the plane, such as its galaxies. Must be passed by keyword.
        """
        raise NotImplementedError

    def _raise_if_couples(self, method: str):
        """Raise if the field has no lensing quantities separate from those of the rest of its plane."""
        if self.couples_to_plane:
            raise exc.GalaxyException(
                f"{type(self).__name__}.{method} is not defined, because the field changes the deflections of every "
                f"other mass in its plane and so cannot be evaluated alone or summed with them. Evaluate the plane "
                f"as a whole: use a Tracer, e.g. Tracer(galaxies=[lens, source], fields=[field]), or pass the "
                f"plane's galaxies as `masses` to the field's plane_{method}."
            )

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D deflection angles the field adds to its plane, if they do not depend on the other masses.

        Raises an exception if the field couples to its plane.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the deflection angles are evaluated.
        """
        raise NotImplementedError

    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D convergence the field adds to its plane, if it does not depend on the other masses.

        Raises an exception if the field couples to its plane.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the convergence are evaluated.
        """
        raise NotImplementedError

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D potential the field adds to its plane, if it has one which does not depend on the other masses.

        Raises an exception if the field couples to its plane, or if it has a rotation.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the potential are evaluated.
        """
        raise NotImplementedError

    def check_profiles_can_be_listed(self, cls: Type):
        """
        Raise if listing the field's profiles of type `cls` would misrepresent the field.

        Code which lists mass profiles generally sums them. The shears of different sight lines must not be summed,
        and a rotation is not held by any profile.
        """
        if self.has(cls=cls) and not self.is_sum_of_profiles:
            raise exc.GalaxyException(
                f"The mass profiles of a {type(self).__name__} cannot be listed, because the field is not their "
                f"sum. Use its attributes by name (e.g. `shear_od`) instead."
            )

    def cls_list_from(self, cls: Type, cls_filtered: Optional[Type] = None) -> List:
        """
        Returns the components of the field which are an instance of `cls` (see `MassProfileAggregate`).

        Raises an exception if this would list shears whose sum is not the field.
        """
        self.check_profiles_can_be_listed(cls=cls)

        return super().cls_list_from(cls=cls, cls_filtered=cls_filtered)

    def extract_attribute(self, cls, attr_name):
        """
        Returns an attribute of every component of the field which is a `cls` (see `MassProfileAggregate`).

        Raises an exception if this would list shears whose sum is not the field.
        """
        self.check_profiles_can_be_listed(cls=cls)

        return super().extract_attribute(cls=cls, attr_name=attr_name)


class LineOfSightField(AbstractLineOfSightField):
    r"""
    The tidal field of the line of sight, with one shear for each of its three sight lines.

    The plane which holds the field has the lens equation (Fleury, Larena & Uzan 2021, Eq. 3.16, without constant
    displacements and with pure shears):

    .. math::

        \beta = A_{\rm os}\,\theta - A_{\rm ds}\,\alpha(A_{\rm od}\,\theta)

    where :math:`\alpha` is the deflection of the other masses in the plane.

    The other masses are described in the undistorted lens plane. A model fitted with an ``ExternalShear`` or a
    ``LineOfSightMinimalField`` without ``shear_od`` instead describes the effective lens, as distorted by the
    foreground.

    The three shears are degenerate in a lens model, so this field is suited to calculations where they are known.
    ``minimal_field_from`` returns the equivalent ``LineOfSightMinimalField``.

    The field always couples to its plane, so it is evaluated through a ``Tracer`` or its ``plane_`` methods. Its
    deflections are not the gradient of a potential in general, so it has none. It assumes one lens plane and one
    source plane.
    """

    def __init__(
        self,
        redshift: float,
        shear_od: Optional[ExternalShear] = None,
        shear_os: Optional[ExternalShear] = None,
        shear_ds: Optional[ExternalShear] = None,
        **kwargs,
    ):
        """
        The tidal field of the line of sight, with one shear for each of its three sight lines.

        Parameters
        ----------
        redshift
            The redshift of the lens plane.
        shear_od
            The shear from the observer to the deflector. `None` is no distortion.
        shear_os
            The shear from the observer to the source, excluding the deflector. `None` is no distortion.
        shear_ds
            The shear from the deflector to the source. `None` is no distortion.
        kwargs
            Only `label` is accepted, the `af.ModelObject` attribute which `dict()` includes.
        """
        super().__init__(redshift=redshift, label=kwargs.pop("label", None))

        self._set_shears(
            kwargs, shear_od=shear_od, shear_os=shear_os, shear_ds=shear_ds
        )

    @property
    def couples_to_plane(self) -> bool:
        """Always `True`: the field is evaluated together with the other masses of its plane."""
        return True

    @property
    def has_potential(self) -> bool:
        """Always `False`: the deflections of the plane are not the gradient of a potential in general."""
        return False

    @property
    def is_sum_of_profiles(self) -> bool:
        return False

    def _plane_matrices_from(self, xp=np) -> Tuple:
        return (
            self._distortion_matrix_from(self.shear_od, xp=xp),
            self._distortion_matrix_from(self.shear_os, xp=xp),
            self._distortion_matrix_from(self.shear_ds, xp=xp),
        )

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Raises an exception, because the field has no deflections separate from those of its plane."""
        self._raise_if_couples(method="deflections_yx_2d_from")

    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Raises an exception, because the field has no convergence separate from that of its plane."""
        self._raise_if_couples(method="convergence_2d_from")

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Raises an exception, because the field has no potential separate from that of its plane."""
        self._raise_if_couples(method="potential_2d_from")

    def plane_potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> aa.Array2D:
        """Raises an exception, because the deflections of the plane are not the gradient of a potential in general."""
        raise exc.GalaxyException(
            "A plane with a LineOfSightField has no potential in general: its deflections are "
            "theta - A_os theta + A_ds alpha(A_od theta), which is not the gradient of a potential unless A_ds is the "
            "transpose of A_od. The LineOfSightMinimalField has a potential if its omega_los is None."
        )

    @property
    def gamma_los(self) -> Tuple[float, float]:
        """
        The (gamma_1, gamma_2) line-of-sight shear gamma_od + gamma_os - gamma_ds, correct to first order in the shears.
        """
        return matrices.gamma_los_first_order_from(
            *(
                (0.0, 0.0) if shear is None else (shear.gamma_1, shear.gamma_2)
                for shear in (self.shear_od, self.shear_os, self.shear_ds)
            )
        )

    def distortion_matrix_los_from(self, xp=np) -> np.ndarray:
        """
        Returns the exact line-of-sight distortion matrix A_LOS = A_od^T inv(A_ds) A_os, which acts on (y,x) vectors.

        It has a convergence and a rotation of second order in the shears.
        """
        matrix_od, matrix_os, matrix_ds = self._plane_matrices_from(xp=xp)

        return matrices.distortion_matrix_los_from(
            distortion_matrix_od=matrix_od,
            distortion_matrix_os=matrix_os,
            distortion_matrix_ds=matrix_ds,
            xp=xp,
        )

    def omega_los_from(self, xp=np) -> float:
        """Returns the rotation of the exact A_LOS, which is of second order in the shears."""
        return matrices.convergence_shear_rotation_from(
            self.distortion_matrix_los_from(xp=xp)
        )[3]

    def source_transformation_from(self, xp=np) -> np.ndarray:
        """
        Returns the matrix M = A_od^T inv(A_ds) which maps this field's source plane to that of the minimal form.

        The relation M beta = A_LOS theta - A_od^T alpha(A_od theta) is exact.
        """
        matrix_od, _, matrix_ds = self._plane_matrices_from(xp=xp)

        return matrices.source_transformation_from(
            distortion_matrix_od=matrix_od, distortion_matrix_ds=matrix_ds, xp=xp
        )

    def minimal_field_from(self, xp=np) -> "LineOfSightMinimalField":
        """
        Returns the `LineOfSightMinimalField` equivalent to this field after the source transformation M.

        Its `shear_los` and `omega_los` are the shear and rotation of the exact A_LOS, not their first-order values. A
        minimal field has no convergence, so the convergence kappa_LOS of A_LOS is dropped. The transformed source
        positions therefore differ by exactly kappa_LOS theta, which is of second order in the shears.
        """
        _, gamma_1, gamma_2, omega = matrices.convergence_shear_rotation_from(
            self.distortion_matrix_los_from(xp=xp)
        )

        return LineOfSightMinimalField(
            redshift=self.redshift,
            shear_los=ExternalShear(gamma_1=gamma_1, gamma_2=gamma_2),
            shear_od=self.shear_od,
            omega_los=omega,
        )


class LineOfSightMinimalField(AbstractLineOfSightField):
    r"""
    The tidal field of the line of sight, with only the combinations of shears a lens model can measure.

    The plane which holds the field has the lens equation (Fleury, Larena & Uzan 2021, Eq. 3.17):

    .. math::

        \tilde\beta = A_{\rm LOS}\,\theta - A_{\rm od}^T\,\alpha(A_{\rm od}\,\theta)

    where :math:`\alpha` is the deflection of the other masses in the plane, :math:`A_{\rm LOS}` has the shear
    ``shear_los`` and the rotation ``omega_los``, and :math:`\tilde\beta` is the source position after a linear
    transformation that an unknown source absorbs. To first order in the shears,
    :math:`\gamma_{\rm LOS} = \gamma_{\rm od} + \gamma_{\rm os} - \gamma_{\rm ds}`.

    **Relation to ExternalShear:** with only ``shear_los``, the field is identical to an ``ExternalShear`` in the lens
    plane. The other masses are then the effective lens, as distorted by the foreground: their potential is
    :math:`\psi(A_{\rm od}\,\theta)`, not :math:`\psi(\theta)`, so for example their ellipticity includes a
    contribution from :math:`\gamma_{\rm od}`. This is not the minimal model of Hogg et al. 2025, which has five
    parameters: both components of ``shear_los``, both components of ``shear_od``, and ``omega_los``. Giving
    ``shear_od`` and ``omega_los`` as well makes it that model.

    The field couples to its plane only if ``shear_od`` is given. It assumes one lens plane and one source plane.
    """

    def __init__(
        self,
        redshift: float,
        shear_los: ExternalShear,
        shear_od: Optional[ExternalShear] = None,
        omega_los: Optional[float] = None,
        **kwargs,
    ):
        """
        The tidal field of the line of sight, with only the combinations of shears a lens model can measure.

        Parameters
        ----------
        redshift
            The redshift of the lens plane.
        shear_los
            The line-of-sight shear, gamma_od + gamma_os - gamma_ds to first order.
        shear_od
            The shear from the observer to the deflector. `None` means the other masses describe the effective lens,
            as distorted by the foreground.
        omega_los
            The line-of-sight rotation, which is of second order in the shears. `None` is no rotation.
        kwargs
            Only `label` is accepted, the `af.ModelObject` attribute which `dict()` includes.
        """
        super().__init__(redshift=redshift, label=kwargs.pop("label", None))

        if shear_los is None:
            raise exc.GalaxyException(
                "LineOfSightMinimalField requires a shear_los, which must be an ExternalShear."
            )

        self._set_shears(kwargs, shear_los=shear_los, shear_od=shear_od)
        self.omega_los = omega_los

    @property
    def couples_to_plane(self) -> bool:
        """
        Whether the field changes the deflections of the other masses in its plane: `True` if `shear_od` is given.

        A `shear_od` of zero couples too, because the result never depends on values.
        """
        return self.shear_od is not None

    @property
    def has_potential(self) -> bool:
        """`True` unless `omega_los` is given, because the deflections of a rotation have a curl."""
        return self.omega_los is None

    @property
    def is_sum_of_profiles(self) -> bool:
        return self.shear_od is None and self.omega_los is None

    def _plane_matrices_from(self, xp=np) -> Tuple:
        matrix_od = self._distortion_matrix_from(self.shear_od, xp=xp)

        return (
            matrix_od,
            self._distortion_matrix_from(self.shear_los, omega=self.omega_los, xp=xp),
            matrix_od.T,
        )

    @property
    def gamma_los(self) -> Tuple[float, float]:
        """The (gamma_1, gamma_2) line-of-sight shear, which are the components of `shear_los`."""
        return self.shear_los.gamma_1, self.shear_los.gamma_2

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D deflection angles of the field: those of `shear_los`, plus the rotation if there is one.

        Raises an exception if `shear_od` is given, because the field then has no deflections separate from those of
        its plane.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the deflection angles are evaluated.
        """
        self._raise_if_couples(method="deflections_yx_2d_from")

        deflections = self.shear_los.deflections_yx_2d_from(grid=grid, xp=xp)

        if self.omega_los is None:
            return deflections

        return deflections + matrices.grid_distorted_from(
            grid=grid,
            distortion_matrix=xp.eye(2)
            - self._distortion_matrix_from(None, omega=self.omega_los, xp=xp),
        )

    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D convergence of the field, which is zero: neither a shear nor a rotation has one.

        Raises an exception if `shear_od` is given, because the field then has no convergence separate from that of
        its plane.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the convergence are evaluated.
        """
        self._raise_if_couples(method="convergence_2d_from")

        return self.shear_los.convergence_2d_from(grid=grid, xp=xp)

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the 2D potential of the field, which is that of `shear_los`.

        Raises an exception if `shear_od` is given, because the field then has no potential separate from that of its
        plane, or if `omega_los` is given, because the deflections of a rotation are not the gradient of a potential.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where values of the potential are evaluated.
        """
        self._raise_if_couples(method="potential_2d_from")
        self._raise_if_rotates()

        return self.shear_los.potential_2d_from(grid=grid, xp=xp)

    def _raise_if_rotates(self):
        """Raise if the field has a rotation, whose deflections have a curl."""
        if self.omega_los is not None:
            raise exc.GalaxyException(
                "A LineOfSightMinimalField with an omega_los has no potential, because the deflections of a rotation "
                "have a curl and so are not the gradient of a potential."
            )

    @aa.over_sample
    @aa.decorators.to_array
    def _plane_potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> np.ndarray:
        grid_distorted = self._grid_distorted_from(grid=grid, xp=xp)

        return _raw_array(self.shear_los.potential_2d_from(grid=grid, xp=xp)) + sum(
            _raw_array(mass.potential_2d_from(grid=grid_distorted, xp=xp))
            for mass in masses
        )

    def plane_potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, *, masses: List
    ) -> aa.Array2D:
        """
        Returns the 2D potential of the whole lens plane: that of `shear_los`, plus psi(A_od theta) for the masses.

        Raises an exception if `omega_los` is given, because the deflections of a rotation are not the gradient of a
        potential.

        Parameters
        ----------
        grid
            The 2D (y, x) image-plane coordinates where the potential is evaluated.
        masses
            The other members of the plane, such as its galaxies. Must be passed by keyword.
        """
        self._raise_if_rotates()
        self._check_masses(masses)

        return self._plane_potential_2d_from(grid=grid, xp=xp, masses=masses)
