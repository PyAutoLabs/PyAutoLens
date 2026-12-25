r"""
The line-of-sight shear which known galaxies and halos are predicted to add to a strong lens.

The fields of ``autolens.lens.line_of_sight.fields`` hold shears which are fitted or assumed. This module calculates
those shears from mass profiles, for example those of galaxies near the lens or of halos in a simulation. The sight
lines ``od``, ``os`` and ``ds`` are defined in ``autolens.lens.line_of_sight.matrices``.

References
----------
- Fleury, Larena & Uzan 2021, arXiv:2104.08883
"""

from typing import Dict, List, Optional, Tuple, Union

import autoarray as aa
import autogalaxy as ag
import numpy as np

from autoarray.validate import is_concrete_scalar

from autogalaxy.galaxy.mass_field import MassField
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.abstract.cosmology import galaxies_in_cosmology_from
from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear

from autolens import exc
from autolens.lens.line_of_sight.fields import (
    AbstractLineOfSightField,
    LineOfSightField,
    LineOfSightMinimalField,
)
from autolens.lens.line_of_sight.matrices import shear_and_rotation_from
from autolens.lens.tracer import Tracer


def _validate_redshifts(redshift_source: float, **redshifts: float):
    """
    Raise unless every one of the named redshifts is between 0 and `redshift_source`.

    Values which are not concrete scalars (e.g. JAX tracers) are not checked.
    """
    if not is_concrete_scalar(redshift_source):
        return

    for name, redshift in redshifts.items():
        if is_concrete_scalar(redshift) and not 0.0 < redshift < redshift_source:
            raise exc.GalaxyException(
                f"{name} must lie strictly between 0 and redshift_source, but {name} = {redshift} and "
                f"redshift_source = {redshift_source}."
            )


def shear_ratio_od_from(
    redshift_perturber: float,
    redshift_lens: float,
    redshift_source: float,
    cosmology: ag.cosmo.LensingCosmology,
    xp=np,
) -> float:
    """
    Returns gamma_od / gamma_os for one perturber, where gamma_os is its shear relative to the final source.

    This is D_pl D_s / (D_l D_ps) for a perturber p in front of the lens l, and zero for one at or behind it.

    Parameters
    ----------
    redshift_perturber
        The redshift of the perturber, strictly between 0 and `redshift_source`.
    redshift_lens
        The redshift of the main deflector, strictly between 0 and `redshift_source`.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology which provides the distances.
    """
    _validate_redshifts(
        redshift_source,
        redshift_lens=redshift_lens,
        redshift_perturber=redshift_perturber,
    )

    # The scaling factor is zero for equal redshifts, so a perturber behind the lens is moved to it.
    return cosmology.scaling_factor_between_redshifts_from(
        redshift_0=xp.minimum(redshift_perturber, redshift_lens),
        redshift_1=redshift_lens,
        redshift_final=redshift_source,
        xp=xp,
    )


def shear_ratio_ds_from(
    redshift_perturber: float,
    redshift_lens: float,
    redshift_source: float,
    cosmology: ag.cosmo.LensingCosmology,
    xp=np,
) -> float:
    """
    Returns gamma_ds / gamma_os for one perturber, where gamma_os is its shear relative to the final source.

    This is D_lp D_s / (D_p D_ls) for a perturber p behind the lens l, and zero for one at or in front of it.

    Parameters
    ----------
    redshift_perturber
        The redshift of the perturber, strictly between 0 and `redshift_source`.
    redshift_lens
        The redshift of the main deflector, strictly between 0 and `redshift_source`.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology which provides the distances.
    """
    _validate_redshifts(
        redshift_source,
        redshift_lens=redshift_lens,
        redshift_perturber=redshift_perturber,
    )

    # The scaling factor is zero for equal redshifts, so a perturber in front of the lens is moved to it.
    return cosmology.scaling_factor_between_redshifts_from(
        redshift_0=redshift_lens,
        redshift_1=xp.maximum(redshift_perturber, redshift_lens),
        redshift_final=redshift_source,
        xp=xp,
    )


class LineOfSightPrediction:
    r"""
    The line-of-sight shear of a strong lens, predicted from the mass of perturbers near its line of sight.

    Each perturber has a shear and a convergence on each sight line. Its mass profiles are scaled to the source, so the
    second derivatives of its potential at ``position`` give its ``os`` values. The others follow from the distances
    (Fleury, Larena & Uzan 2021): a perturber in front of the lens has an ``od`` value, one behind it has a ``ds``
    value, and one at its redshift has neither. The line-of-sight value is :math:`{\rm od} + {\rm os} - {\rm ds}`.

    These first-order values are simple sums over the perturbers, and the fields and tracer use them.
    ``multi_plane_from`` instead gives totals which include the lensing of one perturber by another.

    What to know before using it:

    - **First order:** every method except ``multi_plane_from`` evaluates the perturbers on the straight path at
      ``position`` and leaves out their products. ``multi_plane_from`` includes the bending of the path by nearer
      perturbers and the products. For shears of about 0.03, the measured errors of the first-order shear were 4e-4
      for point masses, and 2e-3 for halos with a line-of-sight convergence of 0.11.
    - **Shear:** the first-order shears are unreduced, so they are not divided by :math:`1 - \kappa`. A fit measures
      the ``los`` ``reduced_shear`` of ``multi_plane_from``, as the source and lens absorb the convergence.
    - **Centres:** the centres of the perturbers are true positions, as in a ``Tracer``. The observed position of a
      background perturber is itself lensed by nearer ones. Using observed positions gave errors of about 0.001 to
      0.002 for shears of 0.03.
    - **Convergence:** it is reported, but the fields hold only shears. Traced positions therefore differ from those of
      full multi-plane ray tracing at first order in the convergences, which rescale the lens and source like a mass
      sheet does. The convergence can be larger than the shear.
    - **Deflection:** the constant deflection of each perturber is left out of the fields, because it cannot be
      observed.
    - **Distance:** a perturber must be far enough away that its shear is uniform across the lens. Flexion is not
      included.
    - **Double counting:** do not also put a perturber in the tracer. ``tracer_from`` raises an exception if you do.
    """

    def __init__(
        self,
        perturbers: List[Union[ag.Galaxy, MassField]],
        redshift_lens: float,
        redshift_source: float,
        cosmology: Optional[ag.cosmo.LensingCosmology] = None,
        position: Tuple[float, float] = (0.0, 0.0),
    ):
        """
        The line-of-sight shear of a strong lens, predicted from the mass of perturbers near its line of sight.

        Parameters
        ----------
        perturbers
            The galaxies and mass fields which shear the lens, excluding the lens itself. The list may be empty.
        redshift_lens
            The redshift of the lens.
        redshift_source
            The redshift of the source, which the mass profiles of the perturbers are scaled to.
        cosmology
            The cosmology which provides the distances. `None` is that of `default_cosmology`.
        position
            The (y,x) position where the shears are evaluated, normally the centre of the lens.
        """
        if not isinstance(perturbers, (list, tuple)):
            raise exc.GalaxyException(
                f"The perturbers of a LineOfSightPrediction must be a list of Galaxy or MassField objects, but a "
                f"{type(perturbers).__name__} was input."
            )

        _validate_redshifts(redshift_source, redshift_lens=redshift_lens)

        for index, perturber in enumerate(perturbers):
            if isinstance(perturber, AbstractLineOfSightField) or not isinstance(
                perturber, (ag.Galaxy, MassField)
            ):
                raise exc.GalaxyException(
                    f"The perturbers of a LineOfSightPrediction must be Galaxy or MassField objects, but the entry at "
                    f"index {index} is a {type(perturber).__name__}. A line-of-sight field already holds the shears "
                    f"which this class predicts, so it cannot be a perturber."
                )

            _validate_redshifts(redshift_source, redshift_perturber=perturber.redshift)

        self.redshift_lens = redshift_lens
        self.redshift_source = redshift_source
        self.cosmology = cosmology or ag.cosmo.default_cosmology()
        self.perturbers = galaxies_in_cosmology_from(
            galaxies=list(perturbers), cosmology=self.cosmology
        )
        self.position = position

    @staticmethod
    def _hessian_from(perturber, position, xp=np) -> List[float]:
        """Returns the (H_yy, H_xy, H_yx, H_xx) of one perturber at a (y,x) position."""
        grid = xp.array([[position[0], position[1]]])

        if xp is np:
            grid = aa.Grid2DIrregular(values=grid)

        return [
            component[0]
            for component in ag.LensCalc.from_mass_obj(perturber).hessian_from(
                grid=grid, xp=xp
            )
        ]

    def _hessians_from(self, xp=np) -> np.ndarray:
        """Returns the (H_yy, H_xy, H_yx, H_xx) of every perturber at `position`, with shape [perturbers, 4]."""
        if not self.perturbers:
            return xp.zeros((0, 4))

        return xp.array(
            [
                self._hessian_from(perturber, position=self.position, xp=xp)
                for perturber in self.perturbers
            ]
        )

    def _sight_lines_from(self, values_os: np.ndarray, xp=np) -> Dict[str, np.ndarray]:
        """Returns the values on every sight line, given those of each perturber from the observer to the source."""
        ratios_od, ratios_ds = (
            xp.array(
                [
                    ratio_from(
                        redshift_perturber=perturber.redshift,
                        redshift_lens=self.redshift_lens,
                        redshift_source=self.redshift_source,
                        cosmology=self.cosmology,
                        xp=xp,
                    )
                    for perturber in self.perturbers
                ]
            )
            for ratio_from in (shear_ratio_od_from, shear_ratio_ds_from)
        )

        # The transposes multiply each row, one per perturber, by its ratio.
        values_od = (values_os.T * ratios_od).T
        values_ds = (values_os.T * ratios_ds).T

        return {
            "od": values_od,
            "os": values_os,
            "ds": values_ds,
            "los": values_od + values_os - values_ds,
        }

    def shears_from(self, xp=np) -> Dict[str, np.ndarray]:
        """
        Returns the shears of every perturber on the sight lines `od`, `os`, `ds` and their combination `los`.

        Each is an array of shape [perturbers, 2] with the (gamma_1, gamma_2) of one perturber in each row.
        """
        h_yy, h_xy, h_yx, h_xx = self._hessians_from(xp=xp).T

        return self._sight_lines_from(
            values_os=xp.stack([0.5 * (h_xx - h_yy), 0.5 * (h_xy + h_yx)], axis=1),
            xp=xp,
        )

    def convergences_from(self, xp=np) -> Dict[str, np.ndarray]:
        """
        Returns the convergences of every perturber on the sight lines `od`, `os`, `ds` and their combination `los`.

        Each is an array of shape [perturbers].
        """
        h_yy, _, _, h_xx = self._hessians_from(xp=xp).T

        return self._sight_lines_from(values_os=0.5 * (h_xx + h_yy), xp=xp)

    def _multi_plane_matrices_from(self, xp=np) -> Dict[str, np.ndarray]:
        r"""
        Returns the distortion matrices `od`, `os` and `ds` of multi-plane ray tracing, which act on (y,x) vectors.

        The perturbers at one redshift form a plane with deflection :math:`\alpha_i` and Hessian :math:`H_i`. With
        :math:`s_{ij}` the scaling factor from plane i to plane j, the ray observed at :math:`\theta` crosses plane j at

        .. math::

            x_j = \theta - \sum_{i<j} s_{ij}\,\alpha_i(x_i)

        Its derivative with respect to :math:`\theta` is :math:`A_j`. Its derivative with respect to a change of
        direction at the lens l, scaled to be the identity at the source without perturbers, is :math:`B_j`:

        .. math::

            A_j = 1 - \sum_{i<j} s_{ij}\,H_i(x_i)\,A_i, \qquad
            B_j = s_{lj} - \sum_{l<i<j} s_{ij}\,H_i(x_i)\,B_i

        The matrices are :math:`A_{\rm od} = A_l`, :math:`A_{\rm os} = A_s` and :math:`A_{\rm ds} = B_s`.
        """
        try:
            redshift_lens = float(self.redshift_lens)
            redshift_source = float(self.redshift_source)
            redshifts = [float(perturber.redshift) for perturber in self.perturbers]
        except TypeError as error:
            raise exc.GalaxyException(
                "The multi-plane calculation of a LineOfSightPrediction orders the perturbers by redshift, so every "
                "redshift must be a number. A redshift which JAX traces, such as a free parameter of a fit, is only "
                "supported by the first-order methods."
            ) from error

        def scaling_factor_from(redshift_0, redshift_1):
            return self.cosmology.scaling_factor_between_redshifts_from(
                redshift_0=redshift_0,
                redshift_1=redshift_1,
                redshift_final=redshift_source,
                xp=xp,
            )

        # The (redshift, alpha, H A, H B) of every plane which the ray has crossed.
        planes = []

        def ray_from(redshift):
            """The position x, and the matrices A and B, where the ray crosses a redshift."""
            position = xp.array(self.position)
            matrix_a = xp.eye(2)

            # The scaling factor is zero for equal redshifts, so B is zero at the lens and in front of it.
            matrix_b = xp.eye(2) * scaling_factor_from(
                redshift_lens, max(redshift, redshift_lens)
            )

            for redshift_plane, deflection, hessian_a, hessian_b in planes:
                if redshift_plane < redshift:
                    scaling_factor = scaling_factor_from(redshift_plane, redshift)

                    position = position - scaling_factor * deflection
                    matrix_a = matrix_a - scaling_factor * hessian_a
                    matrix_b = matrix_b - scaling_factor * hessian_b

            return position, matrix_a, matrix_b

        for redshift in sorted(set(redshifts)):
            position, matrix_a, matrix_b = ray_from(redshift)
            grid = aa.Grid2DIrregular(values=xp.stack([position]))

            deflection = xp.zeros(2)
            hessian = xp.zeros((2, 2))

            for perturber, redshift_perturber in zip(self.perturbers, redshifts):
                if redshift_perturber == redshift:
                    deflection = (
                        deflection
                        + perturber.deflections_yx_2d_from(grid=grid, xp=xp).array[0]
                    )

                    # The transpose puts the derivatives of the y deflection in the first row.
                    hessian = (
                        hessian
                        + xp.array(
                            self._hessian_from(perturber, position=position, xp=xp)
                        )
                        .reshape(2, 2)
                        .T
                    )

            planes.append(
                (redshift, deflection, hessian @ matrix_a, hessian @ matrix_b)
            )

        _, matrix_od, _ = ray_from(redshift_lens)
        _, matrix_os, matrix_ds = ray_from(redshift_source)

        return {"od": matrix_od, "os": matrix_os, "ds": matrix_ds}

    def multi_plane_from(self, xp=np) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Returns the total distortion on the sight lines `od`, `os`, `ds` and `los` from multi-plane ray tracing.

        The path of the ray observed at `position` is bent by each perturber, but not by the lens, and products of the
        perturbers are included. The values are totals, because those of the perturbers no longer add. The `los` values
        are those of the matrix A_od^T inv(A_ds) A_os (see `autolens.lens.line_of_sight.matrices`).

        Each sight line has a dictionary with these entries:

        - `convergence`: a scalar.
        - `shear`: the unreduced (gamma_1, gamma_2).
        - `reduced_shear`: the shear divided by 1 - convergence. A fit measures that of `los`.
        - `omega`: the rotation, which is also unreduced. That of `los` is zero up to rounding errors.

        Every redshift must be a number which JAX does not trace. The number of distances which are calculated grows
        as the square of the number of different redshifts.
        """
        matrices = self._multi_plane_matrices_from(xp=xp)

        matrices["los"] = (
            matrices["od"].T @ xp.linalg.inv(matrices["ds"]) @ matrices["os"]
        )

        def values_from(matrix):
            gamma_1, gamma_2, omega = shear_and_rotation_from(matrix)

            shear = xp.array([gamma_1, gamma_2])
            convergence = 1.0 - 0.5 * xp.trace(matrix)

            return {
                "convergence": convergence,
                "shear": shear,
                "reduced_shear": shear / (1.0 - convergence),
                "omega": omega,
            }

        return {name: values_from(matrix) for name, matrix in matrices.items()}

    def field_from(self, xp=np) -> LineOfSightField:
        """Returns the `LineOfSightField` at the redshift of the lens with the summed shears of the perturbers."""
        shears = self.shears_from(xp=xp)

        def shear_from(sight_line):
            gamma_1, gamma_2 = xp.sum(shears[sight_line], axis=0)

            return ExternalShear(gamma_1=gamma_1, gamma_2=gamma_2)

        return LineOfSightField(
            redshift=self.redshift_lens,
            shear_od=shear_from("od"),
            shear_os=shear_from("os"),
            shear_ds=shear_from("ds"),
        )

    def minimal_field_from(self, xp=np) -> LineOfSightMinimalField:
        """Returns the `LineOfSightMinimalField` which is equivalent to the field of `field_from`."""
        return self.field_from(xp=xp).minimal_field_from(xp=xp)

    @property
    def gamma_los(self) -> Tuple[float, float]:
        """The summed (gamma_1, gamma_2) line-of-sight shear, correct to first order in the perturbers."""
        return self.field_from().gamma_los

    def tracer_from(self, galaxies: List[ag.Galaxy]) -> Tracer:
        """
        Returns a `Tracer` of the galaxies with the predicted `LineOfSightField` and the same cosmology.

        An exception is raised if a perturber is also in the galaxies, as its shear would be counted twice. A copy of a
        perturber, or a galaxy at its redshift which holds one of its mass profiles, is found as well.

        Parameters
        ----------
        galaxies
            The lens and source galaxies. The highest redshift must be `redshift_source`.
        """
        tracer = Tracer(
            galaxies=galaxies, cosmology=self.cosmology, fields=[self.field_from()]
        )

        redshift_final = max((galaxy.redshift for galaxy in galaxies), default=None)

        if redshift_final != self.redshift_source:
            raise exc.LineOfSightException(
                f"The highest redshift of the galaxies is {redshift_final}, but the shears of this "
                f"LineOfSightPrediction are scaled to a source at redshift_source = {self.redshift_source}."
            )

        for index, perturber in enumerate(self.perturbers):
            if any(self._is_perturber_in(perturber, galaxy) for galaxy in galaxies):
                raise exc.LineOfSightException(
                    f"The perturber at index {index}, with redshift {perturber.redshift}, is also in the galaxies, so "
                    f"its shear would be counted twice. Remove it from the galaxies or from the perturbers."
                )

        return tracer

    @staticmethod
    def _is_perturber_in(perturber, galaxy) -> bool:
        """Whether a galaxy is the perturber, or has one of its mass profiles at the same redshift."""
        if perturber is galaxy:
            return True

        return perturber.redshift == galaxy.redshift and any(
            type(mass) is type(other) and mass == other
            for mass in perturber.cls_list_from(cls=MassProfile)
            for other in galaxy.cls_list_from(cls=MassProfile)
        )

    @property
    def summary(self) -> Dict:
        """
        The inputs and first-order values as a dictionary of Python types, which can be written to a .json file.
        """

        def values_from(sight_lines):
            return {
                "per_perturber": {
                    name: values.tolist() for name, values in sight_lines.items()
                },
                "total": {
                    name: values.sum(axis=0).tolist()
                    for name, values in sight_lines.items()
                },
            }

        return {
            "redshift_lens": float(self.redshift_lens),
            "redshift_source": float(self.redshift_source),
            "position": [float(value) for value in self.position],
            "perturber_redshifts": [
                float(perturber.redshift) for perturber in self.perturbers
            ],
            "shears": values_from(self.shears_from()),
            "convergences": values_from(self.convergences_from()),
            "approximation_order": 1,
            "convention": (
                "Unreduced shear at angles as observed, with (gamma_1, gamma_2) as in ExternalShear."
            ),
        }
