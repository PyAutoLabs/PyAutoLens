"""
`_compute_critical_curve_lines` gets critical curves and caustics from one `LensCalc`, so a figure computes the
lensing Hessian once. Its lines must be identical to those of the separate `_critical_curves_from` /
`_caustics_from` helpers on the original two-Hessian, uncached eigen values.
"""
import numpy as np
import pytest

import autoarray as aa
import autolens as al
from autogalaxy.operate.lens_calc import LensCalc
from autogalaxy.util import plot_utils
from autolens.lens.plot import critical_curves


def _tangential_eigen_value_uncached(self, grid, xp=np):
    convergence = self.convergence_2d_via_hessian_from(grid=grid, xp=xp)
    shear_yx = self.shear_yx_2d_via_hessian_from(grid=grid, xp=xp)
    return aa.Array2D(values=1 - convergence - shear_yx.magnitudes, mask=grid.mask)


def _radial_eigen_value_uncached(self, grid, xp=np):
    convergence = self.convergence_2d_via_hessian_from(grid=grid, xp=xp)
    shear = self.shear_yx_2d_via_hessian_from(grid=grid, xp=xp)
    return aa.Array2D(values=1 - convergence + shear.magnitudes, mask=grid.mask)


@pytest.fixture(name="marching_squares")
def make_marching_squares(monkeypatch):
    monkeypatch.setattr(plot_utils, "_critical_curves_method", lambda: "marching_squares")


@pytest.fixture(name="tracer")
def make_tracer():
    # Two lens planes and a source plane; the cored lens has both tangential and radial critical curves.
    return al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.3,
                mass=al.mp.IsothermalCore(
                    centre=(0.05, -0.03),
                    ell_comps=(0.1, 0.05),
                    einstein_radius=1.2,
                    core_radius=0.3,
                ),
            ),
            al.Galaxy(
                redshift=0.6,
                mass=al.mp.IsothermalSph(centre=(0.8, 0.6), einstein_radius=0.3),
            ),
            al.Galaxy(redshift=1.5, light=al.lp.SersicSph(intensity=1.0)),
        ]
    )


@pytest.fixture(name="grid")
def make_grid():
    return al.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.2)


def test__compute_critical_curve_lines__one_hessian__equals_uncached_separate_helpers(
    tracer, grid, monkeypatch, marching_squares
):
    calls = []
    original = LensCalc.hessian_from

    def hessian_from(self, grid, xp=np):
        calls.append(xp)
        return original(self, grid, xp=xp)

    monkeypatch.setattr(LensCalc, "hessian_from", hessian_from)

    ip_lines, ip_colors, sp_lines, sp_colors = critical_curves._compute_critical_curve_lines(
        tracer, grid
    )

    assert len(calls) == 1
    assert "yellow" in ip_colors and "white" in ip_colors

    monkeypatch.setattr(
        LensCalc, "tangential_eigen_value_from", _tangential_eigen_value_uncached
    )
    monkeypatch.setattr(LensCalc, "radial_eigen_value_from", _radial_eigen_value_uncached)

    def _separate_helpers(mass_obj, grid):
        tan_cc, rad_cc = plot_utils._critical_curves_from(mass_obj, grid)
        tan_ca, rad_ca = plot_utils._caustics_from(mass_obj, grid)
        return tan_cc, rad_cc, tan_ca, rad_ca

    monkeypatch.setattr(
        critical_curves, "_critical_curves_and_caustics_from", _separate_helpers
    )
    calls.clear()

    expected = critical_curves._compute_critical_curve_lines(tracer, grid)

    # The original path: 2 eigen values x 2 Hessians in the curves, 3 more eigen values in the area
    # check and the caustics.
    assert len(calls) == 10

    expected_ip_lines, expected_ip_colors, expected_sp_lines, expected_sp_colors = expected

    assert ip_colors == expected_ip_colors
    assert sp_colors == expected_sp_colors
    assert len(ip_lines) == len(expected_ip_lines)
    assert len(sp_lines) == len(expected_sp_lines)
    for line, expected_line in zip(ip_lines + sp_lines, expected_ip_lines + expected_sp_lines):
        assert np.array_equal(line, expected_line)
