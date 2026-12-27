"""
A subhalo at its own redshift adds a plane between the lens and the source, so the source plane is not plane 1.
"""

import numpy as np
import pytest

import autolens as al
from autolens.imaging.plot import fit_imaging_plots
from autolens.lens.plot import subhalo_plots

SOURCE_INTENSITY = 3.0


def _fit_from(dataset, subhalo_redshift=None):
    lens = al.Galaxy(
        redshift=0.5, mass=al.mp.IsothermalSph(centre=(0.05, 0.05), einstein_radius=1.0)
    )
    source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.ExponentialSph(intensity=SOURCE_INTENSITY, effective_radius=0.5),
    )
    galaxies = [lens, source]

    if subhalo_redshift is not None:
        galaxies.append(
            al.Galaxy(
                redshift=subhalo_redshift,
                mass=al.mp.IsothermalSph(centre=(1.0, 0.0), einstein_radius=0.05),
            )
        )

    return al.FitImaging(dataset=dataset, tracer=al.Tracer(galaxies=galaxies))


@pytest.mark.parametrize("subhalo_redshift, plane_total", [(0.5, 2), (0.7, 3), (0.3, 3)])
def test__subplot_detection_fits__draws_the_source_plane_of_each_fit(
    masked_imaging_7x7, subhalo_redshift, plane_total, monkeypatch, tmp_path
):
    images = []
    monkeypatch.setattr(
        fit_imaging_plots, "plot_array", lambda array, **kwargs: images.append(array)
    )

    fit_no_subhalo = _fit_from(masked_imaging_7x7)
    fit_with_subhalo = _fit_from(masked_imaging_7x7, subhalo_redshift)
    assert len(fit_with_subhalo.tracer.planes) == plane_total

    subhalo_plots.subplot_detection_fits(
        fit_no_subhalo, fit_with_subhalo, output_path=tmp_path, output_format="png"
    )

    # Without lensing, both source planes show the same source. The plane of the subhalo has no light.
    image_no_subhalo, image_with_subhalo = images
    assert np.max(image_with_subhalo.array) > 0.0
    assert np.array_equal(image_with_subhalo.array, image_no_subhalo.array)
