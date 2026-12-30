import numpy as np
import pytest

import autolens as al


@pytest.fixture(name="interferometer_beamed")
def make_interferometer_beamed(interferometer_7):
    """
    The `interferometer_7` with visibilities which are not all the same and a primary beam off its centre, which runs
    from 1 down to ~0.1 on the real-space mask.
    """
    mask = interferometer_7.real_space_mask
    grid = al.Grid2D.from_mask(mask=mask).array
    r_squared = (grid[:, 0] - 0.4) ** 2 + (grid[:, 1] + 0.2) ** 2

    return al.Interferometer(
        data=al.Visibilities(
            np.array([3 + 1j, -2 + 2j, 1 - 1j, 4j, -1 - 3j, 2 + 1j, 5 + 0j])
        ),
        noise_map=interferometer_7.noise_map,
        uv_wavelengths=interferometer_7.uv_wavelengths,
        real_space_mask=mask,
        transformer_class=type(interferometer_7.transformer),
        primary_beam=al.Array2D(values=np.exp(-r_squared / 1.5), mask=mask),
    )
