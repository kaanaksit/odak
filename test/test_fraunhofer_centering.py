import numpy as np
import pytest
import torch

import odak


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("shape", [(8, 10), (7, 9), (8, 9), (7, 10)])
def test_fraunhofer_centers_plane_wave(backend, shape):
    """A constant field concentrates at the central far-field pixel.

    Parameters
    ----------
    backend : str
        Propagation implementation under test.
    shape : tuple of int
        Number of rows and columns in the field.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the amplitude or location of the central peak is incorrect.
    """
    wavelength, dx, distance = 532e-9, 8e-6, 0.03
    k = odak.wave.wavenumber(wavelength)
    if backend == "torch":
        field = torch.ones(shape, dtype=torch.complex64)
        result = odak.learn.wave.propagate_beam(
            field, k, distance, dx, wavelength, "Fraunhofer", zero_padding=[False, False, False]
        ).cpu().numpy()
    else:
        field = np.ones(shape, dtype=np.complex64)
        result = odak.wave.propagate_beam(field, k, distance, dx, wavelength, "Fraunhofer")

    rows, columns = shape
    expected = np.zeros(shape)
    expected[rows // 2, columns // 2] = rows * columns * dx**2 / (wavelength * distance)
    np.testing.assert_allclose(np.abs(result), expected, rtol=1e-6, atol=1e-7)


def test_fraunhofer_inverse_on_odd_grid():
    """Recover the original complex field after forward and inverse propagation.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the recovered field differs from the input.
    """
    wavelength, dx, distance = 532e-9, 8e-6, 0.03
    k = odak.wave.wavenumber(wavelength)
    field = np.zeros((7, 9), dtype=np.complex128)
    field[3, 4] = 1 + 2j
    field[1, 2] = 2 - 1j
    propagated = odak.wave.propagate_beam(field, k, distance, dx, wavelength, "Fraunhofer")
    recovered = odak.wave.propagate_beam(propagated, k, distance, dx, wavelength, "Fraunhofer Inverse")
    np.testing.assert_allclose(recovered, field, rtol=1e-12, atol=1e-12)
