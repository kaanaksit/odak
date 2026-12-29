import math

import pytest
import torch

from odak.learn import wave


@pytest.mark.parametrize("shifted", [False, True], ids=["ordinary", "shifted"])
def test_rectangular_bandlimit(shifted):
    """Check that a frequency between the cutoffs passes only along the wider axis.

    Parameters
    ----------
    shifted : bool
        Exercise propagation with a nonzero carrier offset when true.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the propagated amplitudes do not match the expected passband.
    """
    rows, columns = 64, 128
    dx = 8e-6
    wavelength = 532e-9
    distance = 0.03
    k = wave.wavenumber(wavelength)
    y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")

    # 0.1875 cycles/pixel (23.4375 cycles/mm) is exactly on both FFT grids.
    # The horizontal cutoff is about 32.1 cycles/mm, and the vertical cutoff is about 16.0 cycles/mm.
    amplitudes = []
    for coordinate in (x, y):
        field = torch.exp(2j * math.pi * 0.1875 * coordinate)
        if shifted:
            result = wave.shifted_band_limited_angular_spectrum(
                field, k, distance, dx, wavelength, offset_fx=5000.0, offset_fy=-3000.0
            )
        else:
            result = wave.propagate_beam(field, k, distance, dx, wavelength, zero_padding=[False, False, False])
        amplitudes.append(result.abs().mean())

    torch.testing.assert_close(torch.stack(amplitudes), torch.tensor([1.0, 0.0]), atol=1e-5, rtol=0.0)
