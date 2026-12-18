"""Transfer Function Fresnel must propagate in the same direction as Angular Spectrum."""

import sys

import numpy as np
import odak


def test():
    wavelength = 1550e-9
    pixel_pitch = 8e-6
    focal_length = 0.1
    resolution = 256
    k = odak.wave.wavenumber(wavelength)
    x = (np.arange(resolution) - resolution // 2) * pixel_pitch
    radius_squared = x[:, None] ** 2 + x[None, :] ** 2
    amplitude = np.exp(-radius_squared / 0.3e-3**2)
    field = amplitude * np.exp(-0.5j * k / focal_length * radius_squared)
    fresnel = odak.wave.propagate_beam(field, k, focal_length, pixel_pitch, wavelength, "Transfer Function Fresnel")
    angular_spectrum = odak.wave.propagate_beam(field, k, focal_length, pixel_pitch, wavelength, "Angular Spectrum")

    # A Gaussian beam behind a converging lens gets brighter at the focal plane.
    peak_gain = np.abs(fresnel).max() ** 2 / amplitude.max() ** 2
    assert peak_gain > 2.0, "Transfer Function Fresnel spread the beam out (peak gain {:.3f})".format(peak_gain)

    # In this paraxial case the Fresnel result should match the angular spectrum result.
    correlation = np.abs(np.sum(fresnel.conj() * angular_spectrum)) / (
        np.linalg.norm(fresnel) * np.linalg.norm(angular_spectrum)
    )
    assert correlation > 0.99, "Transfer Function Fresnel differs from Angular Spectrum (correlation {:.3f})".format(
        correlation
    )


if __name__ == "__main__":
    sys.exit(test())
