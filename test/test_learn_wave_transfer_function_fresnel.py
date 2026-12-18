"""Transfer Function Fresnel must propagate in the same direction as Angular Spectrum."""

import sys

import odak
import torch


def test():
    wavelength = 1550e-9
    pixel_pitch = 8e-6
    focal_length = 0.1
    resolution = 256
    k = odak.learn.wave.wavenumber(wavelength)
    x = (torch.arange(resolution) - resolution // 2) * pixel_pitch
    amplitude = torch.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / 0.3e-3**2)
    lens = odak.learn.wave.quadratic_phase_function(
        resolution, resolution, k, focal=focal_length, dx=pixel_pitch
    )
    field = amplitude * lens
    results = {}
    for propagation_type in ["Angular Spectrum", "Transfer Function Fresnel"]:
        results[propagation_type] = odak.learn.wave.propagate_beam(
            field, k, focal_length, pixel_pitch, wavelength, propagation_type
        )
    fresnel = results["Transfer Function Fresnel"]
    angular_spectrum = results["Angular Spectrum"]

    # A Gaussian beam behind a converging lens gets brighter at the focal plane.
    peak_gain = (odak.learn.wave.calculate_amplitude(fresnel).max() ** 2 / amplitude.max() ** 2).item()
    assert peak_gain > 2.0, "Transfer Function Fresnel spread the beam out (peak gain {:.3f})".format(peak_gain)

    # In this paraxial case the Fresnel result should match the angular spectrum result.
    correlation = (
        torch.abs(torch.sum(fresnel.conj() * angular_spectrum))
        / (torch.linalg.norm(fresnel) * torch.linalg.norm(angular_spectrum))
    ).item()
    assert correlation > 0.99, "Transfer Function Fresnel differs from Angular Spectrum (correlation {:.3f})".format(
        correlation
    )


if __name__ == "__main__":
    sys.exit(test())
