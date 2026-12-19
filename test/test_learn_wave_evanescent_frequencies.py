"""Pixel pitches below wavelength / sqrt(2) put evanescent frequencies on the grid; they must not turn into NaN."""

import math
import sys

import odak
import torch


def _propagating_reference(field, distance, pixel_pitch, wavelength):
    """Angular spectrum in float64 on the zero-padded grid that propagate_beam uses, evanescent waves set to zero."""
    resolution = field.shape[-1]
    padding = resolution // 2
    padded = torch.nn.functional.pad(field.to(torch.complex128), (padding, padding, padding, padding))
    frequencies = torch.fft.fftfreq(padded.shape[-1], pixel_pitch, dtype=torch.float64)
    fy, fx = torch.meshgrid(frequencies, frequencies, indexing="ij")
    kz_squared = 1 / wavelength**2 - fx**2 - fy**2
    kernel = torch.exp(2j * math.pi * distance * torch.sqrt(kz_squared.clamp(min=0.0))) * (kz_squared >= 0)
    result = torch.fft.ifft2(torch.fft.fft2(padded) * kernel)
    return result[padding:padding + resolution, padding:padding + resolution]


def test():
    wavelength = 1550e-9
    distance = 20e-6
    resolution = 64
    k = odak.learn.wave.wavenumber(wavelength)
    for pixel_pitch in [0.7 * wavelength, 0.5 * wavelength]:
        coordinates = (torch.arange(resolution) - resolution // 2) * pixel_pitch
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        # A small square aperture has plenty of energy at high spatial frequencies.
        amplitude = ((x.abs() < 3 * pixel_pitch) & (y.abs() < 3 * pixel_pitch)).float()
        field = odak.learn.wave.generate_complex_field(amplitude, torch.zeros_like(amplitude))

        for propagation_type in [
            "Angular Spectrum",
            "Bandlimited Angular Spectrum",
            "Incoherent Angular Spectrum",
        ]:
            kernel = odak.learn.wave.get_propagation_kernel(
                resolution,
                resolution,
                dx=pixel_pitch,
                wavelength=wavelength,
                distance=distance,
                propagation_type=propagation_type,
            )
            assert torch.isfinite(kernel).all(), "{} kernel has NaN at a pixel pitch of {:.2f} wavelengths".format(
                propagation_type, pixel_pitch / wavelength
            )

        for propagation_type in ["Angular Spectrum", "Bandlimited Angular Spectrum"]:
            result = odak.learn.wave.propagate_beam(field, k, distance, pixel_pitch, wavelength, propagation_type)
            assert torch.isfinite(result).all(), "{} returned NaN at a pixel pitch of {:.2f} wavelengths".format(
                propagation_type, pixel_pitch / wavelength
            )

        # Without evanescent waves, Angular Spectrum is exact up to float32 rounding.
        result = odak.learn.wave.propagate_beam(field, k, distance, pixel_pitch, wavelength, "Angular Spectrum")
        reference = _propagating_reference(field, distance, pixel_pitch, wavelength)
        error = ((result.to(torch.complex128) - reference).norm() / reference.norm()).item()
        assert error < 1e-4, "Angular Spectrum differs from the reference by {:.2e}".format(error)


if __name__ == "__main__":
    sys.exit(test())
