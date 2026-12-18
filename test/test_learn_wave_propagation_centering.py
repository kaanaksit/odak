"""A beam travelling along the optical axis must stay on the optical axis."""

import sys

import odak
import torch


def _centroid_in_pixels(field):
    intensity = odak.learn.wave.calculate_amplitude(field).double() ** 2
    rows = torch.arange(field.shape[-2], dtype=torch.float64) - field.shape[-2] // 2
    columns = torch.arange(field.shape[-1], dtype=torch.float64) - field.shape[-1] // 2
    total = intensity.sum()
    return (
        ((intensity.sum(dim=-1) * rows).sum() / total).item(),
        ((intensity.sum(dim=-2) * columns).sum() / total).item(),
    )


def test():
    wavelength = 1550e-9
    pixel_pitch = 8e-6
    distance = 0.1
    k = odak.learn.wave.wavenumber(wavelength)
    for resolution in [(512, 512), (511, 511), (512, 400)]:
        y = (torch.arange(resolution[0]) - resolution[0] // 2) * pixel_pitch
        x = (torch.arange(resolution[1]) - resolution[1] // 2) * pixel_pitch
        amplitude = torch.exp(-(y[:, None] ** 2 + x[None, :] ** 2) / 0.3e-3**2)
        field = odak.learn.wave.generate_complex_field(amplitude, torch.zeros_like(amplitude))
        for propagation_type in [
            "Angular Spectrum",
            "Bandlimited Angular Spectrum",
            "Transfer Function Fresnel",
        ]:
            result = odak.learn.wave.propagate_beam(
                field,
                k,
                distance,
                pixel_pitch,
                wavelength,
                propagation_type,
                zero_padding=[False, False, False],
            )
            row, column = _centroid_in_pixels(result)
            message = "{} at {} moved the beam by ({:.3f}, {:.3f}) pixels".format(
                propagation_type, resolution, row, column
            )
            assert abs(row) < 0.05 and abs(column) < 0.05, message


if __name__ == "__main__":
    sys.exit(test())
