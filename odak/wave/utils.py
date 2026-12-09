import numpy as np
from ..tools import save_image


__all__ = [
    "rayleigh_resolution",
    "calculate_intensity",
    "wavenumber",
    "rotationspeed",
    "add_random_phase",
    "add_phase",
    "set_amplitude",
    "generate_complex_field",
    "adjust_phase_only_slm_range",
    "produce_phase_only_slm_pattern",
    "calculate_phase",
    "calculate_amplitude",
]

def rayleigh_resolution(diameter, focal=None, wavelength=0.0005):
    """
    Definition to calculate rayleigh resolution limit of a lens with a certain focal length and an aperture.

    Parameters
    ----------
    diameter    : float
                  Diameter of a lens (must be > 0).
    focal       : float or None
                  Focal length. If provided, returns spatial resolution; otherwise angular.
    wavelength  : float
                  Wavelength of light (must be > 0). Default: 0.0005 mm.

    Returns
    --------
    resolution  : float
                  Resolvable angular or spatial spot size.

    Raises
    ------
    ValueError   : If diameter or wavelength are zero or negative.
    """
    if not isinstance(diameter, (int, float)):
        raise TypeError(f"diameter must be numeric, got {type(diameter).__name__}")
    if diameter <= 0:
        raise ValueError(f"diameter must be positive, got {diameter}")
    if not isinstance(wavelength, (int, float)):
        raise TypeError("wavelength must be numeric")
    if wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")

    resolution = 1.22 * wavelength / diameter
    if focal is not None:
        resolution *= focal
    return resolution


def calculate_intensity(field):
    """
    Definition to calculate intensity of a single or multiple given electric field(s).

    Parameters
    ----------
    field        : ndarray.complex or complex
                   Electric fields or an electric field.

    Returns
    -------
    intensity    : float
                   Intensity or intensities of electric field(s).
    """
    intensity = np.abs(field) ** 2
    return intensity


def wavenumber(wavelength):
    """
    Definition for calculating the wavenumber of a plane wave.

    Parameters
    ----------
    wavelength   : float
                   Wavelength of a wave in mm (must be > 0).

    Returns
    ----- --
    k            : float
                   Wave number for a given wavelength.

    Raises
    ------
    ValueError   : If wavelength is zero or negative.

    Notes
    -----
    Wavenumber formula: k = 2*pi / lambda
    Zero wavelength causes division error.
    """
    if not isinstance(wavelength, (int, float)):
        raise TypeError(f"wavelength must be numeric, got {type(wavelength).__name__}")
    if wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")

    k = 2 * np.pi / wavelength
    return k


def rotationspeed(wavelength, c=3 * 10**11):
    """
    Definition for calculating rotation speed of a wave (w in A*e^(j(wt+phi))).

    Parameters
    ----------
    wavelength   : float
                   Wavelength of a wave in mm (must be > 0).
    c            : float
                   Speed of wave in mm/seconds. Default is the speed of light!

    Returns
    ----- --
    w            : float
                   Rotation speed.

    Raises
    ------
    ValueError   : If wavelength is zero or negative.
    """
    if not isinstance(wavelength, (int, float)):
        raise TypeError(f"wavelength must be numeric, got {type(wavelength).__name__}")
    if wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")

    f = c / wavelength
    w = 2 * np.pi * f
    return w


def add_random_phase(field):
    """
    Definition for adding a random phase to a given complex field.

    Parameters
    ----------
    field        : np.complex64
                   Complex field.

    Returns
    -------
    new_field    : np.complex64
                   Complex field.
    """
    random_phase = np.pi * np.random.random(field.shape)
    new_field = add_phase(field, random_phase)
    return new_field


def add_phase(field, new_phase):
    """
    Definition for adding a phase to a given complex field.

    Parameters
    ----------
    field        : np.complex64
                   Complex field.
    new_phase    : np.complex64
                   Complex phase.

    Returns
    -------
    new_field    : np.complex64
                   Complex field.
    """
    phase = calculate_phase(field)
    amplitude = calculate_amplitude(field)
    new_field = amplitude * np.cos(phase + new_phase) + 1j * amplitude * np.sin(
        phase + new_phase
    )
    return new_field


def set_amplitude(field, amplitude):
    """
    Definition to keep phase as is and change the amplitude of a given field.

    Parameters
    ----------
    field        : np.complex64
                   Complex field.
    amplitude    : np.array or np.complex64
                   Amplitudes.

    Returns
    -------
    new_field    : np.complex64
                   Complex field.
    """
    amplitude = calculate_amplitude(amplitude)
    phase = calculate_phase(field)
    new_field = amplitude * np.cos(phase) + 1j * amplitude * np.sin(phase)
    return new_field


def generate_complex_field(amplitude, phase):
    """
    Definition to generate a complex field with a given amplitude and phase.

    Parameters
    ----------
    amplitude         : ndarray
                        Amplitude of the field.
    phase             : ndarray
                        Phase of the field.

    Returns
    -------
    field             : ndarray
                        Complex field.
    """
    field = amplitude * np.cos(phase) + 1j * amplitude * np.sin(phase)
    return field


def adjust_phase_only_slm_range(native_range, working_wavelength, native_wavelength):
    """
    Definition for calculating the phase range of the Spatial Light Modulator (SLM) for a given wavelength. Here you prove maximum angle as the lower bound is typically zero. If the lower bound isn't zero in angles, you can use this very same definition for calculating lower angular bound as well.

    Parameters
    ----------
    native_range       : float
                         Native range of the phase only SLM in radians (i.e. two pi).
    working_wavelength : float
                         Wavelength of the illumination source or some working wavelength.
    native_wavelength  : float
                         Wavelength which the SLM is designed for.

    Returns
    -------
    new_range          : float
                         Calculated phase range in radians.
    """
    new_range = native_range / working_wavelength * native_wavelength
    return new_range


def produce_phase_only_slm_pattern(
    hologram, slm_range, filename=None, bits=8, default_range=6.28, illumination=None
):
    """
    Definition for producing a pattern for a phase only Spatial Light Modulator (SLM) using a given field.

    Parameters
    ----------
    hologram           : np.complex64
                         Input holographic field.
    slm_range          : float
                         Range of the phase only SLM in radians for a working wavelength (i.e. two pi). See odak.wave.adjust_phase_only_slm_range() for more.
    filename           : str
                         Optional variable, if provided the patterns will be save to given location.
    bits               : int
                         Quantization bits.
    default_range      : float
                         Default range of phase only SLM.
    illumination       : np.ndarray
                         Spatial illumination distribution.

    Returns
    -------
    pattern            : np.complex64
                         Adjusted phase only pattern.
    hologram_digital   : np.int
                         Digital representation of the hologram.
    """
    # hologram_phase   = calculate_phase(hologram) % default_range
    hologram_phase = calculate_phase(hologram)
    hologram_phase = hologram_phase % slm_range
    hologram_phase /= slm_range
    hologram_phase *= 2**bits
    hologram_phase = hologram_phase.astype(np.int32)
    hologram_digital = np.copy(hologram_phase)
    if filename is not None:
        save_image(filename, hologram_phase, cmin=0, cmax=2**bits)
    hologram_phase = hologram_phase.astype(np.float64)
    hologram_phase *= slm_range / 2**bits
    if illumination is None:
        A = 1.0
    else:
        A = illumination
    return (
        A * np.cos(hologram_phase) + A * 1j * np.sin(hologram_phase),
        hologram_digital,
    )


def calculate_phase(field, deg=False):
    """
    Definition to calculate phase of a single or multiple given electric field(s).

    Parameters
    ----------
    field        : ndarray.complex or complex
                   Electric fields or an electric field.
    deg          : bool
                   If set True, the angles will be returned in degrees.

    Returns
    -------
    phase        : float
                   Phase or phases of electric field(s) in radians.
    """
    phase = np.angle(field)
    if deg:
        phase *= 180.0 / np.pi
    return phase


def calculate_amplitude(field):
    """
    Definition to calculate amplitude of a single or multiple given electric field(s).

    Parameters
    ----------
    field        : ndarray.complex or complex
                   Electric fields or an electric field.

    Returns
    -------
    amplitude    : float
                   Amplitude or amplitudes of electric field(s).
    """
    amplitude = np.abs(field)
    return amplitude
