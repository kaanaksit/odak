"""
``odak``
===================
Odak is the fundamental Python library needed for scientific computing in light-related sciences including but not limited to Optics, Display & Camera Technology, Optical Computing, Perceptual Graphics, and Computer Graphics.
"""

import odak.log as log
import odak.tools as tools
import odak.raytracing as raytracing
import odak.wave as wave
import odak.visualize as visualize
import odak.visualize.plotly as plotly
import odak.jones as jones
import odak.catalog as catalog
import odak.measurement as measurement
import odak.learn as learn
import odak.fit as fit
import odak.manager as manager
import numpy as np

version_info = 0, 2, 7
__version__ = ".".join(map(str, version_info))

pi = np.pi

__all__ = [
    "log",
    "tools",
    "raytracing",
    "wave",
    "visualize",
    "plotly",
    "jones",
    "catalog",
    "measurement",
    "learn",
    "fit",
    "manager",
    "version_info",
    "__version__",
    "pi",
]
