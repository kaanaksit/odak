"""
``odak.learn``
==============

Provides necessary definitions for neural networks and learning algorithms.
The definitions are based on torch framework.

This package contains modules for:
- Wave propagation simulations
- Learning tools and utilities
- Perception-based learning
- Ray tracing algorithms
- Neural network models
- Lensless imaging techniques

"""

import odak.learn.wave as wave
import odak.learn.tools as tools
import odak.learn.perception as perception
import odak.learn.raytracing as raytracing
import odak.learn.models as models
import odak.learn.lensless as lensless

# Make modules available at package level
__all__ = ["wave", "tools", "perception", "raytracing", "models", "lensless"]
