import numpy as np
import odak


def test_cylinder_function_batch():
    # A cylinder of radius 2 around the z axis.
    cylinder = np.array([0, 0, 0, 2, 0, 0, 1])
    points = np.array([[2, 0, 1], [0, 2, 3], [0, 0, 4], [3, 0, 0]])
    values = odak.raytracing.cylinder_function(points, cylinder)
    np.testing.assert_allclose(values, [0, 0, -4, 5])
    for point, value in zip(points, values):
        assert odak.raytracing.cylinder_function(point, cylinder) == value
