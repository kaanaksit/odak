import sys
import numpy as np
import odak


def test(header="test_tools_rotate_points.py"):
    points = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    origin = [1.0, 1.0, 1.0]
    expected = np.array(
        [
            [2.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    given_points = points.copy()
    rotated_points = odak.tools.rotate_points(
        given_points, angles=[0.0, 0.0, 90.0], origin=origin
    )
    odak.log.logger.info("{} -> Rotated points: {}".format(header, rotated_points))
    assert np.allclose(rotated_points, expected)
    # The input must stay as it was.
    assert np.array_equal(given_points, points)

    for index in range(points.shape[0]):
        given_point = points[index].copy()
        rotated_point, _, _, _ = odak.tools.rotate_point(
            given_point, angles=[0.0, 0.0, 90.0], origin=origin
        )
        assert np.allclose(rotated_point, expected[index])
        assert np.array_equal(given_point, points[index])

    # Integer points with a fractional origin.
    integer_points = np.array([[1, 0, 0], [0, 1, 0]])
    rotated_points = odak.tools.rotate_points(
        integer_points, angles=[0.0, 0.0, 90.0], origin=[0.5, 0.5, 0.0]
    )
    assert np.allclose(rotated_points, [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


if __name__ == "__main__":
    sys.exit(test())
