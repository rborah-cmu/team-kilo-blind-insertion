from pathlib import Path

import numpy as np
import yaml

from kilo.localization.common import (
    SEARCH_MODE_OFFSET,
    FORCE_THRESHOLD,
    SEARCH_SPACE_CORNERS,
    TABLETOP_HEIGHT,
    VIRTUAL_PROBE_LENGTH,
)


def test_snake_search_config_matches_common():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with config_path.open() as f:
        cfg = yaml.safe_load(f)["snake_search"]

    assert SEARCH_SPACE_CORNERS.tolist() == cfg["corners"]
    assert TABLETOP_HEIGHT == cfg["tabletop_height"]
    assert SEARCH_MODE_OFFSET == cfg["ee_float_height"]
    assert VIRTUAL_PROBE_LENGTH == cfg["virtual_probe_length"]
    assert FORCE_THRESHOLD == cfg["force_threshold"]


def test_crossing_line_accepts_measured_contact_just_outside_scan():
    from kilo.localization.search import generate_ray_probe_waypoints
    origin = np.array([.51780097, -.18184957])
    direction = -np.array([3.84974665, -4.20701971])
    start, end = generate_ray_probe_waypoints([origin, direction], SEARCH_SPACE_CORNERS)
    lo, hi = SEARCH_SPACE_CORNERS.min(axis=0), SEARCH_SPACE_CORNERS.max(axis=0)
    for point in (start, end):
        assert np.all(point >= lo - 1e-12) and np.all(point <= hi + 1e-12)
        delta = point - origin
        assert abs(delta[0] * direction[1] - delta[1] * direction[0]) < 1e-12
    assert np.dot(start - end, direction) > 0


def test_crossing_line_preserves_interior_direction_and_rejects_misses():
    from kilo.localization.search import generate_ray_probe_waypoints
    box = np.array([[0, 0], [1, 1]])
    start, end = generate_ray_probe_waypoints([[.5, .5], [1, 0]], box)
    np.testing.assert_allclose(start, [1, .5])
    np.testing.assert_allclose(end, [0, .5])
    assert generate_ray_probe_waypoints([[.5, 2], [1, 0]], box) == (None, None)
    assert generate_ray_probe_waypoints([[.5, .5], [0, 0]], box) == (None, None)
