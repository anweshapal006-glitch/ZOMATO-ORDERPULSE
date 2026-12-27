"""Unit tests for Haversine distance calculation."""

import numpy as np

from orderpulse.features.geo import haversine_km


def test_haversine_zero_distance() -> None:
    dist = haversine_km([12.9716], [77.5946], [12.9716], [77.5946])
    assert np.isclose(dist[0], 0.0, atol=1e-4)


def test_haversine_known_distance_bengaluru_to_mumbai() -> None:
    dist = haversine_km([12.9716], [77.5946], [19.0760], [72.8777])
    assert 830.0 < float(dist[0]) < 860.0
