"""Vectorized geospatial feature engineering."""

import numpy as np
import numpy.typing as npt

EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lat1: npt.ArrayLike,
    lon1: npt.ArrayLike,
    lat2: npt.ArrayLike,
    lon2: npt.ArrayLike,
) -> npt.NDArray[np.float32]:
    """Compute vectorized Haversine great-circle distance in kilometers.

    Args:
        lat1: Origin latitude(s) in decimal degrees.
        lon1: Origin longitude(s) in decimal degrees.
        lat2: Destination latitude(s) in decimal degrees.
        lon2: Destination longitude(s) in decimal degrees.

    Returns:
        NumPy array of distances in kilometers (float32).
    """
    lat1_rad = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1_rad = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2_rad = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2_rad = np.radians(np.asarray(lon2, dtype=np.float64))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return np.asarray(EARTH_RADIUS_KM * c, dtype=np.float32)
