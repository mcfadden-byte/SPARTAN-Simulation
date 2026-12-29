import math

"""
Various geometric math functions, mostly for converting between lat/lon/alt to x/y/z
"""


EARTH_RADIUS_M = 6371000  # Earth's mean radius in meters

def degrees_to_meters(lat1: float, lon1: float, alt1: float, lat2: float, lon2: float, alt2: float) -> float:
    """
    Calculate 3D distance between two points on Earth.

    Args:
        lat1, lon1, alt1: Starting point (degrees, meters)
        lat2, lon2, alt2: Ending point (degrees, meters)

    Returns:
        Distance in meters
    """
    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Haversine formula for horizontal distance
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    horizontal_distance = EARTH_RADIUS_M * c

    # Vertical distance
    vertical_distance = alt2 - alt1

    # 3D distance
    distance_3d = math.sqrt(horizontal_distance**2 + vertical_distance**2)
    return distance_3d


def meters_to_degrees(lat: float, lon: float, alt: float, bearing: float, distance: float) -> tuple:
    """
    Calculate new point given starting point, bearing, and distance.

    Args:
        lat, lon, alt: Starting point (degrees, meters)
        bearing: Direction in degrees (0-360, where 0/360 is North)
        distance: Displacement in meters (horizontal distance)

    Returns:
        Tuple of (new_lat, new_lon, new_alt)
    """
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    bearing_rad = math.radians(bearing)

    # Angular distance in radians
    angular_distance = distance / EARTH_RADIUS_M

    # Calculate new latitude
    new_lat_rad = math.asin(
        math.sin(lat_rad) * math.cos(angular_distance) +
        math.cos(lat_rad) * math.sin(angular_distance) * math.cos(bearing_rad)
    )

    # Calculate new longitude
    dlon_rad = math.atan2(
        math.sin(bearing_rad) * math.sin(angular_distance) * math.cos(lat_rad),
        math.cos(angular_distance) - math.sin(lat_rad) * math.sin(new_lat_rad)
    )
    new_lon_rad = lon_rad + dlon_rad

    new_lat = math.degrees(new_lat_rad)
    new_lon = math.degrees(new_lon_rad)
    new_alt = alt

    return (new_lat, new_lon, new_alt)


def point_distance(point1, point2):
    """
    Calculate the Euclidean distance between two points.

    Args:
        point1: Array-like representing coordinates of first point
        point2: Array-like representing coordinates of second point

    Returns:
        Float representing the distance between the points
    """
    if len(point1) != len(point2):
        raise ValueError("Points must have the same number of dimensions")

    sum_of_squares = sum((x - y) ** 2 for x, y in zip(point1, point2))
    return sum_of_squares ** 0.5


def local_to_latlon(north_m: float, east_m: float, alt: float, center_lat: float, center_lon: float) -> tuple:
    """Convert (north_m, east_m, alt) relative to a center point back to absolute (lat, lon, alt)."""
    bearing = math.degrees(math.atan2(east_m, north_m)) % 360
    distance = math.sqrt(north_m**2 + east_m**2)
    lat, lon, _ = meters_to_degrees(center_lat, center_lon, 0, bearing, distance)
    return (lat, lon, alt)

def geometric_mean_3d(x1: float, y1: float, z1: float, x2: float, y2: float, z2: float):
    return ((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)**0.5
