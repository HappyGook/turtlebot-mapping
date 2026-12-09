"""Geometry-Functions"""
import math
import statistics


def pixel_to_bearing(px, width, hfov_deg):

    """Converts a pixel column into an angle (rad, positive = left)"""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return -math.atan2(px - width / 2.0, fx)


def scan_range(ranges, angle_min, angle_increment, angle, half_window,
               range_min, range_max, min_valid=3):
    """Median of valid rays around `angle` (None if too few)"""
    n = len(ranges)
    if n == 0 or angle_increment <= 0.0:
        return None
    full_circle = abs(n * angle_increment - 2.0 * math.pi) < 2.0 * angle_increment
    rel = (angle - angle_min) % (2.0 * math.pi)  # auf [0, 2pi) normalisieren
    center = int(round(rel / angle_increment))
    half = max(1, int(round(half_window / angle_increment)))
    values = []
    for k in range(center - half, center + half + 1):
        i = k % n if full_circle else k
        if i < 0 or i >= n:
            continue
        r = ranges[i]
        if math.isfinite(r) and range_min <= r <= range_max:
            values.append(r)
    if len(values) < min_valid:
        return None
    return statistics.median(values)