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


def wall_normal(ranges, angle_min, angle_increment, angle, range_min, range_max,
                half_window=math.radians(15.0)):
    """Unit vector from the wall around `angle` towards the scanner (None if unclear)"""
    n = len(ranges)
    if n == 0 or angle_increment <= 0.0:
        return None
    pts = []
    for i, r in enumerate(ranges):
        a = angle_min + i * angle_increment
        if abs(math.remainder(a - angle, 2.0 * math.pi)) <= half_window \
                and math.isfinite(r) and range_min <= r <= range_max:
            pts.append((r, r * math.cos(a), r * math.sin(a)))
    if len(pts) < 5:
        return None
    middle = statistics.median(p[0] for p in pts)
    pts = [p[1:] for p in pts if abs(p[0] - middle) <= 0.15]     # only the wall itself
    if len(pts) < 5:
        return None
    mx, my = (sum(p[k] for p in pts) / len(pts) for k in (0, 1))
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    syy = sum((y - my) ** 2 for _, y in pts)
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    along = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    nx, ny = -math.sin(along), math.cos(along)
    return (nx, ny) if nx * mx + ny * my < 0.0 else (-nx, -ny)


def range_along_ray(points, x, y, angle, half_window, min_valid=3):
    """Median distance of the scan ``points`` (map frame) seen from (x, y) in
    direction ``angle`` (None if too few)"""
    values = []
    for px, py in points:
        off = math.remainder(math.atan2(py - y, px - x) - angle, 2.0 * math.pi)
        if abs(off) <= half_window:
            values.append(math.hypot(px - x, py - y))
    return statistics.median(values) if len(values) >= min_valid else None


def text_distance(lidar, wall, tolerance=0.2):
    """Distance of a sheet on a wall. The LiDAR may look over the wall (too far),
    the map ray may miss by the pose error: take the LiDAR only if they agree."""
    if lidar is None or wall is None:
        return wall if lidar is None else lidar
    return lidar if abs(lidar - wall) <= tolerance else min(lidar, wall)


def color_distance(box, image_width, image_height, focal, size, lidar, wall, max_range,
                   margin=5):
    """Distance of a colour field of known ``size`` (m), None if nothing fits.

    The apparent size decides whether the LiDAR (else the map ray) can be right: beams
    that fly over the wall and coloured things behind the walls (chairs) do not fit."""
    x, y, w, h = box
    cut_v = y < margin or y + h > image_height - margin
    cut_h = x < margin or x + w > image_width - margin
    for d in (lidar, wall):
        if d is None or not 0.1 <= d <= max_range:
            continue
        height, width = h * d / focal, w * d / focal
        if cut_v:                       # partly visible: at least half of it, unless very close
            fits = height <= 1.3 * size and (height >= 0.5 * size or h >= 0.95 * image_height)
        else:
            fits = 0.75 * size <= height <= 1.3 * size
        if fits and width <= 1.3 * size and (cut_h or cut_v or width >= 0.4 * size):
            return d
    return None


def field_center_px(x, w, image_width, expected_w, margin=5):
    """Pixel column of the middle of a field that is cut off at one image border"""
    left, right = x < margin, x + w > image_width - margin
    if left == right or w >= expected_w:
        return x + w / 2.0
    return x + w - expected_w / 2.0 if left else x + expected_w / 2.0
