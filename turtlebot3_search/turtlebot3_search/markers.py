"""Builders for the RViz messages of the search navigator (the node only calls .publish)."""
import math

import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

SEEN, UNSEEN = 0, 100        # values in the coverage grid (RViz colour scheme "costmap")


def coverage_grid(header, info, model, covered):
    """Wall cells: UNSEEN while any of their faces is not seen, else SEEN; rest -1."""
    data = np.full((model.h, model.w), -1, dtype=np.int8)
    data[model.cells_with(np.ones(model.n_targets, dtype=bool))] = SEEN
    data[model.cells_with(~covered)] = UNSEEN
    return OccupancyGrid(header=header, info=info, data=data.ravel().tolist())


def plan_markers(header, start_xy, stops, current=None, room_xy=None, d_max=0.5, fov_deg=66.0):
    """Tour line, one arrow + FOV wedge per view, the current stop highlighted, room centre."""
    out = MarkerArray()
    clear = Marker(header=header, action=Marker.DELETEALL)
    out.markers.append(clear)

    tour = Marker(header=header, ns='tour', id=0, type=Marker.LINE_STRIP)
    tour.scale.x = 0.015
    tour.pose.orientation.w = 1.0
    tour.color = ColorRGBA(r=0.1, g=0.4, b=1.0, a=0.9)
    pts = [start_xy] + [(s.x, s.y) for s in stops] + ([room_xy] if room_xy else [])
    tour.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in pts]
    out.markers.append(tour)

    fov = Marker(header=header, ns='fov', id=0, type=Marker.LINE_LIST)
    fov.scale.x = 0.006
    fov.pose.orientation.w = 1.0
    fov.color = ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.5)
    half = math.radians(fov_deg) / 2.0
    mid = 1
    for n, s in enumerate(stops):
        for yaw in s.headings:
            a = Marker(header=header, ns='views', id=mid, type=Marker.ARROW)
            mid += 1
            a.pose.position.x, a.pose.position.y = float(s.x), float(s.y)
            a.pose.orientation.z, a.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            a.scale.x, a.scale.y, a.scale.z = 0.15, 0.025, 0.025
            hot = current is not None and n == current
            a.color = ColorRGBA(r=1.0, g=0.1 if hot else 0.55, b=0.0, a=1.0)
            out.markers.append(a)
            p0 = Point(x=float(s.x), y=float(s.y), z=0.02)
            for side in (-half, half):
                fov.points += [p0, Point(x=float(s.x + d_max * math.cos(yaw + side)),
                                         y=float(s.y + d_max * math.sin(yaw + side)), z=0.02)]
        t = Marker(header=header, ns='labels', id=n, type=Marker.TEXT_VIEW_FACING)
        t.pose.position.x, t.pose.position.y, t.pose.position.z = float(s.x), float(s.y), 0.12
        t.pose.orientation.w = 1.0
        t.scale.z = 0.08
        t.color = ColorRGBA(r=0.0, g=0.0, b=0.4, a=1.0)
        t.text = str(n + 1)
        out.markers.append(t)
    out.markers.append(fov)

    if room_xy:
        r = Marker(header=header, ns='room', id=0, type=Marker.CYLINDER)
        r.pose.position.x, r.pose.position.y = float(room_xy[0]), float(room_xy[1])
        r.pose.orientation.w = 1.0
        r.scale.x = r.scale.y = 0.2
        r.scale.z = 0.02
        r.color = ColorRGBA(r=0.0, g=0.8, b=0.2, a=0.8)
        out.markers.append(r)
    return out
