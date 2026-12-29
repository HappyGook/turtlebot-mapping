"""ROS2-Node: rechnet Farb- und Textdetektionen in Weltkoordinaten um."""
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
import tf2_geometry_msgs  # noqa: F401  (registriert PointStamped bei tf2)
from tf2_ros import Buffer, TransformException, TransformListener
from turtlebot3_lab_vision.focus_driver import FocusDriver
from turtlebot3_lab_vision.geometry import (
    color_distance, field_center_px, pixel_to_bearing, range_along_ray, text_distance,
    wall_normal)
from turtlebot3_lab_vision.landmark_map import (
    LandmarkMap, valid_color_box, valid_text)
from turtlebot3_lab_vision.text_focus import (
    FocusConfig, Grid, Sighting, TextFocus, aim_px, judge, plausible_text, reading_pose,
    similarity)
from visualization_msgs.msg import Marker, MarkerArray
import yaml

COLORS = {'red': (1.0, 0.0, 0.0), 'green': (0.0, 1.0, 0.0),
          'blue': (0.0, 0.0, 1.0), 'yellow': (1.0, 1.0, 0.0)}
TEXT_COLOR = (1.0, 0.6, 0.0)


class ObjectLocalizerNode(Node):
    """Combines viewing angle and LiDAR distance to positions in the target frame"""

    _SEARCH_STATES = {
        'NEXT_STOP', 'NAVIGATING', 'TURNING', 'DWELLING', 'LINGER',
        'INSPECTING', 'PAUSED', 'RECOVERING', 'WAIT_ROOM',
    }

    def __init__(self):
        super().__init__('object_localizer')
        defaults = {
            'target_frame': 'map', 'hfov_deg': 62.0, 'scan_window_deg': 3.0,
            'max_range': 3.5, 'max_scan_dt': 0.25, 'max_rate_hz': 5.0,
            'color_size': 0.40, 'color_max_range': 1.2,
            'merge_radius': 0.45, 'text_merge_radius': 0.6,
            'min_sightings_color': 5,
            'min_sightings_text': 3, 'min_aspect': 0.5, 'min_fill': 0.6,
            'edge_margin_px': 5, 'min_text_len': 3, 'min_alnum_ratio': 0.6,
            'text_inspect_min_sightings': 5,
            'text_inspect_max_per_search': 3,
            'text_inspect_short_word_chars': 4,
            'text_inspect_low_confidence': 75.0,
            'text_inspect_disagreement_ratio': 0.75,
            'inspection_text_weight': 2.0,
            'output_file': 'landmarks.yaml', 'save_period_s': 10.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        for name, value in asdict(FocusConfig()).items():
            self.declare_parameter(f'focus_{name}', value)

        self._map = LandmarkMap(self._p('merge_radius'), self._p('text_merge_radius'))
        self._scans = deque(maxlen=50)
        self._last_run = {}
        self._dirty = False
        self._search_state = ''
        self._requested_text_inspections = set()

        self._tf_buffer = Buffer()
        # spin_thread: TF data arrives in its own thread, so transform() can wait
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=True)

        self._grid = None
        driver = FocusDriver(self, self._tf_buffer, self._sensor_time, self._better_place,
                             lambda paused: self._focus.on_manual_pause(paused, self._now()))
        self._driver = driver
        self._focus = TextFocus(
            FocusConfig(**{n: self._p(f'focus_{n}') for n in asdict(FocusConfig())}),
            driver, self._on_text_read, self.get_logger().info)
        self._focus_state = None
        self._pub_focus = self.create_publisher(String, 'vision/text_focus', 10)
        self.create_timer(0.1, self._focus_tick)

        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(String, 'vision/colors', self._on_colors, 10)
        self.create_subscription(String, 'vision/text', self._on_text, 10)
        self.create_subscription(String, 'vision/text_regions', self._on_regions, 10)
        # Optional map-file metadata can also set the frame and landmark output path.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(String, '/map_source', self._on_map_source, latched)
        self.create_subscription(String, '/search/state', self._on_search_state, latched)
        self._pub_markers = self.create_publisher(MarkerArray, 'vision/landmarks', 10)
        self._pub_json = self.create_publisher(String, 'vision/landmarks_json', 10)
        self._pub_green = self.create_publisher(PointStamped, '/green', 10)
        self._pub_inspect = self.create_publisher(PointStamped, '/search/inspect', 10)
        self.create_timer(0.5, self._publish)
        self.create_timer(self._p('save_period_s'), self._autosave)
        self.create_service(Trigger, '~/save', self._srv_save)
        self.create_service(Trigger, '~/reset', self._srv_reset)
        self.get_logger().info(f"Zielframe: {self._p('target_frame')}")

    def _p(self, name):
        return self.get_parameter(name).value

    # ---------- Incoming ----------
    def _on_scan(self, msg):
        self._scans.append(msg)

    def _on_map(self, msg):
        """Use the active map's frame so RViz markers align with its map display."""
        frame = msg.header.frame_id
        if not frame:
            self.get_logger().warn('Ignoring /map with an empty frame_id')
            return
        info = msg.info
        self._grid = Grid(np.array(msg.data, dtype=np.int16).reshape(info.height, info.width),
                          info.resolution, info.origin.position.x, info.origin.position.y)
        if frame != self._p('target_frame'):
            self._map.clear()
            self._focus.reset()
            self._reset_text_inspections()
            self._dirty = False
            self.set_parameters([Parameter('target_frame', value=frame)])
            self.get_logger().info(f'Using /map frame {frame}')

    def _on_map_source(self, msg):
        """Use the map's frame and save as '<map>_landmarks.yaml' next to the map."""
        try:
            src = json.loads(msg.data)
            frame, out = src['frame'], src['landmarks_file']
        except (json.JSONDecodeError, KeyError, TypeError):
            self.get_logger().warn(f'Invalid /map_source: {msg.data!r}')
            return
        if frame != self._p('target_frame'):
            self._map.clear()  # positions in the old frame would be mixed in
            self._focus.reset()
            self._reset_text_inspections()
        self.set_parameters([Parameter('target_frame', value=frame),
                             Parameter('output_file', value=out)])
        self.get_logger().info(f'Map {src.get("map_file")}: frame {frame}, saving to {out}')

    def _on_search_state(self, msg):
        if msg.data == 'WAIT_INPUT' and self._search_state != 'WAIT_INPUT':
            self._reset_text_inspections()
        self._search_state = msg.data
        self._focus.on_search_state(msg.data)

    def _reset_text_inspections(self):
        self._requested_text_inspections.clear()

    def _on_colors(self, msg):
        data = self._parse(msg, 'colors')
        if data is None:
            return
        width = data['image_width']
        for det in data['detections']:
            # margin=0: large/close objects touch the image border, keep them
            if valid_color_box(det, width, self._p('min_aspect'), self._p('min_fill'), margin=0):
                pos = self._locate_color(det, data)
                if pos is not None:
                    self._map.add('color', det['name'], *pos)
                    self._dirty = True

    def _on_regions(self, msg):
        data = self._parse(msg, 'regions')
        if data is not None:
            stamp = data['stamp']
            self._focus.on_regions(self._now(), stamp['sec'] + stamp['nanosec'] * 1e-9,
                                   self._sightings(data['regions'], data))

    def _on_text(self, msg):
        data = self._parse(msg, 'text')
        if data is None:
            return
        blocks = data.get('blocks', [])
        for b in blocks:
            if not (b['complete'] and plausible_text(b['text']) and valid_text(
                    b['text'], self._p('min_text_len'), self._p('min_alnum_ratio'))):
                b['text'] = ''          # seen, but not readable from here
        sightings = self._sightings(blocks, data)
        stamp = data['stamp']
        self._focus.on_text(stamp['sec'] + stamp['nanosec'] * 1e-9, sightings)
        if self._focus.active:
            return                      # the result of the stop counts, see _on_text_read
        for s in sightings:
            if s.text and s.located and not s.clipped:
                self._add_text(s)

    def _add_text(self, s):
        weight = s.conf / 100.0
        if self._search_state == 'INSPECTING':
            weight *= self._p('inspection_text_weight')
        landmark = self._map.add('text', s.text, s.x, s.y, weight=weight)
        self._dirty = True
        self._maybe_request_text_inspection(landmark, s.text, s.conf)

    # ---------- Stopping at text ----------
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _sensor_time(self):
        """Current time on the robot's clock (may differ from this PC's)"""
        if not self._scans:
            return self._now()
        stamp = self._scans[-1].header.stamp
        return stamp.sec + stamp.nanosec * 1e-9

    def _focus_tick(self):
        self._driver.track()
        self._focus.tick(self._now())
        if self._focus.state != self._focus_state:
            self._focus_state = self._focus.state
            job = self._focus.job
            self._pub_focus.publish(String(data=json.dumps({
                'state': self._focus_state,
                'target': [round(float(job.x), 3), round(float(job.y), 3)] if job else None})))

    def _sightings(self, boxes, data):
        """Text boxes with their place in the map, only those close enough"""
        width, margin = data['image_width'], self._p('edge_margin_px')
        cam = self._camera(data)
        if cam is None:
            return []
        found = []
        for b in boxes:
            angle = cam[2] + pixel_to_bearing(b['x'] + b['w'] / 2.0, width, self._p('hfov_deg'))
            lidar, wall = self._distances(cam, angle, data['stamp'])
            dist = text_distance(lidar, wall)
            if dist is not None and dist > self._p('focus_max_distance'):
                continue
            aim = cam[2] + pixel_to_bearing(aim_px(b['x'], b['w'], width, margin), width,
                                            self._p('hfov_deg'))
            left, right = (cam[2] + pixel_to_bearing(px, width, self._p('hfov_deg'))
                           for px in (b['x'], b['x'] + b['w']))
            d = 0.6 if dist is None else dist
            found.append(Sighting(
                cam[0] + d * math.cos(angle), cam[1] + d * math.sin(angle), dist is not None,
                aim, b['x'] < margin, b['x'] + b['w'] > width - margin,
                b.get('text', ''), b.get('conf', 0.0), left, right))
        return found

    def _better_place(self, target, too_close):
        """Pose in front of the text (wall direction from the scan), None if not free."""
        pose = self._driver.pose()
        if self._grid is None or pose is None:
            return None
        facing = math.atan2(pose[1] - target[1], pose[0] - target[0])
        if self._scans:
            scan, frame = self._scans[-1], self._p('target_frame')
            try:
                tx, ty = self._tf_point(*target, frame, TimeMsg(), scan.header.frame_id)
                normal = wall_normal(scan.ranges, scan.angle_min, scan.angle_increment,
                                     math.atan2(ty, tx), scan.range_min, self._p('max_range'))
                if normal is not None:
                    ox, oy = self._tf_point(0.0, 0.0, scan.header.frame_id, TimeMsg(), frame)
                    nx, ny = self._tf_point(*normal, scan.header.frame_id, TimeMsg(), frame)
                    facing = math.atan2(ny - oy, nx - ox)
            except TransformException as exc:
                self.get_logger().warn(f'TF fehlt: {exc}', throttle_duration_sec=5.0)
        near = self._p('focus_standoff')
        dists = (near + 0.2, near + 0.12) if too_close else (near, near + 0.06, near + 0.12)
        return reading_pose(self._grid, target, facing, pose[:2], dists,
                            self._p('focus_clearance'), self._p('focus_path_clearance'))

    def _on_text_read(self, sightings, verdict, reliable):
        """Result of a stop: one landmark with the text most readings agree on."""
        same = [s for s in sightings if similarity(s.text, verdict.text) >= 0.8]
        located = [s for s in same if s.located]
        if not located:
            self.get_logger().warn('text without LiDAR distance: position is only estimated')
        points = [(s.x, s.y) for s in located or same]
        if reliable:
            landmark = self._map.settle(verdict.text, points)
            landmark.count = max(landmark.count, self._p('min_sightings_text'))
        else:
            for s in located or same:
                self._map.add('text', s.text, s.x, s.y, weight=s.conf / 100.0)
        self._dirty = True

    def _parse(self, msg, key):
        """JSON lesen; Farben (30 Hz) auf höchstens `max_rate_hz` begrenzen."""
        now = self.get_clock().now().nanoseconds
        last = self._last_run.get(key)
        if key == 'colors' and last is not None and abs(now - last) < 1e9 / self._p('max_rate_hz'):
            return None
        self._last_run[key] = now
        try:
            return json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn('Ungültiges JSON empfangen')
            return None

    # ---------- Lokalization ----------
    def _camera(self, data):
        """(x, y, yaw) of the camera when the image was taken"""
        stamp = data['stamp']
        return self._driver.frame_pose(
            data['frame_id'], TimeMsg(sec=stamp['sec'], nanosec=stamp['nanosec']))

    def _distances(self, cam, angle, stamp):
        """Distance from the camera in direction ``angle``: (LiDAR, first wall in the map).
        Each scan is placed with the pose at its own time, the robot may be turning."""
        wall = None if self._grid is None else self._grid.ray(
            cam[0], cam[1], angle, self._p('max_range'))
        scan = self._nearest_scan(stamp)
        pose = None if scan is None else self._driver.frame_pose(
            scan.header.frame_id, scan.header.stamp)
        if pose is None:
            return None, wall
        points = []
        for i, r in enumerate(scan.ranges):
            if math.isfinite(r) and scan.range_min <= r <= self._p('max_range'):
                a = pose[2] + scan.angle_min + i * scan.angle_increment
                points.append((pose[0] + r * math.cos(a), pose[1] + r * math.sin(a)))
        return range_along_ray(points, cam[0], cam[1], angle,
                               math.radians(self._p('scan_window_deg'))), wall

    def _locate_color(self, det, data):
        """Map position of the middle of a colour field, None if its size does not fit"""
        width = data['image_width']
        height = data.get('image_height', width * 3 // 4)
        cam = self._camera(data)
        if cam is None:
            return None
        hfov, size = self._p('hfov_deg'), self._p('color_size')
        focal = width / 2.0 / math.tan(math.radians(hfov) / 2.0)
        x, w = det['x'], det['w']
        angle = cam[2] + pixel_to_bearing(x + w / 2.0, width, hfov)
        lidar, wall = self._distances(cam, angle, data['stamp'])
        dist = color_distance((x, det['y'], w, det['h']), width, height, focal, size,
                              lidar, wall, self._p('color_max_range'))
        if dist is None:
            return None
        px = field_center_px(x, w, width, size * focal / dist)
        angle = cam[2] + pixel_to_bearing(px, width, hfov)
        return cam[0] + dist * math.cos(angle), cam[1] + dist * math.sin(angle)

    def _maybe_request_text_inspection(self, landmark, label, confidence):
        if self._p('focus_enabled'):
            return                      # the text stop has already had its close look
        if self._search_state not in self._SEARCH_STATES:
            return
        if landmark.id in self._requested_text_inspections:
            return
        if len(self._requested_text_inspections) >= self._p('text_inspect_max_per_search'):
            return
        if landmark.count < self._p('text_inspect_min_sightings'):
            return

        words = label.split()
        short_word = (len(words) == 1
                      and sum(char.isalnum() for char in words[0])
                      <= self._p('text_inspect_short_word_chars'))
        low_confidence = confidence < self._p('text_inspect_low_confidence')
        votes = landmark.votes
        disagreement = (
            len(votes) > 1 and judge(list(votes.items())).share
            < self._p('text_inspect_disagreement_ratio'))
        if not (short_word or low_confidence or disagreement):
            return

        point = PointStamped()
        point.header.frame_id = self._p('target_frame')
        point.header.stamp = self.get_clock().now().to_msg()
        point.point.x = float(landmark.x)
        point.point.y = float(landmark.y)
        self._pub_inspect.publish(point)
        self._requested_text_inspections.add(landmark.id)
        self.get_logger().info(
            f'text at ({landmark.x:.2f}, {landmark.y:.2f}) remained uncertain '
            f'after {landmark.count} sightings; requesting close inspection')

    def _nearest_scan(self, stamp):
        """Scan, dessen Zeitstempel dem Bild am nächsten liegt."""
        if not self._scans:
            return None
        t_img = stamp['sec'] * 10**9 + stamp['nanosec']

        def dt(scan):
            return abs(scan.header.stamp.sec * 10**9 + scan.header.stamp.nanosec - t_img)

        best = min(self._scans, key=dt)
        return best if dt(best) <= self._p('max_scan_dt') * 1e9 else None

    def _tf_point(self, x, y, frame, stamp, target):
        point = PointStamped()
        point.header.frame_id = frame
        point.header.stamp = stamp
        point.point.x, point.point.y = float(x), float(y)
        out = self._tf_buffer.transform(point, target, timeout=Duration(seconds=0.2))
        return out.point.x, out.point.y

    # ---------- Outgoing ----------
    def _confirmed(self):
        return self._map.confirmed({'color': self._p('min_sightings_color'),
                                    'text': self._p('min_sightings_text')})

    def _publish(self):
        frame = self._p('target_frame')
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        landmarks = self._confirmed()
        greens = []
        for lm in landmarks:
            if lm.kind == 'color' and lm.label == 'green':
                greens.append(lm)

            rgb = COLORS.get(lm.label, TEXT_COLOR) if lm.kind == 'color' else TEXT_COLOR
            body = self._marker(frame, 'landmarks', lm.id, Marker.CUBE, lm, rgb, 0.0)
            body.scale.x = body.scale.y = body.scale.z = 0.15
            markers.markers.append(body)
            text = self._marker(frame, 'labels', lm.id, Marker.TEXT_VIEW_FACING,
                                lm, (1.0, 1.0, 1.0), 0.2)
            text.text = f'{lm.label} ({lm.count})'
            text.scale.z = 0.12
            markers.markers.append(text)
        self._pub_markers.publish(markers)
        if greens:                      # only one plate exists: the one seen most often
            best = max(greens, key=lambda lm: lm.count)
            green = PointStamped()
            green.header.frame_id = frame
            green.header.stamp = self.get_clock().now().to_msg()
            green.point.x, green.point.y = float(best.x), float(best.y)
            self._pub_green.publish(green)
        out = String()
        out.data = json.dumps(self._as_dict(landmarks))
        self._pub_json.publish(out)

    @staticmethod
    def _marker(frame, ns, mid, mtype, lm, rgb, dz):
        m = Marker()
        m.header.frame_id = frame
        m.ns, m.id, m.type, m.action = ns, lm.id, mtype, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = lm.x, lm.y, dz
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = 1.0
        return m

    def _as_dict(self, landmarks):
        return {'frame': self._p('target_frame'),
                'landmarks': [{'id': lm.id, 'kind': lm.kind, 'label': lm.label,
                               'x': round(lm.x, 3), 'y': round(lm.y, 3),
                               'count': lm.count,} for lm in landmarks],}
    # TODO: {'id': lm.id, 'kind': lm.kind, 'label': lm.label, 'x': ..., 'y': ..., 'count': lm.count, 'readings': {k: round(v, 2) for k, v in lm.votes.items()}}

    # ---------- Saving ----------
    def save(self):
        """Schreibt bestätigte Landmarken als YAML (auf dem PC)."""
        path = Path(self._p('output_file')).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self._as_dict(self._confirmed()),
                                       allow_unicode=True, sort_keys=False))
        self._dirty = False
        return path

    def _autosave(self):
        if self._dirty:
            self.save()

    def _srv_save(self, _request, response):
        response.success = True
        response.message = str(self.save())
        return response

    def _srv_reset(self, _request, response):
        self._map.clear()
        self._focus.reset()
        self._reset_text_inspections()
        response.success = True
        response.message = 'Landmarken gelöscht'
        return response


def main(args=None):
    """Entry point"""
    rclpy.init(args=args)
    node = ObjectLocalizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()