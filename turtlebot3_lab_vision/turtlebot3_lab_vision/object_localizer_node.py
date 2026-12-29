"""ROS2-Node: rechnet Farb- und Textdetektionen in Weltkoordinaten um."""
from collections import deque
import json
import math
from pathlib import Path

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped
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
from turtlebot3_lab_vision.geometry import pixel_to_bearing, scan_range
from turtlebot3_lab_vision.landmark_map import (
    LandmarkMap, valid_color_box, valid_text)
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
            'merge_radius': 0.3, 'text_merge_radius': 0.6,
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

        self._map = LandmarkMap(self._p('merge_radius'), self._p('text_merge_radius'))
        self._scans = deque(maxlen=50)
        self._last_run = {}
        self._dirty = False
        self._search_state = ''
        self._requested_text_inspections = set()

        self._tf_buffer = Buffer()
        # spin_thread: TF data arrives in its own thread, so transform() can wait
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=True)

        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(String, 'vision/colors', self._on_colors, 10)
        self.create_subscription(String, 'vision/text', self._on_text, 10)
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
        if frame != self._p('target_frame'):
            self._map.clear()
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
            self._reset_text_inspections()
        self.set_parameters([Parameter('target_frame', value=frame),
                             Parameter('output_file', value=out)])
        self.get_logger().info(f'Map {src.get("map_file")}: frame {frame}, saving to {out}')

    def _on_search_state(self, msg):
        if msg.data == 'WAIT_INPUT' and self._search_state != 'WAIT_INPUT':
            self._reset_text_inspections()
        self._search_state = msg.data

    def _reset_text_inspections(self):
        self._requested_text_inspections.clear()

    def _on_colors(self, msg):
        data = self._parse(msg, 'colors')
        if data is None:
            return
        width = data['image_width']
        for det in data['detections']:
            # margin=0: large/close objects touch the image border, keep them
            if not valid_color_box(det, width, self._p('min_aspect'),
                                   self._p('min_fill'), margin=0):
                continue
            self._handle('color', det['name'], det['x'] + det['w'] / 2.0, data)

    def _on_text(self, msg):
        data = self._parse(msg, 'text')
        if data is None:
            return
        margin = self._p('edge_margin_px')
        width = data['image_width']
        for line in data.get('lines', []):
            text = line['text'].strip()
            if not valid_text(text, self._p('min_text_len'), self._p('min_alnum_ratio')):
                continue
            if line['x'] < margin or line['x'] + line['w'] > width - margin:
                continue
            confidence = line['conf']
            weight = confidence / 100.0
            if self._search_state == 'INSPECTING':
                weight *= self._p('inspection_text_weight')
            self._handle('text', text, line['x'] + line['w'] / 2.0, data,
                         weight, confidence=confidence)

    def _parse(self, msg, key):
        """JSON lesen und auf höchstens `max_rate_hz` begrenzen."""
        now = self.get_clock().now().nanoseconds
        last = self._last_run.get(key)
        if last is not None and abs(now - last) < 1e9 / self._p('max_rate_hz'):
            return None
        self._last_run[key] = now
        try:
            return json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn('Ungültiges JSON empfangen')
            return None

    # ---------- Lokalization ----------
    def _handle(self, kind, label, px, data, weight=1.0, confidence=None):
        pos = self._localize(px, data['image_width'], data['frame_id'], data['stamp'])
        if pos is not None:
            landmark = self._map.add(kind, label, *pos, weight=weight)
            self._dirty = True
            if kind == 'text':
                self._maybe_request_text_inspection(
                    landmark, label,
                    confidence if confidence is not None else weight * 100.0)

    def _maybe_request_text_inspection(self, landmark, label, confidence):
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
        total_weight = sum(votes.values())
        disagreement = (
            len(votes) > 1 and total_weight > 0.0
            and max(votes.values()) / total_weight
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

    def _localize(self, px, width, cam_frame, stamp):
        scan = self._nearest_scan(stamp)
        if scan is None:
            return None
        bearing = pixel_to_bearing(px, width, self._p('hfov_deg'))
        scan_frame = scan.header.frame_id
        try:
            # Rotate the camera's viewing direction into the scan frame (stamp 0 = static)
            ox, oy = self._tf_point(0.0, 0.0, cam_frame, TimeMsg(), scan_frame)
            fx, fy = self._tf_point(math.cos(bearing), math.sin(bearing),
                                    cam_frame, TimeMsg(), scan_frame)
            angle = math.atan2(fy - oy, fx - ox)
            dist = scan_range(
                scan.ranges, scan.angle_min, scan.angle_increment, angle,
                math.radians(self._p('scan_window_deg')), scan.range_min,
                min(scan.range_max, self._p('max_range')))
            if dist is None:
                return None
            return self._tf_point(dist * math.cos(angle), dist * math.sin(angle),
                                  scan_frame, scan.header.stamp, self._p('target_frame'))
        except TransformException as exc:
            self.get_logger().warn(f'TF fehlt: {exc}', throttle_duration_sec=5.0)
            return None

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
        for lm in landmarks:
            if lm.kind == 'color' and lm.label == 'green':
                green = PointStamped()
                green.header.frame_id = frame
                green.header.stamp = self.get_clock().now().to_msg()
                green.point.x = float(lm.x)
                green.point.y = float(lm.y)
                self._pub_green.publish(green)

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