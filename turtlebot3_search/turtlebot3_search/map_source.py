"""Publish once (latched) which map is loaded, for the Lab-Vision landmark sidecar.

Topic /map_source (std_msgs/String, transient local, depth 1), JSON:
  {"map_file": "/abs/maps/lab.yaml", "frame": "map",
   "landmarks_file": "/abs/maps/lab_landmarks.yaml"}

Same conventions as Lab-Vision (turtlebot3_lab_vision.landmark_map_io.load_landmarks
and the explorer's save_map): the landmark document's 'frame' must equal the map
frame, and its file must be '<map stem>_landmarks.yaml' next to the map. A vision
node can take 'landmarks_file' as its output_file and 'frame' as its target_frame.

The map path comes from the map_file argument or, if empty, from map_server's
yaml_filename / frame_id parameters (polled until map_server answers).
Paths are as seen by map_server (the PC running Nav2).
"""
import json
import os

from rcl_interfaces.srv import GetParameters
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

TOPIC = '/map_source'


def map_source_doc(map_file, frame='map'):
    """The message content for a map .yaml path."""
    path = os.path.abspath(os.path.expanduser(map_file))
    stem = os.path.splitext(path)[0]
    return {'map_file': path, 'frame': frame or 'map',
            'landmarks_file': stem + '_landmarks.yaml'}


class MapSourcePublisher:
    """Publishes /map_source exactly once, as soon as the map path is known."""

    def __init__(self, node, map_file='', server='/map_server', retry_s=2.0):
        self.node = node
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.pub = node.create_publisher(String, TOPIC, qos)
        self.done = False
        self._future = None
        self._timer = None
        if map_file:
            self._publish(map_file, 'map')
            return
        self._client = node.create_client(GetParameters, server + '/get_parameters')
        self._timer = node.create_timer(retry_s, self._poll)
        self._poll()

    def _poll(self):
        if self.done:
            return
        if self._future is not None:
            if not self._future.done():
                return
            res, self._future = self._future.result(), None
            values = res.values if res is not None else []
            if len(values) == 2 and values[0].string_value:
                self._publish(values[0].string_value, values[1].string_value)
                return
            self.node.get_logger().warn(
                'map_server has no yaml_filename yet; /map_source not published',
                throttle_duration_sec=30.0)
        if self._client.service_is_ready():
            self._future = self._client.call_async(
                GetParameters.Request(names=['yaml_filename', 'frame_id']))

    def _publish(self, map_file, frame):
        doc = map_source_doc(map_file, frame)
        self.pub.publish(String(data=json.dumps(doc)))
        self.done = True
        if self._timer is not None:
            self._timer.cancel()
        self.node.get_logger().info(
            f"{TOPIC}: map {doc['map_file']} (frame {doc['frame']}), "
            f"landmarks -> {doc['landmarks_file']}")
