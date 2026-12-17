"""RViz output of the search navigator: tour/view markers and the wall coverage grid."""
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Header
from visualization_msgs.msg import MarkerArray

from .markers import coverage_grid, plan_markers


class RvizMixin:
    """Mixed into SearchNavigator; uses its plan, queue, stop, room_xy, covered,
    ``sp``, ``map_msg``, ``map_frame()`` and ``_robot_pose()``."""

    def _init_rviz(self, qos):
        self.marker_pub = self.create_publisher(MarkerArray, '/search/viewpoints', qos)
        self.cov_pub = self.create_publisher(OccupancyGrid, '/search/coverage', qos)

    def _header(self):
        return Header(frame_id=self.map_frame(), stamp=self.get_clock().now().to_msg())

    def _publish_markers(self, current=None):
        """Remaining tour; ``current`` = 0 highlights the stop being driven to."""
        stops = ([self.stop] if current is not None and self.stop else []) + self.queue
        pose = self._robot_pose()
        start = pose[:2] if pose else self.plan.start_xy
        self.marker_pub.publish(plan_markers(self._header(), start, stops, current,
                                             self.room_xy, self.sp.view_range, self.sp.fov_deg))

    def _publish_coverage(self):
        self.cov_pub.publish(coverage_grid(self._header(), self.map_msg.info,
                                           self.plan.model, self.covered))
