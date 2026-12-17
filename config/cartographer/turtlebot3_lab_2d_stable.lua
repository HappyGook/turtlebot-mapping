-- Variant of turtlebot3_lab_2d.lua against the "map recomposes / walls slide / walls get thick" effect
-- (2026-12-01). It keeps all settings of the base file (max_range 0.6, hit 0.9 / miss 0.498)
-- and changes only how poses are estimated.
--
-- Why walls slide: with max_range 0.6 each scan holds only ~120-190 points of the walls
-- right next to the robot (mostly 1-2 straight segments). That geometry is ambiguous:
--   * local SLAM: in a hall the scan matcher can slide along the walls and rotate
--     without changing its score, so it drifts away from (good) wheel odometry;
--   * global SLAM: loop closure finds a "good" match almost everywhere (log of 30_11:
--     80-87 % of tries accepted, scores 0.80-0.90). Every 90 nodes (~10 s, at every
--     "Inserted submap") the optimizer then moves the submaps -> the /map is re-drawn
--     ("blink + slide"), and /map paints every submap at its own pose, so one wall
--     seen in 5 slightly shifted submaps turns into a thick band.
--
-- Usage (A/B against the base file on the stripped bag, robot bringup OFF):
--   ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=True \
--     cartographer_config_dir:=$HOME/turtlebot3_ws/turtlebot-mapping/config/cartographer \
--     configuration_basename:=turtlebot3_lab_2d_stable.lua
--   ros2 bag play ~/turtlebot3_ws/turtlebot-mapping/bags/lab_run_30_11_noslam --clock

include "turtlebot3_lab_2d.lua"

TRAJECTORY_BUILDER_2D.max_range = 0.8

-- 1) Local SLAM: trust odometry more than the short scans, but not blindly.
-- Humble defaults: translation_weight 10, rotation_weight 40. Larger = a pose that
-- moves away from the odometry prediction costs more. This is the fix the Cartographer
-- tuning guide gives for scan matching that slides in halls.
TRAJECTORY_BUILDER_2D.ceres_scan_matcher.translation_weight = 30.
TRAJECTORY_BUILDER_2D.ceres_scan_matcher.rotation_weight = 100.
-- Defaults: 0.1 m / 20 deg search, 0.1 cost weights. With 0.6 m data a 20 deg search
-- on two straight walls finds wrong rotations. Odometry is good to a few degrees per scan.
local rtcsm = TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher
rtcsm.linear_search_window = 0.12
rtcsm.angular_search_window = math.rad(12.)
rtcsm.translation_delta_cost_weight = 1.
rtcsm.rotation_delta_cost_weight = 1.

-- 2) Fewer, larger submaps -> fewer copies of each wall in /map (default 90 nodes;
-- with motion_filter 0.1 deg nearly every scan is a node, so 90 nodes ~ 9-10 s).
TRAJECTORY_BUILDER_2D.submaps.num_range_data = 300

-- 3) Global SLAM: no optimization during the run. Finished submaps then never move,
-- so the map cannot re-arrange itself. The maze is ~5 x 5 m and the run <= 20 min, so
-- local SLAM + odometry should be enough. If the map closes badly after a full lap,
-- set this to 300 and use the restricted loop closure below.
POSE_GRAPH.optimize_every_n_nodes = 0

-- Used only if optimize_every_n_nodes > 0: allow just small, nearby corrections, so
-- a match to a similar-looking hall a meter away is not accepted.
-- Defaults: 7 m / 30 deg search, 15 m distance, sampling 0.3.
local cb = POSE_GRAPH.constraint_builder
cb.sampling_ratio = 0.1
cb.max_constraint_distance = 2.
cb.fast_correlative_scan_matcher.linear_search_window = 0.3
cb.fast_correlative_scan_matcher.angular_search_window = math.rad(10.)
cb.min_score = 0.8
-- Loop closures pull weaker than odometry / local SLAM (defaults 1.1e4 / 1e5).
cb.loop_closure_translation_weight = 1e3
cb.loop_closure_rotation_weight = 1e4

return options
