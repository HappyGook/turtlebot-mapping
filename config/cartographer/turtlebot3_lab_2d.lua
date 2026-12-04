-- Cartographer 2D config for the lab box maze (TurtleBot3 burger, LDS-03).
--
-- Based on turtlebot3_cartographer/config/turtlebot3_lds_2d.lua (Humble).
-- Problem it addresses: box walls get "un-mapped" again. Cartographer lowers the
-- occupancy of every cell a laser ray passes through (a "miss"). The lidar sits
-- ~19 cm above the floor, so some beams graze over the low box walls and hit
-- something behind them; every such ray clears the wall cell it flies over.
-- With the stock values (hit 0.55, miss 0.49) a handful of those rays undo a wall,
-- so walls that were mapped earlier fade once the robot sees "past" them.
--
-- Usage:
--   ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=False \
--     cartographer_config_dir:=$HOME/turtlebot3_ws/turtlebot-mapping/config/cartographer \
--     configuration_basename:=turtlebot3_lab_2d.lua resolution:=0.025

include "map_builder.lua"
include "trajectory_builder.lua"

options = {
  map_builder = MAP_BUILDER,
  trajectory_builder = TRAJECTORY_BUILDER,
  map_frame = "map",
  tracking_frame = "imu_link",
  published_frame = "odom",
  odom_frame = "odom",
  provide_odom_frame = false,
  publish_frame_projected_to_2d = true,
  use_odometry = true,
  use_nav_sat = false,
  use_landmarks = false,
  num_laser_scans = 1,
  num_multi_echo_laser_scans = 0,
  num_subdivisions_per_laser_scan = 1,
  num_point_clouds = 0,
  lookup_transform_timeout_sec = 0.2,
  submap_publish_period_sec = 0.3,
  pose_publish_period_sec = 5e-3,
  trajectory_publish_period_sec = 30e-3,
  rangefinder_sampling_ratio = 1.,
  odometry_sampling_ratio = 1.,
  fixed_frame_pose_sampling_ratio = 1.,
  imu_sampling_ratio = 1.,
  landmarks_sampling_ratio = 1.,
}

MAP_BUILDER.use_trajectory_builder_2d = true

TRAJECTORY_BUILDER_2D.min_range = 0.12
-- r_rel (measured 2026-11-30 with tools/measure_rrel.py, 4 runs, front + back):
-- box walls are hit by >=50 % of beams only up to 0.4-0.6 m. Anything longer is
-- mostly a beam that flew OVER a wall, and would clear that wall in the map.
-- So only returns up to r_rel are used. Trade-off: the scan matcher also only gets
-- these 0.6 m; in 30-60 cm halls that is enough, in open rooms Cartographer leans on
-- odometry. If the map tears / jumps, raise this to 0.8-1.0.
TRAJECTORY_BUILDER_2D.max_range = 0.6
-- Returns beyond max_range are inserted as free rays of this length. Keep it in the
-- range where walls are seen 100 % of the time (<= 0.4 m), so it can't clear walls.
TRAJECTORY_BUILDER_2D.missing_data_ray_length = 0.4
-- Submap cell size (m). Humble default 0.05. Finer cells for the small box maze.
-- The /map topic has its own resolution (occupancy_grid_node -resolution), so pass
-- resolution:=0.025 to the launch file too, or /map is resampled back to 5 cm.
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.resolution = 0.025
TRAJECTORY_BUILDER_2D.use_imu_data = false
TRAJECTORY_BUILDER_2D.use_online_correlative_scan_matching = true
TRAJECTORY_BUILDER_2D.motion_filter.max_angle_radians = math.rad(0.1)

-- Make walls sticky: a hit counts a lot, a pass-through ray barely lowers a cell.
-- Cartographer clamps every cell at p = 0.9, so extra hits do NOT build up a
-- reserve: after the last hit a wall only survives ~(log-odds 0.9 -> 0.65) / |miss|
-- pass-throughs. With miss 0.495 that is ~80 rays (= 8 s of 10 Hz scans grazing the
-- wall) - that is what erased the walls on 2026-11-30 (see analysis_30_11/).
-- miss 0.498 -> ~200 rays; hit 0.9 re-saturates a wall with a single close hit.
-- Offline replay of lab_run_30_11: near walls kept 98 % (stock-like 0.495/3.5 m: 62 %).
local inserter = TRAJECTORY_BUILDER_2D.submaps.range_data_inserter.probability_grid_range_data_inserter
inserter.hit_probability = 0.90
inserter.miss_probability = 0.498

POSE_GRAPH.constraint_builder.min_score = 0.65
POSE_GRAPH.constraint_builder.global_localization_min_score = 0.7

return options
