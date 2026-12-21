
# Relevant commands (yet)

## Robot-Startup
```shell
source ~/turtlebot3_ws/turtlebot-mapping/robot-env.sh
#or
source ~/turtlebot3_ws/turtlebot-mapping/cyclo-robot-env.sh # sets peer in cyclonedds too
```

## Scripts on Robot

- Basic launch (for teleop, cartographer, etc.)
```shell
ros2 launch turtlebot3_bringup robot.launch.py
```

- Launch the camera node (occupies the shell, so do in second shell)
```shell
ros2 run camera_ros camera_node 
# or with arguments
ros2 run camera_ros camera_node --ros-args -p format:=RGB888 -p width:=640 -p height:=480 -p use_node_time:=true # had format mismatch w/o it
```

## Scripts on Remote

### Source env:
```shell
source ~/turtlebot3_ws/turtlebot-mapping/remote-env.sh <ROBOT-IP>

# Since it has a static IP in Lab:
source ~/turtlebot3_ws/turtlebot-mapping/remote-env.sh 192.168.0.147
```

### Run dualsense-teleoperation package:

- VM-side
```shell
ros2 run turtlebot3_teleop_dualsense teleop_dualsense
```

- on Own PC (where the controller is connected)
```shell
python3 run dualsense_sender.py <VM-IP> --port 9999 
```

### View the topics + visualiser + etc.
```shell
rqt
```

### Cartographer node
```shell
ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=False

# Lab maze config (keeps box walls from being erased, see the .lua header)
ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=False \
    cartographer_config_dir:=$HOME/turtlebot3_ws/turtlebot-mapping/config/cartographer \
    configuration_basename:=turtlebot3_lab_2d_stable.lua

# Map saver (requires running cartographer)
ros2 run nav2_map_server map_saver_cli -f ~/maps/<name> --ros-args -p save_map_timeout:=10.0 # name w/o format!
```

### Record runs
```shell
ros2 bag record -o ~/bags/<name> /<topic1> /<topic2> /<topicN>
```

### Nav2 node
```shell
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=False map:=$HOME/maps/<map-file>
```

### Auto-localization node (existing map)
Starts Nav2 (map_server + AMCL + RViz) with the given map, then rotates the robot in place
until AMCL has converged. Nav2 keeps running afterwards for goal navigation.
```shell
ros2 launch turtlebot3_autoloc localize_launch.py map:=$HOME/maps/<map-file>.yaml

# or only the node (Nav2 with the map already running), e.g. with params
ros2 run turtlebot3_autoloc auto_localize --ros-args -p timeout:=180.0 -p debug:=False
```

### Explorer node
(Example params)
```
ros2 run turtlebot3_explorer explorer --ros-args   \
    -p robot_frame:=base_footprint   \
    -p bounds:="[-1.0,-1.0,5.0,4.0]" \ 
    -p save_prefix:=~/maps/<name>
```


### Map diff (task 4: changed lab)
```shell
# 1. fresh Cartographer run (lab config, see above)
# 2. old map on /old_map + diff node + preconfigured RViz (Fixed Frame old_map)
ros2 launch turtlebot3_mapdiff map_diff_launch.py map:=$HOME/maps/<old>.yaml save_prefix:=$HOME/maps/<new>
# 3. drive around (teleop / explorer). Red = added obstacles, green = removed walls.
#    /old_map Map display needs Durability Policy = Transient Local
# 4. save the updated map (old map + re-observed parts); Ctrl+C the launch writes <new>_diff.png
ros2 run nav2_map_server map_saver_cli -t /map_diff/updated -f ~/maps/<new>
```

### Search navigator (task 5)
Scans every wall piece by piece: stands `standoff` (0.30 m) in front of each stretch of wall,
faces it and stands still `dwell_s` (`/search/state` = `DWELLING`), then drives to the centre
of the green room: the point from the green room locator on `/search/goal_point` (see below),
or the centre of a box sent on `/search/goal_room`. A side of a wall is scanned exactly when
the robot can stand in front of it. The building is the convex hull of the walls (the live
`/map` has no unknown cells: map_server reads the grey 205 as free with `free_thresh: 0.25`).
Missed walls (failed stops, pose errors) are re-planned from other spots, mop-up rounds run
until `coverage_target`. Another node's Nav2 goal (or `/search/pause true`) pauses the search;
it continues afterwards from wherever the robot is. Coverage is kept in
`~/.ros/search_progress.npz`: a restarted node continues the run (same map, < 30 min old).

Check a map offline first (PNG with outline, views and tour):
```shell
python3 tools/plan_search_offline.py maps/<map>.yaml --start <x> <y> -o plan.png
```

```shell
# --- shell A: Nav2 (map_server + AMCL + planner/controller + RViz) + auto-localization
ros2 launch turtlebot3_autoloc localize_launch.py map:=$HOME/maps/<map-file>.yaml

# --- Remote, shell B: search, only AFTER "Localized at ..."
ros2 launch turtlebot3_search search_launch.py          # params:=<own yaml>
#   expected: "plan: N stops, M views, ..." then "stop -> (x, y) ..."
```

Without auto-localization (pose set by hand in RViz):
```shell
ros2 launch turtlebot3_navigation2 navigation2.launch.py use_sim_time:=False map:=$HOME/maps/<map-file>.yaml
# RViz: "2D Pose Estimate", then shell B as above
```

If the node keeps waiting, check what is missing:
```shell
ros2 topic info /map                              # map_server running?
ros2 run tf2_ros tf2_echo map base_footprint      # localized?
ros2 action list | grep navigate_to_pose          # Nav2 up?
```

RViz: add MarkerArray `/search/viewpoints` and Map `/search/coverage`
(Durability Transient Local, color scheme costmap). `/search/state` shows the phase:
`NAVIGATING | TURNING | DWELLING | LINGER | INSPECTING | PAUSED | GOTO_ROOM | WAIT_ROOM | DONE`.

Pause / continue by hand (e.g. to drive somewhere with teleop), fresh start instead of resuming:
```shell
ros2 topic pub --once /search/pause std_msgs/Bool "{data: true}"
ros2 topic pub --once /search/pause std_msgs/Bool "{data: false}"
rm ~/.ros/search_progress.npz
```

### Green room locator (task 5, end of the search)

**Important**: Same time needed on robot and vm:

On VM:

```shell
ssh -t user@robot-ip "sudo date -s @$(date +%s.%N)"
ssh user@robot-ip "sudo -n date -s @$(date +%s.%N)"
```

Started by `search_launch.py` as well (`green:=false` leaves it out). Gets the spot where the
green plate was seen, finds the room around it on the map and sends the room's middle to
the search navigator, which ends its tour there.

**Input: topic `/green`, type `geometry_msgs/msg/PointStamped`**
- `point.x`, `point.y`: the green plate, i.e. a point **on the wall or just in front of it**
  (snapped to the nearest wall face within 0.30 m). `point.z` is ignored.
- `header.frame_id`: `map` preferred. Any frame TF knows also works (`odom`,
  `base_footprint`, the camera frame, ...): it is converted with the latest transform.
  Empty frame = `map`. `header.stamp` is ignored.
- Repeated reports closer than 0.15 m (`min_change`) to the last one are ignored; a report
  farther away replaces the room (newest wins).
- The robot should still be near where it saw the plate. On a thin wall with rooms on
  both sides, the side the robot can see wins.

What it does: from the plate's wall face it casts bundles of rays to the first wall in
each of the four directions (away from the plate wall, back to it, both ways along it),
takes the median of every bundle (so one doorway does not open the room), and refines
twice from the middle of the box. The goal is the cell in the room box closest to its
centre that is at least `min_clearance` (0.18 m) from every wall.

**Output**
- `/search/goal_point` (`PointStamped`, map frame, latched): middle of the room. The search
  navigator drives there after the coverage (state `GOTO_ROOM`). This wins over `/search/goal_room`.
- `/green_room/box` (`PolygonStamped`, latched): the room rectangle (4 corners).
- `/green_room/markers` (`MarkerArray`, latched): rectangle, rays, plate, goal (RViz:
  Durability Transient Local).

```shell
# alone (search navigator running separately)
ros2 run turtlebot3_search green_room_locator --ros-args \
    --params-file ~/turtlebot3_ws/install/turtlebot3_search/share/turtlebot3_search/config/search_params.yaml

# test by hand: plate at (0.83, 0.25) in the map frame
ros2 topic pub --once /green geometry_msgs/msg/PointStamped \
    "{header: {frame_id: map}, point: {x: 0.5, y: 1.5, z: 0.0}}"
# expected log: "room D x W m ..., centre (...) -> goal (x, y)"
ros2 topic echo /search/goal_point --qos-durability transient_local
```