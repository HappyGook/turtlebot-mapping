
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
ros2 run camera_ros camera_node --ros-args -p format:=RGB888 -p width:=640 -p height:=480 # had format mismatch w/o it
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
Drives Nav2 so that the camera sees every wall face of the known map (ray-cast visibility,
greedy set cover, shortest tour), stands still `dwell_s` per view (`/search/state` = `DWELLING`),
then drives to the centre of the green room box sent on `/search/goal_room`.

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
`NAVIGATING | TURNING | DWELLING | LINGER | INSPECTING | GOTO_ROOM | WAIT_ROOM | DONE`.