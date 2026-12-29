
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

What it does: it compares all rectangles that have the plate's wall face on one side and
takes the one with the most wall along its outline and the least wall inside. A doorway only
costs its own width, while a box reaching through it into the next room contains the wall
pieces beside the door and loses. The goal is the cell in the room box closest to its
centre that is at least `min_clearance` (0.18 m) from every wall.

**Output**
- `/search/goal_point` (`PointStamped`, map frame, latched): middle of the room. The search
  navigator drives there after the coverage (state `GOTO_ROOM`). This wins over `/search/goal_room`.
- `/green_room/box` (`PolygonStamped`, latched): the room rectangle (4 corners).
- `/green_room/markers` (`MarkerArray`, latched): rectangle, half axes, plate, goal (RViz:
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

### Vision Node (Task 5, detect color and text)

Start the three vision nodes together:
- `color_detector`: Detects colored areas (green, red, blue, yellow) in camera images.
- `text_detector`: Performs OCR using Tesseract (`deu+eng`).
- `object_localizer`: Combines detections with `/scan` and TF to create confirmed landmarks with map positions.

Confirmed landmarks are published to RViz and as JSON. Green landmarks are additionally published to `/green` for the green room locator.
**Prerequisites:** Camera node, `/scan` and valid TF between camera, laser and target frame must be running. The default camera TF (`base_link -> camera`) uses approximate mounting values; check it against the actual camera setup before testing.

```shell
ros2 launch turtlebot3_lab_vision vision.launch.py

# Recommended for localization on the saved map:
ros2 launch turtlebot3_lab_vision vision.launch.py target_frame:=map

# With explicit camera topic, uncompressed images and output file:
ros2 launch turtlebot3_lab_vision vision.launch.py \
    image_topic:=/camera/image_raw compressed:=false \
    target_frame:=map output_file:=$HOME/.ros/lab_landmarks.yaml
```

**Important topics:**
- `/vision/colors` – detected color areas (JSON)
- `/vision/text` – OCR results (JSON)
- `/vision/colors/debug` – debug image with color bounding boxes
- `/vision/text/debug` – debug image with OCR bounding boxes
- `/vision/landmarks` – confirmed landmarks (`MarkerArray`, for RViz)
- `/vision/landmarks_json` – confirmed landmarks (JSON, input for QA node)
- `/green` – confirmed green landmark positions (`PointStamped`, input for green room locator)

**Useful commands:**

```shell
# Check camera and scan topics
ros2 topic list -t | grep -E 'camera|scan'

# Check detections
ros2 topic echo /vision/colors
ros2 topic echo /vision/text

# Check confirmed landmarks
ros2 topic echo /vision/landmarks_json

# Check green landmark positions
ros2 topic echo /green

# RViz: add Image displays for debug topics and MarkerArray /vision/landmarks
```

**Stopping at text:** while the search is running, text-like ink closer than 1 m in two images in a row
makes `object_localizer` send `/search/pause true`. The robot turns until the whole text is in view and
reads until about 3 readings agree, then the search continues (`/search/pause false`). If it stays
unreadable, it drives in front of the text once (Nav2 goal, checked against `/map`). No text in
6 images = noise, go on. The same text does not stop the robot twice. Parameters: `focus_*` in
`config/vision_params.yaml` (`focus_drive: false` = only turn, `focus_enabled: false` = off).
- `/vision/text_regions` – where text-like ink is (JSON, 5 per s); `/vision/text` – the OCR of it
- `/vision/text_focus` – phase of the stop (JSON): `IDLE | STOPPING | SETTLING | MOVING | LOOKING | RELEASING`
- Colour fields: the distance (LiDAR, else map) must fit their size `color_size` (0.40 m); beams over
  the walls and coloured things behind them are dropped. Other field size -> change `color_size`.
- `/search/pause true` by hand always wins: the node then neither drives nor resumes.
- Vision node killed during a stop: the search stays paused, send `/search/pause false` by hand.

Record a complete run (search, Nav2, vision, QA; camera images included to replay the OCR):
```shell
ros2 bag record -o ~/bags/search_$(date +%m%d_%H%M) --include-hidden-topics \
  /map /map_source /tf /tf_static /amcl_pose /initialpose /odom /scan /cmd_vel \
  /search/state /search/pause /search/inspect /search/start \
  /search/viewpoints /search/coverage /search/goal_room /search/goal_point \
  /green /green_room/box /green_room/markers \
  /plan /local_plan /global_costmap/costmap /global_costmap/costmap_updates \
  /navigate_to_pose/_action/status /navigate_to_pose/_action/feedback \
  /spin/_action/status /spin/_action/feedback /backup/_action/status \
  /camera/image_raw/compressed /camera/camera_info \
  /vision/text /vision/text_regions /vision/text_focus /vision/colors /vision/landmarks /vision/landmarks_json \
  /qa/answers /qa/answer_markers \
  /rosout
```

Landmarks are only published after a minimum number of observations (default: 5 for colors, 3 for text). The object localizer publishes confirmed landmarks every 0.5 seconds.

**Saving landmarks:**

```shell
# Save current landmarks immediately
ros2 service call /object_localizer/save std_srvs/srv/Trigger "{}"

# Reset collected landmarks
ros2 service call /object_localizer/reset std_srvs/srv/Trigger "{}"
```

The default output file is `~/.ros/landmarks.yaml`. The vision node also saves landmarks automatically (default interval: 10 seconds).

### Question and Answer Node (Task 5, answer questions)

Processes confirmed text landmarks from the Vision Node and uses an external AcademicCloud Chat Completions service to answer detected questions.

The node:
- Subscribes to `/vision/landmarks_json`.
- Processes only landmarks with `kind: text`.
- Sends OCR text to the LLM for question classification and answering.
- Publishes answers as JSON and as RViz text markers at the corresponding landmark positions.
- Avoids duplicate requests by caching normalized questions and processing new requests asynchronously.

**Prerequisites:**
- Vision Node running (or a saved landmark YAML file provided).
- AcademicCloud API key configured.
- Network access to the AcademicCloud Chat Completions service.

**API-Key setup (once):**

```shell
mkdir -p ~/.config/turtlebot3_query_proc
chmod 700 ~/.config/turtlebot3_query_proc

# Create file and paste API key as plain text
$EDITOR ~/.config/turtlebot3_query_proc/api_key

chmod 600 ~/.config/turtlebot3_query_proc/api_key
```

**Start the node (separate terminal):**

```shell
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/turtlebot3_ws/install/setup.bash

ros2 run turtlebot3_query_proc question_answer_node

# With explicit parameters
ros2 run turtlebot3_query_proc question_answer_node --ros-args \
    -p model:=meta-llama-3.1-8b-instruct \
    -p api_key_file:=$HOME/.config/turtlebot3_query_proc/api_key
```

**Important topics:**
- `/vision/landmarks_json` – input from Vision Node (JSON, only text landmarks are processed)
- `/qa/answers` – JSON answer reports containing `landmark_id`, `question`, `answer`, `frame`, `x` and `y`
- `/qa/answer_markers` – question and answer as RViz text markers (`MarkerArray`, transient-local QoS)

**Useful commands:**

```shell
# Check incoming landmarks
ros2 topic echo /vision/landmarks_json

# Check generated answers
ros2 topic echo /qa/answers

# Check answer markers
ros2 topic echo /qa/answer_markers

# RViz: add MarkerArray /qa/answer_markers
```

**Alternative: Test with saved landmarks (without a running Vision Node):**

```shell
ros2 run turtlebot3_query_proc question_answer_node --ros-args \
    -p landmarks_file:=$HOME/.ros/lab_landmarks.yaml
```

The YAML file must contain `frame` and `landmarks`. Each landmark entry must have at least `id`, `kind: text`, `label`, `x` and `y`.

**Important notes:**
- The default model is `meta-llama-3.1-8b-instruct` -> check and maybe switch out
- The default API-key file is `~/.config/turtlebot3_query_proc/api_key`
