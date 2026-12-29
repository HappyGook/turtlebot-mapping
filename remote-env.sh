#!/usr/bin/env bash
# remote_env.sh - environment for the remote Ubuntu PC/VM
# Usage (must be sourced, not executed):
#   source ~/remote-env.sh <ROBOT_IP> [TEAMMATE_IP] [NETWORK_INTERFACE]
# Examples:
#   source ~/remote-env.sh 192.168.1.42
#   source ~/remote-env.sh 192.168.1.42 enp0s1
#   source ~/remote-env.sh 192.168.1.42 192.168.1.50 enp0s1

ROBOT_IP="$1"
TEAMMATE_IP=""
IFACE="enp0s1"
# Optional arguments: an IPv4 address is the teammate, anything else the interface
for arg in "${@:2}"; do
    if [[ "$arg" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
        TEAMMATE_IP="$arg"
    elif [ -n "$arg" ]; then
        IFACE="$arg"
    fi
done

if [ -z "$ROBOT_IP" ]; then
    echo "Usage: source remote-env.sh <ROBOT_IP> [TEAMMATE_IP] [NETWORK_INTERFACE]"
    return 1 2>/dev/null || exit 1
fi

if ! [[ "$ROBOT_IP" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
    echo "[remote_env] ERROR: '$ROBOT_IP' is not a valid IPv4 address"
    return 1 2>/dev/null || exit 1
fi

if ! ip link show "$IFACE" >/dev/null 2>&1; then
    echo "[remote_env] ERROR: interface '$IFACE' not found. Available:"
    ip -o link show | awk -F': ' '{print "  " $2}'
    return 1 2>/dev/null || exit 1
fi

# --- ROS 2 base installation ---
source /opt/ros/humble/setup.bash
[ -f "$HOME/turtlebot3_ws/install/setup.bash" ] && source "$HOME/turtlebot3_ws/install/setup.bash"

# --- ROS / TurtleBot3 configuration (must match the robot) ---
export ROS_DOMAIN_ID=54
export TURTLEBOT3_MODEL=burger
export LDS_MODEL=LDS-03
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# --- CycloneDDS: unicast discovery, multicast off ---
CYCLONE_FILE="$HOME/cyclonedds.xml"
SELF_IP=$(ip -4 -o addr show "$IFACE" | awk '{print $4}' | cut -d/ -f1 | head -n1)
TEAMMATE_PEER=""
[ -n "$TEAMMATE_IP" ] && TEAMMATE_PEER="          <Peer address=\"${TEAMMATE_IP}\"/>"
cat > "$CYCLONE_FILE" <<EOF
<CycloneDDS>
  <Domain>
    <General>
      <Interfaces>
        <NetworkInterface name="${IFACE}"/>
      </Interfaces>
      <AllowMulticast>false</AllowMulticast>
    </General>
    <Discovery>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>50</MaxAutoParticipantIndex>
        <Peers>
          <Peer address="localhost"/>
          <Peer address="${SELF_IP}"/>
          <Peer address="${ROBOT_IP}"/>
${TEAMMATE_PEER}
      </Peers>
    </Discovery>
      <Tracing>
        <Verbosity>config</Verbosity>
        <OutputFile>/tmp/cdds.log</OutputFile>
      </Tracing>
  </Domain>
</CycloneDDS>
EOF
export CYCLONEDDS_URI="file://${CYCLONE_FILE}"

# --- Restart the ROS 2 daemon so it picks up the new settings ---
ros2 daemon stop >/dev/null 2>&1

echo "[remote_env] robot=$ROBOT_IP teammate=${TEAMMATE_IP:-none} iface=$IFACE domain=$ROS_DOMAIN_ID"
echo "[remote_env] config written to $CYCLONE_FILE"
echo "[remote_env] test with: ros2 topic list"