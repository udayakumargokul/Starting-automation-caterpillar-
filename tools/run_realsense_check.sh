#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ROS_SETUP=""
for candidate in "/opt/ros/${ROS_DISTRO:-lyrical}/setup.bash" /opt/ros/*/setup.bash; do
  if [[ -f "${candidate}" ]]; then
    ROS_SETUP="${candidate}"
    break
  fi
done

if [[ -z "${ROS_SETUP}" ]]; then
  echo "ERROR: No ROS 2 setup.bash found under /opt/ros/." >&2
  exit 1
fi

if [[ ! -f "${WS_DIR}/install/setup.bash" ]]; then
  echo "ERROR: ${WS_DIR}/install/setup.bash not found. Run 'colcon build --symlink-install' in ${WS_DIR} first." >&2
  exit 1
fi

set +u
# shellcheck source=/dev/null
source "${ROS_SETUP}"
# shellcheck source=/dev/null
source "${WS_DIR}/install/setup.bash"
set -u

exec python3 "${SCRIPT_DIR}/realsense_aruco_check.py" "$@"
