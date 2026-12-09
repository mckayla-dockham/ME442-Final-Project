"""Side-grasp and pour geometry (no ROS): gripper poses in base_link.

A side grasp holds the gripper level, pointing from the robot base toward the
object, so the tool axis is horizontal. Turning the last wrist joint then rolls
the held drink about that horizontal axis, which tips it over like a pour.
Quaternions are (x, y, z, w).
"""

import math

from initial.scripts.drink_layout import TABLE_Z
from initial.scripts.drink_shapes import CUPS

POUR_ANGLE = math.radians(110)   # how far the drink is tipped
MOUTH_ABOVE_RIM = 0.03           # gap between the tipped drink's mouth and the mixer rim
BACK_OFF = 0.10                  # pre-grasp height above the grasp
# end_effector_link to the finger pads, for a level side grasp. Tuned in Gazebo:
# 0.157 (the fingertips) only caught some drinks at the tips, 0.098 jammed them in the palm.
SIDE_REACH = 0.13
CUP_REACH = 0.157  # the wider cups grip best at the fingertips (tested in Gazebo)
# Cups: open only part way (0.0 is about 111 mm wide), so the fingers do not
# sweep into the mixing cup next to the yellow cup. Bottles need the full opening.
CUP_OPEN = 0.35
LIFT = 0.12                      # lift after grasping, before travelling


def q_mul(a, b):
    """Hamilton product a*b of two (x, y, z, w) quaternions (apply b, then a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def q_inv(q):
    """Inverse of a unit quaternion (its conjugate)."""
    return (-q[0], -q[1], -q[2], q[3])


def q_axis(axis, angle):
    """Quaternion for a rotation of angle radians about a unit axis."""
    s = math.sin(angle / 2)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2))


def rotate(q, v):
    """Rotate the 3-vector v by the unit quaternion q (q v q^-1)."""
    x, y, z, w = q_mul(q_mul(q, (*v, 0.0)), q_inv(q))
    return (x, y, z)


def add(a, b):
    """Element-wise sum of two vectors."""
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    """Element-wise difference a - b of two vectors."""
    return tuple(x - y for x, y in zip(a, b))


def scale(a, k):
    """Vector a multiplied by the scalar k."""
    return tuple(x * k for x in a)


def side_quat(yaw, tilt=0.0):
    """Tool z level and pointing along yaw; tilt rolls it about its own axis."""
    level = q_mul(q_axis((0, 0, 1), yaw), q_axis((0, 1, 0), math.pi / 2))
    return q_mul(level, q_axis((0, 0, 1), tilt))


def heading(xy):
    """Yaw angle (rad) from the robot base toward a tabletop point."""
    return math.atan2(xy[1], xy[0])


def tool_axis(yaw):
    """Unit vector of a level gripper pointing along yaw."""
    return (math.cos(yaw), math.sin(yaw), 0.0)


def grasp_pose(item, xy=None):
    """Gripper pose that holds item's middle from the side."""
    x, y = item.source if xy is None else xy
    yaw = heading((x, y))
    center = (x, y, TABLE_Z + item.size[2] / 2)
    # Wide cups are held at the fingertips, bottles deeper in the fingers.
    position = sub(center, scale(tool_axis(yaw), CUP_REACH if item.name in CUPS else SIDE_REACH))
    return position, side_quat(yaw)


def pre_grasp(position, quat):
    """Straight above the grasp: the level, open gripper drops down around the drink.

    (Backing off along the tool axis instead puts the wrist too close to the
    robot base to reach for most table spots.)
    """
    return add(position, (0, 0, BACK_OFF)), quat


def mouth_in_tool(item, grip_position, grip_quat):
    """The drink's opening (top center) in the gripper frame, fixed while held."""
    x, y = item.source
    mouth = (x, y, TABLE_Z + item.size[2])
    return rotate(q_inv(grip_quat), sub(mouth, grip_position))


def pour_pose(mouth_tool, mixer, tilt, lift=0.0):
    """Gripper pose that puts the drink's mouth over the mixer at this tilt.

    The gripper points from the base toward the mixer; lift raises the mouth.
    """
    yaw = heading(mixer.source)
    quat = side_quat(yaw, tilt)
    target = (*mixer.source, TABLE_Z + mixer.size[2] + MOUTH_ABOVE_RIM + lift)
    return sub(target, rotate(quat, mouth_tool)), quat


def perform_pour(robot, item, mixer, hold_seconds=2.0):
    """Side-grasp item, pour it over the mixer, and put it back where it was.

    robot needs open(position), close, contact, attach, detach, report, wait and
    move_pose(position, quat, straight). Stops at the first failed step and
    keeps a held drink attached on failure.
    """
    grasp = grasp_pose(item)
    # Cups only open part way so the fingers do not sweep into the mixer.
    opening = CUP_OPEN if item.name in CUPS else 0.0
    approach = pre_grasp(*grasp)
    lifted = (add(grasp[0], (0, 0, LIFT)), grasp[1])
    mouth = mouth_in_tool(item, *grasp)
    upright = pour_pose(mouth, mixer, 0.0, lift=item.size[2] + MOUTH_ABOVE_RIM)
    tipped = {}

    def tip():
        """Tip the held drink over the mixer, trying both roll directions."""
        # Loop: try +110 deg first, then -110 deg if the first is unreachable.
        for angle in (POUR_ANGLE, -POUR_ANGLE):
            pose = pour_pose(mouth, mixer, angle)
            # Keep the first tilt the planner can reach in a straight line.
            if robot.move_pose(*pose, straight=True):
                tipped['pose'] = pose
                return True
        return False

    steps = (
        ('open', lambda: robot.open(opening)),
        ('allow finger contact', lambda: robot.contact(item, True)),
        ('line up beside it', lambda: robot.move_pose(*approach)),
        ('lower around it', lambda: robot.move_pose(*grasp, straight=True)),
        ('close', lambda: robot.close()),
        ('attach', lambda: robot.attach(item)),
        ('lift', lambda: robot.move_pose(*lifted, straight=True)),
        ('carry over the mixing cup', lambda: robot.move_pose(*upright)),
        ('tip to pour', tip),
        ("pour (hold)", lambda: robot.wait(hold_seconds)),
        ('turn upright', lambda: robot.move_pose(*upright, straight=True)),
        ('carry back', lambda: robot.move_pose(*lifted)),
        ('set down', lambda: robot.move_pose(*grasp, straight=True)),
        ('release', lambda: robot.open(opening)),
        ('detach', lambda: robot.detach(item)),
        ('lift away', lambda: robot.move_pose(*approach, straight=True)),
        ('restore collisions', lambda: robot.contact(item, False)),
    )
    # Loop: run each named step in order and log it.
    for label, action in steps:
        robot.report(f'{item.name}: {label}')
        # Stop at the first failure so the arm never continues from a bad state.
        if not action():
            raise RuntimeError(f'{item.name}: {label} failed; sequence stopped')
