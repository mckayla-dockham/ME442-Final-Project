"""Pick-and-place demo: MoveIt plans the motion, Gazebo shows the object move.

By default the arm goes to where the colour detector sees each object
(/drink_detections). Use --layout for the fixed positions in drink_layout.py.
When the Gazebo props exist, a held object is carried kinematically by
gz_carry (see that module); MoveIt gets the matching attached collision object.
"""

import argparse
import copy
import dataclasses
import math
import statistics
import shutil
import threading
import time

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry, AttachedCollisionObject, CollisionObject,
    ObjectColor, PlanningScene, PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.executors import MultiThreadedExecutor
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from rclpy.utilities import remove_ros_args
from shape_msgs.msg import SolidPrimitive

from initial.scripts.arm import ArmNode, TOP_DOWN, TOUCH_LINKS, WORK
from initial.scripts.camera_geometry import POSITION as CAMERA_POSITION
from initial.scripts.drink_layout import ITEMS, parse_xy, perform_transfer
from initial.scripts.table import GAZEBO_WORLD, ROBOT_BASE_HEIGHT, table_boxes
from initial.scripts.gazebo_table import spawn_table
from initial.scripts.gazebo_drinks import existing_props, spawn_drinks
from initial.scripts.drink_shapes import COLORS, parts
from initial.scripts.gz_carry import GazeboProps
from initial.scripts.drink_layout import MIXER, PROPS, SPOON
from initial.scripts.pour import perform_pour

DETECTION_FRAMES = 5


# Measured in the sim: a closed bottle's detected point sits about 1.3 cm from
# its axis toward the camera (the visible side). The open cup is seen from
# inside, so its detection is already centered.
SURFACE_OFFSET = {'drink_bottle': 0.013, 'drink_bottle_2': 0.013, 'drink_cup': 0.013, 'drink_mixer': 0.0}


def surface_to_center(name, xy):
    """Shift a detected surface point back to the object's axis (away from the camera)."""
    dx, dy = xy[0] - CAMERA_POSITION[0], xy[1] - CAMERA_POSITION[1]
    length = math.hypot(dx, dy) or 1.0
    offset = SURFACE_OFFSET.get(name, 0.0)
    return (xy[0] + offset * dx / length, xy[1] + offset * dy / length)




def box(name, size, position):
    """Build a collision box in the robot base frame."""
    obj = CollisionObject()
    obj.header.frame_id = 'base_link'
    obj.id = name
    obj.operation = CollisionObject.ADD
    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = list(size)
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = position
    pose.orientation.w = 1.0
    obj.primitives = [primitive]
    obj.primitive_poses = [pose]
    return obj


def drink_object(item, placed=False):
    """Use the exact same component geometry as the Gazebo props."""
    obj = CollisionObject()
    obj.header.frame_id = 'base_link'
    obj.id = item.name
    obj.operation = CollisionObject.ADD
    center = item.center(placed)
    for kind, dimensions, xyz, yaw in parts(item):
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX if kind == 'box' else SolidPrimitive.CYLINDER
        primitive.dimensions = list(dimensions)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (
            center[i] + xyz[i] for i in range(3)
        )
        pose.orientation.z = math.sin(yaw / 2)
        pose.orientation.w = math.cos(yaw / 2)
        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
    return obj


class DrinkDemo(ArmNode):
    """Execute staged transfers with acknowledged planning-scene updates."""

    def __init__(self):
        super().__init__('drink_pick_place')
        self.apply_client = self.create_client(ApplyPlanningScene, 'apply_planning_scene')
        self.scene_client = self.create_client(GetPlanningScene, 'get_planning_scene')
        self.original_acm = None
        self.items = {item.name: item for item in PROPS}
        self.props = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.detections = []
        self.create_subscription(Detection3DArray, '/drink_detections',
                                 self.detections.append, 10)

    def gripper_pose(self):
        """((x, y, z), (qx, qy, qz, qw)) of end_effector_link in base_link, or None."""
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'end_effector_link', Time(),
                                                Duration(seconds=0.2)).transform
        except TransformException:
            return None
        p, q = t.translation, t.rotation
        return (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)

    def detected_positions(self, timeout=20.0):
        """Median object centers (xy) over the next few detection messages."""
        self.detections.clear()
        deadline = time.monotonic() + timeout
        while len(self.detections) < DETECTION_FRAMES and time.monotonic() < deadline:
            time.sleep(0.1)
        if not self.detections:
            raise RuntimeError('No /drink_detections received. Is drink_detector running? '
                               '(or use --layout for the fixed positions)')
        samples = {}
        for array in list(self.detections):
            for d in array.detections:
                p = d.bbox.center.position
                samples.setdefault(d.id, []).append((p.x, p.y))
        found = {}
        for name, points in samples.items():
            if name in self.items:
                xy = (statistics.median(p[0] for p in points),
                      statistics.median(p[1] for p in points))
                found[name] = surface_to_center(name, xy)
        return found

    def use_positions(self, sources, destinations):
        for name, xy in sources.items():
            item = self.items[name]
            dest = destinations.get(name, item.destination)
            try:
                self.items[name] = dataclasses.replace(item, source=xy, destination=dest)
            except ValueError as error:
                raise RuntimeError(f'{name} at ({xy[0]:.3f}, {xy[1]:.3f}) -> '
                                   f'({dest[0]:.3f}, {dest[1]:.3f}): {error}') from error
        for name, dest in destinations.items():
            if name not in sources:
                self.items[name] = dataclasses.replace(self.items[name], destination=dest)

    def report(self, message):
        self.get_logger().info(message)

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f'Missing service: {client.srv_name}')
        future = client.call_async(request)
        deadline = time.monotonic() + 10.0
        while not future.done() and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.02)
        if not future.done():
            future.cancel()
            raise RuntimeError('Planning scene service timed out')
        return future.result()

    def scene(self):
        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        )
        return self.call(self.scene_client, request).scene

    def apply(self, objects=(), attached=(), acm=None, colors=()):
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects = list(objects)
        scene.object_colors = list(colors)
        scene.robot_state.attached_collision_objects = list(attached)
        if acm is not None:
            scene.allowed_collision_matrix = acm
        request = ApplyPlanningScene.Request()
        request.scene = scene
        if not self.call(self.apply_client, request).success:
            raise RuntimeError('MoveIt rejected the scene update')
        return True

    def setup_scene(self):
        current = self.scene()
        if current.robot_state.attached_collision_objects:
            # Left over from an interrupted run: drop it so this run starts clean.
            leftovers = []
            for old in current.robot_state.attached_collision_objects:
                drop = AttachedCollisionObject()
                drop.link_name = old.link_name
                drop.object.id = old.object.id
                drop.object.operation = CollisionObject.REMOVE
                leftovers.append(drop)
            self.apply(attached=leftovers)
            self.report('Cleared leftover attached objects from an earlier run.')
        self.original_acm = copy.deepcopy(current.allowed_collision_matrix)
        objects = [drink_object(item) for item in self.items.values()]
        objects.extend(box(name, size, (0.0, 0.0, z))
                       for name, (size, z) in table_boxes().items())
        colors = []
        for item in self.items.values():
            color = ObjectColor()
            color.id = item.name
            color.color.r, color.color.g, color.color.b, color.color.a = COLORS[item.name]
            colors.append(color)
        self.apply(objects=objects, colors=colors)
        for item in self.items.values():
            x, y = item.source
            self.report(f'{item.name} at ({x:.3f}, {y:.3f})')
        self.report('RViz scene ready: red bottle, blue bottle, yellow cup, green mixing cup, grey spoon.')

    def contact(self, item, enabled):
        if not enabled:
            return self.apply(acm=self.original_acm)
        acm = copy.deepcopy(self.original_acm)
        for name in [item.name, *TOUCH_LINKS]:
            if name not in acm.entry_names:
                for row in acm.entry_values:
                    row.enabled.append(False)
                acm.entry_names.append(name)
                row = AllowedCollisionEntry()
                row.enabled = [False] * len(acm.entry_names)
                acm.entry_values.append(row)
        i = acm.entry_names.index(item.name)
        for link in TOUCH_LINKS:
            j = acm.entry_names.index(link)
            acm.entry_values[i].enabled[j] = True
            acm.entry_values[j].enabled[i] = True
        return self.apply(acm=acm)

    def attach(self, item):
        attached = AttachedCollisionObject()
        attached.link_name = 'end_effector_link'
        attached.touch_links = list(TOUCH_LINKS)
        attached.object = drink_object(item)
        # MoveIt moves the same-named world object onto the gripper itself; an
        # explicit REMOVE in the same update makes it reject the whole diff.
        ok = self.apply(attached=[attached])
        if ok and self.props is not None:
            gripper = self.gripper_pose()
            if gripper is None:
                raise RuntimeError('No base_link -> end_effector_link transform')
            self.props.hold(item, gripper, item.center(), self.gripper_pose)
        return ok

    def detach(self, item):
        attached = AttachedCollisionObject()
        attached.link_name = 'end_effector_link'
        attached.object.id = item.name
        attached.object.operation = CollisionObject.REMOVE
        if self.props is not None:
            self.props.release(item, item.center(placed=True))
        return self.apply(objects=[drink_object(item, placed=True)],
                          attached=[attached])

    def open(self, position=0.0):
        measured = self.open_gripper(position)
        # The simulated fingers rest slightly past 0 (about -0.1) when fully open.
        return measured is not None and measured < position + 0.05

    def close(self):
        # Fingers stop early on the object (or close fully on a virtual one).
        measured = self.close_gripper()
        self.report(f'finger position after closing: {measured}')
        # Fully closed (0.8) means the fingers missed and are holding nothing.
        return measured is not None and 0.2 < measured < 0.75

    def wait(self, seconds):
        time.sleep(seconds)
        return True

    def move_pose(self, position, quat, straight=False):
        """Move end_effector_link to a full pose (used by the side grasp and pour)."""
        self.moveit2.max_velocity = 0.10
        self.moveit2.max_acceleration = 0.10
        trajectory = self.moveit2.plan(
            position=position, quat_xyzw=quat, cartesian=straight,
            max_step=0.005, cartesian_fraction_threshold=1.0,
        )
        if trajectory is None:
            return False
        self.moveit2.execute(trajectory)
        return bool(self.moveit2.wait_until_executed())

    def move(self, x, y, z, straight=False):
        self.moveit2.max_velocity = 0.10
        self.moveit2.max_acceleration = 0.10
        trajectory = self.moveit2.plan(
            position=(x, y, z), quat_xyzw=TOP_DOWN, cartesian=straight,
            max_step=0.005, cartesian_fraction_threshold=1.0,
        )
        if trajectory is None:
            return False
        self.moveit2.execute(trajectory)
        return bool(self.moveit2.wait_until_executed())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-only', action='store_true', help='Add objects without moving')
    parser.add_argument('--gazebo-table', action='store_true',
                        help='Also spawn the midterm table and mount in Gazebo')
    parser.add_argument('--gazebo-objects', action='store_true',
                        help='Spawn static bottles, cup and table; requires --scene-only')
    parser.add_argument('--gazebo-world', default=GAZEBO_WORLD)
    parser.add_argument('--robot-base-height', type=float, default=ROBOT_BASE_HEIGHT,
                        help='Robot base_link height in Gazebo world coordinates (meters)')
    parser.add_argument('--object', choices=['bottle', 'bottle_2', 'cup', 'all'], default='cup')
    parser.add_argument('--layout', action='store_true',
                        help='Use the fixed source positions in drink_layout.py, not detections')
    parser.add_argument('--to', type=parse_xy, metavar='X,Y',
                        help='Destination for a single --object, base_link meters')
    parser.add_argument('--pour', action='store_true',
                        help='Grab from the side, pour into the yellow mixing cup, put it back')
    args = parser.parse_args(remove_ros_args()[1:])
    if args.to and args.pour:
        parser.error('--pour puts the drink back where it was; leave out --to')
    if args.to and args.object == 'all':
        parser.error('--to needs a single --object')
    rclpy.init()
    node = DrinkDemo()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        if not node.get_parameter('use_sim_time').value:
            raise RuntimeError('Demo requires --ros-args -p use_sim_time:=true')
        if not node.wait_until_ready():
            raise RuntimeError('MoveIt is not ready')
        if args.gazebo_table or args.gazebo_objects:
            node.report(spawn_table(args.gazebo_world, args.robot_base_height))
        if args.gazebo_objects:
            node.report(spawn_drinks(args.gazebo_world, args.robot_base_height))
        if shutil.which('gz') and existing_props(args.gazebo_world):
            node.props = GazeboProps(args.gazebo_world, args.robot_base_height)
        sources = {} if args.layout else node.detected_positions()
        missing = sorted(set(node.items) - set(sources) - {SPOON.name})
        if not args.layout and missing:
            node.get_logger().warn(f'Not detected, using layout positions: {missing}')
        destinations = {f'drink_{args.object}': args.to} if args.to else {}
        node.use_positions(sources, destinations)
        node.setup_scene()
        if not args.scene_only:
            node.moveit2.max_velocity = 0.10
            node.moveit2.max_acceleration = 0.10
            if not node.move_to_joints(WORK, attempts=1):
                raise RuntimeError('Could not reach WORK')
            selected = [item for item in node.items.values() if item.name not in (MIXER, SPOON.name)] \
                if args.object == 'all' else [node.items[f'drink_{args.object}']]
            for item in selected:
                if args.pour:
                    # It goes back where it was picked up.
                    item = dataclasses.replace(item, destination=item.source)
                    node.items[item.name] = item
                    perform_pour(node, item, node.items[MIXER])
                else:
                    perform_transfer(node, item)
            node.report('Pick and place complete.')
    except (RuntimeError, KeyboardInterrupt) as error:
        node.get_logger().error(str(error))
        # Do not automatically open or detach a possibly suspended load.
        raise SystemExit(1) from error
    finally:
        executor.shutdown(timeout_sec=2.0)
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
