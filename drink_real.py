"""Run the bartender on the REAL Gen3 Lite with the overhead USB webcam.

Start the arm first with the course's `kinova-moveit` (container started with
--device /dev/video0). Calibrate the webcam once with webcam_table.py. At WORK
the webcam finds the red, blue and yellow drinks, the green mixing cup and the
gray spoon (searched within 8 cm of its spot, 42 cm forward, 17 cm left; if it
is not seen, the spot itself is used). --no-camera uses the fixed
drink_layout.py spots instead.

Run with python3 -m (no rebuild of entry points needed):
  python3 -m initial.scripts.drink_real --z-offset 0.10 --drink orange   # dry run in the air
  python3 -m initial.scripts.drink_real --drink orange                   # real heights
  python3 -m initial.scripts.drink_real                                  # type to the bartender

Safety: every planned motion is capped at --max-speed (default 10 % of the
arm's maximum). --z-offset raises every Cartesian target by that many meters
and skips the "did the fingers close on something" check, so the whole routine
runs above the table with nothing in the gripper. Keep a hand on the E-stop:
Ctrl+C stops the program but the current motion may finish.
"""

import argparse
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.utilities import remove_ros_args

from initial.scripts.drink_bartender import make_drink, orders, stir_config_path
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject

from initial.scripts.arm import WORK
from initial.scripts.drink_layout import ITEMS, SPOON, transfer_height
from initial.scripts.drink_pick_place import DrinkDemo
from initial.scripts import webcam_table


# The Gen3 Lite's own Home pose (read from /joint_states at the lab): the arm is
# folded up, out of the side camera's view of the drinks.
HOME = [0.0, -0.28, 1.31, 0.0, -1.05, 0.0]


class RealDrinkDemo(DrinkDemo):
    """DrinkDemo with fixed positions, a speed cap and an optional height offset."""

    def __init__(self, max_speed, z_offset, grip_check, camera_args=None, fixed=()):
        """Set up the camera (optional) and wrap MoveIt's planner with the safety caps."""
        super().__init__()
        self.fixed = set(fixed)
        self.camera = None
        self.scanned = None
        # Only open the camera and calibration when the camera is used.
        if camera_args is not None:
            self.table = webcam_table.TableMap.load(camera_args.calibration,
                                                    *webcam_table.camera_override(camera_args))
            self.colors = webcam_table.load_config(camera_args.colors)
            self.camera = webcam_table.open_camera(camera_args.camera)
        self.z_offset = z_offset
        self.grip_check = grip_check and z_offset <= 0.0
        self.props = None  # no Gazebo
        plan = self.moveit2.plan

        def capped_plan(*args, **kwargs):
            """MoveIt plan() with the speed cap and the dry-run height offset applied."""
            self.moveit2.max_velocity = min(self.moveit2.max_velocity or max_speed, max_speed)
            self.moveit2.max_acceleration = min(self.moveit2.max_acceleration or max_speed,
                                                max_speed)
            # Dry run: raise position targets by z_offset.
            if z_offset and kwargs.get('position') is not None:
                x, y, z = kwargs['position']
                kwargs['position'] = (x, y, z + z_offset)
            # Dry run: raise full pose targets by z_offset too.
            if z_offset and kwargs.get('pose') is not None:
                kwargs['pose'].position.z += z_offset
            return plan(*args, **kwargs)

        self.moveit2.plan = capped_plan

    def detected_positions(self, timeout=0.0):
        """Positions from the startup scan.

        At WORK the arm hides some drinks from the side camera, so the scene is
        scanned once at startup (arm out of the way) and reused; every drink is
        put back where it was picked up, so the positions stay valid.
        """
        # No camera: keep the taped positions from drink_layout.py.
        if self.camera is None:
            return {}  # keep the taped layout positions from drink_layout.py
        # Scan only once; later calls reuse the first scan.
        if self.scanned is None:
            self.scanned = self.scan()
        return dict(self.scanned)

    def scan(self):
        """Locate every drink with the camera; fall back to taped spots when allowed."""
        wanted = {item.name for item in ITEMS}
        # Loop: retry up to 8 times until every non-fixed drink is seen.
        for _ in range(8):
            found = webcam_table.median_positions(self.camera, self.colors, self.table)
            # Stop early once all wanted drinks are found.
            if wanted - self.fixed <= found.keys():
                break
            time.sleep(0.5)
        for name in self.fixed:  # placed by hand on the taped spot
            found[name] = next(item.source for item in (*ITEMS, SPOON) if item.name == name)
            self.report(f'{name}: using its taped spot (--fixed)')
        missing = sorted(wanted - found.keys())
        # More than one drink unseen: something is wrong, so stop safely.
        if len(missing) > 1:
            raise RuntimeError(f'Webcam cannot see {missing}. Move the arm out of the '
                               'camera view (Home) and check with: '
                               'python3 -m initial.scripts.webcam_table check --camera N')
        for name in missing:  # one unseen drink: trust its usual spot
            found[name] = next(item.source for item in ITEMS if item.name == name)
            self.report(f'WARNING: webcam cannot see {name}; using its usual spot '
                        f'{found[name][0] * 100:.0f} cm forward, {found[name][1] * 100:+.0f} cm left')
        # Loop: log each position and warn if it is far from its taped spot.
        for item in ITEMS:
            x, y = found[item.name]
            ex, ey = item.source
            self.report(f'webcam: {item.name} at x={x * 100:.1f} y={y * 100:.1f} cm '
                        f'(taped spot {ex * 100:.0f}, {ey * 100:.0f})')
            # More than 8 cm off usually means a wrong detection.
            if abs(x - ex) > 0.08 or abs(y - ey) > 0.08:
                self.report(f'WARNING: {item.name} is over 8 cm from its usual spot')
        positions = {name: found[name] for name in wanted}
        # The spoon is optional: use the camera position only if it was seen.
        if SPOON.name in found:
            x, y = positions[SPOON.name] = found[SPOON.name]
            self.report(f'webcam: spoon at x={x * 100:.1f} y={y * 100:.1f} cm')
        else:
            self.report('WARNING: webcam did not see the spoon; using its taped spot')
        return positions

    def get_clear(self):
        """From wherever the last run stopped: open, lift straight up, go to HOME.

        HOME (the arm's own Home pose) keeps the arm out of the camera's view.
        The drinks are taken out of MoveIt's scene first, because a gripper
        left around a drink would count as a collision and block all planning.
        """
        current = self.scene()
        # Drop anything still attached to the gripper from a stopped run.
        if current.robot_state.attached_collision_objects:
            drops = []
            # Loop: build one REMOVE request per attached object.
            for old in current.robot_state.attached_collision_objects:
                drop = AttachedCollisionObject()
                drop.link_name = old.link_name
                drop.object.id = old.object.id
                drop.object.operation = CollisionObject.REMOVE
                drops.append(drop)
            self.apply(attached=drops)
        removes = []
        # Loop: remove every drink from MoveIt's world.
        for item in (*ITEMS, SPOON):
            gone = CollisionObject()
            gone.header.frame_id = 'base_link'
            gone.id = item.name
            gone.operation = CollisionObject.REMOVE
            removes.append(gone)
        self.apply(objects=removes)
        self.open(0.0)
        pose = self.moveit2.compute_fk()
        # If the gripper is low (near the drinks), lift straight up first.
        if pose is not None and pose.pose.position.z < 0.20:
            p, q = pose.pose.position, pose.pose.orientation
            self.report('Lifting straight up out of the way first')
            self.move_pose((p.x, p.y, p.z + 0.12), (q.x, q.y, q.z, q.w), straight=True)
        # Home is required before scanning; give up if it cannot be reached.
        if not self.move_to_joints(HOME, attempts=3):
            raise RuntimeError('Could not move to Home; move the arm to Home in the web app')

    def arrange(self):
        """Top-grab every drink from where the camera saw it and set it on its spot.

        Closing the fingers centres the drink between them, so after this every
        drink stands exactly on its drink_layout.py spot, whatever the camera
        error was. Pours then use those exact spots.
        """
        seen = self.detected_positions()
        spots = {item.name: item.source for item in ITEMS}
        current = {name: seen[name] for name in spots}
        self.use_positions(current, spots)
        self.setup_scene()
        todo = [item.name for item in ITEMS if item.name not in self.fixed]
        # Loop: move drinks one at a time until all are on their spots.
        while todo:
            def free(name):
                """True if no other unmoved drink stands on this drink's target spot."""
                tx, ty = spots[name]
                return all(abs(current[o][0] - tx) > 0.06 or abs(current[o][1] - ty) > 0.06
                           for o in todo if o != name)
            ready = [name for name in todo if free(name)]
            # Every target spot is blocked: ask the user to tidy up.
            if not ready:
                raise RuntimeError('Drinks are standing on each other\'s spots; move them '
                                   'roughly to their spots and run again')
            name = ready[0]
            self.transfer(self.items[name])
            current[name] = spots[name]
            todo.remove(name)
            # Put it back in the collision scene at its new spot.
            self.use_positions({name: spots[name]}, {})
            self.setup_scene()
        # Finish arranging at WORK.
        if not self.move_to_joints(WORK, attempts=2):
            raise RuntimeError('Could not reach WORK after arranging')
        self.scanned = {**spots, **{k: v for k, v in seen.items() if k not in spots}}
        self.report('All drinks are on their spots.')

    def transfer(self, item):
        """Top grab at item.source, set down at item.destination (drink_layout spots)."""
        z = item.grasp_z
        high = transfer_height()
        sx, sy = item.source
        dx, dy = item.destination
        # Bottles: open part way so the fingers do not hit the neighbours;
        # the 60 mm mixing cup needs the full opening.
        opening = 0.0 if item.size[0] > 0.05 else 0.25
        steps = (
            ('open', lambda: self.open(opening)),
            ('above it', lambda: self.move(sx, sy, high)),
            ('allow finger contact', lambda: self.contact(item, True)),
            ('lower', lambda: self.move(sx, sy, z, straight=True)),
            ('close', lambda: self.close()),
            ('attach', lambda: self.attach(item)),
            ('lift', lambda: self.move(sx, sy, high, straight=True)),
            ('carry to its spot', lambda: self.move(dx, dy, high, straight=True)),
            ('set down', lambda: self.move(dx, dy, z + 0.003, straight=True)),
            ('release', lambda: self.open(opening)),
            ('detach', lambda: self.detach(item)),
            ('lift away', lambda: self.move(dx, dy, high, straight=True)),
            ('restore collisions', lambda: self.contact(item, False)),
        )
        # Loop: run each named step in order and log it.
        for label, action in steps:
            self.report(f'arrange {item.name}: {label}')
            # Stop at the first failure so the arm never continues from a bad state.
            if not action():
                raise RuntimeError(f'arrange {item.name}: {label} failed; sequence stopped')

    def destroy_node(self):
        """Release the camera before shutting the node down."""
        # The camera is only open when it was used.
        if self.camera is not None:
            self.camera.release()
        super().destroy_node()

    def open(self, position=0.0):
        """Open in small steps, so a drink that sticks to a finger pad is let go gently."""
        now = self.finger_position()
        # Large openings are split into small steps; small ones go in one move.
        if now is not None and now - position > 0.1:
            steps = max(2, int((now - position) / 0.06))
            # Loop: open a little, pause, repeat.
            for k in range(1, steps):
                self.gripper.move_to_position(now - (now - position) * k / steps)
                time.sleep(0.35)
        return super().open(position)

    def close(self):
        """Close the gripper; fail if the fingers closed on nothing."""
        measured = self.close_gripper()
        self.report(f'finger position after closing: {measured}')
        # Dry runs (nothing in the gripper) skip the grip check.
        if not self.grip_check:
            return True
        return measured is not None and 0.2 < measured < 0.75


def main():
    """Parse the safety options, then clear, scan, arrange and make drinks."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--drink', help='Make this menu drink without the conversation')
    parser.add_argument('--say', action='append', help='Say this to the bartender (repeatable)')
    parser.add_argument('--listen', action='store_true', help='Take orders from /drink_order')
    parser.add_argument('--max-speed', type=float, default=0.10,
                        help='Velocity/acceleration scaling cap, 0-1 (default 0.10)')
    parser.add_argument('--z-offset', type=float, default=0.0,
                        help='Raise every target by this many meters (dry run), e.g. 0.10')
    parser.add_argument('--no-grip-check', action='store_true',
                        help='Do not stop when the fingers close fully')
    parser.add_argument('--stir-config', default=None)
    parser.add_argument('--no-camera', action='store_true',
                        help='Use the fixed taped spots instead of the webcam')
    parser.add_argument('--fixed', action='append', default=[],
                        choices=['red', 'blue', 'yellow', 'green', 'spoon'],
                        help='This one stands exactly on its taped spot; ignore the camera '
                             'for it (repeatable), e.g. --fixed yellow')
    parser.add_argument('--no-arrange', action='store_true',
                        help='Skip moving the drinks onto their exact spots first')
    webcam_table.add_camera_args(parser)
    args = parser.parse_args(remove_ros_args()[1:])
    # Never allow more than 30 % speed on the real arm.
    if not 0.0 < args.max_speed <= 0.3:
        parser.error('--max-speed must be between 0 and 0.3 on the real arm')

    rclpy.init()
    names = {'red': 'drink_bottle', 'blue': 'drink_bottle_2', 'yellow': 'drink_cup',
             'green': 'drink_mixer', 'spoon': SPOON.name}
    node = RealDrinkDemo(args.max_speed, args.z_offset, not args.no_grip_check,
                         None if args.no_camera else args, [names[f] for f in args.fixed])
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        # MoveIt must be up before any motion.
        if not node.wait_until_ready():
            raise RuntimeError('MoveIt is not ready. Is kinova-moveit running?')
        mode = f'DRY RUN {args.z_offset * 100:.0f} cm above the table' if args.z_offset \
            else 'REAL heights'
        source = 'taped spots' if args.no_camera else 'webcam'
        node.report(f'Real arm, {mode}, speed cap {args.max_speed:.2f}, positions from {source}')
        node.report('Moving to Home (out of the camera view)...')
        node.get_clear()
        # With the camera: scan the table, then put every drink on its exact spot.
        if not args.no_camera:
            node.report('Scanning the table...')
            node.detected_positions()
            # The arrange step can be skipped with --no-arrange.
            if not args.no_arrange:
                node.report('Setting every drink on its exact spot (top grab)...')
                node.arrange()
        config = args.stir_config or stir_config_path()
        # Loop: make every order in turn.
        for order in orders(args, node):
            make_drink(node, order, config)
            time.sleep(0.5)
    except (RuntimeError, KeyboardInterrupt) as error:
        node.get_logger().error(str(error))
        raise SystemExit(1) from error
    finally:
        executor.shutdown(timeout_sec=2.0)
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
