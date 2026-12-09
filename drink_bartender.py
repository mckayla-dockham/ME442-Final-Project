"""Bartender: take an order, pour its ingredients into the mixing cup, stir, go to WORK.

The order comes from the bartender_bot LLM (bartender-llm/bartender.py, local,
no API keys). Each recipe ingredient is a colour, matched to one cup on the table:

    red    -> drink_bottle   (red bottle)
    yellow -> drink_cup      (yellow cup)
    blue   -> drink_bottle_2 (blue bottle)

For each ingredient the arm side-grabs that cup, pours it into the green mixing
cup and puts it back (pour.py). Then it stirs with the spoon (drink_shapes.spoon_parts)
using bartender_mixing's stir_plan, and finishes at WORK.

Examples (add --ros-args -p use_sim_time:=true in the sim):
  ros2 run initial drink_bartender                       # type to the bartender
  ros2 run initial drink_bartender --say "an orange please" --say yes
  ros2 run initial drink_bartender --drink purple        # skip the conversation
  ros2 run initial drink_bartender --listen              # orders from /drink_order
                                                         # (bartender-llm/order_node.py)
LLM backend: BARTENDER_BACKEND=keyword (default) | llamacpp | ollama.
"""

import argparse
import dataclasses
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from initial.scripts.arm import WORK
from initial.scripts.drink_layout import MIXER, SPOON, TABLE_Z
from initial.scripts.drink_pick_place import DrinkDemo
from initial.scripts.gazebo_drinks import existing_props
from initial.scripts.gz_carry import GazeboProps
from initial.scripts.pour import perform_pour
from initial.scripts.table import GAZEBO_WORLD, ROBOT_BASE_HEIGHT

INGREDIENT_CUPS = {'red': 'drink_bottle', 'yellow': 'drink_cup', 'blue': 'drink_bottle_2'}

# With colcon --symlink-install this file resolves into the source tree:
# <repo>/ros2_ws/src/initial/initial/scripts/drink_bartender.py
REPO = Path(__file__).resolve().parents[5]
LLM_DIR = Path(os.getenv('BARTENDER_LLM_DIR', REPO / 'bartender-llm'))


def stir_config_path():
    """Find stir_sim.yaml in the installed package, else in the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('initial')) / 'config' / 'stir_sim.yaml'
        # Prefer the installed copy when colcon has installed one.
        if path.exists():
            return path
    except Exception:  # noqa: BLE001 - fall back to the source tree
        pass
    return Path(__file__).resolve().parents[2] / 'config' / 'stir_sim.yaml'


def load_bartender():
    """Import the bartender-llm chat agent (local model, no API keys)."""
    sys.path.insert(0, str(LLM_DIR))
    try:
        from bartender import Bartender
    except ImportError as error:
        raise RuntimeError(f'Could not load bartender-llm from {LLM_DIR}: {error}') from error
    return Bartender()


def cups_for(order):
    """Order JSON from the bartender -> list of our item names, in recipe order."""
    names = []
    # Loop: translate every ingredient colour into the cup that holds it.
    for ingredient in order['ingredients']:
        colour = ingredient['name']
        # Refuse unknown colours instead of guessing a cup.
        if colour not in INGREDIENT_CUPS:
            raise RuntimeError(f'No cup for ingredient {colour!r}; known: {sorted(INGREDIENT_CUPS)}')
        names.append(INGREDIENT_CUPS[colour])
    return names


def stir(robot, mixer, spoon, config_path):
    """Run bartender_mixing's stir plan with our arm, scene and Gazebo carry."""
    from bartender_mixing.stir_plan import describe, load_config, plan_stir
    cfg = load_config(config_path)
    cup_xyz = (*mixer.source, TABLE_Z)
    spoon_xyz = (*spoon.source, TABLE_Z)
    steps = plan_stir(cfg, cup_xyz, spoon_xyz)
    robot.report('Stir plan:\n' + describe(steps))

    def run(step):
        """Execute one step dict from the stir plan on our arm."""
        kind = step['do']
        # Dispatch on the step type; each branch returns True on success.
        if kind == 'move':
            return robot.move(*step['xyz'], straight=step['cartesian'])
        if kind == 'work':
            return robot.move_to_joints(WORK, attempts=2)
        if kind == 'open':
            return robot.open()
        if kind == 'close':
            return robot.close()  # also fails if the fingers closed on nothing
        if kind == 'check_grasp':
            return True
        if kind == 'attach':
            return robot.attach(spoon)
        if kind == 'detach':
            return robot.detach(spoon)
        if kind == 'wait':
            return robot.wait(step['s'])
        raise RuntimeError(f'Unknown stir step {kind!r}')

    robot.contact(spoon, True)
    # Loop: run every stir step in order, logging why each one happens.
    for number, step in enumerate(steps, 1):
        robot.report(f'stir {number}/{len(steps)}: {step.get("why", step["do"])}')
        # Abort the stir at the first failed step.
        if not run(step):
            raise RuntimeError(f'Stir stopped at step {number} ({step.get("why", step["do"])})')
    robot.contact(spoon, False)


def make_drink(robot, order, config_path):
    """Pour every ingredient of the order into the mixer, stir, return to WORK."""
    robot.report(f'Making {order["drink"]}: '
                 + ', '.join(i['name'] for i in order['ingredients']))
    # Start from the WORK pose so every pour begins from the same place.
    if not robot.move_to_joints(WORK, attempts=2):
        raise RuntimeError('Could not reach WORK')
    sources = robot.detected_positions()
    robot.use_positions(sources, {})
    robot.setup_scene()
    mixer = robot.items[MIXER]
    # Loop: pour each ingredient cup, then put it back on its own spot.
    for name in cups_for(order):
        item = dataclasses.replace(robot.items[name], destination=robot.items[name].source)
        robot.items[name] = item
        perform_pour(robot, item, mixer)
    stir(robot, mixer, robot.items[SPOON.name], config_path)
    # Finish at WORK so the next order starts from a known pose.
    if not robot.move_to_joints(WORK, attempts=2):
        raise RuntimeError('Could not return to WORK')
    robot.report(f'{order["drink"]} is ready. Arm back at WORK.')


def orders(args, node):
    """Yield order dicts from --drink, --say, --listen or the terminal."""
    # --drink: skip the conversation and build the order directly.
    if args.drink:
        sys.path.insert(0, str(LLM_DIR))
        from bartender import build_order, load_menu
        yield build_order(args.drink, load_menu())
        return
    # --listen: take JSON orders published on /drink_order (voice node).
    if args.listen:
        incoming = queue.Queue()
        node.create_subscription(String, 'drink_order',
                                 lambda msg: incoming.put(json.loads(msg.data)), 10)
        node.report('Waiting for orders on /drink_order (Ctrl+C to stop)')
        # Loop: hand out orders as they arrive until ROS shuts down.
        while rclpy.ok():
            try:
                yield incoming.get(timeout=0.5)
            except queue.Empty:
                continue
        return
    bot = load_bartender()
    node.report(f'Bartender ready (backend: {bot.backend})')
    lines = iter(args.say) if args.say else None
    # Loop: chat with the bartender until it produces an order.
    while True:
        # Scripted lines from --say, otherwise read from the keyboard.
        if lines is not None:
            text = next(lines, None)
            if text is None:
                return
            print(f'You: {text}')
        else:
            try:
                text = input('You: ').strip()
            except EOFError:
                return
            # Typing quit or exit ends the session.
            if text.lower() in ('quit', 'exit'):
                return
        result = bot.respond(text)
        print(f'Bartender: {result["reply"]}', flush=True)
        # The bartender only returns an order once the customer confirms.
        if result['order']:
            yield result['order']
            if lines is not None:
                return


def main():
    """Parse options, start the ROS node, and make each order that comes in."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--drink', help='Make this menu drink without the conversation')
    parser.add_argument('--say', action='append', help='Say this to the bartender (repeatable)')
    parser.add_argument('--listen', action='store_true', help='Take orders from /drink_order')
    parser.add_argument('--stir-config', default=None, help='Stirring yaml (default stir_sim.yaml)')
    parser.add_argument('--gazebo-world', default=GAZEBO_WORLD)
    parser.add_argument('--robot-base-height', type=float, default=ROBOT_BASE_HEIGHT)
    args = parser.parse_args(remove_ros_args()[1:])
    config_path = Path(args.stir_config) if args.stir_config else stir_config_path()

    rclpy.init()
    node = DrinkDemo()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        if not node.get_parameter('use_sim_time').value:
            node.get_logger().warn('use_sim_time is false; in the sim add '
                                   '--ros-args -p use_sim_time:=true')
        if not node.wait_until_ready():
            raise RuntimeError('MoveIt is not ready')
        # In Gazebo, carry the prop models along with the gripper.
        if existing_props(args.gazebo_world):
            node.props = GazeboProps(args.gazebo_world, args.robot_base_height)
        # Loop: make every order in turn.
        for order in orders(args, node):
            make_drink(node, order, config_path)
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
