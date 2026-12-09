"""Placeholder detections in base_link, in meters; no ROS dependency."""

import argparse
from dataclasses import dataclass
import math

TABLE_Z = -0.0627
GRIPPER_LENGTH = 0.1567
CLEARANCE = 0.10


@dataclass(frozen=True)
class Item:
    """An upright box with source and destination tabletop XY coordinates."""

    name: str
    size: tuple[float, float, float]
    source: tuple[float, float]
    destination: tuple[float, float]

    def __post_init__(self):
        """Reject bad sizes or positions before the arm is ever sent there."""
        values = (*self.size, *self.source, *self.destination)
        # Every number must be a real, finite value.
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Object dimensions and coordinates must be finite')
        # Objects need a name and a positive size.
        if not self.name or any(v <= 0 for v in self.size):
            raise ValueError('Objects need a name and positive dimensions')
        # The Gen3 Lite gripper can only hold small objects.
        if max(self.size[:2]) > 0.07 or self.size[2] > 0.12:
            raise ValueError('Placeholder exceeds the initial grasp envelope')
        # Loop: both the pick and the place spot must be inside the reachable area.
        for x, y in (self.source, self.destination):
            if not (0.25 <= x <= 0.45 and abs(y) <= 0.25):
                raise ValueError('Position is outside the demo workspace')

    def center(self, placed=False):
        """3D centre of the object at its source (or destination if placed)."""
        x, y = self.destination if placed else self.source
        return (x, y, TABLE_Z + self.size[2] / 2)

    @property
    def grasp_z(self):
        """Gripper height that puts the finger pads at the object's middle."""
        return self.center()[2] + GRIPPER_LENGTH


MIXER = 'drink_mixer'

ITEMS = (
    Item('drink_bottle', (0.04, 0.04, 0.10), (0.35, -0.20), (0.35, -0.08)),
    Item('drink_bottle_2', (0.04, 0.04, 0.10), (0.43, -0.16), (0.43, 0.16)),
    Item('drink_cup', (0.04, 0.04, 0.10), (0.35, 0.12), (0.35, 0.20)),
    # The mixing cup the others pour into. It stays put (destination = source).
    Item('drink_mixer', (0.06, 0.06, 0.07), (0.37, 0.00), (0.37, 0.00)),
)


# The stirring spoon (shape in drink_shapes.spoon_parts), standing upright at a
# fixed spot and grabbed from above. Not one of ITEMS, so the camera, random
# layouts and transfers ignore it.
SPOON = Item('drink_spoon', (0.04, 0.04, 0.12), (0.42, 0.17), (0.42, 0.17))
PROPS = (*ITEMS, SPOON)

def transfer_height(items=ITEMS):
    """Keep a held object's bottom above the tallest obstacle during travel."""
    tallest = max(item.size[2] for item in items)
    return TABLE_Z + tallest + CLEARANCE + GRIPPER_LENGTH + tallest / 2


def perform_transfer(robot, item):
    """Stop at the first failed step, retaining an attached load on failure."""
    z = item.grasp_z
    high = transfer_height()
    sx, sy = item.source
    dx, dy = item.destination
    steps = (
        ('open', lambda: robot.open()),
        ('approach', lambda: robot.move(sx, sy, high)),
        ('allow finger contact', lambda: robot.contact(item, True)),
        ('descend', lambda: robot.move(sx, sy, z, straight=True)),
        ('close', lambda: robot.close()),
        ('attach', lambda: robot.attach(item)),
        ('lift', lambda: robot.move(sx, sy, high, straight=True)),
        ('transfer', lambda: robot.move(dx, dy, high, straight=True)),
        ('lower', lambda: robot.move(dx, dy, z, straight=True)),
        ('release', lambda: robot.open()),
        ('detach', lambda: robot.detach(item)),
        ('retreat', lambda: robot.move(dx, dy, high, straight=True)),
        ('restore collisions', lambda: robot.contact(item, False)),
    )
    # Loop: run each named step in order and log it.
    for label, action in steps:
        robot.report(f'{item.name}: {label}')
        # Stop at the first failure so the arm never continues from a bad state.
        if not action():
            raise RuntimeError(f'{item.name}: {label} failed; sequence stopped')


def parse_xy(text):
    """Parse "X,Y" meters for command-line options."""
    try:
        x, y = (float(v) for v in text.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected X,Y in meters, e.g. 0.35,0.15') from error
    return (x, y)
