"""Find the drinks with a plain USB webcam looking down at the table (no depth).

A webcam gives no distance, so we map image pixels to table positions with a
homography: you put 6 small marks on the table at known spots (MARKS below,
base_link metres, x forward, y to the robot's left) and click them once. A
detected colour blob is then mapped to the table and moved toward the spot
under the camera, because the blob is the drink's top part, not its base.

No windows are needed (the course image's OpenCV has no GUI): calibrate finds
the 6 black dots by itself, uses the drinks on their usual spots to tell left
from right, and saves a labelled picture next to the calibration file.

Steps (in the container, the camera passed in with --device; the lab's
RealSense colour stream is --camera 4):
  python3 -m initial.scripts.webcam_table calibrate --camera 4
  python3 -m initial.scripts.webcam_table check --camera 4
  python3 -m initial.scripts.webcam_table snap --camera 4   # frame.png for color_tuner
"""

import argparse
import dataclasses
import itertools
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
import yaml

from initial.scripts.color_detection import DEFAULT_CONFIG_PATH, Detection, detect, load_config, mask_for
from initial.scripts.drink_layout import PROPS, SPOON

# Calibration marks (base_link metres). Corners and middle edges of a 22 x 50 cm patch
# that covers every drink spot. Clicked in this order.
MARKS = (
    (0.28, 0.25), (0.50, 0.25),    # left side: near, far
    (0.28, 0.00), (0.50, 0.00),    # centre line: near, far
    (0.28, -0.25), (0.50, -0.25),  # right side: near, far
)
CAMERA_HEIGHT = 0.737  # lens above the table (29 in)
# Where in a drink's height the colour blob's centre sits, seen from above.
BLOB_HEIGHT = 0.75
SIZES = {item.name: item.size for item in PROPS}
# The gray spoon looks like shadows or the arm, so only accept gray blobs this close
# to its taped spot.
SPOON_SEARCH = 0.08


def default_calibration_path():
    workspaces = Path.home() / 'workspaces'
    return (workspaces if workspaces.is_dir() else Path.cwd()) / 'webcam_calibration.yaml'


def default_colors_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('initial')) / 'config' / 'drink_colors.yaml'
        if path.is_file():
            return path
    except Exception:  # noqa: BLE001 - fall back to the source tree
        pass
    return DEFAULT_CONFIG_PATH


def open_camera(device):
    source = int(device) if str(device).isdigit() else device
    camera = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise RuntimeError(f'Cannot open webcam {device}. Is it plugged in, and was the '
                           'container started with --device /dev/video0?')
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # Auto exposure and white balance need ~2 s after opening; colours read
    # earlier are off (the yellow bottle was missed right after opening).
    start = time.monotonic()
    while time.monotonic() - start < 3.0:
        camera.read()
    return camera


def read_frame(camera):
    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError('The webcam stopped sending images')
    return frame  # BGR


# RealSense D435 colour stream: about 69 degrees across, so fx = fy = 0.72 * width.
FOCAL_PER_WIDTH = 0.72


def camera_pose(homography, image_size):
    """Lens position (table xy under it, height above the table) from the dot homography.

    Works for a tilted camera too: table -> pixel is K [r1 r2 t] up to scale.
    """
    width, height = image_size
    focal = FOCAL_PER_WIDTH * width
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    m = np.linalg.inv(k) @ np.linalg.inv(np.asarray(homography, dtype=float))
    scale = 1.0 / np.linalg.norm(m[:, 0])
    if m[2, 2] * scale < 0:
        scale = -scale
    r1, r2, t = scale * m[:, 0], scale * m[:, 1], scale * m[:, 2]
    u, _, vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    centre = -(u @ vt).T @ t
    return (float(centre[0]), float(centre[1])), float(abs(centre[2]))


class TableMap:
    """Pixels -> table xy, with the camera position for the height correction."""

    def __init__(self, homography, camera_xy, camera_height=CAMERA_HEIGHT):
        self.homography = np.asarray(homography, dtype=float)
        self.camera_xy = tuple(camera_xy)
        self.camera_height = camera_height

    @classmethod
    def from_clicks(cls, pixels, image_size, camera_height=CAMERA_HEIGHT):
        src = np.asarray(pixels, dtype=np.float32)
        dst = np.asarray(MARKS[:len(pixels)], dtype=np.float32)
        homography, _ = cv2.findHomography(src, dst, 0)
        if homography is None:
            raise RuntimeError('Calibration failed; click the marks again in order')
        table = cls(homography, (0.0, 0.0), camera_height)
        table.camera_xy, table.camera_height = camera_pose(homography, image_size)
        return table

    def to_table(self, pixel):
        point = self.homography @ np.array([pixel[0], pixel[1], 1.0])
        return (float(point[0] / point[2]), float(point[1] / point[2]))

    def object_center(self, name, pixel):
        """Blob centre pixel -> the drink's xy on the table."""
        x, y = self.to_table(pixel)
        cx, cy = self.camera_xy
        # Seen from straight above the blob centre is near the top (BLOB_HEIGHT);
        # seen from the side it is about half way up.
        steep = self.camera_height / max(1e-6, np.hypot(self.camera_height, np.hypot(x - cx, y - cy)))
        fraction = 0.5 + (BLOB_HEIGHT - 0.5) * steep
        height = SIZES.get(name, (0, 0, 0.08))[2] * fraction
        keep = (self.camera_height - height) / self.camera_height
        return (cx + (x - cx) * keep, cy + (y - cy) * keep)

    def base_center(self, name, us, vs):
        """Blob pixels -> the drink's xy, from where it stands on the table.

        Every pixel of an upright drink, mapped onto the table plane, lands at or
        beyond its true spot as seen from the camera; only the bottom edge
        lands exactly. So take the blob pixels nearest the spot under the
        camera (the bottom front edge) and step one radius further away.
        """
        h = self.homography @ np.vstack([us, vs, np.ones_like(us)]).astype(float)
        x, y = h[0] / h[2], h[1] / h[2]
        cx, cy = self.camera_xy
        distance = np.hypot(x - cx, y - cy)
        edge = distance <= np.percentile(distance, 1.5)
        ex, ey = float(x[edge].mean()), float(y[edge].mean())
        dx, dy = float(np.median(x)) - cx, float(np.median(y)) - cy
        length = float(np.hypot(dx, dy)) or 1.0
        radius = SIZES.get(name, (0.04, 0.04, 0.1))[0] / 2
        if name == SPOON.name:
            radius = 0.012  # the spoon stands on its 24 mm disc
        return (ex + dx / length * radius, ey + dy / length * radius)

    def errors(self, pixels):
        return [float(np.hypot(*np.subtract(self.to_table(p), m))) for p, m in zip(pixels, MARKS)]

    def save(self, path, pixels):
        data = {'homography': self.homography.tolist(), 'camera_xy': list(self.camera_xy),
                'camera_height': self.camera_height, 'clicked_pixels': [[float(v) for v in p] for p in pixels],
                'marks': [list(m) for m in MARKS]}
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')

    @classmethod
    def load(cls, path, camera_xy=None, camera_height=None):
        path = Path(path)
        if not path.is_file():
            raise RuntimeError(f'No webcam calibration at {path}. Run: '
                               'python3 -m initial.scripts.webcam_table calibrate')
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        return cls(data['homography'], camera_xy or data['camera_xy'],
                   camera_height or data.get('camera_height', CAMERA_HEIGHT))


def blobs(hsv, spec, kernel_px):
    """(area, labels==i pixel coords, bbox, centroid) for each blob of this colour."""
    mask = mask_for(hsv, spec, kernel_px)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if spec.min_area_px <= area <= spec.max_area_px:
            vs, us = np.nonzero(labels == i)
            yield area, us, vs, tuple(map(int, stats[i, :4])), tuple(map(float, centroids[i]))


def find_spoon(hsv, spec, kernel_px, table):
    """Largest gray blob standing within SPOON_SEARCH of the spoon's taped spot, or None."""
    best = None
    for area, us, vs, bbox, centroid in blobs(hsv, spec, kernel_px):
        xy = table.base_center(SPOON.name, us, vs)
        if np.hypot(xy[0] - SPOON.source[0], xy[1] - SPOON.source[1]) > SPOON_SEARCH:
            continue
        if best is None or area > best[0]:
            best = (area, xy, bbox, centroid)
    return best


# Only look for drinks over this part of the table (base_link metres), so buckets,
# wood and people around the table are ignored. Wider than the reachable spots
# because a tilted camera sees a drink's top beyond its base.
WORK_AREA = ((0.15, 0.65), (-0.40, 0.40))


def work_area_only(frame, table):
    (x0, x1), (y0, y1) = WORK_AREA
    to_pixel = np.linalg.inv(table.homography)
    corners = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        u, v, w = to_pixel @ np.array([x, y, 1.0])
        corners.append((u / w, v / w))
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 255)
    out = np.full_like(frame, 128)  # gray: no colour matches
    out[mask > 0] = frame[mask > 0]
    return out


def find_drinks(frame, colors, table):
    """One BGR frame -> {name: (x, y)} and the detections (for drawing)."""
    rgb = cv2.cvtColor(work_area_only(frame, table), cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    found, detections = {}, []
    for spec in colors.objects:
        if not spec.enabled:
            continue
        if spec.name == SPOON.name:
            hit = find_spoon(hsv, spec, colors.morph_kernel_px, table)
        else:
            biggest = max(blobs(hsv, spec, colors.morph_kernel_px), key=lambda b: b[0],
                          default=None)
            hit = None if biggest is None else (
                biggest[0], table.base_center(spec.name, biggest[1], biggest[2]),
                biggest[3], biggest[4])
        if hit is not None:
            area, xy, bbox, centroid = hit
            found[spec.name] = xy
            detections.append(Detection(spec.name, centroid, bbox, area, None, None))
    return found, detections


def median_positions(camera, colors, table, frames=10):
    for _ in range(5):  # drop frames buffered while the arm was moving
        camera.grab()
    samples = {}
    for _ in range(frames):
        found, _ = find_drinks(read_frame(camera), colors, table)
        for name, xy in found.items():
            samples.setdefault(name, []).append(xy)
    return {name: (statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts))
            for name, pts in samples.items() if len(pts) >= frames // 2}


def draw(frame, detections, positions, colors):
    rgb_colors = {s.name: tuple(round(c * 255) for c in reversed(s.marker_rgb))
                  for s in colors.objects}
    for d in detections:
        x, y, w, h = d.bbox
        color = rgb_colors.get(d.name, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        if d.name in positions:
            px, py = positions[d.name]
            label = f'{d.name} x={px * 100:.0f}cm y={py * 100:.0f}cm'
            cv2.putText(frame, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color, 2, cv2.LINE_AA)
    return frame


def find_dots(frame, max_candidates=20):
    """Small specks clearly darker than the white paper around them, as pixel centres."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((21, 21), np.uint8))
    paper = cv2.dilate(gray, np.ones((25, 25), np.uint8))  # brightest nearby = background
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        (contrast > 35).astype(np.uint8), connectivity=8)
    bright = np.percentile(gray, 60)
    dots = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if not 3 <= area <= 400 or w > 25 or h > 25 or not 0.4 <= w / h <= 2.5:
            continue
        u, v = centroids[i]
        if paper[int(v), int(u)] < bright:
            continue  # not on the white sheet
        dots.append((int(contrast[y:y + h, x:x + w].max()), (float(u), float(v))))
    dots.sort(reverse=True)
    return [c for _, c in dots[:max_candidates]]


def grid_order(points):
    """Order 6 points like MARKS (up to the 4 mirror flips): 3 columns of 2."""
    pts = np.asarray(points, dtype=float)
    centred = pts - pts.mean(axis=0)
    _, _, axes = np.linalg.svd(centred)
    long_axis, short_axis = axes[0], axes[1]
    by_long = sorted(range(6), key=lambda i: centred[i] @ long_axis)
    ordered = []
    for column in range(3):
        pair = sorted(by_long[2 * column:2 * column + 2], key=lambda i: centred[i] @ short_axis)
        ordered += [pts[i] for i in pair]
    return ordered  # columns along one side to the other, near/far within each


def flips(ordered):
    """The 4 ways the image grid can match MARKS (left/right, near/far mirror)."""
    columns = [ordered[0:2], ordered[2:4], ordered[4:6]]
    for reverse_columns in (False, True):
        cols = columns[::-1] if reverse_columns else columns
        for swap in (False, True):
            yield [p for c in cols for p in (c[::-1] if swap else c)]


def fit_error(pixels):
    homography, _ = cv2.findHomography(np.asarray(pixels, np.float32),
                                       np.asarray(MARKS, np.float32), 0)
    if homography is None:
        return None, float('inf')
    table = TableMap(homography, (0, 0))
    return table, max(table.errors(pixels))


def layout_score(table, frame, colors):
    """How far the detected drinks are from their usual spots with this mapping."""
    rgb = cv2.cvtColor(work_area_only(frame, table), cv2.COLOR_BGR2RGB)
    others = dataclasses.replace(colors, objects=tuple(
        s for s in colors.objects if s.name != SPOON.name))
    expected = {item.name: item.source for item in PROPS}
    score, seen = 0.0, 0
    for d in detect(rgb, None, None, others):
        if d.name in expected:
            x, y = table.to_table(d.centroid_px)
            score += float(np.hypot(x - expected[d.name][0], y - expected[d.name][1]))
            seen += 1
    return score / seen if seen else float('inf'), seen


def auto_calibrate(frame, colors, camera_height):
    candidates = find_dots(frame)
    if len(candidates) < 6:
        raise RuntimeError(f'Found only {len(candidates)} dark dots; need the 6 black dots '
                           'clearly visible (nothing on top of them, good light).')
    best = None
    for subset in itertools.combinations(candidates, 6):
        ordered = grid_order(subset)
        _, error = fit_error(ordered)
        if best is None or error < best[0]:
            best = (error, ordered)
    error, ordered = best
    if error > 0.02:
        raise RuntimeError(f'The dark dots do not form the 2 x 3 grid (best fit off by '
                           f'{error * 100:.1f} cm). Check the dot positions, and that all 6 are in the picture.')
    scored = []
    for pixels in flips(ordered):
        table, _ = fit_error(pixels)
        score, seen = layout_score(table, frame, colors)
        scored.append((score, seen, pixels))
    scored.sort(key=lambda s: s[0])
    score, seen, pixels = scored[0]
    if seen < 2:
        raise RuntimeError('Need at least 2 drinks on their usual spots to tell left from '
                           'right; place the drinks and run calibrate again.')
    size = (frame.shape[1], frame.shape[0])
    table = TableMap.from_clicks(pixels, size, camera_height)
    return table, [tuple(p) for p in pixels], score


def save_view(path, frame, pixels=(), detections=(), positions=None, colors=None):
    view = frame.copy()
    for number, (u, v) in enumerate(pixels, 1):
        cv2.circle(view, (int(u), int(v)), 10, (0, 0, 255), 2)
        cv2.putText(view, str(number), (int(u) + 12, int(v) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if colors is not None:
        draw(view, list(detections), positions or {}, colors)
    cv2.imwrite(str(path), view)
    return path


def view_path(args, name):
    return Path(args.calibration).with_name(name)


def parse_points(text):
    points = [tuple(float(v) for v in pair.split(',')) for pair in text.split(';') if pair.strip()]
    if len(points) != len(MARKS):
        raise SystemExit(f'--points needs {len(MARKS)} "u,v" pairs separated by ";"')
    return points


def calibrate(args):
    colors = load_config(args.colors)
    camera = open_camera(args.camera)
    frame = read_frame(camera)
    camera.release()
    cv2.imwrite(str(view_path(args, 'calibration_raw.png')), frame)
    if args.points:
        pixels = parse_points(args.points)
        table = TableMap.from_clicks(pixels, (frame.shape[1], frame.shape[0]), args.camera_height)
        score = layout_score(table, frame, colors)[0]
    else:
        table, pixels, score = auto_calibrate(frame, colors, args.camera_height)
    if args.camera_x is not None:
        table.camera_xy = (args.camera_x, args.camera_y)
    if args.camera_height is not None:
        table.camera_height = args.camera_height
    table.save(args.calibration, pixels)
    errors = table.errors(pixels)
    positions, detections = find_drinks(frame, colors, table)
    view = save_view(view_path(args, 'calibration_view.png'), frame, pixels, detections,
                     positions, colors)
    print(f'Saved {args.calibration}')
    print('Dots (pixel -> spot):')
    for number, ((u, v), (x, y)) in enumerate(zip(pixels, MARKS), 1):
        print(f'  {number}: ({u:.0f}, {v:.0f}) -> {x * 100:.0f} cm forward, {y * 100:+.0f} cm left')
    print('Dot fit errors (cm): ' + ', '.join(f'{e * 100:.1f}' for e in errors))
    print(f'Camera lens is over x={table.camera_xy[0] * 100:.0f} cm, '
          f'y={table.camera_xy[1] * 100:.0f} cm, {table.camera_height * 100:.0f} cm above the table')
    print_positions(positions)
    print(f'Picture with the numbered dots and drinks: {view}')
    if max(errors) > 0.01:
        print('WARNING: a dot is off by over 1 cm. Re-measure that dot.')
    if score > 0.05:
        print(f'WARNING: drinks are on average {score * 100:.0f} cm from their usual spots.')
    return 0


def print_positions(positions):
    print('  '.join(f'{n}=({x * 100:.0f} fwd, {y * 100:+.0f} left)cm'
                    for n, (x, y) in sorted(positions.items())) or 'nothing found', flush=True)


def check(args):
    table = TableMap.load(args.calibration, *camera_override(args))
    colors = load_config(args.colors)
    camera = open_camera(args.camera)
    for _ in range(args.seconds):
        frame = read_frame(camera)
        positions, detections = find_drinks(frame, colors, table)
        print_positions(positions)
        time.sleep(1.0)
    camera.release()
    view = save_view(view_path(args, 'check_view.png'), frame, (), detections, positions, colors)
    print(f'Picture with the detections: {view}')
    if args.debug:
        diagnose(frame, colors, table, view_path(args, 'check_masks.png'))
    return 0


def spot_pixel(table, xy, height):
    """Pixel where a point `height` m above table spot xy appears."""
    cx, cy = table.camera_xy
    scale = table.camera_height / max(1e-6, table.camera_height - height)
    px, py = cx + (xy[0] - cx) * scale, cy + (xy[1] - cy) * scale
    u, v, w = np.linalg.inv(table.homography) @ np.array([px, py, 1.0])
    return int(round(u / w)), int(round(v / w))


def diagnose(frame, colors, table, path):
    """Print every blob of every colour and the HSV seen at each taped spot,
    and save one picture with each colour's mask tinted in."""
    rgb = cv2.cvtColor(work_area_only(frame, table), cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    raw_hsv = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2HSV)
    spots = {item.name: (item.source, item.size[2]) for item in PROPS}
    overlay = (frame * 0.4).astype(np.uint8)
    print(f'DEBUG camera over x={table.camera_xy[0]:.3f} y={table.camera_xy[1]:.3f} '
          f'h={table.camera_height:.3f} m; image {frame.shape[1]}x{frame.shape[0]}')
    for spec in colors.objects:
        if not spec.enabled:
            continue
        mask = mask_for(hsv, spec, colors.morph_kernel_px)
        tint = tuple(round(c * 255) for c in reversed(spec.marker_rgb))
        overlay[mask > 0] = tint
        ranges = ' '.join(f'{list(r.lower)}-{list(r.upper)}' for r in spec.ranges)
        print(f'DEBUG {spec.name}: range {ranges}, min_area {spec.min_area_px}, '
              f'{int(np.count_nonzero(mask))} mask px')
        count, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        listed = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:5]
        for i in listed:
            area = int(stats[i, cv2.CC_STAT_AREA])
            vs, us = np.nonzero(labels == i)
            bx, by = table.base_center(spec.name, us, vs)
            cx, cy = table.to_table(cents[i])
            print(f'    blob area {area:6d} px at pixel ({cents[i][0]:.0f},{cents[i][1]:.0f}) '
                  f'centroid->({cx * 100:.1f},{cy * 100:+.1f})cm base->({bx * 100:.1f},'
                  f'{by * 100:+.1f})cm{"" if area >= spec.min_area_px else "  (too small)"}')
        if spec.name in spots:
            (sx, sy), height = spots[spec.name]
            for frac in (0.2, 0.5, 0.8):
                u, v = spot_pixel(table, (sx, sy), height * frac)
                if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                    patch = raw_hsv[max(0, v - 4):v + 5, max(0, u - 4):u + 5].reshape(-1, 3)
                    h, s, val = np.median(patch, axis=0)
                    print(f'    taped spot ({sx * 100:.0f},{sy * 100:+.0f})cm at {frac:.0%} height '
                          f'-> pixel ({u},{v}) HSV {h:.0f} {s:.0f} {val:.0f}')
                    cv2.drawMarker(overlay, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
                else:
                    print(f'    taped spot at {frac:.0%} height is outside the picture ({u},{v})')
    cv2.imwrite(str(path), overlay)
    print(f'DEBUG masks picture (white crosses = taped spots): {path}')


def snap(args):
    camera = open_camera(args.camera)
    frame = read_frame(camera)
    camera.release()
    cv2.imwrite(args.output, frame)
    print(f'Saved {args.output}. Tune colours with: '
          f'python3 -m initial.scripts.color_tuner {args.output}')
    return 0


def camera_override(args):
    xy = (args.camera_x, args.camera_y) if args.camera_x is not None else None
    return xy, args.camera_height


def add_camera_args(parser):
    parser.add_argument('--camera', default='0', help='Webcam index or /dev/videoN (default 0)')
    parser.add_argument('--calibration', default=str(default_calibration_path()))
    parser.add_argument('--colors', default=str(default_colors_path()),
                        help='HSV colour yaml (default config/drink_colors.yaml)')
    parser.add_argument('--camera-x', type=float, default=None,
                        help='Override: metres forward of the robot base under the lens')
    parser.add_argument('--camera-y', type=float, default=0.0)
    parser.add_argument('--camera-height', type=float, default=None,
                        help='Override: lens height above the table, metres '
                             '(calibrate works it out from the dots)')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('calibrate', 'check', 'snap'))
    parser.add_argument('--output', default='frame.png', help='snap: image file to write')
    parser.add_argument('--points', default=None,
                        help='calibrate: the 6 dot pixels "u,v;u,v;..." in MARKS order '
                             '(skips the automatic dot finder)')
    parser.add_argument('--seconds', type=int, default=5, help='check: how long to watch')
    parser.add_argument('--debug', action='store_true',
                        help='check: print every colour blob + HSV at each taped spot, save check_masks.png')
    add_camera_args(parser)
    args = parser.parse_args()
    return {'calibrate': calibrate, 'check': check, 'snap': snap}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
