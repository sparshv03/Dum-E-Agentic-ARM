"""
tools.py - what the arm can actually do, taken from the stacking script that
stacks reliably (scan_and_stack.py). Same calibration, same moves:

    home_pos()      up to the observation pose, gripper pointing down, camera over the table
    scan()          colour image + point cloud -> every object in world millimetres
    pick(id)        above it -> down -> grab (other grip angles if one fails) -> lift
    place(x, y)     down onto the table, or onto the object / stack at (x, y) -> release -> lift
    stack(ids)      pick + place each object onto the stacking spot, bottom first, then home

and the drawer unit at the far end of the table (drawer.py, waypoints.json):

    move_drawer(n)      open or close drawer 1 or 2 with drawer.py's recorded knob moves
    put_in_drawer(n)    drop the held object into an open drawer, from just above it
    sort_into_drawers   pick every object and drop it into its drawer, then close them

Positions are world-frame millimetres. On this robot the arm's base is the world
origin and z = 0 is the table top.

A Workcell also remembers the table between calls: after every pick and place it
knows where each object is and what it stands on, so later moves steer around the
others and put things down at the right height. That is what makes "put the red
cube on the blue one" work without a new scan. robot_tools.py turns all of this
into the tools the AI can call.

The drawer unit isn't an object: scan() leaves out its three red knobs (the smallest
red things on the table), anything on top of it and whatever lies in an open drawer.
Where each knob is tells whether its drawer is open.

With can_move=False (the assistant's offline and safe modes) every step runs the
same way, but the arm only pretends: moves are printed and grabs always succeed.
Without a machine (offline) scan() returns a made-up table.
"""
import asyncio
import contextlib
import copy
import math
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.proto.common import (Geometry, GeometriesInFrame, Pose, PoseInFrame, RectangularPrism,
                               Vector3, WorldState)
from viam.proto.service.motion import CollisionSpecification, Constraints
from viam.services.motion import MotionClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)       # drawer.py and its waypoints.json live in the repo root
import drawer  # noqa: E402

WORLD = "world"
PCD_MARKER = b"DATA binary\n"

# ------------------------------------------ calibration (the stacking script's numbers)
Z0_ARM = 180.0              # arm z that puts the gripper at real world z = 0 (the table top)
PICK_ARM_Z = 180.0          # arm z for gripping an object that stands on the table
TRAVEL_LIFT_MM = 100.0      # approach and leave every pick / place from this far above it
PLACE_Z_OFFSET_MM = -5      # release a little lower than the calculated height
MAX_GRIP_OPENING_MM = 80.0
STACK_X, STACK_Y = 250.0, 0.0    # where stack() builds the tower, right under home
GRASP_YAW_OFFSET_DEG = 0.0
GRIPPER_THETA_OFFSET_DEG = 0.0   # the gripper is mounted turned 180 deg on the arm flange
SQUARE_ASPECT = 1.1
OBSTACLE_INSET_MM = 5.0

GRIPPER_SPEED = 2000
GRIPPER_FORCE = 1

MIN_BLOB_PX = 100          # colour specks smaller than this in the picture aren't worth measuring in 3D
TOP_SLICE_MM = 10.0        # an object's top face: its points within this of its top z (at most half its height)
MIN_AREA_MM2 = 150.0       # top-face area limits, from the point cloud (knobs ~280-320, a 30 x 24 block ~650)
MAX_AREA_MM2 = 6400.0      # 80 x 80 mm, the widest the gripper opens
MIN_OBJECT_HEIGHT_MM = 8.0
MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 2.0
MIN_CLUSTER_POINTS = 1

# The planner's camera box on the flange clips the modelled wrist_link, which the real, rigidly
# mounted camera can't. Let the camera touch any arm link; table objects are still obstacles.
ALLOWED_COLLISIONS = [("arm", "cam_origin")]
MOTION_CONSTRAINTS = Constraints(collision_specification=[CollisionSpecification(allows=[
    CollisionSpecification.AllowedFrameCollisions(frame1=a, frame2=b) for a, b in ALLOWED_COLLISIONS])])

DOWN = Pose(o_x=0.0, o_y=0.0, o_z=-1.0, theta=GRIPPER_THETA_OFFSET_DEG)
HOME = Pose(x=300.0, y=0.0, z=600.0, o_x=0.0, o_y=0.0, o_z=-1.0, theta=0.0)   # scan pose: no gripper offset

# Pale things pass for colours below this saturation: the bluish shadows on the white table (~65)
# read as blue, the cream drawer unit and power strip (~60-85) as yellow. The blocks are ~200+.
MIN_SATURATION = 120
COLORS = {
    "red": [((0, MIN_SATURATION, 60), (10, 255, 255)), ((170, MIN_SATURATION, 60), (179, 255, 255))],
    "yellow": [((20, MIN_SATURATION, 60), (35, 255, 255))],
    "green": [((40, MIN_SATURATION, 60), (85, 255, 255))],
    "blue": [((90, MIN_SATURATION, 60), (135, 255, 255))],
}
SHAPES = ("cube", "cuboid", "cylinder", "triangle", "polygon")

# ------------------------------------------ table bookkeeping (not in the stacking script)
ON_TOP_RADIUS_MM = 10.0    # aiming within half an object's width (at least this) of its centre = on top of it
CLEARANCE_MM = 10.0        # extra gap a put-down object needs from the objects beside it
SAME_OBJECT_MM = 30.0      # a rescan that finds something we stacked this close to where we left it keeps its height

# ------------------------------------------ the drawer unit (drawer.py, waypoints.json)
# Three drawers side by side at the far end of the table, fronts towards the arm, a red ball knob on
# each. drawer.py opens and closes the outer two with gripper poses recorded in waypoints.json, and
# those poses also say where each knob is when its drawer is open and when it's closed.
DRAWERS = (1, 2)            # the middle drawer isn't used
KNOB_MAX_AREA_MM2 = 380.0   # knobs are the smallest red things: top faces ~280-320 mm² from HOME, blocks 430+
KNOB_NEAR_MM = 35.0         # knobs are looked for this far around their travel, open to closed
KNOB_AT_MM = 25.0           # a knob this close to its open / closed spot: the drawer is open / closed
KNOB_RADIUS_MM = 15.0
UNIT_FRONT_MM = 25.0        # a drawer's front is this far behind its knob
DRAWER_WIDTH_MM = 75.0
DRAWER_HEIGHT_MM = 80.0     # the unit's top is about 82 mm up
DRAWER_DROP_Z = 100.0       # put_in_drawer lets go with the fingertips this high, above the drawer walls
CLAWS_MM = (45.0, 120.0)    # the gripper's claws as the planner models them: thickness, width wide open


class ToolError(Exception):
    """A problem the AI should explain to the person (nothing there, no safe path, empty grab...)."""


def log(msg: str):
    print(f"[arm] {msg}")


# --------------------------------------------------------------- perception
def parse_pcd(data: bytes) -> np.ndarray:
    body = data[data.index(PCD_MARKER) + len(PCD_MARKER):]
    return np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])


def shape_name(contour, area: float) -> str:
    perimeter = cv2.arcLength(contour, True)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)
    if circularity > 0.8:
        return "cylinder"
    if vertices == 3:
        return "triangle"
    if vertices == 4:
        return "quad"
    return "polygon"


def top_area_mm2(pts: np.ndarray, top_z: float, height: float) -> float:
    """Area of an object's top face in mm², from its point cloud: the outline (convex hull) of the
    points near its top (TOP_SLICE_MM, or half its height for a flat one, so its sides stay out),
    seen from above. Unlike the blob's pixel count this doesn't change with how far the object is
    from the camera."""
    top = pts[pts[:, 2] >= top_z - min(TOP_SLICE_MM, height / 2.0)]
    if len(top) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(top[:, :2].astype(np.float32))))


def locate_objects(bgr: np.ndarray, points: np.ndarray, k, matrix: np.ndarray,
                   origin: np.ndarray) -> tuple[list[dict], float]:
    """The stacking script's detector: coloured blobs in the picture, measured in 3D with the
    point cloud. `k` is the camera intrinsics, matrix/origin map camera mm to world mm.
    Returns (objects biggest-in-the-picture first with ids in that order, table-top z)."""
    img_h, img_w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    z = points["z"]
    valid = np.isfinite(z) & (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)
    local = np.column_stack([points["x"][valid], points["y"][valid], points["z"][valid]]) * 1000.0
    world = local @ matrix.T + origin
    board_z = float(np.median(world[:, 2]))
    u = np.round(k.focal_x_px * local[:, 0] / local[:, 2] + k.center_x_px).astype(int)
    v = np.round(k.focal_y_px * local[:, 1] / local[:, 2] + k.center_y_px).astype(int)
    inside = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u, v, world = u[inside], v[inside], world[inside]

    objects = []
    for color, ranges in COLORS.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            blob_px = cv2.contourArea(contour)
            if blob_px < MIN_BLOB_PX:
                continue
            region = np.zeros(hsv.shape[:2], np.uint8)
            cv2.drawContours(region, [contour], -1, 255, -1)
            selected = region[v, u] > 0
            if int(selected.sum()) < MIN_CLUSTER_POINTS:
                continue
            pts = world[selected]
            top_z = float(np.percentile(pts[:, 2], 90))
            if top_z < board_z + MIN_OBJECT_HEIGHT_MM:
                continue
            area = top_area_mm2(pts, top_z, top_z - board_z)
            if area < MIN_AREA_MM2 or area > MAX_AREA_MM2:
                continue
            base_shape = shape_name(contour, blob_px)
            x = float(np.median(pts[:, 0]))
            y = float(np.median(pts[:, 1]))
            (cx, cy), (rect_w, rect_h), angle = cv2.minAreaRect(contour)
            image_deg = angle if rect_w >= rect_h else angle + 90.0
            rad = math.radians(image_deg)
            du, dv = math.cos(rad), math.sin(rad)
            world_dir = (du / k.focal_x_px) * matrix[:, 0] + (dv / k.focal_y_px) * matrix[:, 1]
            yaw = math.degrees(math.atan2(world_dir[1], world_dir[0]))
            height = top_z - board_z
            band = pts[pts[:, 2] >= board_z + 0.7 * height]
            if len(band) < 3:
                band = pts
            c = math.cos(math.radians(-yaw))
            s = math.sin(math.radians(-yaw))
            along = (band[:, 0] - x) * c - (band[:, 1] - y) * s
            across = (band[:, 0] - x) * s + (band[:, 1] - y) * c
            long_mm = float(along.max() - along.min())
            short_mm = float(across.max() - across.min())
            if base_shape == "quad":
                shape = "cube" if long_mm < SQUARE_ASPECT * short_mm else "cuboid"
            else:
                shape = base_shape
            bx, by, bw, bh = cv2.boundingRect(contour)
            objects.append({
                "label": f"{color} {shape}",
                "color": color,
                "shape": shape,
                "x": x,
                "y": y,
                "z": top_z,          # world z of its top
                "height": height,
                "base_h": 0.0,       # how high its underside is above the table (0 = on the table)
                "yaw": yaw,
                "long_mm": long_mm,
                "short_mm": short_mm,
                "area_mm2": area,    # its top face, from the point cloud
                # where it is in the picture, for the dashboard's overlay
                "center_px": [round(cx, 1), round(cy, 1)],
                "bbox": [bx, by, bw, bh],
                "angle_deg": round(angle % 90, 1),
            })
    objects.sort(key=lambda o: o["area_mm2"], reverse=True)
    for i, o in enumerate(objects):
        o["id"] = i
    return objects, board_z


# Offline mode's pretend table, modelled on a real scan from HOME: the objects in front, the drawer
# unit behind them with its three red knobs and a patch of its cream top that passes for yellow.
# scan() leaves the last four out, like it does on the real table.
FAKE_TABLE = [
    {"color": "red", "shape": "cuboid", "x": 253.9, "y": -175.9, "height": 27.7, "yaw": -19.6,
     "long_mm": 54.1, "short_mm": 33.6, "area_mm2": 1818.0,
     "center_px": [995.0, 536.8], "bbox": [953, 480, 88, 115], "angle_deg": 17.4},
    {"color": "blue", "shape": "cuboid", "x": 200.0, "y": -130.0, "height": 25.0, "yaw": 35.0,
     "long_mm": 50.0, "short_mm": 25.0, "area_mm2": 1250.0,
     "center_px": [926.4, 635.4], "bbox": [881, 598, 90, 75], "angle_deg": 35.0},
    {"color": "red", "shape": "cylinder", "x": 193.3, "y": -56.2, "height": 57.6, "yaw": 0.0,
     "long_mm": 29.5, "short_mm": 27.6, "area_mm2": 640.0,
     "center_px": [809.0, 656.5], "bbox": [780, 615, 62, 82], "angle_deg": 63.4},
    {"color": "green", "shape": "cylinder", "x": 245.8, "y": -94.4, "height": 59.7, "yaw": 0.0,
     "long_mm": 28.5, "short_mm": 28.4, "area_mm2": 635.0,
     "center_px": [868.6, 564.1], "bbox": [838, 527, 67, 71], "angle_deg": 32.8},
    {"color": "yellow", "shape": "cube", "x": 265.8, "y": -117.9, "height": 28.7, "yaw": 35.0,
     "long_mm": 32.1, "short_mm": 27.8, "area_mm2": 892.0,
     "center_px": [899.1, 522.1], "bbox": [864, 490, 74, 66], "angle_deg": 52.8},
    {"color": "green", "shape": "cube", "x": 161.9, "y": 33.6, "height": 29.4, "yaw": -22.1,
     "long_mm": 29.5, "short_mm": 28.0, "area_mm2": 826.0,
     "center_px": [661.6, 701.4], "bbox": [630, 669, 56, 51], "angle_deg": 19.8},
    # the drawer unit: knobs of drawer 1, the middle drawer and drawer 2 (all closed), and its top
    {"color": "red", "shape": "polygon", "x": 449.5, "y": -14.3, "height": 44.9, "yaw": -2.3,
     "long_mm": 22.4, "short_mm": 25.6, "area_mm2": 300.0,
     "center_px": [720.5, 221.5], "bbox": [699, 198, 44, 48], "angle_deg": 0.0},
    {"color": "red", "shape": "polygon", "x": 452.7, "y": -88.7, "height": 41.8, "yaw": -92.3,
     "long_mm": 26.4, "short_mm": 20.3, "area_mm2": 290.0,
     "center_px": [844.5, 213.5], "bbox": [822, 192, 46, 44], "angle_deg": 0.0},
    {"color": "red", "shape": "polygon", "x": 453.6, "y": -163.4, "height": 44.0, "yaw": -83.5,
     "long_mm": 32.5, "short_mm": 22.0, "area_mm2": 310.0,
     "center_px": [973.1, 204.3], "bbox": [951, 181, 45, 46], "angle_deg": 81.3},
    {"color": "yellow", "shape": "polygon", "x": 553.5, "y": -99.9, "height": 79.5, "yaw": -92.3,
     "long_mm": 52.6, "short_mm": 28.8, "area_mm2": 1515.0,
     "center_px": [879.0, 23.5], "bbox": [831, 0, 97, 48], "angle_deg": 0.0},
]


def fake_scan() -> tuple[list[dict], float, list[int]]:
    objects = copy.deepcopy(FAKE_TABLE)
    for i, o in enumerate(objects):
        o.update(id=i, label=f"{o['color']} {o['shape']}", z=o["height"], base_h=0.0)
    return objects, 0.0, [1280, 720]


# ------------------------------------------------------------------ motion
def down_pose(x: float, y: float, z: float, theta: float = 0.0) -> Pose:
    """theta is the gripper's angle; the arm is sent theta + GRIPPER_THETA_OFFSET_DEG."""
    return Pose(x=x, y=y, z=z, o_x=DOWN.o_x, o_y=DOWN.o_y, o_z=DOWN.o_z,
                theta=theta + GRIPPER_THETA_OFFSET_DEG)


def norm_theta(deg: float) -> float:
    return ((deg + 90.0) % 180.0) - 90.0


def pick_thetas(obj: dict) -> list:
    """Grip angles to try, best first."""
    if obj["shape"] == "cylinder":
        return [0.0]
    base = -obj["yaw"] + GRASP_YAW_OFFSET_DEG
    if obj["long_mm"] < SQUARE_ASPECT * obj["short_mm"]:
        primary = min((norm_theta(base), norm_theta(base + 90.0)), key=abs)
    else:
        primary = norm_theta(base)
    candidates = [primary]
    if obj["long_mm"] < MAX_GRIP_OPENING_MM:
        candidates.append(primary + 90.0)
    candidates += [c + 180.0 for c in list(candidates)]
    ordered, seen = [], set()
    for c in candidates:
        key = round(c % 360.0, 3)
        if key not in seen:
            seen.add(key)
            ordered.append(c)
    return ordered


def box_geometry(center: Pose, dims, label: str) -> Geometry:
    inset = 2.0 * OBSTACLE_INSET_MM
    x = max(dims[0] - inset, 1.0)
    y = max(dims[1] - inset, 1.0)
    z = max(dims[2] - inset, 1.0)
    return Geometry(center=center, box=RectangularPrism(dims_mm=Vector3(x=x, y=y, z=z)), label=label)


def distance(o: dict, x: float, y: float) -> float:
    return math.hypot(o["x"] - x, o["y"] - y)


def on_top_radius(o: dict) -> float:
    return max(o["short_mm"] / 2.0, ON_TOP_RADIUS_MM)


# ------------------------------------------------------------ the drawer unit
def load_drawer_layout() -> dict[int, dict]:
    """Each drawer's knob, from drawer.py's grab poses: its y, and its x with the drawer open / closed."""
    layout = {}
    for n in DRAWERS:
        try:
            opened, closed = drawer._load_pose(f"draw{n}_open"), drawer._load_pose(f"draw{n}_close")
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f"Can't read drawer {n}'s poses from {drawer.WAYPOINTS_PATH}: {e}")
        layout[n] = {"y": closed.y, "open_x": opened.x, "closed_x": closed.x}
    return layout


DRAWER_LAYOUT = load_drawer_layout()


def unit_span_y(margin: float = 0.0) -> tuple[float, float]:
    """Where the drawer unit's sides are: the outer edges of drawers 1 and 2 (the middle one is between)."""
    ys = [d["y"] for d in DRAWER_LAYOUT.values()]
    return min(ys) - DRAWER_WIDTH_MM / 2.0 - margin, max(ys) + DRAWER_WIDTH_MM / 2.0 + margin


def unit_front_x() -> float:
    return max(d["closed_x"] for d in DRAWER_LAYOUT.values()) + UNIT_FRONT_MM


def is_knob(o: dict) -> bool:
    """A drawer knob: small and red, along the unit's front where a knob travels between open and closed."""
    lo, hi = unit_span_y(margin=DRAWER_WIDTH_MM / 2.0)
    xs = [x for d in DRAWER_LAYOUT.values() for x in (d["open_x"], d["closed_x"])]
    return (o["color"] == "red" and o["area_mm2"] <= KNOB_MAX_AREA_MM2 and lo <= o["y"] <= hi
            and min(xs) - KNOB_NEAR_MM <= o["x"] <= max(xs) + KNOB_NEAR_MM)


def on_drawer_unit(x: float, y: float) -> bool:
    """Behind the unit's front: on top of it, or inside it."""
    lo, hi = unit_span_y(margin=DRAWER_WIDTH_MM / 2.0)
    return x > unit_front_x() and lo <= y <= hi


def knob_state(knobs: list[dict], d: dict) -> str | None:
    """Drawer d from where its knob was seen: open, closed or partly open. None if it wasn't seen."""
    mine = [k for k in knobs if abs(k["y"] - d["y"]) < DRAWER_WIDTH_MM / 2.0]
    if not mine:
        return None
    to_open, to_closed = min(((abs(k["x"] - d["open_x"]), abs(k["x"] - d["closed_x"])) for k in mine), key=min)
    if min(to_open, to_closed) > KNOB_AT_MM:
        return "partly open"
    return "open" if to_open < to_closed else "closed"


def pulled_out(d: dict) -> tuple[float, float]:
    """x of the front and the back of the part of drawer d that's out of the unit when it's open."""
    return d["open_x"] + UNIT_FRONT_MM, d["closed_x"] + UNIT_FRONT_MM


def in_open_drawer(x: float, y: float, d: dict) -> bool:
    front, back = pulled_out(d)
    return front <= x <= back and abs(y - d["y"]) <= DRAWER_WIDTH_MM / 2.0


def drop_spot(d: dict) -> tuple[float, float]:
    """The middle of open drawer d's opening."""
    front, back = pulled_out(d)
    return (front + back) / 2.0, d["y"]


def in_drawer_path(o: dict, d: dict) -> bool:
    """Would opening or closing drawer d hit the object: the drawer sliding, or the gripper's claws
    going down around its knob and moving with it?"""
    r = o["long_mm"] / 2.0 + CLEARANCE_MM
    front, back = d["open_x"] - CLAWS_MM[0] / 2.0, d["closed_x"] + UNIT_FRONT_MM
    return front - r < o["x"] < back + r and abs(o["y"] - d["y"]) < CLAWS_MM[1] / 2.0 + r


def box_between(x0: float, x1: float, y0: float, y1: float, label: str) -> Geometry:
    return box_geometry(Pose(x=(x0 + x1) / 2.0, y=(y0 + y1) / 2.0, z=DRAWER_HEIGHT_MM / 2.0,
                             o_x=0.0, o_y=0.0, o_z=1.0, theta=0.0),
                        (x1 - x0, y1 - y0, DRAWER_HEIGHT_MM), label)


def unit_front_box() -> Geometry:
    """The unit's front, where the closed drawers' knobs stick out. (The robot's own config has the
    unit itself as an obstacle, from a little further back.)"""
    lo, hi = unit_span_y()
    front = min(d["closed_x"] for d in DRAWER_LAYOUT.values()) - KNOB_RADIUS_MM
    return box_between(front, unit_front_x(), lo, hi, "drawer unit front")


def open_drawer_box(n: int, d: dict) -> Geometry:
    """Open drawer n, from its knob back to the unit's front."""
    _, back = pulled_out(d)
    half = DRAWER_WIDTH_MM / 2.0
    return box_between(d["open_x"] - KNOB_RADIUS_MM, back, d["y"] - half, d["y"] + half, f"drawer {n} (open)")


class DrawerMotion:
    """The motion service as drawer.py's moves see it, run the Workcell's way: only pretending in the
    offline and safe modes, and planning around `world_state` with the same camera allowance as every
    other move. Errors are raised, not swallowed, so drawer.py's retry sees them."""

    def __init__(self, cell: "Workcell", world_state: WorldState | None):
        self.cell, self.world_state = cell, world_state

    async def move(self, component_name: str, destination: PoseInFrame, world_state=None) -> bool:
        p = destination.pose
        if not self.cell.can_move:
            log(f"Moving {component_name} to x={p.x:.1f} y={p.y:.1f} z={p.z:.1f} (pretend)")
            return True
        log(f"Moving {component_name} to x={p.x:.1f} y={p.y:.1f} z={p.z:.1f}")
        return await self.cell.motion.move(component_name, destination, self.world_state, MOTION_CONSTRAINTS)


class PretendGripper:
    """drawer.py's gripper when the arm only pretends: it always gets hold of the knob."""

    async def open(self):
        pass

    async def grab(self) -> bool:
        return True

    async def is_holding_something(self):
        return SimpleNamespace(is_holding_something=True)


class Workcell:
    """The arm, gripper and camera, and what we know about the table."""

    def __init__(self, machine=None, can_move: bool = False,
                 arm: str = "arm", gripper: str = "gripper", camera: str = "cam"):
        self.machine = machine
        self.can_move = can_move and machine is not None
        self.arm_name = arm
        self.objects: list[dict] = []      # what's on the table (not the held object)
        self.held: dict | None = None      # what's in the gripper, from pick()
        self.held_theta = 0.0              # the grip angle it was picked with
        self.board_z = 0.0
        self.image_size: list[int] | None = None   # set by the first scan
        self.sim_pose = HOME                # offline: where the pretend arm is
        self.drawers = {n: "unknown" for n in DRAWER_LAYOUT}     # open / closed / partly open / unknown
        self.drawer_contents = {n: [] for n in DRAWER_LAYOUT}    # labels of what we put in each drawer
        self.seen_in_drawers = {n: [] for n in DRAWER_LAYOUT}    # what the last scan saw in an open one
        self.gripper_ready = False
        self.arm = self.gripper = self.camera = self.motion = None
        if machine is not None:
            self.motion = MotionClient.from_robot(machine, "builtin")
            self.arm = Arm.from_robot(machine, arm)
            self.gripper = Gripper.from_robot(machine, gripper)
            self.camera = Camera.from_robot(machine, camera)

    # ------------------------------------------------------------ moving
    async def get_pose(self) -> Pose:
        if self.machine is None:
            return self.sim_pose
        return (await self.motion.get_pose(self.arm_name, WORLD)).pose

    async def go(self, pose: Pose, world_state: WorldState | None = None) -> bool:
        """Plan and make one move of the arm, steering around `world_state`. False if it can't."""
        if not self.can_move:
            log(f"Moving arm to x={pose.x:.1f} y={pose.y:.1f} z={pose.z:.1f} (pretend)")
            if self.machine is None:
                self.sim_pose = pose
            return True
        log(f"Moving arm to x={pose.x:.1f} y={pose.y:.1f} z={pose.z:.1f}")
        try:
            ok = await self.motion.move(self.arm_name, PoseInFrame(reference_frame=WORLD, pose=pose),
                                        world_state, MOTION_CONSTRAINTS)
        except Exception as exc:
            log(f"Motion error: {exc}")
            return False
        if not ok:
            log("Motion planner failed.")
        return ok

    async def home_pos(self) -> bool:
        """Up to the observation pose: gripper pointing straight down, camera over the table.
        Scans start from here so the camera always sees the table the same way."""
        return await self.go(HOME, self.world_state())

    async def move_to(self, pose: dict) -> bool:
        """Move to a pose given as a dict (x, y, z, o_x, o_y, o_z, theta), around the objects."""
        return await self.go(Pose(**pose), self.world_state())

    async def stop(self):
        if self.machine is not None:
            await asyncio.gather(self.arm.stop(), self.gripper.stop(), return_exceptions=True)

    # ------------------------------------------------------------ gripper
    async def _setup_gripper(self):
        if self.gripper_ready:
            return
        self.gripper_ready = True
        for command in ({"set_gripper_speed": GRIPPER_SPEED}, {"set_gripper_torque": GRIPPER_FORCE}):
            try:
                await self.gripper.do_command(command)
            except Exception:
                pass

    async def _open(self):
        if self.can_move:
            await self._setup_gripper()
            await self.gripper.open()

    async def grab(self) -> bool:
        """Close the gripper. True if something is between the fingers."""
        if not self.can_move:
            return True
        await self._setup_gripper()
        return bool(await self.gripper.grab())

    async def release(self) -> dict | None:
        """Open the gripper. Returns what it was holding: that fell where the arm is, so we no
        longer know where it is."""
        await self._open()
        dropped, self.held = self.held, None
        return dropped

    async def _settle(self):
        if self.can_move:
            await asyncio.sleep(0.3)

    # ------------------------------------------------------------ looking
    async def scan(self) -> list[dict]:
        """home_pos, then find every object on the table. Replaces what we knew about it."""
        if not await self.home_pos():
            raise ToolError("I couldn't move up to the home position to look at the table.")
        if self.machine is None:
            found, board_z, size = fake_scan()
        else:
            found, board_z, size = await self._look()
        found = self._leave_out_drawer_unit(found)
        self._keep_stacked(found, board_z)
        self.objects, self.board_z, self.image_size = found, board_z, size
        return found

    async def _look(self) -> tuple[list[dict], float, list[int]]:
        matrix, origin = await self._cam_to_world()
        k = (await self.camera.get_properties()).intrinsic_parameters
        images, _ = await self.camera.get_images()
        color_bytes = None
        for im in images:
            if im.mime_type.startswith("image/jpeg") or im.mime_type == "image/png":
                color_bytes = im.data
        if color_bytes is None:
            raise ToolError("The camera didn't send a colour picture.")
        bgr = cv2.imdecode(np.frombuffer(color_bytes, np.uint8), cv2.IMREAD_COLOR)
        points = await self._read_point_cloud()
        objects, board_z = await asyncio.to_thread(locate_objects, bgr, points, k, matrix, origin)
        return objects, board_z, [bgr.shape[1], bgr.shape[0]]

    async def _cam_to_world(self) -> tuple[np.ndarray, np.ndarray]:
        async def probe(x, y, z):
            r = await self.machine.transform_pose(
                PoseInFrame(reference_frame=self.camera.name, pose=Pose(x=x, y=y, z=z)), WORLD)
            return np.array([r.pose.x, r.pose.y, r.pose.z])

        o = await probe(0.0, 0.0, 0.0)
        ex = await probe(1000.0, 0.0, 0.0)
        ey = await probe(0.0, 1000.0, 0.0)
        ez = await probe(0.0, 0.0, 1000.0)
        m = np.column_stack([(ex - o) / 1000.0, (ey - o) / 1000.0, (ez - o) / 1000.0])
        return m, o

    async def _read_point_cloud(self, attempts: int = 3) -> np.ndarray:
        last = None
        for _ in range(attempts):
            try:
                return parse_pcd((await self.camera.get_point_cloud(timeout=30))[0])
            except Exception as exc:
                last = exc
                await asyncio.sleep(1.0)
        raise last

    def _leave_out_drawer_unit(self, found: list[dict]) -> list[dict]:
        """The drawer unit isn't something to pick up: leave out its knobs, anything on it (its cream
        top can pass for yellow) and whatever lies in an open drawer. Where the knobs are says whether
        each drawer is open. Returns the rest, renumbered."""
        knobs = [o for o in found if is_knob(o)]
        for n, d in DRAWER_LAYOUT.items():
            state = knob_state(knobs, d)
            if state is not None:       # knob not seen: keep what we knew
                self.drawers[n] = state
        self.seen_in_drawers = {n: [] for n in DRAWER_LAYOUT}
        table, on_unit = [], 0
        for o in found:
            if any(o is k for k in knobs):
                continue
            inside = [n for n, d in DRAWER_LAYOUT.items()
                      if self.drawers[n] in ("open", "partly open") and in_open_drawer(o["x"], o["y"], d)]
            if inside:
                self.seen_in_drawers[inside[0]].append(o["label"])
            elif on_drawer_unit(o["x"], o["y"]):
                on_unit += 1
            else:
                table.append(o)
        for i, o in enumerate(table):
            o["id"] = i
        states = ", ".join(f"drawer {n} {s}" for n, s in self.drawers.items())
        log(f"Drawer unit: left out {len(knobs)} knob(s), {on_unit} thing(s) on it and "
            f"{sum(map(len, self.seen_in_drawers.values()))} in open drawers; {states}")
        return table

    def _keep_stacked(self, found: list[dict], board_z: float):
        """A camera looking down only measures tops. For anything we stacked ourselves that's
        still where we left it, keep what we know: what it stands on and its own size."""
        for old in self.objects:
            if old["base_h"] <= 0:
                continue
            same = [o for o in found if o["color"] == old["color"] and o["base_h"] == 0
                    and distance(o, old["x"], old["y"]) < SAME_OBJECT_MM]
            if same:
                new = min(same, key=lambda o: distance(o, old["x"], old["y"]))
                new.update({key: old[key] for key in
                            ("x", "y", "yaw", "height", "base_h", "long_mm", "short_mm", "shape", "label")})
                new["z"] = board_z + new["base_h"] + new["height"]

    # ------------------------------------------------------------ the table
    def object(self, object_id: int) -> dict:
        if self.image_size is None:
            raise ToolError("I haven't looked at the table yet. Call scan_scene first.")
        if self.held is not None and self.held["id"] == object_id:
            raise ToolError(f"I'm already holding the {self.held['label']}.")
        for o in self.objects:
            if o["id"] == object_id:
                return o
        raise ToolError(f"There's no object with id {object_id} in the last scan.")

    def world_state(self, exclude=(), drawer_move: int | None = None) -> WorldState | None:
        """What the planner has to steer around, as boxes: every object on the table except `exclude`,
        the drawer unit's front and every open drawer. Moving drawer n (drawer_move=n) leaves out the
        front and drawer n itself: the gripper has to reach in there for the knob."""
        geoms = [box_geometry(Pose(x=o["x"], y=o["y"], z=o["z"] - o["height"] / 2.0,
                                   o_x=0.0, o_y=0.0, o_z=1.0, theta=o["yaw"]),
                              (o["long_mm"], o["short_mm"], o["height"]), f"{o['label']} #{o['id']}")
                 for o in self.objects if not any(o is e for e in exclude)]
        if drawer_move is None:
            geoms.append(unit_front_box())
        geoms += [open_drawer_box(n, d) for n, d in DRAWER_LAYOUT.items()
                  if self.drawers[n] in ("open", "partly open") and n != drawer_move]
        if not geoms:
            return None
        return WorldState(obstacles=[GeometriesInFrame(reference_frame=WORLD, geometries=geoms)])

    def at(self, x: float, y: float, width: float) -> tuple[list[dict], list[dict]]:
        """For putting something `width` mm long down at (x, y): the objects it would stand on,
        and the ones too close beside it."""
        support, near = [], []
        for o in self.objects:
            d = distance(o, x, y)
            if d <= on_top_radius(o):
                support.append(o)
            elif d < (o["long_mm"] + width) / 2.0 + CLEARANCE_MM:
                near.append(o)
        return support, near

    def on_top_of(self, obj: dict) -> list[dict]:
        """What stands on obj, top first."""
        top = obj["base_h"] + obj["height"]
        above = [o for o in self.objects if o is not obj and o["base_h"] >= top - 1.0
                 and distance(o, obj["x"], obj["y"]) <= on_top_radius(obj)]
        return sorted(above, key=lambda o: o["base_h"], reverse=True)

    def below(self, obj: dict) -> dict | None:
        """The object obj stands on, if we know it."""
        under = [o for o in self.objects if o is not obj
                 and abs(o["base_h"] + o["height"] - obj["base_h"]) < 5.0
                 and distance(o, obj["x"], obj["y"]) <= max(on_top_radius(o), on_top_radius(obj))]
        return max(under, key=lambda o: o["base_h"], default=None)

    # ------------------------------------------------------------ skills
    async def pick(self, object_id: int) -> dict:
        """Pick an object from the table and lift it. Returns the object, now in self.held."""
        obj = self.object(object_id)
        if self.held is not None:
            raise ToolError(f"I'm already holding the {self.held['label']}. Put it down first.")
        above = self.on_top_of(obj)
        if above:
            raise ToolError(f"The {obj['label']} has the {above[0]['label']} on top of it. Move that first.")
        pick_z = PICK_ARM_Z + obj["base_h"]
        ws = self.world_state(exclude=[obj])
        thetas = pick_thetas(obj)
        log(f"[{obj['id']}] {obj['label']}")
        log(f"PICK  x={obj['x']:.1f} y={obj['y']:.1f} z={pick_z:.1f} theta={thetas[0]:.1f}")

        await self._open()
        problem = "the arm couldn't find a safe path to it"
        for theta in thetas:
            log(f"Attempting grip theta={theta:.1f}")
            high = down_pose(obj["x"], obj["y"], pick_z + TRAVEL_LIFT_MM, theta)
            if not await self.go(high, ws):
                continue
            if not await self.go(down_pose(obj["x"], obj["y"], pick_z, theta), ws):
                await self.go(high, ws)
                continue
            if not await self.grab():
                log("Empty grab; retrying other orientation.")
                problem = "the gripper closed on nothing"
                await self.go(high, ws)
                await self._open()      # the fingers have to be open again for the next try
                continue
            await self._settle()
            await self.go(high, ws)
            log(f"Gripped at theta={theta:.1f}")
            self.objects = [o for o in self.objects if o is not obj]
            self.held, self.held_theta = obj, theta
            return obj
        log("Pick failed for all grip orientations.")
        raise ToolError(f"I couldn't pick up the {obj['label']}: {problem} at every grip angle I tried.")

    async def place(self, x: float, y: float) -> dict:
        """Put the held object down at (x, y): on the table, or centred on top of whatever is
        there. Returns {"object": it, "on": what it now stands on (None = table), "x", "y"}."""
        obj = self.held
        if obj is None:
            raise ToolError("I'm not holding anything. Pick something up first.")
        if on_drawer_unit(x, y) or any(self.drawers[n] in ("open", "partly open") and in_open_drawer(x, y, d)
                                       for n, d in DRAWER_LAYOUT.items()):
            raise ToolError("That spot is on the drawer unit, not the table. Things go into a drawer "
                            "with put_in_drawer.")
        support, _ = self.at(x, y, obj["long_mm"])
        if support:     # aimed at an object or a stack: centre it on the top one
            top = max(support, key=lambda o: o["base_h"] + o["height"])
            x, y = top["x"], top["y"]
        support, near = self.at(x, y, obj["long_mm"])
        support_h = max((o["base_h"] + o["height"] for o in support), default=0.0)
        near = [o for o in near if o["base_h"] + o["height"] > support_h]   # lower ones stay clear below it
        if near:
            o = near[0]
            need = (o["long_mm"] + obj["long_mm"]) / 2.0 + CLEARANCE_MM
            raise ToolError(f"That spot is too close to the {o['label']} at x {o['x']:.0f}, y {o['y']:.0f}. "
                            f"Put it at least {need:.0f} mm from that object's centre, or at exactly "
                            f"its x and y to put it on top.")
        place_z = Z0_ARM + support_h
        place_high = place_z + TRAVEL_LIFT_MM + PLACE_Z_OFFSET_MM
        ws = self.world_state(exclude=support)
        log(f"PLACE x={x:.1f} y={y:.1f} z={place_z:.1f} theta=0.0")

        if not await self.go(down_pose(x, y, place_high, 0.0), ws):
            log("Failed at place approach.")
            raise ToolError(f"I couldn't get above that spot, so I'm still holding the {obj['label']}.")
        if not await self.go(down_pose(x, y, place_z + PLACE_Z_OFFSET_MM, 0.0), ws):
            log("Failed at place descend.")
            raise ToolError(f"I couldn't lower the {obj['label']} onto that spot, so I'm still holding it.")
        await self._open()
        log("Released.")
        await self._settle()

        # placed with the gripper at theta 0, so the object turned by the angle it was picked at
        obj.update(x=x, y=y, base_h=support_h, yaw=norm_theta(obj["yaw"] + self.held_theta),
                   z=self.board_z + support_h + obj["height"])
        self.objects.append(obj)
        self.held = None
        on = max(support, key=lambda o: o["base_h"] + o["height"], default=None)

        if not await self.go(down_pose(x, y, place_high, 0.0), ws):
            log("Failed at place retreat.")
            raise ToolError(f"The {obj['label']} is down, but the arm couldn't lift away from it.")
        return {"object": obj, "on": on, "x": x, "y": y}

    async def stack(self, object_ids: list[int]) -> dict:
        """The stacking script's routine: pick each object and put it on the stacking spot, on top
        of the one before, bottom first; then home. Stops at the first failure."""
        if not object_ids:
            raise ToolError("Tell me which objects to stack.")
        if len(set(object_ids)) != len(object_ids):
            raise ToolError("Each object can only be in the stack once.")
        if self.held is not None:
            raise ToolError(f"I'm holding the {self.held['label']}. Put it down first.")
        objs = [self.object(i) for i in object_ids]

        # The bottom object is picked up first, so it may already be on the spot (it just gets put
        # back). Anything else on the spot stays and the new objects go on top of it.
        widest = max(o["long_mm"] for o in objs)
        built_on = []
        for o in self.objects:
            if o is objs[0]:
                continue
            d = distance(o, STACK_X, STACK_Y)
            on_spot = d <= on_top_radius(o)
            if not on_spot and d >= (o["long_mm"] + widest) / 2.0 + CLEARANCE_MM:
                continue
            if any(o is s for s in objs):
                raise ToolError(f"The {o['label']} is on or right next to the stacking spot, so it "
                                f"has to go first, at the bottom.")
            if not on_spot:
                raise ToolError(f"The {o['label']} is in the way of the stacking spot at x {STACK_X:.0f}, "
                                f"y {STACK_Y:.0f}. Move it or include it in the stack.")
            built_on.append(o)
        built_on.sort(key=lambda o: o["base_h"])

        await self._open()
        stacked = []
        for n, obj in enumerate(objs, 1):
            log(f"({n}/{len(objs)}) stacking the {obj['label']}")
            try:
                await self.pick(obj["id"])
                await self.place(STACK_X, STACK_Y)
            except ToolError as e:
                done = ", ".join(o["label"] for o in stacked) or "nothing yet"
                raise ToolError(f"{e} Stacked so far: {done}.") from None
            stacked.append(obj)
            top = obj["base_h"] + obj["height"]
            log(f"Stack height h={top:.1f} -> next place z={Z0_ARM + top:.1f}")

        if not await self.home_pos():
            log("Couldn't get back home after stacking.")
        log("Done.")
        return {"stacked": stacked, "built_on": built_on, "height_mm": stacked[-1]["base_h"] + stacked[-1]["height"]}

    # ------------------------------------------------------------ the drawers
    def _drawer_unsure(self, n: int) -> ToolError:
        if self.drawers[n] == "partly open":
            return ToolError(f"Drawer {n} looks partly open. Someone has to push it fully open or shut, "
                             f"then scan again.")
        return ToolError(f"I can't tell whether drawer {n} is open or closed. Scan the table first so I "
                         f"can see its knob.")

    def _check_drawer_path(self, n: int, table: list[dict] | None = None):
        """Raise if anything on the table (or on `table`, a table to come) is in drawer n's way."""
        for o in self.objects if table is None else table:
            if in_drawer_path(o, DRAWER_LAYOUT[n]):
                raise ToolError(f"The {o['label']} at x {o['x']:.0f}, y {o['y']:.0f} is in the way of "
                                f"drawer {n}. Move it away from the front of the drawers first.")

    async def move_drawer(self, n: int, open_it: bool) -> bool:
        """Open or close drawer n with drawer.py's recorded knob moves. False if it already was."""
        want = "open" if open_it else "closed"
        if self.drawers[n] == want:
            return False
        if self.drawers[n] != ("closed" if open_it else "open"):
            raise self._drawer_unsure(n)
        if self.held is not None:
            raise ToolError(f"I'm holding the {self.held['label']}, and the drawer needs the gripper. "
                            f"Put it down first.")
        self._check_drawer_path(n)
        log(f"{'OPEN' if open_it else 'CLOSE'} drawer {n}")
        motion = DrawerMotion(self, self.world_state(drawer_move=n))
        self.drawers[n] = "unknown"     # until it's done: if it fails or is stopped half way, who knows
        try:
            await drawer.FUNCTIONS[f"draw{n}_{'opener' if open_it else 'closer'}"](
                motion, self.gripper if self.can_move else PretendGripper())
        except Exception as e:
            log(f"Drawer {n} failed: {e}")
            await self._back_off()
            reason = (str(e).splitlines() or [type(e).__name__])[0]
            raise ToolError(f"I couldn't {'open' if open_it else 'close'} drawer {n}: {reason}. I let go "
                            f"of it, so scan the table to see where it is now.") from None
        self.drawers[n] = want
        return True

    async def _back_off(self):
        """After a drawer move went wrong: let go of the knob and lift straight up. Best effort."""
        if not self.can_move:
            return
        with contextlib.suppress(Exception):
            await self.gripper.open()
        with contextlib.suppress(Exception):
            p = (await self.motion.get_pose(drawer.GRIPPER_NAME, WORLD)).pose
            if p.z < drawer.APPROACH_Z:
                up = Pose(x=p.x, y=p.y, z=drawer.APPROACH_Z, o_x=p.o_x, o_y=p.o_y, o_z=p.o_z, theta=p.theta)
                await self.motion.move(drawer.GRIPPER_NAME, PoseInFrame(reference_frame=WORLD, pose=up),
                                       None, MOTION_CONSTRAINTS)

    async def put_in_drawer(self, n: int) -> dict:
        """Drop the held object into open drawer n: above the middle of its opening, down until the
        fingertips are just above its walls, let go, back up. Returns the object."""
        obj = self.held
        if obj is None:
            raise ToolError("I'm not holding anything. Pick something up first.")
        if self.drawers[n] == "closed":
            raise ToolError(f"Drawer {n} is closed. Open it first.")
        if self.drawers[n] != "open":
            raise self._drawer_unsure(n)
        x, y = drop_spot(DRAWER_LAYOUT[n])
        drop_z = Z0_ARM + DRAWER_DROP_Z
        high = down_pose(x, y, drop_z + TRAVEL_LIFT_MM, 0.0)
        ws = self.world_state()
        log(f"DROP into drawer {n} x={x:.1f} y={y:.1f} z={drop_z:.1f}")

        if not await self.go(high, ws):
            raise ToolError(f"I couldn't get above drawer {n}, so I'm still holding the {obj['label']}.")
        if not await self.go(down_pose(x, y, drop_z, 0.0), ws):
            raise ToolError(f"I couldn't lower the {obj['label']} into drawer {n}, so I'm still holding it.")
        await self._open()
        log("Released.")
        await self._settle()
        self.held = None
        self.drawer_contents[n].append(obj["label"])

        if not await self.go(high, ws):
            raise ToolError(f"The {obj['label']} is in drawer {n}, but the arm couldn't lift away from it.")
        return obj

    async def sort_into_drawers(self, groups: dict[int, list[int]]) -> dict:
        """Put objects away ({drawer: object ids}): each object goes into its drawer as soon as
        nothing is on top of it and its drawer is open or can be opened, then the drawers close and
        the arm goes home. The whole plan is checked before the first move; stops at the first failure."""
        ids = [i for n in groups for i in groups[n]]
        if not ids:
            raise ToolError("Tell me which objects go in which drawer.")
        if len(set(ids)) != len(ids):
            raise ToolError("Each object can only go in one drawer, once.")
        if self.held is not None:
            raise ToolError(f"I'm holding the {self.held['label']}. Put it down first.")
        todo = {n: [self.object(i) for i in groups[n]] for n in DRAWER_LAYOUT if groups.get(n)}
        for n in todo:
            if self.drawers[n] not in ("open", "closed"):
                raise self._drawer_unsure(n)
        steps = self._sort_plan(todo)

        done = {n: [] for n in todo}
        k = 0
        try:
            for step in steps:
                if step[0] == "put":
                    _, obj, n = step
                    k += 1
                    log(f"({k}/{len(ids)}) the {obj['label']} into drawer {n}")
                    await self.pick(obj["id"])
                    await self.put_in_drawer(n)
                    done[n].append(obj["label"])
                else:
                    await self.move_drawer(step[1], open_it=step[0] == "open")
        except ToolError as e:
            raise ToolError(f"{e} {self._sorted_so_far(done)}") from None

        if not await self.home_pos():
            log("Couldn't get back home after sorting.")
        log("Done.")
        return {"drawers": done}

    def _sort_plan(self, todo: dict[int, list[dict]]) -> list[tuple]:
        """sort_into_drawers' steps, worked out before anything moves: ("open", n), ("put", object, n)
        and ("close", n). Again and again the first object that's free (nothing left on top of it)
        goes in, opening its drawer first if nothing left on the table is in the drawer's way, and a
        drawer closes once its last object is in. So a thing in front of one drawer that goes in the
        other is put away before that drawer opens."""
        left = list(self.objects)                       # the table as the plan goes along
        waiting = [(o, n) for n, objs in todo.items() for o in objs]
        opened = [n for n in todo if self.drawers[n] == "open"]
        steps = []
        while waiting:
            problem = None
            for o, n in waiting:
                above = [a for a in self.on_top_of(o) if any(a is x for x in left)]
                if above:
                    problem = problem or ToolError(
                        f"The {o['label']} has the {above[0]['label']} on top of it. Take the "
                        f"{above[0]['label']} off first, or put it in a drawer too.")
                    continue
                if n not in opened:
                    try:
                        self._check_drawer_path(n, left)
                    except ToolError as e:
                        problem = problem or e
                        continue
                    steps.append(("open", n))
                    opened.append(n)
                steps.append(("put", o, n))
                left = [x for x in left if x is not o]
                waiting = [w for w in waiting if w[0] is not o]
                if not any(w[1] == n for w in waiting):
                    self._check_drawer_path(n, left)    # a drawer that was open already has to close too
                    steps.append(("close", n))
                    opened.remove(n)
                break
            else:
                raise problem
        return steps

    def _sorted_so_far(self, done: dict[int, list[str]]) -> str:
        parts = [f"drawer {n} got the {' and the '.join(labels)}" if labels else f"drawer {n} got nothing"
                 for n, labels in done.items()]
        still_open = [str(n) for n, s in self.drawers.items() if s == "open"]
        text = f"So far {'; '.join(parts)}."
        if still_open:
            text += f" Drawer {' and '.join(still_open)} {'is' if len(still_open) == 1 else 'are'} still open."
        return text
