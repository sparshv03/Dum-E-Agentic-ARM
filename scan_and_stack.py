import asyncio
import logging
import math
import os
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.proto.common import (
    Geometry,
    GeometriesInFrame,
    Pose,
    PoseInFrame,
    RectangularPrism,
    Vector3,
    WorldState,
)
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient

load_dotenv()

WORLD = "world"
ARM = "arm"
GRIPPER = "gripper"
CAM = "cam"
PCD_MARKER = b"DATA binary\n"

# Calibration: arm z that puts the gripper at real world z=0.
Z0_ARM = 180.0
PICK_ARM_Z = 180.0
TRAVEL_LIFT_MM = 100.0
PLACE_Z_OFFSET_MM = -5
MAX_GRIP_OPENING_MM = 80.0
PLACE_X = 250.0
PLACE_Y = 0.0
GRASP_YAW_OFFSET_DEG = 0.0
SQUARE_ASPECT = 1.1
OBSTACLE_INSET_MM = 5.0

GRIPPER_SPEED = 2000
GRIPPER_FORCE = 1

MIN_AREA_PX = 400
MAX_AREA_PX = 25000
MIN_OBJECT_HEIGHT_MM = 8.0
MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 2.0
MIN_CLUSTER_POINTS = 1

DOWN = Pose(o_x=0.0, o_y=0.0, o_z=-1.0, theta=0.0)
# HOME = Pose(x=150.0, y=0.0, z=450.0, o_x=0.3, o_y=0.0, o_z=-1.0, theta=0.0)
HOME = Pose(x=250.0, y=0.0, z=470.0, o_x=0, o_y=0.0, o_z=-1.0, theta=0.0)

COLORS = {
    "red": [((0, 60, 60), (10, 255, 255)), ((170, 60, 60), (179, 255, 255))],
    "yellow": [((20, 60, 60), (35, 255, 255))],
    "green": [((40, 60, 60), (85, 255, 255))],
    "blue": [((90, 60, 60), (135, 255, 255))],
}

LOG_DIR = Path("logs")
SINK: ContextVar = ContextVar("sink", default=None)


def make_session_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logger = logging.getLogger(f"scan_and_stack.session.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(LOG_DIR / f"session_{stamp}.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    return logger


def emit(msg: str) -> None:
    sink = SINK.get()
    if sink is None:
        print(msg)
        return
    to_terminal, logger = sink
    logger.info(msg)
    if to_terminal:
        print(msg)


HELP = """\
Commands:
  scan                  detect colored objects, print numbered list with world x/y/z
  stack i j k ...       run the listed picks/places in the background (stack at 250, 0)
  status                show whether a background stack is running and its progress
  stop                  cancel the background stack and stop the arm + gripper
  grip, toggle          toggle the gripper open/closed
  home                  move arm to the observation pose
  p, pose               print current arm world pose
  h, help               show this help
  q, quit, exit         exit
"""


async def connect() -> RobotClient:
    opts = RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"],
        api_key_id=os.environ["VIAM_API_KEY_ID"],
    )
    return await RobotClient.at_address(os.environ["VIAM_ADDRESS"], opts)


async def current_pose(motion: MotionClient, component: str) -> Pose:
    return (await motion.get_pose(component, WORLD)).pose


def parse_pcd(data: bytes) -> np.ndarray:
    body = data[data.index(PCD_MARKER) + len(PCD_MARKER):]
    return np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])


async def read_point_cloud(cam: Camera, attempts: int = 3) -> np.ndarray:
    last = None
    for _ in range(attempts):
        try:
            return parse_pcd((await cam.get_point_cloud(timeout=30))[0])
        except Exception as exc:
            last = exc
            await asyncio.sleep(1.0)
    raise last


async def cam_to_world(machine: RobotClient):
    async def probe(x, y, z):
        r = await machine.transform_pose(PoseInFrame(reference_frame=CAM, pose=Pose(x=x, y=y, z=z)), WORLD)
        return np.array([r.pose.x, r.pose.y, r.pose.z])

    o = await probe(0.0, 0.0, 0.0)
    ex = await probe(1000.0, 0.0, 0.0)
    ey = await probe(0.0, 1000.0, 0.0)
    ez = await probe(0.0, 0.0, 1000.0)
    m = np.column_stack([(ex - o) / 1000.0, (ey - o) / 1000.0, (ez - o) / 1000.0])
    return m, o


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


async def scan_objects(machine: RobotClient, cam: Camera, cam_map) -> list:
    matrix, origin = cam_map if cam_map else await cam_to_world(machine)
    props = await cam.get_properties()
    k = props.intrinsic_parameters

    images, _ = await cam.get_images()
    color_bytes = None
    for im in images:
        if im.mime_type.startswith("image/jpeg") or im.mime_type == "image/png":
            color_bytes = im.data

    if color_bytes is None:
        emit("Camera did not return a color image.")
        return []

    bgr = cv2.imdecode(np.frombuffer(color_bytes, np.uint8), cv2.IMREAD_COLOR)
    height, width = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    points = await read_point_cloud(cam)
    z = points["z"]
    valid = np.isfinite(z) & (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)
    local = np.column_stack([points["x"][valid], points["y"][valid], points["z"][valid]]) * 1000.0
    world = local @ matrix.T + origin
    board_z = float(np.median(world[:, 2]))
    u = np.round(k.focal_x_px * local[:, 0] / local[:, 2] + k.center_x_px).astype(int)
    v = np.round(k.focal_y_px * local[:, 1] / local[:, 2] + k.center_y_px).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)

    objects = []
    for color, ranges in COLORS.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_AREA_PX or area > MAX_AREA_PX:
                continue
            region = np.zeros(hsv.shape[:2], np.uint8)
            cv2.drawContours(region, [contour], -1, 255, -1)
            selected = inside & (region[v, u] > 0)
            if int(selected.sum()) < MIN_CLUSTER_POINTS:
                continue
            pts = world[selected]
            top_z = float(np.percentile(pts[:, 2], 90))
            if top_z < board_z + MIN_OBJECT_HEIGHT_MM:
                continue
            base_shape = shape_name(contour, area)
            x = float(np.median(pts[:, 0]))
            y = float(np.median(pts[:, 1]))
            _, (rect_w, rect_h), angle = cv2.minAreaRect(contour)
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
            objects.append({
                "label": f"{color} {shape}",
                "shape": shape,
                "x": x,
                "y": y,
                "z": top_z,
                "height": height,
                "yaw": yaw,
                "long_mm": long_mm,
                "short_mm": short_mm,
                "area": float(area),
            })
    objects.sort(key=lambda o: o["area"], reverse=True)
    return objects, board_z


def down_pose(x: float, y: float, z: float, theta: float = 0.0) -> Pose:
    return Pose(x=x, y=y, z=z, o_x=DOWN.o_x, o_y=DOWN.o_y, o_z=DOWN.o_z, theta=theta)


def norm_theta(deg: float) -> float:
    return ((deg + 90.0) % 180.0) - 90.0


def pick_thetas(obj: dict) -> list:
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


def build_world_state(objects: list, active, stack_boxes: list):
    geoms = []
    for i in active:
        o = objects[i]
        geoms.append(box_geometry(
            Pose(x=o["x"], y=o["y"], z=o["z"] - o["height"] / 2.0, o_x=0.0, o_y=0.0, o_z=1.0, theta=o["yaw"]),
            (o["long_mm"], o["short_mm"], o["height"]), f"{o['label']} #{i}"))
    for k, s in enumerate(stack_boxes):
        geoms.append(box_geometry(
            Pose(x=PLACE_X, y=PLACE_Y, z=s["base_z"] + s["height"] / 2.0, o_x=0.0, o_y=0.0, o_z=1.0, theta=0.0),
            (s["long_mm"], s["short_mm"], s["height"]), f"{s['label']} stack{k}"))
    if not geoms:
        return None
    return WorldState(obstacles=[GeometriesInFrame(reference_frame=WORLD, geometries=geoms)])


async def go(motion: MotionClient, pose: Pose, world_state=None) -> bool:
    emit(f"Moving arm to x={pose.x:.1f} y={pose.y:.1f} z={pose.z:.1f}")
    try:
        ok = await motion.move(ARM, PoseInFrame(reference_frame=WORLD, pose=pose), world_state)
    except Exception as exc:
        emit(f"Motion error: {exc}")
        return False
    if not ok:
        emit("Motion planner failed.")
    return ok


async def configure_gripper(gripper: Gripper) -> None:
    for command in ({"set_gripper_speed": GRIPPER_SPEED}, {"set_gripper_torque": GRIPPER_FORCE}):
        try:
            await gripper.do_command(command)
        except Exception:
            pass


async def toggle_gripper(gripper: Gripper) -> None:
    position = None
    try:
        position = (await gripper.do_command({"get": True})).get("pos")
    except Exception:
        pass
    if position is not None and position < 400:
        await gripper.open()
        emit("Gripper opened.")
    else:
        emit(f"Grab: {await gripper.grab()}")


async def scan(machine: RobotClient, motion: MotionClient, cam: Camera, state: dict) -> None:
    await go(motion, HOME)
    state["cam_map"] = await cam_to_world(machine)
    objects, board_z = await scan_objects(machine, cam, state["cam_map"])
    state["objects"] = objects
    state["board_z"] = board_z
    if not objects:
        emit("No objects detected.")
        return
    emit(f"board z (frame)={board_z:.1f}")
    for i, obj in enumerate(objects):
        emit(f"  [{i}] {obj['label']:16} x={obj['x']:.1f} y={obj['y']:.1f} z={obj['z'] - board_z:.1f} "
              f"(h={obj['height']:.1f}) yaw={obj['yaw']:.1f} {obj['long_mm']:.0f}x{obj['short_mm']:.0f}")


async def stack(machine: RobotClient, motion: MotionClient, cam: Camera, gripper: Gripper, state: dict, indices: list) -> None:
    objects = state.get("objects") or []
    if not objects:
        emit("Run 'scan' first.")
        return
    stack_h = 0.0
    active = set(range(len(objects)))
    stack_boxes = []
    await gripper.open()

    for done, index in enumerate(indices):
        obj = objects[index]
        state["progress"] = (done + 1, len(indices), obj["label"])
        pick_z = PICK_ARM_Z
        place_z = Z0_ARM + stack_h
        ws = build_world_state(objects, active - {index}, stack_boxes)
        ws_place = build_world_state(objects, active - {index}, [])
        place_high = place_z + TRAVEL_LIFT_MM + PLACE_Z_OFFSET_MM
        thetas = pick_thetas(obj)
        primary = thetas[0]
        emit(f"[{index}] {obj['label']}")
        emit(f"PICK  x={obj['x']:.1f} y={obj['y']:.1f} z={pick_z:.1f} theta={primary:.1f}")
        emit(f"PLACE x={PLACE_X:.1f} y={PLACE_Y:.1f} z={place_z:.1f} theta=0.0")

        await gripper.open()
        picked = False
        for theta in thetas:
            emit(f"Attempting grip theta={theta:.1f}")
            if not await go(motion, down_pose(obj["x"], obj["y"], pick_z + TRAVEL_LIFT_MM, theta), ws):
                continue
            if not await go(motion, down_pose(obj["x"], obj["y"], pick_z, theta), ws):
                await go(motion, down_pose(obj["x"], obj["y"], pick_z + TRAVEL_LIFT_MM, theta), ws)
                continue
            if not (await gripper.grab()):
                emit("Empty grab; retrying other orientation.")
                await go(motion, down_pose(obj["x"], obj["y"], pick_z + TRAVEL_LIFT_MM, theta), ws)
                continue
            await asyncio.sleep(0.3)
            await go(motion, down_pose(obj["x"], obj["y"], pick_z + TRAVEL_LIFT_MM, theta), ws)
            picked = True
            break
        if not picked:
            emit("Pick failed for all grip orientations.")
            return
        emit(f"Gripped at theta={theta:.1f}")

        if not await go(motion, down_pose(PLACE_X, PLACE_Y, place_high, 0.0), ws_place):
            emit("Failed at place approach.")
            return
        if not await go(motion, down_pose(PLACE_X, PLACE_Y, place_z + PLACE_Z_OFFSET_MM, 0.0), ws_place):
            emit("Failed at place descend.")
            return
        await gripper.open()
        emit("Released.")
        await asyncio.sleep(0.3)

        if not await go(motion, down_pose(PLACE_X, PLACE_Y, place_high, 0.0), ws_place):
            emit("Failed at place retreat.")
            return

        stack_h += obj["height"]
        active.discard(index)
        stack_boxes.append({"base_z": Z0_ARM + stack_h - obj["height"], "height": obj["height"],
                            "long_mm": obj["long_mm"], "short_mm": obj["short_mm"], "label": obj["label"]})
        emit(f"Stack height h={stack_h:.1f} -> next place z={Z0_ARM + stack_h:.1f}")

    await go(motion, HOME, build_world_state(objects, active, stack_boxes))
    emit("Done.")


async def run_stack(machine: RobotClient, motion: MotionClient, cam: Camera, gripper: Gripper,
                    arm: Arm, state: dict, indices: list) -> None:
    token = SINK.set((False, state["logger"]))
    try:
        await stack(machine, motion, cam, gripper, state, indices)
        emit("Stack complete.")
    except asyncio.CancelledError:
        emit("Stack cancelled by user.")
        raise
    except Exception as exc:
        emit(f"Stack error: {exc}")
    finally:
        state["task"] = None
        state["progress"] = None
        SINK.reset(token)


async def repl() -> None:
    async with await connect() as machine:
        motion = MotionClient.from_robot(machine, "builtin")
        arm = Arm.from_robot(machine, ARM)
        cam = Camera.from_robot(machine, CAM)
        gripper = Gripper.from_robot(machine, GRIPPER)
        logger = make_session_logger()
        SINK.set((True, logger))
        await configure_gripper(gripper)
        await gripper.open()
        state = {"objects": [], "cam_map": None, "task": None, "progress": None, "logger": logger}
        emit("Connected.")
        emit(HELP)

        async def stop_task() -> bool:
            task = state.get("task")
            if task is None:
                return False
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await arm.stop()
            await gripper.stop()
            return True

        try:
            while True:
                try:
                    line = await asyncio.to_thread(input, "scan> ")
                except (EOFError, KeyboardInterrupt):
                    emit("")
                    break
                command = line.strip()
                if not command:
                    continue
                parts = command.split()
                name = parts[0].lower()
                try:
                    if name in ("q", "quit", "exit"):
                        break
                    if name in ("h", "help"):
                        emit(HELP)
                    elif name == "home":
                        if state["task"] is not None:
                            emit("Stack running; wait or 'stop' first.")
                        else:
                            await go(motion, HOME)
                    elif name in ("p", "pose"):
                        pose = await current_pose(motion, ARM)
                        emit(f'arm pose: {{"x":{pose.x},"y":{pose.y},"z":{pose.z},'
                              f'"oX":{pose.o_x},"oY":{pose.o_y},"oZ":{pose.o_z},"theta":{pose.theta}}}')
                    elif name == "scan":
                        if state["task"] is not None:
                            emit("Stack running; wait or 'stop' first.")
                        else:
                            await scan(machine, motion, cam, state)
                    elif name in ("grip", "toggle"):
                        await toggle_gripper(gripper)
                    elif name == "status":
                        if state["task"] is None:
                            emit("Idle.")
                        else:
                            progress = state.get("progress")
                            emit(f"Running {progress[0]}/{progress[1]} {progress[2]}" if progress else "Running.")
                    elif name == "stop":
                        emit("Stopped." if await stop_task() else "No stack running.")
                    elif name == "stack":
                        if state["task"] is not None:
                            emit("A stack is already running.")
                        elif len(parts) < 2:
                            emit("Usage: stack i j k ...")
                        else:
                            indices = [int(p) for p in parts[1:]]
                            if any(i < 0 or i >= len(state["objects"]) for i in indices):
                                emit("Index out of range. Run 'scan' first.")
                            else:
                                state["task"] = asyncio.create_task(
                                    run_stack(machine, motion, cam, gripper, arm, state, indices))
                                emit(f"Stacking {indices}; logs -> {logger.handlers[0].baseFilename}")
                    else:
                        emit("Unknown command. Type 'help'.")
                except Exception as exc:
                    emit(f"Error: {exc}")
        finally:
            if state.get("task") is not None:
                await stop_task()


if __name__ == "__main__":
    asyncio.run(repl())