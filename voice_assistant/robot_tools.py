"""
robot_tools.py - everything the AI (OpenCode, Gemini or Claude) can do to the robot.

Each tool is an async function marked with @tool. The decorator records its
description and parameters so the AI can be told about it. The AI sees a
tool only when it's switched on in config.TOOLS_ENABLED *and* listed under the
current task in tasks.json.

The arm skills behind the tools - home_pos, the scan, pick, place and stack, and
the drawer moves from drawer.py - live in tools.py. This file describes them to
the AI and checks what it asks for.

Adding a tool:

    @tool("One sentence telling the AI what this does and when to use it.",
          params={"height_mm": number("How high to lift, in mm")},
          moves_robot=True)
    async def lift(robot: RobotContext, height_mm: float):
        pose = await robot.get_pose()
        ...
        return {"lifted_mm": height_mm}      # anything JSON-serialisable

then add  "lift": True  to config.TOOLS_ENABLED, and "lift" to the "tools" of
every task in tasks.json that should use it.

Raise ToolError("...") for problems the AI should explain to the person
(out of reach, nothing detected...). Tools talk to hardware only through
RobotContext and its robot.cell (a tools.Workcell), which is what makes the
offline/safe modes work.

This file doesn't know which AI is driving it: opencode_api.py, claude_api.py and gemini_api.py
both use tools_for(), system_prompt() and run_in_order() from here.
"""
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import config
from tools import (DRAWER_LAYOUT, HOME, STACK_X, STACK_Y, ToolError, Workcell, unit_front_x,
                   unit_span_y)

POSE_KEYS = ("x", "y", "z", "o_x", "o_y", "o_z", "theta")


# ------------------------------------------------------------------ registry
@dataclass
class Tool:
    name: str
    description: str
    params: dict
    fn: Callable[..., Awaitable[Any]]
    moves_robot: bool


REGISTRY: dict[str, Tool] = {}


def tool(description: str, params: dict | None = None, moves_robot: bool = False):
    def register(fn):
        REGISTRY[fn.__name__] = Tool(fn.__name__, description, params or {}, fn, moves_robot)
        return fn
    return register


# small helpers so parameter lists stay readable
def number(description: str) -> dict:
    return {"type": "number", "description": description}


def integer(description: str) -> dict:
    return {"type": "integer", "description": description}


def integers(description: str) -> dict:
    return {"type": "array", "items": {"type": "integer"}, "description": description}


def text(description: str) -> dict:
    return {"type": "string", "description": description}


def check_tool_config():
    for name in config.TOOLS_ENABLED:
        if name not in REGISTRY:
            print(f"[tools] config.TOOLS_ENABLED lists '{name}' but robot_tools.py has no such tool")
    for name in REGISTRY:
        if name not in config.TOOLS_ENABLED:
            print(f"[tools] '{name}' is defined but not in config.TOOLS_ENABLED, so the AI can't use it")


def tools_for(names: list[str]) -> list[Tool]:
    """The tools out of `names` (a task's tool list) that are switched on in config."""
    return [REGISTRY[n] for n in names if n in REGISTRY and config.TOOLS_ENABLED.get(n)]


async def run_tool(robot: "RobotContext", name: str, args: dict,
                   allowed: set[str]) -> tuple[dict, bool]:
    """Run one tool call. Returns (result, is_error); on error the result is {"error": "..."}."""
    t = REGISTRY.get(name)
    if t is None or name not in allowed:
        return {"error": f"No tool called {name}."}, True
    try:
        result = await t.fn(robot, **args)
    except ToolError as e:
        return {"error": str(e)}, True
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}, True
    if robot.mode == "offline" or (t.moves_robot and not robot.can_move):
        result = {"simulated": True, **result}
    return json.loads(json.dumps(result, default=str)), False   # plain JSON types only


async def run_in_order(robot: "RobotContext", calls: list[tuple[str, dict]],
                       allowed: set[str]) -> list[tuple[dict, bool]]:
    """Run tool calls one at a time, in the order the AI gave them. Only tools in `allowed`
    (the current task's) run. After a failure the rest are skipped, so e.g. the gripper
    doesn't close if the move before it was refused."""
    results, failed = [], False
    for name, args in calls:
        if failed:
            results.append(({"error": "Skipped because an earlier action failed."}, True))
            continue
        print(f"  [tool] {name}({json.dumps(args)})")
        result, failed = await run_tool(robot, name, args, allowed)
        shown = json.dumps(result)
        print(f"  [tool]   -> {shown if len(shown) < 300 else shown[:300] + ' ...'}")
        results.append((result, failed))
    return results


# ------------------------------------------------------------ system prompt
MODE_NOTES = {
    "offline": ("The robot is not connected (offline test mode). Every tool result is simulated "
                'and marked "simulated": true; nothing physical happens. Mention this once if '
                "it matters, not every time."),
    "safe": ("Safe mode: camera and position readings are real, but motion is simulated and "
             'marked "simulated": true, so the arm does not actually move. Mention this once '
             "if it matters, not every time."),
    "live": "",
}


def system_prompt(mode: str, task) -> str:
    """config.SYSTEM_PROMPT plus the current task's instructions (a tasks.Task) and the
    facts about this robot setup."""
    limits = ", ".join(f"{axis} from {lo} to {hi}"
                       for axis, (lo, hi) in config.WORKSPACE_LIMITS.items())
    lo_y, hi_y = unit_span_y()
    setup = (f"Positions are in millimetres in the world frame, which the arm and the camera share. "
             f"{config.FRAME_DESCRIPTION} z = 0 is the table top.\n"
             f"scan_scene gives each object's centre on the table (x_mm, y_mm), its height_mm and its "
             f"footprint size_mm. Use those numbers for pick_object and place_object; the _px values "
             f"only say where it appears in the camera picture.\n"
             f"The stacking spot, where stack_objects builds towers, is x {STACK_X:.0f}, y {STACK_Y:.0f}.\n"
             f"At the far end of the table stands a drawer unit, its front at about x {unit_front_x():.0f} "
             f"from y {lo_y:.0f} to {hi_y:.0f}: three drawers side by side, each with a small red ball "
             f"knob. You can open and close drawer 1 (y {DRAWER_LAYOUT[1]['y']:.0f}) and drawer 2 "
             f"(y {DRAWER_LAYOUT[2]['y']:.0f}); the middle one isn't used. The unit and its knobs are not "
             f"objects: scan_scene leaves them out and says whether each drawer is open.\n"
             f"Safe workspace (mm): {limits}. A single move_arm_to or move_arm_by can be at most "
             f"{config.MAX_MOVE_MM} mm.\n"
             f"{MODE_NOTES[mode]}")
    return (f"{config.SYSTEM_PROMPT}\n\n"
            f"<task name=\"{task.name}\">\n{task.description}\n\n{task.instructions}\n</task>\n\n"
            f"<robot_setup>\n{setup.strip()}\n</robot_setup>")


# ------------------------------------------------------------ robot handle
class RobotContext:
    """The tools' only way to touch hardware. Decides what is real and what is pretend:

    offline - nothing is connected; a pretend arm and a made-up table stand in
    safe     - reads (camera, arm position) are real; motion is skipped
    live     - everything is real

    robot.cell (tools.Workcell) does the work and remembers where everything on the table is.
    """

    def __init__(self, mode: str, machine=None):
        self.mode = mode
        self.machine = machine
        self.connected = machine is not None
        self.can_move = mode == "live"
        self.cell = Workcell(machine, can_move=self.can_move, arm=config.ARM_NAME,
                             gripper=config.GRIPPER_NAME, camera=config.CAMERA_NAME)
        self.arm = self.cell.arm    # the dashboard asks it whether it's moving

    async def get_pose(self) -> dict:
        p = await self.cell.get_pose()
        return {k: round(getattr(p, k), 2) for k in POSE_KEYS}

    async def stop(self):
        await self.cell.stop()

    async def close(self):
        if self.machine is not None:
            await self.machine.close()


async def connect_robot(mode: str = config.ROBOT_MODE) -> RobotContext:
    if mode == "offline":
        return RobotContext(mode)
    if mode not in ("safe", "live"):
        raise ValueError(f"ROBOT_MODE must be offline, safe or live, not {mode!r}")
    if not (config.VIAM_ADDRESS and config.VIAM_API_KEY and config.VIAM_API_KEY_ID):
        raise SystemExit("Set VIAM_ADDRESS, VIAM_API_KEY and VIAM_API_KEY_ID (or use ROBOT_MODE = 'offline').")
    from viam.robot.client import RobotClient
    opts = RobotClient.Options.with_api_key(api_key=config.VIAM_API_KEY,
                                            api_key_id=config.VIAM_API_KEY_ID)
    print(f"[robot] connecting to {config.VIAM_ADDRESS} ...")
    return RobotContext(mode, await RobotClient.at_address(config.VIAM_ADDRESS, opts))


# ----------------------------------------------------------------- helpers
def xyz(pose: dict) -> dict:
    return {k: round(pose[k], 1) for k in ("x", "y", "z")}


def check_move(current: dict, target: dict):
    for axis, (lo, hi) in config.WORKSPACE_LIMITS.items():
        if not lo <= target[axis] <= hi:
            raise ToolError(f"{axis} = {target[axis]:.0f} mm is outside the safe workspace "
                            f"({lo} to {hi} mm).")
    dist = math.dist([current[k] for k in "xyz"], [target[k] for k in "xyz"])
    if dist > config.MAX_MOVE_MM:
        raise ToolError(f"That move is {dist:.0f} mm, over the {config.MAX_MOVE_MM} mm limit for "
                        f"one move. Check the distance with the person; if they confirm, "
                        f"move in steps of at most {config.MAX_MOVE_MM} mm.")


def check_reach(x: float, y: float):
    for axis, value in (("x", x), ("y", y)):
        lo, hi = config.WORKSPACE_LIMITS[axis]
        if not lo <= value <= hi:
            raise ToolError(f"{axis} = {value:.0f} mm is outside the safe workspace ({lo} to {hi} mm).")


async def move(robot: RobotContext, target: dict):
    if not await robot.cell.move_to(target):
        raise ToolError("The arm couldn't find a safe way to get there.")


def name_of(o: dict) -> str:
    return f"{o['label']} (id {o['id']})"


def describe(robot: RobotContext, o: dict, pixels: bool = False) -> dict:
    """An object as the AI sees it: where it is in world mm. With pixels=True also where it is
    in the camera picture, which the dashboard draws."""
    d = {"id": o["id"], "color": o["color"], "shape": o["shape"],
         "x_mm": round(o["x"], 1), "y_mm": round(o["y"], 1), "height_mm": round(o["height"], 1),
         "size_mm": [round(o["long_mm"]), round(o["short_mm"])], "top_area_mm2": round(o["area_mm2"])}
    if o["base_h"] > 0:
        below = robot.cell.below(o)
        d["on_top_of"] = name_of(below) if below else f"something {o['base_h']:.0f} mm tall"
    if pixels:
        d.update(center_px=o["center_px"], bbox=o["bbox"], angle_deg=o["angle_deg"])
    return d


def table(robot: RobotContext) -> list[dict]:
    if robot.cell.image_size is None:
        raise ToolError("I haven't looked at the table yet. Call scan_scene first.")
    return robot.cell.objects


def drawers(robot: RobotContext) -> dict:
    """Each drawer as the AI sees it: whether it's open, what it put in there, and what the camera
    saw inside it if it was open at the last scan."""
    cell = robot.cell
    report = {}
    for n, state in cell.drawers.items():
        d = {"state": state, "you_put_in": list(cell.drawer_contents[n])}
        if cell.seen_in_drawers[n]:
            d["seen_inside"] = list(cell.seen_in_drawers[n])
        report[str(n)] = d
    return report


def check_drawer(drawer) -> int:
    n = int(drawer)
    if n not in DRAWER_LAYOUT:
        raise ToolError(f"There's no drawer {n} I can use, only drawer 1 and drawer 2.")
    return n


# ------------------------------------------------------------------- tools
@tool("Move the arm to its home pose and look at the table with the camera on the arm. Returns "
      "every coloured object with an id, colour, shape, its centre on the table (x_mm, y_mm), "
      "height_mm and footprint size_mm (long and short side), and for each drawer whether it's open "
      "and what's in it. The drawer unit and its red knobs are left out of the objects. Object ids "
      "are only valid until the next scan. Takes about ten seconds.")
async def scan_scene(robot: RobotContext):
    objects = await robot.cell.scan()
    counts = Counter(o["label"] for o in objects)
    summary = ", ".join(f"{n}x {label}" for label, n in counts.items()) or "no objects"
    states = ", ".join(f"drawer {n} {s}" for n, s in robot.cell.drawers.items())
    scene = {"summary": f"{summary}; {states}",
             "image_size_px": robot.cell.image_size,
             "objects": [describe(robot, o, pixels=True) for o in objects],
             "drawers": drawers(robot)}
    if robot.cell.held is not None:
        scene["holding"] = robot.cell.held["label"]
    return scene


SHAPE_WORDS = {"square": "cube", "rectangle": "cuboid", "circle": "cylinder", "round": "cylinder"}


@tool("List the objects from the most recent scan_scene that match a colour and a shape, with "
      "where they are now. Pass 'any' for either one to match everything, e.g. colour 'red' and "
      "shape 'any' for all red objects.",
      params={"color": text("red, yellow, green, blue, or any"),
              "shape": text("cube, cuboid, cylinder, triangle, polygon, or any")})
async def find_objects(robot: RobotContext, color: str, shape: str):
    color, shape = color.strip().lower(), shape.strip().lower()
    shape = SHAPE_WORDS.get(shape, shape)
    matches = [describe(robot, o) for o in table(robot)
               if color in ("any", o["color"]) and shape in ("any", o["shape"])]
    return {"count": len(matches), "objects": matches}


@tool("Get the gripper's current position in millimetres (world frame) and its orientation.")
async def get_arm_position(robot: RobotContext):
    return await robot.get_pose()


@tool("Move the gripper to an absolute position in millimetres (world frame), keeping its "
      "current orientation.",
      params={"x": number("Target x in mm"),
              "y": number("Target y in mm"),
              "z": number("Target z (height) in mm")},
      moves_robot=True)
async def move_arm_to(robot: RobotContext, x: float, y: float, z: float):
    current = await robot.get_pose()
    target = {**current, "x": x, "y": y, "z": z}
    check_move(current, target)
    await move(robot, target)
    return {"moved_to": xyz(target)}


@tool("Move the gripper relative to where it is now, in millimetres, keeping its orientation. "
      "Use this for requests like 'move left 5 cm' or 'go up a bit'. Pass 0 for axes that "
      "shouldn't change.",
      params={"dx": number("Change in x, mm"),
              "dy": number("Change in y, mm"),
              "dz": number("Change in z (height), mm")},
      moves_robot=True)
async def move_arm_by(robot: RobotContext, dx: float, dy: float, dz: float):
    current = await robot.get_pose()
    target = {**current, "x": current["x"] + dx, "y": current["y"] + dy, "z": current["z"] + dz}
    check_move(current, target)
    await move(robot, target)
    return {"moved_from": xyz(current), "moved_to": xyz(target)}


@tool("Move the arm to its home pose: up above the table, gripper pointing straight down, camera "
      "seeing the whole table. scan_scene and stack_objects go there by themselves.",
      moves_robot=True)
async def home_pos(robot: RobotContext):
    if not await robot.cell.home_pos():
        raise ToolError("The arm couldn't find a safe way back home.")
    return {"moved_to": {"x": HOME.x, "y": HOME.y, "z": HOME.z}}


@tool("Open the gripper, releasing whatever it's holding.", moves_robot=True)
async def open_gripper(robot: RobotContext):
    dropped = await robot.cell.release()
    if dropped is None:
        return {"gripper": "open"}
    return {"gripper": "open", "dropped": dropped["label"],
            "note": "It fell wherever the arm was. Scan again to see where it landed."}


@tool("Close the gripper to grab whatever is between its fingers. Reports whether it's now "
      "holding something. To pick up an object from the scan, use pick_object instead.",
      moves_robot=True)
async def close_gripper(robot: RobotContext):
    return {"holding_something": await robot.cell.grab()}


@tool("Immediately stop the arm and gripper.")
async def stop_robot(robot: RobotContext):
    await robot.stop()
    return {"stopped": True}


@tool("Pick up an object from the most recent scan_scene, by its id: the arm goes above it, "
      "down, grips it (trying other grip angles if one fails) and lifts it. Put it down with "
      "place_object.",
      params={"object_id": integer("Object id from scan_scene")},
      moves_robot=True)
async def pick_object(robot: RobotContext, object_id: int):
    obj = robot.cell.object(int(object_id))
    check_reach(obj["x"], obj["y"])
    await robot.cell.pick(obj["id"])
    return {"picked": obj["label"], "from_mm": [round(obj["x"], 1), round(obj["y"], 1)]}


@tool("Put down the object you're holding at a spot in millimetres (same coordinates as "
      "scan_scene). If an object or a stack is at that spot, it goes on top, centred: to put it on "
      "an object, pass that object's x_mm and y_mm. Anywhere else, leave about one object width "
      "of space from other objects.",
      params={"x_mm": number("Target x in mm"), "y_mm": number("Target y in mm")},
      moves_robot=True)
async def place_object(robot: RobotContext, x_mm: float, y_mm: float):
    check_reach(x_mm, y_mm)
    placed = await robot.cell.place(x_mm, y_mm)
    return {"placed": placed["object"]["label"], "at_mm": [round(placed["x"], 1), round(placed["y"], 1)],
            "on": name_of(placed["on"]) if placed["on"] else "table"}


@tool("Build a tower at the stacking spot from objects in the most recent scan_scene, with the "
      "tested stacking routine: each object in turn is picked up and put on top of the one "
      "before, then the arm goes home. Give the ids bottom first. Takes a minute or more, and "
      "stops at the first pick or place that fails.",
      params={"object_ids": integers("Object ids from scan_scene, bottom of the stack first")},
      moves_robot=True)
async def stack_objects(robot: RobotContext, object_ids: list[int]):
    ids = [int(i) for i in object_ids]
    for i in ids:
        obj = robot.cell.object(i)
        check_reach(obj["x"], obj["y"])
    done = await robot.cell.stack(ids)
    result = {"stacked_bottom_to_top": [o["label"] for o in done["stacked"]],
              "at_mm": [STACK_X, STACK_Y], "height_mm": round(done["height_mm"], 1)}
    if done["built_on"]:
        result["on_top_of"] = [name_of(o) for o in done["built_on"]]
    return result


@tool("Open drawer 1 or drawer 2 of the drawer unit: the arm takes hold of its knob, pulls the drawer "
      "out and lets go. The gripper has to be empty. Needs a scan_scene first, which shows whether "
      "the drawer is already open.",
      params={"drawer": integer("1 or 2")},
      moves_robot=True)
async def open_drawer(robot: RobotContext, drawer: int):
    n = check_drawer(drawer)
    if not await robot.cell.move_drawer(n, open_it=True):
        return {"drawer": n, "state": "open", "note": "It was already open."}
    return {"drawer": n, "state": "open"}


@tool("Close drawer 1 or drawer 2 by pushing its knob back in. The gripper has to be empty.",
      params={"drawer": integer("1 or 2")},
      moves_robot=True)
async def close_drawer(robot: RobotContext, drawer: int):
    n = check_drawer(drawer)
    if not await robot.cell.move_drawer(n, open_it=False):
        return {"drawer": n, "state": "closed", "note": "It was already closed."}
    return {"drawer": n, "state": "closed"}


@tool("Drop the object you're holding into drawer 1 or drawer 2, from just above it. The drawer has "
      "to be open (open_drawer, done before picking the object up) and you have to be holding the "
      "object (pick_object).",
      params={"drawer": integer("1 or 2")},
      moves_robot=True)
async def put_in_drawer(robot: RobotContext, drawer: int):
    n = check_drawer(drawer)
    obj = await robot.cell.put_in_drawer(n)
    return {"put": obj["label"], "drawer": n, "drawer_now_has": list(robot.cell.drawer_contents[n])}


@tool("Put objects from the most recent scan_scene away into the two drawers: it opens the drawers it "
      "needs, picks up each object and drops it into its drawer, closes the drawers and takes the arm "
      "home. Give the object ids for each drawer; an empty list leaves that drawer alone. An object "
      "standing in front of a drawer is in that drawer's way, but it can go in the other drawer: it's "
      "put away before the blocked drawer opens. Takes a few minutes, and stops at the first step that "
      "fails.",
      params={"drawer_1_ids": integers("Object ids from scan_scene to put in drawer 1"),
              "drawer_2_ids": integers("Object ids from scan_scene to put in drawer 2")},
      moves_robot=True)
async def sort_into_drawers(robot: RobotContext, drawer_1_ids: list[int], drawer_2_ids: list[int]):
    groups = {1: [int(i) for i in drawer_1_ids], 2: [int(i) for i in drawer_2_ids]}
    for ids in groups.values():
        for i in ids:
            obj = robot.cell.object(i)
            check_reach(obj["x"], obj["y"])
    done = await robot.cell.sort_into_drawers(groups)
    return {**{f"drawer_{n}": done["drawers"].get(n, []) for n in groups},
            "note": "The drawers are closed again and the arm is home."}
