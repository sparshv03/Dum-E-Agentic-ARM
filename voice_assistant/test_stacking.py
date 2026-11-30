"""
test_stacking.py - try stacking without talking to the assistant.

    python test_stacking.py                          offline: made-up table, nothing connects
    python test_stacking.py safe                     real camera scan; the arm only pretends
    python test_stacking.py live                     the arm really stacks (asks first)
    python test_stacking.py safe --ids 2 0 1         these objects, bottom first
    python test_stacking.py safe --ai "stack the blocks"    the whole AI path: router -> task -> tools

Without --ai it calls the same tools the AI would (scan_scene, then stack_objects),
so problems show up here before anyone has to talk to the robot. Without --ids it
picks like the AI is told to: widest (by the shorter side) at the bottom, no round objects.
"""
import argparse
import asyncio
import importlib
import json
import os
import sys

import config
from robot_tools import connect_robot, run_in_order

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def use_camera_feed_credentials():
    """Like the dashboard: fill in any Viam credential config.py left empty from camera_feed.py (both read the VIAM_* environment variables)."""
    sys.path.insert(0, ROOT)
    import camera_feed
    config.VIAM_ADDRESS = config.VIAM_ADDRESS or camera_feed.MACHINE_ADDRESS
    config.VIAM_API_KEY = config.VIAM_API_KEY or camera_feed.API_KEY
    config.VIAM_API_KEY_ID = config.VIAM_API_KEY_ID or camera_feed.API_KEY_ID


def confirm(robot) -> bool:
    return not robot.can_move or input("The arm will really move. Type yes to go on: ").strip().lower() == "yes"


async def call(robot, name: str, **args) -> dict:
    [(result, failed)] = await run_in_order(robot, [(name, args)], {name})
    if failed:
        raise SystemExit(f"{name} failed: {result['error']}")
    return result


async def stack_directly(robot, ids: list[int] | None):
    scene = await call(robot, "scan_scene")
    print(f"\nTable: {scene['summary']}")
    for o in scene["objects"]:
        print(f"  #{o['id']} {o['color']:6} {o['shape']:9} x {o['x_mm']:6.1f}  y {o['y_mm']:6.1f}  "
              f"{o['height_mm']:5.1f} mm tall  {o['size_mm'][0]}x{o['size_mm'][1]} mm")
    if not ids:
        blocks = [o for o in scene["objects"] if o["shape"] != "cylinder"]
        ids = [o["id"] for o in sorted(blocks, key=lambda o: (o["size_mm"][1], o["size_mm"][0]), reverse=True)]
    if not ids:
        print("Nothing to stack.")
        return
    print(f"\nStacking {ids}, bottom first.")
    if not confirm(robot):
        print("Not moving.")
        return
    print(json.dumps(await call(robot, "stack_objects", object_ids=ids), indent=2))


async def stack_with_ai(robot, command: str, provider: str):
    agent = importlib.import_module(f"{provider}_api").RobotAgent(robot)
    if not confirm(robot):
        print("Not moving.")
        return

    async def say(text: str):
        print(f"Robot: {text}")

    print(f"\nYou: {command}")
    await agent.respond(command, say)


async def main(args):
    if args.mode != "offline":
        use_camera_feed_credentials()
    robot = await connect_robot(args.mode)
    print(f"[robot] mode: {robot.mode}")
    try:
        if args.ai:
            await stack_with_ai(robot, args.ai, args.provider)
        else:
            await stack_directly(robot, args.ids)
    finally:
        if robot.can_move:
            await robot.stop()
        await robot.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Try the stacking pipeline.")
    p.add_argument("mode", nargs="?", default="offline", choices=("offline", "safe", "live"))
    p.add_argument("--ids", type=int, nargs="+", help="object ids from the scan, bottom first")
    p.add_argument("--ai", metavar="COMMAND", help='go through the AI, e.g. --ai "stack the blocks"')
    p.add_argument("--provider", choices=("opencode", "gemini", "claude"), default=config.LLM_PROVIDER)
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        print("\nstopped")
