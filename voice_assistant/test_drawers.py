"""
test_drawers.py - try the drawer unit without talking to the assistant.

    python test_drawers.py                        offline: made-up table, nothing connects
    python test_drawers.py safe                   real camera scan: the objects, and each drawer's state
    python test_drawers.py safe sort              the whole sort, but the arm only pretends
    python test_drawers.py live open 1            really opens drawer 1 (asks first); also close 1, open 2 ...
    python test_drawers.py live sort              put everything away in the drawers (asks first)
    python test_drawers.py live sort --drawer1 0 2 --drawer2 1

Like test_stacking.py it calls the same tools the AI would: scan_scene first (which leaves the
drawer unit and its knobs out and reads the drawers' states from the knobs), then open_drawer,
close_drawer or sort_into_drawers. Without --drawer1 / --drawer2, sort splits the objects by
colour, the colours taking turns between the two drawers.
"""
import argparse
import asyncio
import json

from robot_tools import connect_robot
from test_stacking import call, confirm, use_camera_feed_credentials


def show(scene: dict):
    print(f"\nTable: {scene['summary']}")
    for o in scene["objects"]:
        print(f"  #{o['id']} {o['color']:6} {o['shape']:9} x {o['x_mm']:6.1f}  y {o['y_mm']:6.1f}  "
              f"{o['height_mm']:5.1f} mm tall  {o['size_mm'][0]}x{o['size_mm'][1]} mm")
    for n, d in scene["drawers"].items():
        seen = f", seen inside: {', '.join(d['seen_inside'])}" if d.get("seen_inside") else ""
        print(f"  drawer {n}: {d['state']}{seen}")


def by_colour(objects: list[dict]) -> tuple[list[int], list[int]]:
    colours = sorted({o["color"] for o in objects})
    first = set(colours[::2])
    return ([o["id"] for o in objects if o["color"] in first],
            [o["id"] for o in objects if o["color"] not in first])


async def main(args):
    if args.mode != "offline":
        use_camera_feed_credentials()
    robot = await connect_robot(args.mode)
    print(f"[robot] mode: {robot.mode}")
    try:
        scene = await call(robot, "scan_scene")
        show(scene)
        if args.action == "scan":
            return
        if args.action in ("open", "close"):
            if args.drawer is None:
                raise SystemExit(f"Which drawer? For example: {args.mode} {args.action} 1")
            print(f"\n{'Opening' if args.action == 'open' else 'Closing'} drawer {args.drawer}.")
            if not confirm(robot):
                print("Not moving.")
                return
            print(json.dumps(await call(robot, f"{args.action}_drawer", drawer=args.drawer), indent=2))
            return

        if args.drawer1 or args.drawer2:
            ids_1, ids_2 = args.drawer1 or [], args.drawer2 or []
        else:
            ids_1, ids_2 = by_colour(scene["objects"])
        if not ids_1 and not ids_2:
            print("Nothing to sort.")
            return
        print(f"\nSorting {ids_1} into drawer 1 and {ids_2} into drawer 2.")
        if not confirm(robot):
            print("Not moving.")
            return
        print(json.dumps(await call(robot, "sort_into_drawers", drawer_1_ids=ids_1, drawer_2_ids=ids_2),
                         indent=2))
    finally:
        if robot.can_move:
            await robot.stop()
        await robot.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Try the drawer unit.")
    p.add_argument("mode", nargs="?", default="offline", choices=("offline", "safe", "live"))
    p.add_argument("action", nargs="?", default="scan", choices=("scan", "open", "close", "sort"))
    p.add_argument("drawer", nargs="?", type=int, choices=(1, 2), help="for open / close")
    p.add_argument("--drawer1", type=int, nargs="+", metavar="ID", help="sort: object ids for drawer 1")
    p.add_argument("--drawer2", type=int, nargs="+", metavar="ID", help="sort: object ids for drawer 2")
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        print("\nstopped")
