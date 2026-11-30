"""Quick smoke test: connect to Viam, scan the table, save an annotated image.

Set VIAM_ADDRESS, VIAM_API_KEY and VIAM_API_KEY_ID (from the CONNECT tab in
app.viam.com, see .env.example), then run:  python test_perception.py
"""
import asyncio
import os

import cv2
from viam.components.camera import Camera
from viam.robot.client import RobotClient

from perception import annotate, grab_frame, scan_scene

ADDRESS = os.environ.get("VIAM_ADDRESS", "")
API_KEY = os.environ.get("VIAM_API_KEY", "")
API_KEY_ID = os.environ.get("VIAM_API_KEY_ID", "")
CAMERA_NAME = "cam"  # must match the component name in your Viam config


async def main():
    opts = RobotClient.Options.with_api_key(api_key=API_KEY, api_key_id=API_KEY_ID)
    robot = await RobotClient.at_address(ADDRESS, opts)
    try:
        cam = Camera.from_robot(robot, CAMERA_NAME)
        scene = await scan_scene(cam)
        print(scene["summary"])
        for o in scene["objects"]:
            print(o["id"], o["color"], o["shape"], o["center_px"], o["angle_deg"])
        cv2.imwrite("annotated.jpg", annotate(await grab_frame(cam), scene["objects"]))
    finally:
        await robot.close()


asyncio.run(main())