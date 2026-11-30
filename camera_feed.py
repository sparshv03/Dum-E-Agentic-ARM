import asyncio
import os

import cv2
import numpy as np
from viam.robot.client import RobotClient
from viam.components.camera import Camera

# From your machine's CONNECT tab in the Viam app, via environment variables (see .env.example)
MACHINE_ADDRESS = os.environ.get("VIAM_ADDRESS", "")
API_KEY = os.environ.get("VIAM_API_KEY", "")
API_KEY_ID = os.environ.get("VIAM_API_KEY_ID", "")
CAMERA_NAMES = ["cam", "webcam"]


async def grab_frame(cam):
    images, _ = await cam.get_images()
    return cv2.imdecode(np.frombuffer(images[0].data, np.uint8), cv2.IMREAD_COLOR)


async def main():
    opts = RobotClient.Options.with_api_key(api_key=API_KEY, api_key_id=API_KEY_ID)
    machine = await RobotClient.at_address(MACHINE_ADDRESS, opts)
    cams = {name: Camera.from_robot(machine, name) for name in CAMERA_NAMES}

    print("Streaming... press 'q' in any video window to quit.")
    try:
        while True:
            # Fetch all cameras at the same time
            results = await asyncio.gather(
                *(grab_frame(cam) for cam in cams.values()),
                return_exceptions=True,
            )

            for name, frame in zip(cams.keys(), results):
                if isinstance(frame, Exception):
                    print(f"[{name}] error: {frame}")
                    continue
                if frame is None:
                    continue
                cv2.imshow(name, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            await asyncio.sleep(0.01)
    finally:
        cv2.destroyAllWindows()
        await machine.close()


if __name__ == "__main__":
    asyncio.run(main())