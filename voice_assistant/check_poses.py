"""
check_poses.py - which arm poses can the motion planner actually reach? Nothing moves.

Each pose goes to the motion service's "plan" DoCommand, which runs the same IK + collision
checks as motion.move but only returns the plan. So it is safe on the shared arm.

    python check_poses.py                      # HOME at theta 0/90/180/270 + a pick height
    python check_poses.py 300 0 600 180        # one pose: x y z theta (gripper pointing down)
    python check_poses.py --allow-cam ...      # also re-plan with wrist_link vs cam_origin allowed:
                                               # what tools.py now does on every move
"""
import asyncio
import sys

from google.protobuf.json_format import MessageToJson
from viam.components.arm import Arm
from viam.proto.common import Pose, PoseInFrame
from viam.proto.service.motion import CollisionSpecification, Constraints, MoveRequest
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient

import config

ARM, WORLD = "arm", "world"
CAM_PAIR = ("arm", "cam_origin")     # the same allowance tools.py now sends with every move


def down(x, y, z, theta):
    return Pose(x=x, y=y, z=z, o_x=0.0, o_y=0.0, o_z=-1.0, theta=theta)


def fmt(p: Pose) -> str:
    return (f"x={p.x:7.1f} y={p.y:7.1f} z={p.z:7.1f}  "
            f"o=({p.o_x:5.2f},{p.o_y:5.2f},{p.o_z:5.2f}) theta={p.theta:7.1f}")


def allow(frame1: str, frame2: str) -> Constraints:
    return Constraints(collision_specification=[CollisionSpecification(
        allows=[CollisionSpecification.AllowedFrameCollisions(frame1=frame1, frame2=frame2)])])


async def plan(motion: MotionClient, pose: Pose, constraints: Constraints | None = None) -> str:
    req = MoveRequest(name=motion.name, component_name=ARM, constraints=constraints,
                      destination=PoseInFrame(reference_frame=WORLD, pose=pose))
    try:
        out = await motion.do_command({"plan": MessageToJson(req)})
    except Exception as exc:
        msg = str(exc)
        return "FAIL  " + (msg[msg.find("all IK"):] if "all IK" in msg else msg)[:300]
    steps = out.get("plan") or []
    last = steps[-1].get(ARM) if steps and isinstance(steps[-1], dict) else None
    return f"OK    {len(steps)} steps" + (f"  end joints={str(last)[:120]}" if last else "")


async def main():
    if not (config.VIAM_ADDRESS and config.VIAM_API_KEY and config.VIAM_API_KEY_ID):
        raise SystemExit("Set VIAM_ADDRESS, VIAM_API_KEY and VIAM_API_KEY_ID first.")
    opts = RobotClient.Options.with_api_key(api_key=config.VIAM_API_KEY,
                                            api_key_id=config.VIAM_API_KEY_ID)
    machine = await RobotClient.at_address(config.VIAM_ADDRESS, opts)
    try:
        motion = MotionClient.from_robot(machine, "builtin")
        arm = Arm.from_robot(machine, ARM)

        print("== where the arm is now")
        print("  pose  ", fmt((await motion.get_pose(ARM, WORLD)).pose))
        joints = await arm.get_joint_positions()
        print("  joints", [round(v, 1) for v in joints.values])

        print("\n== frames and collision geometry the planner uses")
        for f in await machine.get_frame_system_config():
            geo = f.frame.physical_object
            shape = geo.WhichOneof("geometry_type") if geo.ByteSize() else None
            dims = getattr(geo, shape) if shape else ""
            print(f"  {f.frame.reference_frame:<12} parent={f.frame.pose_in_observer_frame.reference_frame:<10}"
                  f" at {fmt(f.frame.pose_in_observer_frame.pose)}")
            if shape:
                print(f"               geometry {geo.label or '-'} {shape} "
                      f"{str(dims).replace(chr(10), ' ')} centre {fmt(geo.center)}")

        args = [a for a in sys.argv[1:] if a != "--allow-cam"]
        allow_cam = len(args) != len(sys.argv) - 1
        if len(args) == 4:
            x, y, z, t = map(float, args)
            poses = [down(x, y, z, t)]
        else:
            poses = [down(300, 0, 600, t) for t in (0, 90, 180, -90)]
            poses += [down(300, 0, 280, t) for t in (0, 180)]

        print("\n== planning (nothing moves)")
        for p in poses:
            print(f"  {fmt(p)}  ->  {await plan(motion, p)}")
            if allow_cam:
                print(f"  {'':>67}  with {CAM_PAIR[0]} vs {CAM_PAIR[1]} allowed"
                      f" ->  {await plan(motion, p, allow(*CAM_PAIR))}")
    finally:
        await machine.close()


if __name__ == "__main__":
    asyncio.run(main())
