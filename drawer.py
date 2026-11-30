"""
Standalone drawer open/close motions. No WSController, no TaskContext, no
world state - just the Viam motion client driving the gripper directly
through pre-recorded waypoints from waypoints.json.

Waypoints (draw1_open, draw1_close, draw2_open, draw2_close) are GRIPPER
poses in world frame, recorded directly - used as-is with motion.move(), with
no tip/orientation correction (unlike PickPlace.py's object-grasp poses,
which need GRIPPER_TIP_OFFSET_MM/GRIPPER_THETA_OFFSET_DEG since those are
derived from detected-object positions, not a directly-recorded gripper pose).

Each of the 4 exposed functions:
  1. approach above the grab pose (at APPROACH_Z)
  2. open, descend to the grab pose, close, verify IsHoldingSomething
  3. move in a straight line to the release pose (only x differs between
     draw*_open/draw*_close, so this is a pull/push in one axis)
  4. release, retreat back up to APPROACH_Z

draw1_opener/draw2_opener grab at the "close" waypoint and release at "open";
draw1_closer/draw2_closer reverse that (grab at "open", release at "close").

The voice assistant runs these same four functions (tools.Workcell.move_drawer in
"voice_assistant/tools.py"), passing a motion service that only pretends in its
offline/safe modes and plans around the objects on the table. It also reads the
knob positions from waypoints.json, to recognise the knobs in its scans.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from viam.components.gripper import Gripper
from viam.proto.common import Pose, PoseInFrame
from viam.services.motion import MotionClient

GRIPPER_NAME = "gripper"
WAYPOINTS_PATH = Path(__file__).parent / "waypoints.json"

# The task description's intro said "up to z 300" but the detailed per-function
# steps say "z = 200" twice - going with the more detailed, repeated value.
# One constant to change if 300 was actually intended.
APPROACH_Z = 200.0

SETTLE_S = 0.3

RETRY_ATTEMPTS = 3
RETRY_DELAY_S = 1.5


async def _with_retry(coro_fn, *args, **kwargs):
    """
    Retry an actuation call (move/open/grab/...) a couple of times on failure.
    Viam ties every such call to a safety session with a background
    heartbeat - on a flaky/proxied connection the heartbeat can miss a beat,
    expiring the session, which rejects the next call with
    "INVALID_ARGUMENT: SESSION_EXPIRED". The SDK resets its stale session
    state as soon as it sees that error, so simply retrying the same call
    picks up a fresh session and succeeds - the SDK expects the caller to do
    this, it doesn't retry for you.
    """
    last_exc = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return await coro_fn(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if attempt < RETRY_ATTEMPTS - 1:
                await asyncio.sleep(RETRY_DELAY_S)
    raise last_exc


def _load_pose(name: str, path: Path = WAYPOINTS_PATH) -> Pose:
    waypoints = json.loads(path.read_text())
    if name not in waypoints:
        raise ValueError(f"no waypoint '{name}' in {path.name} (have: {', '.join(waypoints)})")
    w = waypoints[name]
    return Pose(x=w["x"], y=w["y"], z=w["z"], o_x=w["oX"], o_y=w["oY"], o_z=w["oZ"], theta=w["theta"])


def _at_z(pose: Pose, z: float) -> Pose:
    return Pose(x=pose.x, y=pose.y, z=z, o_x=pose.o_x, o_y=pose.o_y, o_z=pose.o_z, theta=pose.theta)


async def _move(motion: MotionClient, pose: Pose) -> None:
    success = await _with_retry(
        motion.move, component_name=GRIPPER_NAME, destination=PoseInFrame(reference_frame="world", pose=pose)
    )
    if not success:
        raise RuntimeError(f"motion.move to {pose} failed")


async def _grab_and_pull(motion: MotionClient, gripper: Gripper, grab_pose: Pose, release_pose: Pose) -> None:
    """Shared sequence behind all 4 functions - openers and closers are the
    same motion with grab_pose/release_pose swapped."""
    await _move(motion, _at_z(grab_pose, APPROACH_Z))
    await _with_retry(gripper.open)
    await asyncio.sleep(SETTLE_S)

    await _move(motion, grab_pose)
    await _with_retry(gripper.grab)
    await asyncio.sleep(SETTLE_S)
    holding = await _with_retry(gripper.is_holding_something)
    if not holding.is_holding_something:
        raise RuntimeError(f"gripper failed to grab the handle at {grab_pose}")

    await _move(motion, release_pose)
    await _with_retry(gripper.open)
    await asyncio.sleep(SETTLE_S)

    await _move(motion, _at_z(release_pose, APPROACH_Z))


async def draw1_opener(motion: MotionClient, gripper: Gripper) -> None:
    await _grab_and_pull(motion, gripper, _load_pose("draw1_close"), _load_pose("draw1_open"))


async def draw1_closer(motion: MotionClient, gripper: Gripper) -> None:
    await _grab_and_pull(motion, gripper, _load_pose("draw1_open"), _load_pose("draw1_close"))


async def draw2_opener(motion: MotionClient, gripper: Gripper) -> None:
    await _grab_and_pull(motion, gripper, _load_pose("draw2_close"), _load_pose("draw2_open"))


async def draw2_closer(motion: MotionClient, gripper: Gripper) -> None:
    await _grab_and_pull(motion, gripper, _load_pose("draw2_open"), _load_pose("draw2_close"))


FUNCTIONS = {
    "draw1_opener": draw1_opener,
    "draw1_closer": draw1_closer,
    "draw2_opener": draw2_opener,
    "draw2_closer": draw2_closer,
}


# ─── STANDALONE CLI ──────────────────────────────────────────────────────────

async def _main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in FUNCTIONS:
        print(f"usage: python drawer.py <{'|'.join(FUNCTIONS)}>")
        return

    from main import connect  # local import: only needed for the standalone CLI, not the functions themselves

    async with await connect() as machine:
        motion = MotionClient.from_robot(machine, "builtin")
        gripper = Gripper.from_robot(machine, GRIPPER_NAME)
        await FUNCTIONS[sys.argv[1]](motion, gripper)
        print(f"{sys.argv[1]} done")


# ─── SELF-CHECK (no hardware) ────────────────────────────────────────────────

def _demo() -> None:
    """Runnable check: exact move/gripper call sequence for an opener and its
    closer (grab/release poses swapped), and a failed-grab raises."""
    import tempfile

    class _FakeGripper:
        def __init__(self, holds=True):
            self.calls = []
            self.holds = holds

        async def open(self):
            self.calls.append("open")

        async def grab(self):
            self.calls.append("grab")
            return True

        async def is_holding_something(self):
            return type("HoldingStatus", (), {"is_holding_something": self.holds})()

    class _FakeMotion:
        def __init__(self):
            self.moves = []  # destination poses, in order

        async def move(self, component_name, destination, world_state=None):
            assert component_name == GRIPPER_NAME
            self.moves.append(destination.pose)
            return True

    waypoints = {
        "draw1_close": {"x": 443, "y": -8, "z": 85, "oX": 0.0, "oY": -0.0, "oZ": -1, "theta": -180},
        "draw1_open": {"x": 350, "y": -8, "z": 85, "oX": 0.0, "oY": -0.0, "oZ": -1, "theta": -180},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "waypoints.json"
        path.write_text(json.dumps(waypoints))
        close_pose = _load_pose("draw1_close", path=path)
        open_pose = _load_pose("draw1_open", path=path)

    async def _run():
        motion, gripper = _FakeMotion(), _FakeGripper()
        await _grab_and_pull(motion, gripper, close_pose, open_pose)

        assert gripper.calls == ["open", "grab", "open"]
        approach, grab, release, retreat = motion.moves
        assert approach.x == close_pose.x and approach.z == APPROACH_Z  # approach above grab pose
        assert grab.x == close_pose.x and grab.z == close_pose.z  # descend to actual grab pose
        assert release.x == open_pose.x and release.z == open_pose.z  # pull to release pose, only x differs
        assert release.y == grab.y  # straight line: y unchanged
        assert retreat.x == open_pose.x and retreat.z == APPROACH_Z  # retreat above release pose

        # closer reverses grab/release relative to opener
        motion2 = _FakeMotion()
        await _grab_and_pull(motion2, gripper, open_pose, close_pose)
        approach2, grab2, release2, retreat2 = motion2.moves
        assert grab2.x == open_pose.x and release2.x == close_pose.x

        # a grab that doesn't register as holding must raise, not proceed to pull
        failing_gripper = _FakeGripper(holds=False)
        try:
            await _grab_and_pull(_FakeMotion(), failing_gripper, close_pose, open_pose)
            raise AssertionError("expected RuntimeError when not holding after grab")
        except RuntimeError:
            pass

    async def _run_retry():
        global RETRY_DELAY_S
        original_delay = RETRY_DELAY_S
        RETRY_DELAY_S = 0  # skip the real delay for this check
        try:
            # fails twice (simulating SESSION_EXPIRED-then-recovered), then succeeds
            calls = {"n": 0}

            async def flaky():
                calls["n"] += 1
                if calls["n"] < 3:
                    raise RuntimeError("SESSION_EXPIRED")
                return "ok"

            result = await _with_retry(flaky)
            assert result == "ok" and calls["n"] == 3

            # exhausts all attempts -> raises the last error, not silently succeeds
            async def always_fails():
                raise RuntimeError("still expired")

            try:
                await _with_retry(always_fails)
                raise AssertionError("expected RuntimeError after exhausting retries")
            except RuntimeError as e:
                assert str(e) == "still expired"
        finally:
            RETRY_DELAY_S = original_delay

    asyncio.run(_run())
    asyncio.run(_run_retry())
    print("drawer self-check OK")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        asyncio.run(_main())
    else:
        _demo()