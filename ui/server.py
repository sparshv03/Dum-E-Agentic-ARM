#!/usr/bin/env python3
"""
ui/server.py - the web dashboard for the robot arm, so nothing has to be run
from the terminal:

    python ui/server.py                  # opens http://localhost:8765 in your browser
    python ui/server.py --mode safe --provider opencode --port 8765 --no-browser

What's on the page
  * both cameras from camera_feed.py (arm camera + system view), streamed live,
    with perception.py's colour/shape detections drawn over the arm camera
  * the same pipeline as voice_assistant/assistant.py (Whisper -> task
    router -> OpenCode/Gemini/Claude + robot tools -> Piper voice), driven from the
    browser: type a command, press the mic button, or turn on hands-free
  * every task switch, tool call and reply as it happens, the arm's position,
    the scene, and the whole console log
  * emergency stop, robot mode (offline / safe / live) and AI provider switches

Listens on 127.0.0.1 only by default: whoever can open the page can move the arm.
"""
import argparse
import asyncio
import contextlib
import importlib
import itertools
import json
import sys
import threading
import time
import traceback
import webbrowser
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = ROOT / "voice_assistant"
WEB_DIR = Path(__file__).resolve().parent / "web"
sys.path[:0] = [str(VOICE_DIR), str(ROOT)]

import cv2
import numpy as np
from aiohttp import WSMsgType, web

import camera_feed
import config
import perception
from robot_tools import REGISTRY, connect_robot, tools_for
from tasks import load_tasks
from tts import TextToSpeech

# What each camera in camera_feed.CAMERA_NAMES shows. The "arm" camera is the one
# perception.py looks through, so it gets the live detections drawn on top.
CAMERA_LABELS = {
    "cam": ("Arm camera", "arm"),
    "webcam": ("System view", "overview"),
}
MAX_FPS = 20              # per camera
DETECT_EVERY_S = 0.25     # live detection rate on the arm camera
POSE_EVERY_S = 0.3        # arm position polling
QUICK_COMMANDS = [
    "What do you see?",
    "Where is the arm?",
    "Sort the blocks by colour",
    "Stack the blocks",
    "Open the gripper",
]
MODES = ("offline", "safe", "live")
PROVIDERS = ("opencode", "gemini", "claude")
MODE_TEXT = {
    "offline": "Offline mode: no robot connection, every action is simulated.",
    "safe": "Safe mode: real camera and arm readings, but the arm won't move.",
    "live": "Live mode: the arm really moves. Keep the stop button in reach.",
}


def use_camera_feed_credentials():
    """Fill in any Viam credential config.py left empty from camera_feed.py (both read the VIAM_* environment variables)."""
    config.VIAM_ADDRESS = config.VIAM_ADDRESS or camera_feed.MACHINE_ADDRESS
    config.VIAM_API_KEY = config.VIAM_API_KEY or camera_feed.API_KEY
    config.VIAM_API_KEY_ID = config.VIAM_API_KEY_ID or camera_feed.API_KEY_ID


def describe(e: BaseException) -> str:
    return str(e) or type(e).__name__


def model_name(provider: str) -> str:
    return {"opencode": config.OPENCODE_MODEL, "gemini": config.GEMINI_MODEL,
            "claude": config.CLAUDE_MODEL}[provider]


# ---------------------------------------------------------------- browser link
class Hub:
    """Sends JSON events to every open browser tab."""

    def __init__(self):
        self.clients: dict[web.WebSocketResponse, asyncio.Queue] = {}
        self.history = deque(maxlen=400)   # the conversation, replayed to tabs opened later
        self.logs = deque(maxlen=800)

    def emit(self, kind: str, keep: bool = False, **data):
        msg = {"type": kind, "t": round(time.time(), 3), **data}
        if keep:
            self.history.append(msg)
        text = json.dumps(msg, default=str)
        for queue in self.clients.values():
            with contextlib.suppress(asyncio.QueueFull):   # a stuck tab just misses events
                queue.put_nowait(text)

    def log(self, line: str, stream: str):
        entry = {"line": line[:2000], "stream": stream, "t": round(time.time(), 3)}
        self.logs.append(entry)
        self.emit("log", **entry)

    async def feed(self, ws: web.WebSocketResponse, first: dict):
        """Write events to one tab until it closes."""
        queue = asyncio.Queue(maxsize=2000)
        queue.put_nowait(json.dumps(first, default=str))
        self.clients[ws] = queue
        try:
            while not ws.closed:
                await ws.send_str(await queue.get())
        except ConnectionResetError:
            pass
        finally:
            self.clients.pop(ws, None)


class ConsoleTee:
    """Copies everything printed, from any thread, to the dashboard's console."""

    def __init__(self, stream, name: str, hub: Hub, loop: asyncio.AbstractEventLoop):
        self.stream, self.name, self.hub, self.loop = stream, name, hub, loop
        self.partial = ""
        self.lock = threading.Lock()

    def write(self, text: str) -> int:
        self.stream.write(text)
        with self.lock:
            lines = (self.partial + text).replace("\r", "\n").split("\n")
            self.partial = lines.pop()
        for line in lines:
            if line.strip():
                with contextlib.suppress(RuntimeError):   # loop already closed
                    self.loop.call_soon_threadsafe(self.hub.log, line.rstrip(), self.name)
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


# --------------------------------------------------------------------- cameras
def to_jpeg(image) -> tuple[bytes, np.ndarray]:
    """A Viam image as (JPEG bytes for the browser, BGR frame for perception)."""
    data = image.data
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:   # a raw format OpenCV can't read
        from viam.media.utils.pil import viam_to_pil_image
        frame = cv2.cvtColor(np.array(viam_to_pil_image(image).convert("RGB")), cv2.COLOR_RGB2BGR)
    if data[:2] == b"\xff\xd8":
        return data, frame
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes(), frame


class Feed:
    """The latest frame of one camera, and everyone waiting for the next one."""

    def __init__(self, name: str):
        self.name = name
        self.label, self.role = CAMERA_LABELS.get(name, (name, "overview"))
        self.jpeg: bytes | None = None
        self.size: list[int] | None = None
        self.seq = 0
        self.error: str | None = "connecting"
        self.last_ok = 0.0
        self.frame_times = deque(maxlen=30)
        self.changed = asyncio.Condition()

    async def publish(self, jpeg: bytes, size: list[int]):
        async with self.changed:
            self.jpeg, self.size, self.error = jpeg, size, None
            self.seq += 1
            self.last_ok = time.monotonic()
            self.frame_times.append(self.last_ok)
            self.changed.notify_all()

    async def next_jpeg(self, seen: int) -> tuple[bytes, int]:
        async with self.changed:
            await self.changed.wait_for(lambda: self.seq != seen and self.jpeg is not None)
            return self.jpeg, self.seq

    def stats(self) -> dict:
        live = self.jpeg is not None and time.monotonic() - self.last_ok < 3
        fps = 0.0
        if live and len(self.frame_times) > 1:
            span = self.frame_times[-1] - self.frame_times[0]
            fps = (len(self.frame_times) - 1) / span if span > 0 else 0.0
        return {"live": live, "fps": round(fps, 1), "size": self.size,
                "error": None if live else (self.error or "no frames")}

    def info(self) -> dict:
        return {"name": self.name, "label": self.label, "role": self.role}


class Cameras:
    """Streams every camera in camera_feed.CAMERA_NAMES over its own connection, so
    switching the robot's mode never interrupts the video."""

    def __init__(self, hub: Hub, ctrl: "Controller"):
        self.hub, self.ctrl = hub, ctrl
        self.feeds = {name: Feed(name) for name in camera_feed.CAMERA_NAMES}
        self.machine = None
        self.arm_frame: np.ndarray | None = None   # newest arm camera frame, for scans
        self.last_detect = 0.0
        self.detecting: asyncio.Task | None = None

    async def run(self):
        """Connect, stream, and reconnect whenever the machine drops."""
        from viam.components.camera import Camera
        from viam.robot.client import RobotClient

        delay = 2
        while True:
            try:
                print(f"[cameras] connecting to {config.VIAM_ADDRESS} ...")
                opts = RobotClient.Options.with_api_key(api_key=config.VIAM_API_KEY,
                                                        api_key_id=config.VIAM_API_KEY_ID)
                self.machine = await asyncio.wait_for(
                    RobotClient.at_address(config.VIAM_ADDRESS, opts), 40)
                print(f"[cameras] connected, streaming {', '.join(self.feeds)}")
                delay = 2
                pumps = [asyncio.create_task(self.pump(feed, Camera))
                         for feed in self.feeds.values()]
                try:
                    await self.watch()
                finally:
                    for p in pumps:
                        p.cancel()
                    await asyncio.gather(*pumps, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                for feed in self.feeds.values():
                    feed.error = f"can't connect: {describe(e)}"
                print(f"[cameras] {describe(e)} - retrying in {delay} s")
            finally:
                await self.close()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)

    async def watch(self):
        """Returns when no camera has sent a frame for 20 s, to force a reconnect."""
        started = time.monotonic()
        while True:
            await asyncio.sleep(2)
            now = time.monotonic()
            if all(now - max(f.last_ok, started) > 20 for f in self.feeds.values()):
                print("[cameras] no frames for 20 s, reconnecting")
                return

    async def pump(self, feed: Feed, Camera):
        try:
            camera = Camera.from_robot(self.machine, feed.name)
        except Exception as e:
            feed.error = f"not on this machine ({describe(e)})"
            print(f"[cameras] {feed.name}: {feed.error}")
            return
        last_error = None
        while True:
            started = time.monotonic()
            try:
                images, _meta = await asyncio.wait_for(camera.get_images(), 10)
                jpeg, frame = await asyncio.to_thread(to_jpeg, images[0])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                feed.error = describe(e)
                if feed.error != last_error:
                    print(f"[cameras] {feed.name}: {feed.error}")
                    last_error = feed.error
                await asyncio.sleep(1)
                continue
            last_error = None
            height, width = frame.shape[:2]
            await feed.publish(jpeg, [width, height])
            if feed.role == "arm":
                self.arm_frame = frame
                self.maybe_detect(feed, frame)
            await asyncio.sleep(max(0.0, 1 / MAX_FPS - (time.monotonic() - started)))

    def maybe_detect(self, feed: Feed, frame: np.ndarray):
        if (not self.ctrl.detect_live or (self.detecting and not self.detecting.done())
                or time.monotonic() - self.last_detect < DETECT_EVERY_S):
            return
        self.last_detect = time.monotonic()
        self.detecting = asyncio.create_task(self.detect(feed, frame))

    async def detect(self, feed: Feed, frame: np.ndarray):
        try:
            objects = await asyncio.to_thread(perception.detect_objects, frame)
        except Exception as e:
            print(f"[perception] {describe(e)}")
            return
        if self.ctrl.detect_live:
            self.hub.emit("detections", camera=feed.name, objects=objects,
                          size=[frame.shape[1], frame.shape[0]])

    async def report(self):
        while True:
            await asyncio.sleep(1)
            self.hub.emit("cams", cams=self.stats())

    def stats(self) -> dict:
        return {name: feed.stats() for name, feed in self.feeds.items()}

    async def close(self):
        machine, self.machine = self.machine, None
        if machine is not None:
            with contextlib.suppress(Exception):
                await machine.close()


# ------------------------------------------------------------------- the brain
class ListenAborted(Exception):
    pass


class Controller:
    """assistant.py's loop, turned inside out: the browser sends commands, and
    everything the pipeline does is reported back through the Hub."""

    def __init__(self, hub: Hub, mode: str, provider: str):
        self.hub = hub
        self.mode, self.provider = mode, provider
        self.cams: Cameras | None = None
        self.robot = None
        self.agent = None
        self.robot_state = ("connecting", "")
        self.brain_state = ("waiting", "waiting for the robot connection")
        self.tts: TextToSpeech | None = None
        self.voice_out = config.VOICE_OUTPUT
        self.stt = None
        self.stt_state = ("loading", "") if config.VOICE_INPUT else ("off", "config.VOICE_INPUT is False")
        self.handsfree = False
        self.detect_live = True
        self.job: asyncio.Task | None = None          # the command being handled
        self.listen_phase: str | None = None          # listening / recording / transcribing
        self.listen_stop: threading.Event | None = None
        self.handsfree_task: asyncio.Task | None = None
        self.tools_running = 0
        self.state = "idle"
        self.last_scene: dict | None = None
        self.last_pose: dict | None = None
        self.gripper: dict | None = None
        self.switching = asyncio.Lock()
        self.background: set[asyncio.Task] = set()
        tasks, _default = load_tasks()
        self.catalog = [{"name": t.name, "description": t.description,
                         "tools": [x.name for x in tools_for(t.tools)]} for t in tasks.values()]

    # ------------------------------------------------------------ plumbing
    def spawn(self, coro) -> asyncio.Task:
        """Run in the background; errors go to the console instead of vanishing."""
        task = asyncio.create_task(coro)
        self.background.add(task)

        def done(t: asyncio.Task):
            self.background.discard(t)
            if not t.cancelled() and t.exception() is not None:
                e = t.exception()
                print("".join(traceback.format_exception(e)).rstrip())
                self.notice("error", describe(e))
        task.add_done_callback(done)
        return task

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "provider": self.provider,
            "model": model_name(self.provider),
            "address": config.VIAM_ADDRESS,
            "robot": {"state": self.robot_state[0], "detail": self.robot_state[1]},
            "brain": {"state": self.brain_state[0], "detail": self.brain_state[1]},
            "stt": {"state": self.stt_state[0], "detail": self.stt_state[1]},
            "tts": {"engine": self.tts.engine if self.tts else None, "on": self.voice_out},
            "handsfree": self.handsfree,
            "detect_live": self.detect_live,
            "busy": self.job is not None,
            "switching": self.switching.locked(),
            "task": self.agent.task.name if self.agent else None,
        }

    def push_status(self):
        self.hub.emit("status", status=self.status())

    def hello(self) -> dict:
        return {
            "type": "hello",
            "status": self.status(),
            "state": self.state,
            "tasks": self.catalog,
            "cameras": [f.info() for f in self.cams.feeds.values()],
            "cams": self.cams.stats(),
            "limits": config.WORKSPACE_LIMITS,
            "max_move": config.MAX_MOVE_MM,
            "frame": config.FRAME_DESCRIPTION,
            "quick": QUICK_COMMANDS,
            "history": list(self.hub.history),
            "logs": list(self.hub.logs),
            "scene": self.last_scene,
            "pose": self.last_pose,
            "gripper": self.gripper,
        }

    def system(self, text: str, level: str = "info"):
        """A line in the conversation that isn't from the person or the robot."""
        print(f"[dashboard] {text}")
        self.hub.emit("system", keep=True, text=text, level=level)

    def notice(self, level: str, text: str):
        """A pop-up in the corner of the page."""
        self.hub.emit("notice", level=level, text=text)

    # ------------------------------------------------------------ startup
    async def start(self):
        self.tts = await asyncio.to_thread(TextToSpeech, config.TTS_ENGINE)
        self.push_status()
        # Whisper measures the room noise while loading, so greet only after that
        await asyncio.gather(self.load_whisper(), self.connect())
        if self.agent:
            await self.say(config.GREETING)

    async def load_whisper(self):
        if not config.VOICE_INPUT:
            return
        self.stt_state = ("loading", f"loading Whisper {config.WHISPER_MODEL} ...")
        self.push_status()
        try:
            wisper = await asyncio.to_thread(importlib.import_module, "wisper")
            stt = await asyncio.to_thread(wisper.SpeechToText)
            self.stt_state = ("loading", "measuring room noise, stay quiet ...")
            self.push_status()
            await asyncio.to_thread(stt.calibrate)
        except Exception as e:
            self.stt_state = ("error", describe(e))
            print(f"[stt] voice input unavailable: {describe(e)}")
        else:
            self.stt = stt
            self.stt_state = ("ready", f"Whisper {config.WHISPER_MODEL}")
        self.push_status()

    async def connect(self):
        """(Re)connect the robot in self.mode and build a fresh agent."""
        async with self.switching:
            await self.cancel_job()
            await self.close_robot()
            self.robot_state = ("connecting", f"{self.mode} mode")
            self.brain_state = ("waiting", "waiting for the robot connection")
            self.push_status()
            try:
                self.robot = await asyncio.wait_for(connect_robot(self.mode), 40)
            except (Exception, SystemExit) as e:
                self.robot_state = ("error", describe(e))
                self.brain_state = ("error", "no robot connection")
                print(f"[robot] {describe(e)}")
                self.push_status()
                return
            self.robot_state = ("ready", MODE_TEXT[self.mode])
            await self.build_agent()
            self.push_status()

    async def build_agent(self):
        self.agent = None
        self.brain_state = ("connecting", f"starting {model_name(self.provider)}")
        self.push_status()
        try:
            module = await asyncio.to_thread(
                importlib.import_module, f"{self.provider}_api")
            agent = module.RobotAgent(self.robot)
        except (Exception, SystemExit) as e:
            self.brain_state = ("error", describe(e))
            print(f"[brain] {describe(e)}")
            return
        self.trace_router(agent)
        self.agent = agent
        self.brain_state = ("ready", model_name(self.provider))

    def trace_router(self, agent):
        """Report every task the router picks."""
        route = agent.router.route

        async def traced_route(command, classify):
            before = agent.router.current.name
            task = await route(command, classify)
            self.hub.emit("task", keep=True, name=task.name, switched=task.name != before)
            self.push_status()
            return task
        agent.router.route = traced_route

    async def close_robot(self):
        robot, self.robot, self.agent = self.robot, None, None
        if robot is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(robot.stop(), 5)
            with contextlib.suppress(Exception):
                await robot.close()

    async def shutdown(self):
        self.cancel_listen()
        await self.cancel_job()
        await self.close_robot()

    # ------------------------------------------------------------ commands
    def command(self, text: str, source: str = "typed"):
        text = text.strip()
        if not text:
            return
        if self.job is not None:
            self.notice("warn", "Still working on the last command. Press Stop to cancel it.")
            return
        if self.switching.locked():
            self.notice("warn", "Hang on, the robot is reconnecting.")
            return
        if self.listen_phase == "listening":   # hands-free mic mustn't hear the reply
            self.cancel_listen()
        self.job = self.spawn(self.handle(text, source))
        self.push_status()

    async def handle(self, text: str, source: str):
        try:
            self.hub.emit("user", keep=True, text=text, source=source)
            print(f"You ({source}): {text}")
            said = text.lower().strip(" .,!?")
            if said in config.STOP_WORDS:
                await self.stop_hardware()
                await self.say("Stopped.")
            elif said in config.RESET_WORDS:
                if self.agent:
                    self.agent.reset()
                await self.say("Okay, starting fresh.")
            elif said in config.EXIT_WORDS:
                await self.say("Bye! I'll be right here if you need me.")
            elif self.agent is None:
                self.system(f"The AI isn't ready: {self.brain_state[1] or self.robot_state[1]}", "error")
            else:
                await self.agent.respond(text, say=self.say)
        except SystemExit as e:   # the agents raise this for a bad API key
            self.brain_state = ("error", describe(e))
            self.system(describe(e), "error")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print("".join(traceback.format_exception(e)).rstrip())
            self.system(f"Something went wrong: {describe(e)}", "error")
        finally:
            if self.job is asyncio.current_task():
                self.job = None
            self.push_status()

    async def say(self, text: str):
        self.hub.emit("say", keep=True, text=text)
        if self.voice_out and self.tts:
            await self.tts.say(text)
        else:
            print(f"Robot: {text}")

    async def cancel_job(self) -> bool:
        job, self.job = self.job, None
        if job is None or job.done():
            return False
        job.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await job
        return True

    async def stop_hardware(self):
        if self.robot is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.robot.stop(), 5)

    def stop_speaking(self):
        with contextlib.suppress(Exception):
            import audio_io
            if audio_io.sd is not None:
                audio_io.sd.stop()

    async def emergency_stop(self):
        print("[dashboard] EMERGENCY STOP")
        self.hub.emit("estop")
        await self.stop_hardware()           # first, before anything else
        self.cancel_listen()
        cancelled = await self.cancel_job()
        await self.stop_hardware()           # again, in case a move started meanwhile
        self.stop_speaking()
        if cancelled and self.agent:
            self.agent.reset()   # the cancelled turn left the history half-finished
            self.system("Emergency stop: arm stopped and the command cancelled. "
                        "The conversation starts fresh.", "warn")
        else:
            self.system("Emergency stop: arm stopped.", "warn")
        self.push_status()

    async def reset(self):
        await self.cancel_job()
        if self.agent:
            self.agent.reset()
        self.hub.history.clear()
        self.hub.emit("cleared")
        self.system("New conversation.")
        self.push_status()

    async def set_mode(self, mode: str):
        if mode not in MODES or (mode == self.mode and self.robot is not None):
            return
        self.mode = config.ROBOT_MODE = mode
        self.system(f"Switching to {mode} mode ...")
        await self.connect()
        if self.agent:
            self.system(MODE_TEXT[mode], "warn" if mode == "live" else "info")

    async def set_provider(self, provider: str):
        if provider not in PROVIDERS or provider == self.provider:
            return
        async with self.switching:
            await self.cancel_job()
            self.provider = config.LLM_PROVIDER = provider
            if self.robot is not None:
                await self.build_agent()
            self.push_status()
        if self.agent:
            self.system(f"Now thinking with {model_name(provider)}. The conversation starts fresh.")
        else:
            self.system(f"Couldn't start {model_name(provider)}: {self.brain_state[1]}", "error")

    # ------------------------------------------------------------ voice
    async def listen(self, timeout: float | None) -> str:
        """Record one utterance from this computer's microphone and transcribe it."""
        stop = self.listen_stop = threading.Event()
        loop = asyncio.get_running_loop()
        last_sent = [0.0]

        def on_level(level: float):   # runs in the recording thread, every 30 ms
            if stop.is_set():
                raise ListenAborted
            now = time.monotonic()
            if now - last_sent[0] > 0.05:
                last_sent[0] = now
                loop.call_soon_threadsafe(self.on_level, level)

        self.listen_phase = "listening"
        self.update_state()
        try:
            if self.tts:
                await self.tts.wait()   # never listen while talking, or the mic hears the speaker
            if stop.is_set():
                return ""
            audio = await asyncio.to_thread(self.stt.record, timeout, on_level)
            if audio is None or stop.is_set():
                return ""
            self.listen_phase = "transcribing"
            self.update_state()
            return await asyncio.to_thread(self.stt.transcribe, audio)
        except ListenAborted:
            return ""
        finally:
            stop.set()
            if self.listen_stop is stop:
                self.listen_stop = None
                self.listen_phase = None
            self.update_state()

    def on_level(self, level: float):
        threshold = self.stt.threshold if self.stt else None
        if self.listen_phase == "listening" and threshold and level > threshold:
            self.listen_phase = "recording"
            self.update_state()
        self.hub.emit("level", level=round(level, 1), threshold=threshold)

    def cancel_listen(self):
        if self.listen_stop is not None:
            self.listen_stop.set()

    async def push_to_talk(self):
        if self.listen_phase:            # pressed again: stop listening
            self.cancel_listen()
            return
        if self.stt is None:
            self.notice("warn", f"Voice input isn't available: {self.stt_state[1] or 'still loading'}")
            return
        if self.handsfree:
            self.notice("info", "Hands-free is on, just start talking.")
            return
        if self.job is not None:
            self.notice("warn", "Still working on the last command.")
            return
        heard = await self.listen(config.LISTEN_TIMEOUT_SECONDS)
        if heard:
            self.command(heard, "voice")
        else:
            self.notice("info", "Didn't catch anything.")

    def set_handsfree(self, on: bool):
        if on and self.stt is None:
            self.notice("warn", f"Voice input isn't available: {self.stt_state[1] or 'still loading'}")
            on = False
        self.handsfree = on
        if on and (self.handsfree_task is None or self.handsfree_task.done()):
            self.handsfree_task = self.spawn(self.handsfree_loop())
        if not on:
            self.cancel_listen()
        self.push_status()

    async def handsfree_loop(self):
        while self.handsfree:
            if self.job is not None or self.switching.locked() or self.listen_phase:
                await asyncio.sleep(0.2)
                continue
            heard = await self.listen(None)
            if heard and self.handsfree:
                self.command(heard, "voice")
            if self.job is not None:
                await asyncio.wait({self.job})

    # ------------------------------------------------------------ what the robot does
    def tool_started(self, call: int, tool, args: dict):
        self.tools_running += 1
        self.hub.emit("tool_start", keep=True, id=call, name=tool.name, args=args,
                      moves=tool.moves_robot)
        self.update_state()

    def tool_finished(self, call: int, tool, ms: int, outcome: dict):
        self.tools_running -= 1
        self.hub.emit("tool_end", keep=True, id=call, name=tool.name, ms=ms, **outcome)
        if outcome.get("ok"):
            result, simulated = outcome["result"], outcome["simulated"]
            if tool.name == "scan_scene":
                self.publish_scene(result, "AI scan", simulated=self.robot is not None
                                   and not self.robot.connected)
            elif tool.name == "open_gripper":
                self.set_gripper("open", simulated)
            elif tool.name == "close_gripper":
                self.set_gripper("holding" if result.get("holding_something") else "closed", simulated)
            elif tool.name == "pick_object":
                self.set_gripper("holding", simulated)
            elif tool.name in ("place_object", "stack_objects", "put_in_drawer", "sort_into_drawers",
                               "open_drawer", "close_drawer"):
                self.set_gripper("open", simulated)
        self.update_state()

    def set_gripper(self, state: str, simulated: bool):
        self.gripper = {"state": state, "simulated": simulated}
        self.hub.emit("gripper", gripper=self.gripper)

    def publish_scene(self, scene: dict, source: str, simulated: bool = False):
        self.last_scene = {**scene, "source": source, "simulated": simulated, "at": time.time()}
        self.hub.emit("scene", scene=self.last_scene)

    async def scan(self):
        """Run perception on the arm camera's newest frame (never moves anything)."""
        frame = self.cams.arm_frame if self.cams else None
        if frame is None:
            self.notice("warn", "The arm camera has no picture yet.")
            return
        objects = await asyncio.to_thread(perception.detect_objects, frame)
        height, width = frame.shape[:2]
        self.publish_scene({"summary": perception.summarize(objects),
                            "image_size_px": [width, height], "objects": objects}, "Manual scan")

    def set_detect(self, on: bool):
        self.detect_live = on
        if not on:
            self.hub.emit("detections", camera=None, objects=[], size=None)
        self.push_status()

    # ------------------------------------------------------------ status loops
    def current_state(self) -> str:
        speaking = self.tts is not None and self.tts._speaking is not None and not self.tts._speaking.done()
        if self.listen_phase:
            return self.listen_phase
        if self.tools_running:
            return "acting"
        if speaking:
            return "speaking"
        if self.job is not None:
            return "thinking"
        return "idle"

    def update_state(self):
        state = self.current_state()
        if state != self.state:
            self.state = state
            self.hub.emit("state", state=state)

    async def ticker(self):
        while True:
            await asyncio.sleep(0.12)
            self.update_state()

    async def pose_loop(self):
        last_sent, failures = 0.0, 0
        while True:
            await asyncio.sleep(POSE_EVERY_S)
            robot = self.robot
            if robot is None or self.switching.locked():
                continue
            try:
                pose = await asyncio.wait_for(robot.get_pose(), 3)
                moving = bool(await asyncio.wait_for(robot.arm.is_moving(), 3)) if robot.connected else False
            except Exception as e:
                failures += 1
                if failures in (1, 20):
                    print(f"[robot] can't read the arm position: {describe(e)}")
                await asyncio.sleep(2)
                continue
            failures = 0
            snapshot = {**pose, "moving": moving, "simulated": not robot.connected}
            if snapshot != self.last_pose or time.monotonic() - last_sent > 3:
                self.last_pose, last_sent = snapshot, time.monotonic()
                self.hub.emit("pose", pose=snapshot)

    # ------------------------------------------------------------ browser messages
    def on_message(self, msg: dict):
        kind = msg.get("type")
        if kind == "command":
            self.command(str(msg.get("text", "")))
        elif kind == "talk":
            self.spawn(self.push_to_talk())
        elif kind == "stop":
            self.spawn(self.emergency_stop())
        elif kind == "reset":
            self.spawn(self.reset())
        elif kind == "mode":
            self.spawn(self.set_mode(str(msg.get("mode"))))
        elif kind == "provider":
            self.spawn(self.set_provider(str(msg.get("provider"))))
        elif kind == "voice_out":
            self.voice_out = bool(msg.get("on"))
            if not self.voice_out:
                self.stop_speaking()
            self.push_status()
        elif kind == "handsfree":
            self.set_handsfree(bool(msg.get("on")))
        elif kind == "detect":
            self.set_detect(bool(msg.get("on")))
        elif kind == "scan":
            self.spawn(self.scan())


def trace_tools(ctrl: Controller):
    """Wrap every robot tool so the dashboard sees each call start and finish."""
    ids = itertools.count(1)

    def traced(tool, fn):
        async def run(robot, **args):
            call = next(ids)
            ctrl.tool_started(call, tool, args)
            started = time.perf_counter()
            outcome = {"ok": False, "error": "cancelled"}
            try:
                result = await fn(robot, **args)
                simulated = robot.mode == "offline" or (tool.moves_robot and not robot.can_move)
                outcome = {"ok": True, "result": result, "simulated": simulated}
                return result
            except Exception as e:
                outcome = {"ok": False, "error": describe(e)}
                raise
            finally:
                ctrl.tool_finished(call, tool, round((time.perf_counter() - started) * 1000), outcome)
        return run

    for tool in REGISTRY.values():
        tool.fn = traced(tool, tool.fn)


# ------------------------------------------------------------------- web server
def make_app(hub: Hub, ctrl: Controller, cams: Cameras) -> web.Application:
    async def index(_request):
        return web.FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    async def websocket(request):
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        writer = asyncio.create_task(hub.feed(ws, ctrl.hello()))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict):
                    ctrl.on_message(data)
        finally:
            writer.cancel()
        return ws

    def feed_for(request) -> Feed:
        feed = cams.feeds.get(request.match_info["name"])
        if feed is None:
            raise web.HTTPNotFound(text="no such camera")
        return feed

    async def stream(request):
        """MJPEG: the browser shows it in a plain <img>."""
        feed = feed_for(request)
        response = web.StreamResponse(headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store",
        })
        await response.prepare(request)
        seen = -1
        with contextlib.suppress(ConnectionResetError, ConnectionError):
            while True:
                jpeg, seen = await feed.next_jpeg(seen)
                await response.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        return response

    async def snapshot(request):
        feed = feed_for(request)
        if feed.jpeg is None:
            raise web.HTTPServiceUnavailable(text="no picture yet")
        return web.Response(body=feed.jpeg, content_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})

    @web.middleware
    async def no_cache(request, handler):
        response = await handler(request)
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app = web.Application(middlewares=[no_cache])
    app.router.add_get("/", index)
    app.router.add_get("/ws", websocket)
    app.router.add_get("/stream/{name}", stream)
    app.router.add_get("/snapshot/{name}", snapshot)
    app.router.add_static("/static/", WEB_DIR)
    return app


async def main(args):
    use_camera_feed_credentials()
    loop = asyncio.get_running_loop()
    hub = Hub()
    real_stdout, real_stderr = sys.stdout, sys.stderr
    sys.stdout = ConsoleTee(real_stdout, "out", hub, loop)
    sys.stderr = ConsoleTee(real_stderr, "err", hub, loop)

    config.ROBOT_MODE, config.LLM_PROVIDER = args.mode, args.provider
    ctrl = Controller(hub, args.mode, args.provider)
    cams = Cameras(hub, ctrl)
    ctrl.cams = cams
    trace_tools(ctrl)

    runner = web.AppRunner(make_app(hub, ctrl, cams), access_log=None, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, args.host, args.port).start()
    except OSError as e:
        sys.stdout, sys.stderr = real_stdout, real_stderr
        await runner.cleanup()
        raise SystemExit(f"Can't listen on {args.host}:{args.port} ({e}). "
                         f"Is the dashboard already running? Try --port {args.port + 1}.")
    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0", "::") else args.host
    url = f"http://{host}:{args.port}"
    print(f"[dashboard] running at {url}  (Ctrl+C to quit)")
    if not args.no_browser:
        loop.run_in_executor(None, webbrowser.open, url)

    workers = [ctrl.spawn(c) for c in (cams.run(), cams.report(), ctrl.start(),
                                       ctrl.ticker(), ctrl.pose_loop())]
    try:
        await asyncio.Event().wait()
    finally:
        print("[dashboard] shutting down, stopping the arm ...")
        for w in workers:
            w.cancel()
        await ctrl.shutdown()
        await cams.close()
        await runner.cleanup()
        sys.stdout, sys.stderr = real_stdout, real_stderr


def parse_args():
    p = argparse.ArgumentParser(description="Web dashboard for the Viam robot arm.")
    p.add_argument("--mode", choices=MODES, default=config.ROBOT_MODE,
                   help=f"robot mode to start in (default from config.py: {config.ROBOT_MODE})")
    p.add_argument("--provider", choices=PROVIDERS, default=config.LLM_PROVIDER,
                   help=f"AI to start with (default from config.py: {config.LLM_PROVIDER})")
    p.add_argument("--host", default="127.0.0.1",
                   help="address to listen on; 0.0.0.0 lets other computers control the arm")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    return p.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main(parse_args()))
    except KeyboardInterrupt:
        print("\nbye")
