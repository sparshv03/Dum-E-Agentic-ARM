# Dum-E — An Agentic ARM

**Talk to a robot arm. It looks at the table, picks things up, stacks them, and sorts them into drawers.**

Dum-E is a voice assistant for a [Viam](https://www.viam.com/) robot arm. You say something like *"sort the blocks by colour"*. The arm's wrist camera finds every object on the table, an LLM plans the job, and the arm opens the drawers, drops each block into the right one, and closes them again. A browser dashboard shows the live cameras, every decision the AI makes, and a big red **STOP** button.

![What the wrist camera sees: blocks detected by colour and shape](annotated.jpg)

---

## What it can do

| Say something like… | What happens |
|---|---|
| "What do you see?" | Scans the table and describes each object (colour, shape, size, position) |
| "Pick up the red block" | Finds it, picks it up, and tries other grip angles if the first one fails |
| "Put the red cube on the blue one" | Picks up one object and places it on another, at the right height |
| "Stack the blocks" | Builds a tower with the biggest block at the bottom and leaves round objects out |
| "Sort the blocks by colour" | Opens both drawers, puts each group in its drawer, closes them, goes home |
| "Open drawer one" / "Put the cube in drawer two" | Drives the drawer unit with recorded knob moves |
| "Move left five centimetres" / "Go home" | Moves the arm directly |
| "Stop" | Stops right away. Stop words skip the AI entirely |

It also does small talk. Commands that don't involve the robot get a normal spoken answer.

## How it works

```mermaid
flowchart LR
    A[Mic] --> B[faster-whisper<br/>speech to text]
    B --> C[Task router<br/>tasks.json]
    C --> D[LLM agent<br/>Gemini / Claude / OpenCode]
    D -- tool calls --> E[robot_tools.py]
    E --> F[tools.py Workcell<br/>scan, pick, place, stack, drawers]
    F --> G[Viam SDK<br/>arm, gripper, camera, motion]
    D -- reply --> H[Piper TTS<br/>speaker]
```

1. **Speech to text.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes the command. You can use push-to-talk, hands-free listening, or just type.
2. **Task routing.** A quick, cheap LLM call sorts the command into one of the tasks in `tasks.json` (`chat`, `general`, `sorting`, `stacking`). Each task has its own instructions and **only the tools it needs**, so the model can't, say, open a drawer while it's chatting.
3. **Agent loop.** The LLM calls robot tools until the job is done (up to 10 rounds by default, 40 for sorting and stacking).
4. **Perception.** `scan_scene` combines the wrist camera's colour image (HSV colour + contour shape detection) with its point cloud to place every object in world coordinates (millimetres), with its height and size. It recognises the drawer unit's knobs, leaves them out of the object list, and uses their position to tell whether each drawer is open.
5. **Motion.** Every move goes through Viam's motion planner. The other objects on the table are passed in as obstacles, so the arm steers around them. The `Workcell` keeps track of the table between commands (where each object is and what it's standing on), so "put the red cube on the blue one" works without scanning again.
6. **Voice.** Replies are spoken by [Piper](https://github.com/rhasspy/piper), an offline neural TTS. The voice model downloads itself the first time it's needed.

## Safety

This software moves a real robot, so safety is built in at several levels:

- **Three robot modes**, switchable in `config.py` or on the dashboard:
  - `offline`: no robot connection. A made-up table, and every action is simulated.
  - `safe`: real camera and arm readings, but motion is only *pretended* (printed, not executed).
  - `live`: the arm really moves.
- **Workspace limits**: moves outside a configurable box are refused.
- **`MAX_MOVE_MM` (250 mm)**: any single move longer than this is refused. This catches "fifty centimetres" misheard for "five".
- **Instant stop**: saying "stop", "halt" or "freeze" stops the arm without waiting for the LLM. The dashboard has a STOP button (or press `Esc`), and `Ctrl+C` stops the arm before quitting.
- **Localhost only**: the dashboard listens on `127.0.0.1` by default, because anyone who can open it can move the arm.
- **The test scripts ask you to type `yes`** before any live motion.

> ⚠️ Run new setups in `safe` mode first, and set `WORKSPACE_LIMITS` in `config.py` to your own table before using `live`.

## Hardware and robot setup

Dum-E was built on an xArm with a gripper and a wrist-mounted depth camera, all configured in Viam. To run it on your own setup you need a Viam machine with these parts:

| Viam resource | Name in code | Notes |
|---|---|---|
| Arm | `arm` | Arm base = world origin, z = 0 at the table top |
| Gripper | `gripper` | |
| Camera | `cam` | Wrist camera with **colour images and point clouds** (RealSense-style) |
| Camera (optional) | `webcam` | Overview camera, shown on the dashboard only |
| Motion service | `builtin` | Used for collision-aware planning |

For drawer sorting you also need a drawer unit with knobs. Record the gripper poses for grabbing each knob (open and closed) in `waypoints.json`.

**Calibration is specific to each rig.** The pick/place heights, gripper offsets, home pose and stacking spot are at the top of `voice_assistant/tools.py`. The colour thresholds are in `tools.py` and `perception.py`. Expect to tune these for your arm, camera and lighting.

## Installation

Developed on Linux with Python 3.14.

```bash
git clone https://github.com/<your-username>/Dum-E--An-Agentic-ARM.git
cd Dum-E--An-Agentic-ARM

python3 -m venv viam_venv          # ui/start.sh expects this name
source viam_venv/bin/activate

pip install viam-sdk opencv-python python-dotenv
pip install -r voice_assistant/requirements.txt

# Optional, for the sounddevice mic backend (otherwise arecord/aplay are used):
sudo apt install libportaudio2
```

**No NVIDIA GPU?** Whisper runs on CUDA by default. In `voice_assistant/config.py`, set:

```python
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
```

## Configuration

Copy the template and fill it in (`.env` is git-ignored, so your keys stay local):

```bash
cp .env.example .env
```

```bash
# Viam: from the CONNECT tab of your machine in app.viam.com
VIAM_ADDRESS=your-machine-main.xxxxxxxx.viam.cloud
VIAM_API_KEY=...
VIAM_API_KEY_ID=...

# The AI you use (pick one; set LLM_PROVIDER in config.py to match)
GEMINI_API_KEY=...        # https://aistudio.google.com/apikey
ANTHROPIC_API_KEY=...     # https://console.anthropic.com
OPENCODE_API_KEY=...      # https://opencode.ai/auth
```

Everything else you're likely to change is in **`voice_assistant/config.py`**:

| Setting | What it does |
|---|---|
| `ROBOT_MODE` | `offline` / `safe` / `live` |
| `LLM_PROVIDER` | `gemini`, `claude` or `opencode` |
| `VOICE_INPUT`, `VOICE_OUTPUT`, `PUSH_TO_TALK` | Turn the mic and speaker on or off, and switch between push-to-talk and always listening |
| `TOOLS_ENABLED` | Master switch for each ability the AI has |
| `WORKSPACE_LIMITS`, `MAX_MOVE_MM` | Safety limits |
| `WHISPER_MODEL`, `PIPER_VOICE` | Speech models |

> 💡 **Gemini free tier:** about 20 requests per day per model. Each spoken command uses at least two (the router plus the answer), and a stack takes about four. For demos, use a paid key or another provider.

## Usage

### Dashboard (recommended)

```bash
./ui/start.sh                    # loads .env and opens http://localhost:8765
# or
python ui/server.py --mode safe --provider gemini
```

| Flag | Meaning |
|---|---|
| `--mode` | `offline`, `safe` or `live` |
| `--provider` | `opencode`, `gemini` or `claude` |
| `--port` | Default `8765` |
| `--host` | Default `127.0.0.1`. `0.0.0.0` lets other computers control the arm |
| `--no-browser` | Don't open the page automatically |

The dashboard shows both camera feeds with live detections drawn on top, the arm's position, every task switch, tool call and reply, and switches for mode and AI provider. Keyboard shortcuts: `Space` to talk, `/` to type, `S` to scan, `Esc` to stop.

There's also a desktop launcher, `ui/viam-arm-control.desktop`. Edit the paths in it to match where you cloned the repo.

### Voice assistant in the terminal

```bash
set -a; source .env; set +a      # load the keys into this shell
python voice_assistant/assistant.py
```

Press Enter and speak, or type a command. Say *"reset"* to start a new conversation and *"goodbye"* to quit.

### Testing without the assistant

These scripts call the same tools the AI uses, so problems show up before anyone has to talk to the robot:

```bash
# Stacking
python voice_assistant/test_stacking.py                 # offline, made-up table
python voice_assistant/test_stacking.py safe            # real scan, the arm only pretends
python voice_assistant/test_stacking.py safe --ids 2 0 1
python voice_assistant/test_stacking.py safe --ai "stack the blocks"   # full AI path

# Drawers
python voice_assistant/test_drawers.py safe             # objects + each drawer's state
python voice_assistant/test_drawers.py safe sort        # whole sort, simulated
python voice_assistant/test_drawers.py live open 1      # really opens drawer 1 (asks first)

# Can the planner reach these poses? (plans only, nothing moves)
python voice_assistant/check_poses.py 300 0 600 180

# Drawer motion self-check (no hardware)
python drawer.py

# Perception smoke test: scans the table and saves annotated.jpg
python test_perception.py

# Raw camera viewer
python camera_feed.py
```

## Extending it

**Add a new ability:**

1. Write an `@tool` function in `voice_assistant/robot_tools.py`:
   ```python
   @tool("Wave hello by rocking the gripper side to side.", moves_robot=True)
   async def wave(robot: RobotContext):
       ...
       return {"waved": True}
   ```
2. Enable it in `TOOLS_ENABLED` in `config.py`.
3. Add its name to the `tools` list of each task in `tasks.json` that should be able to use it.

The tool's description and parameters are converted automatically into the format each LLM provider expects.

**Add a new task:** add an entry to `tasks.json` with a `description` (the router reads it to choose the task), the `tools` it may use, step-by-step `instructions`, and optionally `max_tool_rounds`.

## Project structure

```
.
├── voice_assistant/          # the voice assistant
│   ├── assistant.py          # entry point: mic → router → LLM + tools → voice
│   ├── config.py             # all the settings
│   ├── tasks.json / tasks.py # task definitions and the router
│   ├── robot_tools.py        # the @tool functions the AI can call, plus safety checks
│   ├── tools.py              # Workcell: scan, pick, place, stack, drawers, calibration
│   ├── gemini_api.py         # LLM back-ends (same RobotAgent interface)
│   ├── claude_api.py
│   ├── opencode_api.py
│   ├── wisper.py             # speech to text (faster-whisper)
│   ├── tts.py / audio_io.py  # text to speech (Piper) and mic/speaker I/O
│   ├── test_stacking.py      # test scripts (offline / safe / live)
│   ├── test_drawers.py
│   └── check_poses.py        # motion-planner reachability check
├── ui/
│   ├── server.py             # aiohttp dashboard: camera streams + WebSocket control
│   ├── web/                  # dashboard frontend (HTML/CSS/JS)
│   └── start.sh              # launcher
├── drawer.py                 # drawer open/close motions from recorded waypoints
├── waypoints.json            # recorded knob poses for each drawer
├── perception.py             # colour + shape detection on camera frames
├── camera_feed.py            # standalone multi-camera viewer
├── scan_and_stack.py         # the original scan-and-stack script tools.py is based on
├── test_perception.py        # perception smoke test
├── main.py                   # connection check: lists the machine's resources
├── .env.example              # template for your keys (copy to .env)
└── LICENSE
```

## Known limitations

- **Tuned for one rig.** Heights, offsets, waypoints and colour thresholds all need re-tuning on other hardware.
- **Scans take a few seconds.** Capturing the point cloud took around 9 s on our setup.
- **Colour detection is threshold-based.** Pale or shadowed surfaces can be misread as coloured objects, and objects seen at an angle are sometimes labelled with the wrong shape.
- **A tall tower's top can't be measured.** Surfaces very close to the depth camera return unreliable depth.

## Built with

[Viam](https://www.viam.com/) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [Piper](https://github.com/rhasspy/piper) · [OpenCV](https://opencv.org/) · [aiohttp](https://docs.aiohttp.org/) · Gemini / Claude / OpenCode

## License

[MIT](LICENSE)
