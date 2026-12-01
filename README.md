<div align="center">

# 🦾 Dum-E — An Agentic ARM

### A voice-controlled AI agent for a UFactory xArm 6 that sees in 3D, plans multi-step jobs and moves without collisions.

*"Hi, I'm Dum-E. What can I do for you today?"*

<br/>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![UFactory xArm 6](https://img.shields.io/badge/UFactory-xArm_6-0A66C2?style=for-the-badge)
![Viam](https://img.shields.io/badge/Viam-Robotics_Platform-111111?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-RGB--D_Perception-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
<br/>
![LLMs](https://img.shields.io/badge/LLM-Gemini_%7C_Claude_%7C_OpenCode-D97757?style=for-the-badge)
![Whisper](https://img.shields.io/badge/STT-faster--whisper-412991?style=for-the-badge)
![Piper](https://img.shields.io/badge/TTS-Piper-2E7D32?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

[Capabilities](#-capabilities) ·
[How it works](#-how-it-works) ·
[Engineering highlights](#-engineering-highlights) ·
[Dashboard](#-mission-control-dashboard) ·
[Getting started](#-getting-started)

</div>

<!-- 🎥 DEMO: drag the demo videos into this spot in GitHub's README editor -->

---

## 🧭 Overview

**Dum-E** turns natural speech into physical action. Talk to it the way you'd talk to a person: *"sort the blocks by colour"*, *"put the blue cube in drawer two"*, *"what do you see?"*. You can also just chat with it.

Behind that is a complete **perceive → reason → act** loop:

- **Hear:** Whisper transcribes your speech locally, in an always-listening mode.
- **Route:** an LLM router decides what kind of job it is.
- **Plan:** an LLM agent with scoped tools plans the steps.
- **See:** RGB-D perception places every object on the table in 3D.
- **Act:** a collision-aware motion planner drives a **UFactory xArm 6** to do the work, and Dum-E narrates out loud as it goes.

> **Where Viam fits:** [Viam](https://www.viam.com/) is the robotics software layer between this code and the hardware. It provides the xArm 6, gripper and camera drivers, the frame system that relates the camera to the arm, and the motion planner. Dum-E talks to all of it through the Viam Python SDK.

---

## ✨ Capabilities

<table>
<tr>
<td width="33%" valign="top">

### 💬 Chats like a normal LLM
Ask it anything: general questions, maths, jokes, advice. The router recognises small talk and answers with **no robot tools loaded**. The moment you give a real command, it switches back to robot mode.

</td>
<td width="33%" valign="top">

### 🎙️ Always listening
Hands-free mode **calibrates to the room's noise**, detects when you start and stop talking, and transcribes on the GPU. It **mutes its own mic while speaking**, so it never hears itself. Push-to-talk and typing also work.

</td>
<td width="33%" valign="top">

### 👁️ Sees in 3D
Combines the wrist camera's colour image with its **depth point cloud**. For every object it gets the colour, shape, footprint, height and exact position on the table, in millimetres.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### 🗂️ Sorts objects
*"Sort by colour"*, *"by shape"*, *"red ones in drawer one"*. It **plans every step before moving** and works out the order things have to happen in. If your instruction is ambiguous, it asks one short clarifying question.

</td>
<td width="33%" valign="top">

### 📦 Stores things away
Opens and closes **real drawers**, drops objects inside, and remembers what it put in each one, so you can ask *"What's in drawer one?"*. It reads whether each drawer is open from where its knob is.

</td>
<td width="33%" valign="top">

### 🏗️ Stacks towers
Builds towers with the biggest block at the bottom and leaves round objects out. It places each piece at the **right height** on the one below. Also handles *"put the red cube on the blue one"*.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### 🤏 Precise pick & place
Picks a **grip angle** from each object's orientation and size, **checks the grip actually holds**, and retries at another angle if it doesn't. You can also drive it directly: *"move left five centimetres"*.

</td>
<td width="33%" valign="top">

### 🗣️ Narrates its actions
Speaks with a natural, **offline neural voice**, and tells you what it's doing *while* the arm is moving. Replies are kept short and conversational.

</td>
<td width="33%" valign="top">

### 🛑 Safe by design
**Simulated and read-only modes**, workspace limits, a cap on how far one move can go, and an emergency stop by voice or keyboard that **bypasses the AI entirely**.

</td>
</tr>
</table>

### 🗨️ Try saying

| Command | What Dum-E does |
|---|---|
| *"How's it going? What's 12 times 8?"* | Just chats: no tools, no robot motion |
| *"What do you see?"* | Scans the table and describes each object and whether the drawers are open |
| *"Sort the blocks by colour"* | Proposes a split, then opens both drawers, puts each group away, closes them and goes home |
| *"Put the blue cube in drawer two"* | Opens the drawer, picks up the cube, drops it in and closes the drawer |
| *"Stack the blocks"* | Builds a tower, widest block first |
| *"Put the red cube on the blue one"* | Picks one object and places it on the other, at the right height |
| *"Move left five centimetres"* / *"Go home"* | Moves the arm directly |
| *"Stop!"* | Stops instantly, without asking the LLM |

---

## 🧠 How it works

```mermaid
flowchart TB
    subgraph IO["🎙️ Interface"]
        direction LR
        MIC["Microphone<br/>hands-free · push-to-talk"]
        UI["Web dashboard<br/>aiohttp · WebSocket · MJPEG"]
        SPK["Speaker<br/>Piper neural TTS"]
    end

    subgraph BRAIN["🧠 Agent"]
        direction LR
        STT["faster-whisper<br/>local STT on CUDA"]
        ROUTER["Task router<br/>LLM + JSON schema"]
        AGENT["Tool-calling agent<br/>Gemini · Claude · OpenCode"]
        REG["Tool registry<br/>16 scoped tools + safety checks"]
    end

    subgraph SKILLS["🦾 Skills: Workcell"]
        direction LR
        PERC["RGB-D perception<br/>colour + point-cloud fusion"]
        WM["World model<br/>objects · stacks · drawers"]
        PLAN["Manipulation planning<br/>grasp · stack · sort"]
    end

    subgraph VIAM["⚙️ Viam platform"]
        direction LR
        FS["Frame system<br/>camera ↔ world transforms"]
        MOT["Motion service<br/>collision-aware planning"]
    end

    subgraph HW["🔩 Hardware"]
        direction LR
        CAM["Wrist RGB-D camera"]
        ARM["UFactory xArm 6"]
        GRIP["Gripper"]
        DRW["Drawer unit"]
    end

    MIC --> STT --> ROUTER --> AGENT
    UI <--> AGENT
    AGENT --> SPK
    AGENT <--> REG --> PLAN
    CAM --> PERC
    FS --> PERC
    PERC --> WM --> PLAN
    PLAN --> MOT
    MOT --> ARM
    MOT --> GRIP
    GRIP -.-> DRW
```

### A command, end to end

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant S as Whisper
    participant R as Task router
    participant A as LLM agent
    participant W as Workcell
    participant V as Viam + xArm 6

    U->>S: "Sort the blocks by colour"
    S->>R: transcript
    R->>A: task = sorting, with only its tools and instructions
    A->>W: scan_scene()
    W->>V: colour image + point cloud + frame transforms
    V-->>W: RGB-D data
    W-->>A: objects with colour, shape and x/y/z in mm, plus drawer states
    A-->>U: 🔊 "Red and yellow in drawer one, green and blue in drawer two?"
    U->>A: "Yes"
    A->>W: sort_into_drawers(drawer 1, drawer 2)
    W->>W: plan every step and check each drawer's path is clear
    loop for each step
        W->>V: open drawer · pick · drop in · close (collision-aware)
    end
    W-->>A: what went where
    A-->>U: 🔊 "Done. Red and yellow are in drawer one, green and blue in drawer two."
```

---

## 🔬 Engineering highlights

### Agent architecture
- **Two-stage routing.** Each command first goes through a fast router call. It returns a task through **JSON-schema structured output** and sees the last few commands, so follow-ups like *"now the green ones too"* stay in the same task. The main agent then gets **only that task's tools** and step-by-step instructions. That means fewer wrong tool calls and smaller prompts.
- **Provider-agnostic tool layer.** Each tool is a plain async Python function registered with an `@tool` decorator. The same registry is translated into **Gemini function declarations**, **Anthropic tool schemas**, and **OpenAI-style Chat Completions / Responses** formats (for OpenCode). You can switch the LLM provider from the dashboard while it's running.
- **Fail-fast tool execution.** Tool calls run strictly in order. If one fails, the rest are skipped and the error goes back to the model to explain, so the gripper never closes after a refused move. Adding a new skill takes one decorated function and one JSON entry.

### Perception
- **RGB-D fusion.** HSV colour segmentation and contour analysis find each object in the colour image. Each object is then matched with the **point cloud by projecting the 3D points through the camera intrinsics**. That gives its position in world coordinates, its height and its footprint.
- **Live extrinsics.** The transform from camera to world is computed on every scan from **Viam's frame system** by transforming four probe points. Perception stays correct wherever the wrist camera is.
- **Size that doesn't depend on distance.** Object size is the **convex hull of the top slice of the object's point cloud, in mm²**, rather than pixel area, which changes with distance from the camera.
- **Scene semantics.** Drawer knobs are recognised by size, colour and position, and **each knob's position tells whether its drawer is open, closed or partly open**. The drawer unit, its knobs and anything inside open drawers are left out of the object list.

### Manipulation & planning
- **Collision-aware motion.** Every move is planned by Viam's motion service against a **live `WorldState`** built from the world model. Every other object, the front of the drawer unit and each open drawer become obstacle boxes.
- **Persistent world model.** The `Workcell` updates its model of the table after every pick and place, including **what is standing on what**. A top-down camera only sees the tops of things, so Dum-E remembers stacks it built itself, and placements land at the correct height without a new scan.
- **Grasp planning with verification.** Candidate gripper angles come from the object's orientation and aspect ratio, limited by the gripper's 80 mm maximum opening, plus 180° flips. Each grasp is checked with the gripper's holding sensor, and the next angle is tried if it slipped.
- **Plan-before-act sorting.** `sort_into_drawers` builds the whole plan before the arm moves. An object goes in once nothing is on top of it. A drawer opens only when nothing on the table blocks its path, and closes after its last object is in. If the plan is blocked, the agent swaps which group goes in which drawer and tries again before asking you.

### Speech & real-time systems
- **Speech recognition.** Whisper runs locally on CUDA. A **pre-roll buffer** means the first syllable is never clipped. A **VAD filter** stops Whisper from inventing words out of noise, and a **domain vocabulary prompt** helps it spell words like *gripper* and *drawer* correctly.
- **Talking while moving.** Speech output runs **at the same time as tool execution**, so the arm narrates while it moves. The mic is switched off while Dum-E speaks.
- **Resilient connections.** On a flaky network, Viam's session heartbeat can expire (`SESSION_EXPIRED`), so commands to the arm and gripper **retry automatically**. Camera streams run on their own connection, with a **watchdog that reconnects after 20 s without a frame**.

---

## 🖥️ Mission-control dashboard

A browser control room, so nothing needs to be run from the terminal:

- **Two live camera feeds** (MJPEG, up to 20 fps), side by side or picture-in-picture, with snapshots
- **Live object detections** drawn over the arm camera, 4 times a second
- **Top-down workspace map** that tracks the arm's position and path, plus a height gauge
- **Live transcript** that shows every task switch, tool call and result as it happens
- **Animated voice orb** that reacts to the mic level, with a hands-free toggle
- **Switch robot mode and LLM provider while it's running**, with a confirmation step before going live
- **Emergency STOP** (`Esc`), a filterable console, and keyboard shortcuts (`Space` to talk, `/` to type, `S` to scan)

Built with **aiohttp, WebSockets and vanilla JavaScript**, with no build step.

---

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| **Hardware** | UFactory xArm 6 · gripper · wrist-mounted RGB-D camera · overview webcam |
| **Robotics platform** | Viam: hardware drivers, frame system, motion planning (Python SDK) |
| **Perception** | OpenCV · NumPy · point clouds (PCD) |
| **Speech in** | faster-whisper (CTranslate2, CUDA) |
| **Reasoning** | Gemini · Claude · OpenCode Go models, with function/tool calling |
| **Speech out** | Piper neural TTS (runs offline) |
| **Interface** | aiohttp · WebSockets · MJPEG · vanilla JS · Canvas · SVG |

---

## 🛡️ Safety

| Guard | What it does |
|---|---|
| **Three robot modes** | `offline` (made-up table, everything simulated) · `safe` (real camera and arm readings, motion simulated) · `live` |
| **Workspace limits** | Moves, picks and placements outside a configured box are refused |
| **Move-length cap** | Any single move over 250 mm is refused. This catches *"fifty centimetres"* misheard for *"five"* |
| **Instant stop** | *"Stop"* skips the LLM entirely. There's also a STOP button, `Esc`, and `Ctrl+C` |
| **Tool scoping** | Each task can only call the tools it actually needs |
| **Local only** | The dashboard only accepts connections from the same computer by default |

---

## 🚀 Getting started

### Requirements

- Linux and Python 3.14 (what it was developed on). An NVIDIA GPU is recommended for Whisper, but the CPU works too.
- A Viam machine with these resources:

  | Resource | Name | Notes |
  |---|---|---|
  | Arm | `arm` | The arm's base is the world origin, and z = 0 is the table top |
  | Gripper | `gripper` | |
  | Camera | `cam` | Wrist camera that provides **colour images and point clouds** |
  | Camera (optional) | `webcam` | Overview camera, shown on the dashboard only |
  | Motion service | `builtin` | |

- For sorting and storing: a drawer unit, with the gripper poses for each knob recorded in `waypoints.json`.

### Install

```bash
git clone https://github.com/sparshv03/Dum-E-Agentic-ARM.git
cd Dum-E-Agentic-ARM

python3 -m venv viam_venv          # ui/start.sh expects this name
source viam_venv/bin/activate

pip install viam-sdk opencv-python python-dotenv
pip install -r voice_assistant/requirements.txt

sudo apt install libportaudio2     # optional: better mic support
```

> **No NVIDIA GPU?** In `voice_assistant/config.py`, set `WHISPER_DEVICE = "cpu"` and `WHISPER_COMPUTE_TYPE = "int8"`.

### Configure

```bash
cp .env.example .env               # then fill in your keys. .env is git-ignored
```

| Variable | Where to get it |
|---|---|
| `VIAM_ADDRESS`, `VIAM_API_KEY`, `VIAM_API_KEY_ID` | Your machine's **CONNECT** tab in [app.viam.com](https://app.viam.com) |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENCODE_API_KEY` | The LLM provider you use. Set `LLM_PROVIDER` in `config.py` to match |

Everything else is in **`voice_assistant/config.py`**: robot mode, LLM provider, always-listening vs. push-to-talk, which tools are enabled, safety limits, and the speech models.

> 💡 **Calibration is specific to each rig.** The pick and place heights, gripper offsets, home pose and colour thresholds are at the top of `voice_assistant/tools.py`. Start in `safe` mode, and set `WORKSPACE_LIMITS` for your own table before going `live`.

### Run

```bash
./ui/start.sh                                      # dashboard: loads .env, opens http://localhost:8765
python ui/server.py --mode safe --provider gemini  # or choose mode and provider yourself
```

Or use voice only, in the terminal:

```bash
set -a; source .env; set +a
python voice_assistant/assistant.py
```

<details>
<summary><b>🧪 Test tools: try every skill without talking to the robot</b></summary>

<br/>

```bash
python voice_assistant/test_stacking.py                       # offline: made-up table, nothing connects
python voice_assistant/test_stacking.py safe                  # real scan, simulated motion
python voice_assistant/test_stacking.py safe --ai "stack the blocks"   # the full LLM path
python voice_assistant/test_drawers.py safe sort              # whole drawer sort, simulated
python voice_assistant/test_drawers.py live open 1            # really opens drawer 1 (asks first)
python voice_assistant/check_poses.py 300 0 600 180           # can the planner reach this pose? (nothing moves)
python drawer.py                                              # drawer-motion self-check, no hardware
python test_perception.py                                     # perception smoke test on the live camera
```

</details>

<details>
<summary><b>🧩 Extending Dum-E: add a skill or a task</b></summary>

<br/>

**A new skill** is one decorated function in `voice_assistant/robot_tools.py`:

```python
@tool("Wave hello by rocking the gripper side to side.", moves_robot=True)
async def wave(robot: RobotContext):
    ...
    return {"waved": True}
```

Then enable it in `TOOLS_ENABLED` in `config.py`, and list it under the tasks in `tasks.json` that should be able to use it. It's converted automatically into the format each LLM provider expects.

**A new task** is one entry in `voice_assistant/tasks.json`:
- a `description`, which the router reads to pick the task
- its `tools`
- step-by-step `instructions`
- optionally `max_tool_rounds`

</details>

<details>
<summary><b>📁 Project structure</b></summary>

<br/>

```
.
├── voice_assistant/
│   ├── assistant.py          # entry point: mic → router → LLM + tools → voice
│   ├── config.py             # every setting in one place
│   ├── tasks.json / tasks.py # task definitions + the LLM router
│   ├── robot_tools.py        # the @tool functions the AI can call, plus safety checks
│   ├── tools.py              # Workcell: perception, world model, pick/place/stack/drawers
│   ├── gemini_api.py         # LLM back-ends behind one RobotAgent interface
│   ├── claude_api.py
│   ├── opencode_api.py
│   ├── wisper.py             # speech to text (faster-whisper)
│   ├── tts.py / audio_io.py  # Piper TTS and mic/speaker I/O
│   ├── test_stacking.py      # test tools: offline / safe / live
│   ├── test_drawers.py
│   └── check_poses.py        # motion-planner reachability check
├── ui/
│   ├── server.py             # dashboard backend: camera streams, WebSocket event hub
│   ├── web/                  # dashboard frontend (HTML/CSS/JS)
│   └── start.sh              # launcher
├── drawer.py                 # drawer open/close motions from recorded waypoints
├── waypoints.json            # recorded knob poses for each drawer
├── perception.py             # colour and shape detection
├── scan_and_stack.py         # the original scan-and-stack prototype
├── camera_feed.py            # standalone multi-camera viewer
├── test_perception.py        # perception smoke test
├── main.py                   # connection check
├── .env.example              # template for your keys
└── LICENSE
```

</details>

---

## 📌 Known limitations

- **Tuned for one rig.** Heights, offsets, waypoints and colour thresholds need re-tuning on other hardware.
- **Colour-based detection.** The detector uses HSV thresholds, so pale or shadowed surfaces can be misread, and objects seen at an angle are sometimes given the wrong shape.
- **Scans take seconds, not milliseconds.** Capturing the point cloud took about 9 s on our setup.
- **A tall tower's top can't be measured.** Depth readings very close to the camera are unreliable.

---

## 👤 Author

**Sparsh Vaidya**: [github.com/sparshv03](https://github.com/sparshv03)

## 📄 License

Released under the [MIT License](LICENSE).
