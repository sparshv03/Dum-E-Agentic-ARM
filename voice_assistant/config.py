"""


Everything you're likely to change lives here: which pipeline stages are on,
which robot tools LLM may use, model settings, audio settings and safety
limits. The other files only read these values.
"""
import os

# ============================================================ pipeline stages
VOICE_INPUT = True    # True: talk into the mic (Whisper). False: type commands.
VOICE_OUTPUT = True   # True: replies are spoken aloud. False: printed only.
PUSH_TO_TALK = True   # True: press Enter before each command (best in noisy rooms).
                      # False: always listening, starts recording when you speak.

# "offline" -> no robot connection; every tool pretends. Test voice + Claude anywhere.
# "safe"    -> connects to the robot; camera and position reads are real, but
#              anything that moves the arm or gripper only pretends.
# "live"    -> the real thing: the arm moves.
ROBOT_MODE = "safe"

# ================================================================= robot tools
# Every ability the AI has is an @tool function in robot_tools.py.
# This is the master switch: a tool switched off here is never used, whatever
# the task says. To add a new ability:
#   1. write an @tool function in robot_tools.py
#   2. add its name here with True
#   3. add it to the "tools" of each task in tasks.json that should use it
TOOLS_ENABLED = {
    # looking
    "scan_scene": True,      # goes to home_pos first: the camera rides on the arm
    "find_objects": True,
    "get_arm_position": True,
    # moving
    "move_arm_to": True,
    "move_arm_by": True,
    "home_pos": True,
    "open_gripper": True,
    "close_gripper": True,
    "stop_robot": True,
    # the stacking script's pick / place / stack routines (tools.py)
    "pick_object": True,
    "place_object": True,
    "stack_objects": True,
    # the drawer unit: drawer.py's recorded knob moves, run through tools.py
    "open_drawer": True,
    "close_drawer": True,
    "put_in_drawer": True,
    "sort_into_drawers": True,
}

# ======================================================================= tasks
# Before handling a command, a quick extra LLM call picks the task it belongs to
# (general / sorting / stacking ...). Each task in tasks.json lists the tools it
# may use and the instructions it follows. Add new tasks there.
TASKS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks.json")
ROUTER_CLAUDE_EFFORT = "low"            # the router's job is easy; keep it fast
ROUTER_GEMINI_THINKING_LEVEL = "low"

# ======================================================================= brain
LLM_PROVIDER = "opencode"    # "gemini" (gemini_api.py), "claude" (claude_api.py)
                             # or "opencode" (opencode_api.py)
MAX_TOOL_ROUNDS = 10         # cap on back-and-forth tool calls for one spoken command
                             # (a task in tasks.json can raise it with "max_tool_rounds")

# Gemini - needs GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_THINKING_LEVEL = "low"   # minimal | low | medium | high (Gemini 3 models; lower = faster)

# Claude - needs ANTHROPIC_API_KEY
CLAUDE_MODEL = "claude-opus-5"
CLAUDE_EFFORT = "medium"     # low | medium | high | xhigh | max  (lower = faster replies)
CLAUDE_MAX_TOKENS = 16000

# OpenCode Go - needs OPENCODE_API_KEY (https://opencode.ai/auth)
# Works with muse-spark-*, gpt-*, grok-* (Responses format) and kimi-*, glm-*,
# deepseek-*, mimo-*, longcat-*, hy* (chat format). Not minimax-* / qwen*: Go
# serves those in Anthropic's format. Full list: curl https://opencode.ai/zen/go/v1/models
OPENCODE_API_KEY = os.environ.get("OPENCODE_API_KEY", "")
OPENCODE_BASE_URL = "https://opencode.ai/zen/go/v1"
OPENCODE_MODEL = "muse-spark-1.3-contributor"
OPENCODE_ROUTER_MODEL = "glm-5.3-flash"   # picks the task for each command; a fast model is plenty
OPENCODE_MAX_TOKENS = 16000

SYSTEM_PROMPT = """\
You are the voice of a robot arm. A person gives you spoken commands; their words come \
from speech recognition and may contain small mistakes, so read them generously \
("grip her" probably means "gripper"). Everything you write is read aloud by a \
text-to-speech voice.

Speaking:
- Keep replies to one or two short sentences of plain spoken English. No markdown, lists, emoji or symbols.
- Round numbers the way a person would say them ("about five centimetres") unless asked for exact values.
- Before calling a tool that moves the arm or gripper, say a few words about what you're doing, like "Opening the gripper."

Acting:
- Do what the person asked and nothing more. If a request is ambiguous or looks unsafe, ask one short question instead of guessing.
- If none of your tools can do what they asked, say so plainly.
- If a tool returns an error, explain it briefly and don't keep retrying the same action."""

# How the arm's axes map to what a person means by left/right/forward.
# PLACEHOLDER - check it on your arm: move +x a little and see which way it goes.
FRAME_DESCRIPTION = (
    "+x points forward, away from the robot base; +y points to the robot's left; +z points up."
)

# ============================================================== speech-to-text
WHISPER_MODEL = "base.en"    # tiny.en / base.en / small.en / medium.en - bigger = more accurate, slower
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_LANGUAGE = "en"
# Words Whisper should expect, so it spells robot terms right.
WHISPER_HINT = ("Robot arm commands: gripper, pick up, put down, place, cube, block, drawer, "
                "sort, red, blue, green, yellow, left, right, up, down, centimetres.")

MIC_SAMPLE_RATE = 16000
SILENCE_SECONDS = 1.0        # stop recording after this much quiet
MAX_RECORD_SECONDS = 15
LISTEN_TIMEOUT_SECONDS = 8   # push-to-talk: give up if nobody starts talking within this
# Mic tuning - only touch if it cuts you off early or never stops recording.
SPEECH_THRESHOLD_MULTIPLIER = 3.0  # how much louder than room noise counts as speech
MIN_SPEECH_LEVEL = 300             # floor for that threshold (int16 RMS)

# ============================================================== text-to-speech
TTS_ENGINE = "piper"   # "piper" (natural, offline) | "system" (spd-say/espeak/say) | "print"
PIPER_VOICE = "en_US-lessac-medium"   # list others: python -m piper.download_voices
PIPER_VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")

# ================================================================ conversation
GREETING = "Hi, I'm Dum E. What can I do for you today?"
STOP_WORDS = {"stop", "halt", "freeze", "emergency stop", "stop stop"}  # skips Claude, stops instantly
RESET_WORDS = {"reset", "new conversation", "forget everything"}
EXIT_WORDS = {"exit", "quit", "goodbye", "shut down"}

# ======================================================================= robot
VIAM_ADDRESS = os.environ.get("VIAM_ADDRESS", "")
VIAM_API_KEY = os.environ.get("VIAM_API_KEY", "")
VIAM_API_KEY_ID = os.environ.get("VIAM_API_KEY_ID", "")
ARM_NAME = "arm"
GRIPPER_NAME = "gripper"
CAMERA_NAME = "cam"
# The home pose, the stacking spot and the pick / place heights are calibration
# from the stacking script: they live at the top of tools.py.

# ====================================================================== safety
# Moves, picks and put-down spots outside this box are refused (mm, world frame;
# on this robot the arm's base is the world origin).
# PLACEHOLDERS - jog the arm to the edges of your table, read get_arm_position,
# and put real numbers here before using "live" mode.
WORKSPACE_LIMITS = {"x": (-700, 700), "y": (-700, 700), "z": (50, 700)}
MAX_MOVE_MM = 250   # refuse any single move_arm_to / move_arm_by longer than this (catches "50 cm" misheard for "5 cm")
