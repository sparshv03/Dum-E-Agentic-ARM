"""
tasks.py - the task layer between what the person says and the robot tools.

    "sort the blocks by colour"
        -> router: one quick LLM call picks a task from tasks.json  ->  "sorting"
        -> the agent handles the command with only that task's tools and instructions

Tasks are defined in tasks.json. Each one has:
    description      - how the router recognises it (examples of what people say help most)
    tools            - which @tool functions from robot_tools.py the task may use
    instructions     - the step-by-step recipe the AI follows for this task
    max_tool_rounds  - optional, overrides config.MAX_TOOL_ROUNDS for long jobs

Adding a task (chess, folding clothes, ...):
    1. write any new @tool functions it needs in robot_tools.py and switch them on
       in config.TOOLS_ENABLED
    2. add an entry to tasks.json
"""
import json
from dataclasses import dataclass
from typing import Awaitable, Callable

import config
from robot_tools import REGISTRY, check_tool_config

RECENT_COMMANDS = 4   # how many earlier commands the router sees, so follow-ups stay in their task

ROUTER_SYSTEM = """\
You route spoken commands for a robot arm to the task that should handle them. The words \
come from speech recognition and may contain small mistakes, so read them generously.

Pick the one task whose description fits the new command best. If the command continues, \
adjusts or answers a question about the current task ("now the green ones too", "by shape \
instead", "yes", "keep going"), pick the current task. Otherwise switch, even back to \
"{default}" - e.g. the person finishes a robot job and then just chats, asks something \
unrelated, or a robot job finishes and they move on. Pick "{default}" when nothing else \
clearly fits.

<tasks>
{catalog}
</tasks>"""

# (system, prompt, json_schema) -> the parsed JSON reply, or None if the call failed.
# opencode_api.py, claude_api.py and gemini_api.py each provide one.
Classify = Callable[[str, str, dict], Awaitable[dict | None]]


@dataclass
class Task:
    name: str
    description: str
    tools: list[str]
    instructions: str
    max_tool_rounds: int


def load_tasks(path: str = config.TASKS_FILE) -> tuple[dict[str, Task], str]:
    """Read tasks.json. Returns ({name: Task}, default task name)."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"Can't read the task file {path}: {e}")

    check_tool_config()
    tasks = {}
    for name, spec in data["tasks"].items():
        unknown = [t for t in spec["tools"] if t not in REGISTRY]
        if unknown:
            raise SystemExit(f"tasks.json: task '{name}' lists {', '.join(unknown)}, "
                             f"but robot_tools.py has no such tool")
        off = [t for t in spec["tools"] if not config.TOOLS_ENABLED.get(t)]
        if off:
            print(f"[tasks] '{name}' can't use {', '.join(off)}: switched off in config.TOOLS_ENABLED")
        instructions = spec.get("instructions", "")
        if isinstance(instructions, list):   # a list of lines reads better in JSON
            instructions = "\n".join(instructions)
        tasks[name] = Task(name, spec["description"], spec["tools"], instructions,
                           spec.get("max_tool_rounds", config.MAX_TOOL_ROUNDS))

    default = data.get("default_task", "general")
    if default not in tasks:
        raise SystemExit(f"tasks.json: default_task '{default}' isn't one of the tasks")
    return tasks, default


class TaskRouter:
    """Picks the task for each command and remembers the current one."""

    def __init__(self):
        self.tasks, self.default = load_tasks()
        self.current = self.tasks[self.default]
        self.recent: list[str] = []
        catalog = "\n".join(f"- {t.name}: {t.description}" for t in self.tasks.values())
        self.system = ROUTER_SYSTEM.format(default=self.default, catalog=catalog)
        self.schema = {
            "type": "object",
            "properties": {"task": {"type": "string", "enum": list(self.tasks)}},
            "required": ["task"],
            "additionalProperties": False,
        }

    def reset(self):
        self.current = self.tasks[self.default]
        self.recent.clear()

    async def route(self, command: str, classify: Classify) -> Task:
        if len(self.tasks) > 1:
            choice = await classify(self.system, self._prompt(command), self.schema)
            name = (choice or {}).get("task")
            if name in self.tasks:
                self.current = self.tasks[name]
            else:
                print(f"[router] couldn't pick a task, staying with '{self.current.name}'")
        self.recent = (self.recent + [command])[-RECENT_COMMANDS:]
        return self.current

    def _prompt(self, command: str) -> str:
        earlier = "\n".join(f"- {c}" for c in self.recent) or "(none)"
        return (f"Current task: {self.current.name}\n"
                f"Earlier commands, oldest first:\n{earlier}\n\n"
                f"New command: {command}")
