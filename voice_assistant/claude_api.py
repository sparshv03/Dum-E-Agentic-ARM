"""
claude_api.py - the "brain": sends what the person said to Claude, runs the
robot tools Claude asks for, and passes along everything Claude wants to say.

Each command first goes through the task router (tasks.py): a quick Claude call
picks the task (sorting, stacking, ...), and Claude then works on the command
with only that task's tools and instructions.

The conversation history lives in RobotAgent, so follow-ups like "now put it
down" work. agent.reset() starts fresh.

Used when config.LLM_PROVIDER = "claude". Needs ANTHROPIC_API_KEY in the environment.
Try it without voice or robot:  python claude_api.py
"""
import asyncio
import json
from typing import Awaitable, Callable

import anthropic

import config
from robot_tools import RobotContext, Tool, run_in_order, system_prompt, tools_for
from tasks import Task, TaskRouter

# Opus 5 can decline a request on safety grounds; this beta re-runs a declined
# request on Anthropic's recommended fallback model instead of failing.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

Say = Callable[[str], Awaitable[None]]


def claude_tool(t: Tool) -> dict:
    return {
        "name": t.name,
        "description": t.description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": t.params,
            "required": list(t.params),
            "additionalProperties": False,
        },
    }


def tool_result(call, result: dict, is_error: bool = False) -> dict:
    return {"type": "tool_result", "tool_use_id": call.id,
            "content": json.dumps(result), "is_error": is_error}


class RobotAgent:
    def __init__(self, robot: RobotContext):
        self.robot = robot
        self.client = anthropic.AsyncAnthropic()
        if not (self.client.api_key or self.client.auth_token or self.client.credentials):
            raise SystemExit("No Claude credentials found. Run: export ANTHROPIC_API_KEY=sk-ant-...")
        self.router = TaskRouter()
        self.history: list[dict] = []
        self.use_task(self.router.current)

    def use_task(self, task: Task):
        """Switch Claude to a task's tools and instructions."""
        self.task = task
        tools = tools_for(task.tools)
        self.tool_names = [t.name for t in tools]
        self.tools = [claude_tool(t) for t in tools]
        self.system = system_prompt(self.robot.mode, task)

    def reset(self):
        self.history.clear()
        self.router.reset()
        self.use_task(self.router.current)

    async def respond(self, user_text: str, say: Say) -> None:
        """Handle one thing the person said. `say` is awaited with every bit of text Claude produces."""
        task = await self.router.route(user_text, self._classify)
        print(f"[task] {task.name}")
        if task is not self.task:
            self.use_task(task)
        self.history.append({"role": "user", "content": user_text})
        for _ in range(task.max_tool_rounds):
            response = await self._ask_claude(say)
            if response is None:
                return
            if response.stop_reason == "refusal":
                await say("Sorry, I can't help with that one.")
                return
            self.history.append({"role": "assistant", "content": response.content})

            words = " ".join(b.text for b in response.content if b.type == "text").strip()
            if words:
                await say(words)

            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                return
            if response.stop_reason != "tool_use":
                # Cut off mid tool call (max_tokens). Answer the calls so history stays valid.
                self.history.append({"role": "user", "content": [
                    tool_result(c, {"error": "Not run: the response was cut off."}, True) for c in calls]})
                return
            results = await run_in_order(self.robot, [(c.name, c.input) for c in calls],
                                         set(self.tool_names))
            self.history.append({"role": "user", "content": [
                tool_result(c, result, is_error) for c, (result, is_error) in zip(calls, results)]})

        await say("That took more steps than I'm allowed for one command. Tell me if I should keep going.")

    async def _classify(self, system: str, prompt: str, schema: dict) -> dict | None:
        """One JSON answer from Claude, shaped by `schema`. Used by the task router."""
        try:
            response = await self.client.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=4000,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": config.ROUTER_CLAUDE_EFFORT,
                               "format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.APIError as e:
            print(f"[router] Claude call failed: {e}")
            return None
        if response.stop_reason != "end_turn":
            print(f"[router] no answer ({response.stop_reason})")
            return None
        return json.loads(next(b.text for b in response.content if b.type == "text"))

    async def _ask_claude(self, say: Say):
        kwargs = {"tools": self.tools} if self.tools else {}
        try:
            return await self.client.beta.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=config.CLAUDE_MAX_TOKENS,
                system=self.system,
                messages=self.history,
                thinking={"type": "adaptive"},
                output_config={"effort": config.CLAUDE_EFFORT},
                cache_control={"type": "ephemeral"},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                **kwargs,
            )
        except anthropic.AuthenticationError:
            raise SystemExit("Claude rejected the API key. Set ANTHROPIC_API_KEY and restart.")
        except anthropic.RateLimitError:
            await say("I'm being rate limited. Give me a few seconds and ask again.")
        except anthropic.APIStatusError as e:
            print(f"[claude] API error {e.status_code}: {e.message}")
            await say("Something went wrong talking to Claude. Try again.")
        except anthropic.APIConnectionError:
            await say("I can't reach Claude right now. Check the internet connection.")
        return None


if __name__ == "__main__":
    # Text-only chat with the offline robot: checks the Claude + tools part on its own.
    from robot_tools import connect_robot

    async def chat():
        agent = RobotAgent(await connect_robot("offline"))
        print(f"Tasks: {', '.join(agent.router.tasks)}\nType a command (Ctrl+C to quit).")

        async def say(text: str):
            print(f"Robot: {text}")

        while True:
            await agent.respond(input("\nYou: "), say)

    try:
        asyncio.run(chat())
    except (KeyboardInterrupt, EOFError):
        pass
