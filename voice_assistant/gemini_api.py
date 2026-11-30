"""
gemini_api.py - the "brain" (Gemini version): sends what the person said to
Gemini, runs the robot tools Gemini asks for, and passes along everything
Gemini wants to say.

Each command first goes through the task router (tasks.py): a quick Gemini call
picks the task (sorting, stacking, ...), and Gemini then works on the command
with only that task's tools and instructions.

Used when config.LLM_PROVIDER = "gemini". Needs GEMINI_API_KEY in the
environment (free key: https://aistudio.google.com/apikey).
Try it without voice or robot:  python gemini_api.py
"""
import asyncio
import json
from typing import Awaitable, Callable

import httpx
from google import genai
from google.genai import errors, types

import config
from robot_tools import RobotContext, Tool, run_in_order, system_prompt, tools_for
from tasks import Task, TaskRouter

Say = Callable[[str], Awaitable[None]]


def gemini_tool(t: Tool) -> types.FunctionDeclaration:
    decl = types.FunctionDeclaration(name=t.name, description=t.description)
    if t.params:  # tools without arguments must leave the schema out
        decl.parameters_json_schema = {
            "type": "object",
            "properties": t.params,
            "required": list(t.params),
        }
    return decl


def thinking(level: str) -> types.ThinkingConfig | None:
    # thinking levels only exist on Gemini 3 models
    return types.ThinkingConfig(thinking_level=level) if config.GEMINI_MODEL.startswith("gemini-3") else None


class RobotAgent:
    def __init__(self, robot: RobotContext):
        self.robot = robot
        try:
            self.client = genai.Client(http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=3)))  # rides out brief 429s / 5xx
        except ValueError:
            raise SystemExit("No Gemini API key found. Run: export GEMINI_API_KEY=...")
        self.router = TaskRouter()
        self.history: list[types.Content] = []
        self.use_task(self.router.current)

    def use_task(self, task: Task):
        """Switch Gemini to a task's tools and instructions."""
        self.task = task
        tools = tools_for(task.tools)
        self.tool_names = [t.name for t in tools]
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt(self.robot.mode, task),
            tools=[types.Tool(function_declarations=[gemini_tool(t) for t in tools])] if tools else None,
            # we run the tools ourselves (in order, with safety checks), not the SDK
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=thinking(config.GEMINI_THINKING_LEVEL),
        )

    def reset(self):
        self.history.clear()
        self.router.reset()
        self.use_task(self.router.current)

    async def respond(self, user_text: str, say: Say) -> None:
        """Handle one thing the person said. `say` is awaited with every bit of text Gemini produces."""
        task = await self.router.route(user_text, self._classify)
        print(f"[task] {task.name}")
        if task is not self.task:
            self.use_task(task)
        self.history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
        for _ in range(task.max_tool_rounds):
            response, problem = await self._ask_gemini()
            if response is None:
                return await self._reply(say, problem)

            candidate = response.candidates[0] if response.candidates else None
            content = candidate.content if candidate else None
            if not content or not content.parts:
                reason = candidate.finish_reason if candidate else response.prompt_feedback
                print(f"[gemini] no usable reply ({reason})")
                return await self._reply(say, "Sorry, I couldn't work that one out. Could you say it another way?")
            # Keep the model's turn exactly as sent: Gemini 3 needs its hidden
            # thought signatures back on the next request.
            self.history.append(content)

            words = " ".join(p.text for p in content.parts if p.text and not p.thought).strip()
            if words:
                await say(words)

            calls = [p.function_call for p in content.parts if p.function_call]
            if not calls:
                return
            results = await run_in_order(self.robot, [(c.name, dict(c.args or {})) for c in calls],
                                         set(self.tool_names))
            self.history.append(types.Content(role="user", parts=[
                types.Part(function_response=types.FunctionResponse(
                    id=c.id, name=c.name, response=result if is_error else {"output": result}))
                for c, (result, is_error) in zip(calls, results)]))

        await self._reply(say, "That took more steps than I'm allowed for one command. "
                               "Tell me if I should keep going.")

    async def _classify(self, system: str, prompt: str, schema: dict) -> dict | None:
        """One JSON answer from Gemini, shaped by `schema`. Used by the task router."""
        try:
            response = await self.client.aio.models.generate_content(
                model=config.GEMINI_MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema={k: v for k, v in schema.items()
                                          if k != "additionalProperties"},
                    thinking_config=thinking(config.ROUTER_GEMINI_THINKING_LEVEL),
                ))
            return json.loads(response.text or "")
        except (errors.APIError, httpx.TransportError, json.JSONDecodeError) as e:
            print(f"[router] Gemini call failed: {e}")
            return None

    async def _reply(self, say: Say, text: str):
        """Say something that didn't come from Gemini (errors, limits) and record it as the
        model's turn, so the history keeps alternating user / model."""
        self.history.append(types.Content(role="model", parts=[types.Part(text=text)]))
        await say(text)

    async def _ask_gemini(self) -> tuple[types.GenerateContentResponse | None, str]:
        """Returns (response, "") or (None, what to tell the person)."""
        try:
            response = await self.client.aio.models.generate_content(
                model=config.GEMINI_MODEL, contents=self.history, config=self.config)
            return response, ""
        except errors.ClientError as e:
            if e.code in (401, 403):
                raise SystemExit(f"Gemini rejected the API key ({e.code}). Check GEMINI_API_KEY.")
            if e.code == 429:
                return None, "I've hit Gemini's rate limit. Give me a few seconds and ask again."
            print(f"[gemini] API error {e.code}: {e.message}")
            return None, "Something went wrong talking to Gemini. Try again."
        except errors.ServerError as e:
            print(f"[gemini] server error {e.code}: {e.message}")
            return None, "Gemini is having trouble right now. Try again in a moment."
        except httpx.TransportError as e:
            print(f"[gemini] network error: {e}")
            return None, "I can't reach Gemini right now. Check the internet connection."


if __name__ == "__main__":
    # Text-only chat with the offline robot: checks the Gemini + tools part on its own.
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
