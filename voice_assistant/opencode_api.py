"""
opencode_api.py - the "brain" (OpenCode Go version): sends what the person said
to a model on OpenCode Go (Muse Spark, Kimi, GLM ...), runs the robot tools it
asks for, and passes along everything it wants to say.

Each command first goes through the task router (tasks.py): a quick call picks
the task (sorting, stacking, ...), and the model then works on the command
with only that task's tools and instructions.

OpenCode Go serves most models in the OpenAI chat-completions format and some
(Muse Spark, GPT, Grok) only in the OpenAI Responses format. The conversation
is kept in chat format and translated for Responses models. Plain httpx, no
extra SDK.

Used when config.LLM_PROVIDER = "opencode". Needs OPENCODE_API_KEY in the
environment (https://opencode.ai/auth).
Try it without voice or robot:  python opencode_api.py
"""
import asyncio
import json
import uuid
from typing import Awaitable, Callable

import httpx

import config
from robot_tools import RobotContext, Tool, run_in_order, system_prompt, tools_for
from tasks import Task, TaskRouter

Say = Callable[[str], Awaitable[None]]

# the parts of an assistant message worth sending back next round; reasoning
# models (DeepSeek, Kimi) want their reasoning back alongside their tool calls
KEEP_KEYS = ("role", "content", "tool_calls", "reasoning_content", "reasoning", "reasoning_details")

# models Go only serves on /responses; everything else goes to /chat/completions
RESPONSES_MODELS = ("muse-spark", "gpt-", "grok-")

# Go refuses requests without a user agent of the app's own and a stable
# x-opencode-session per conversation (https://opencode.ai/docs/go/)
USER_AGENT = "viam-arm-assistant/1.0"


class OpenCodeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def openai_tool(t: Tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": {
                "type": "object",
                "properties": t.params,
                "required": list(t.params),
            },
        },
    }


def arguments(call: dict) -> dict:
    """A tool call's arguments. Garbled JSON gives {}, so the tool fails with a missing-argument
    error the model can read, and run_in_order skips whatever came after it."""
    try:
        args = json.loads(call["function"].get("arguments") or "{}")
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}


def tool_message(call: dict, result: dict) -> dict:
    return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}


# ------------------------------------------------ Responses-format translation
def responses_tool(tool: dict) -> dict:
    # strict off: the Responses API turns it on by default, which needs schemas we don't write
    return {"type": "function", **tool["function"], "strict": False}


def responses_input(messages: list[dict]) -> list[dict]:
    """The chat-format history as Responses input items."""
    items = []
    for m in messages:
        if m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": m["content"]})
            continue
        if m.get("content"):
            items.append({"role": m["role"], "content": m["content"]})
        for c in m.get("tool_calls") or []:
            items.append({"type": "function_call", "call_id": c["id"],
                          "name": c["function"]["name"], "arguments": c["function"]["arguments"]})
    return items


def responses_choice(data: dict) -> dict | None:
    """A Responses reply as a chat-format choice, or None if it holds nothing usable."""
    text, calls = [], []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            text += [c.get("text", "") for c in item.get("content") or [] if c.get("type") == "output_text"]
        elif item.get("type") == "function_call":
            calls.append({"id": item["call_id"], "type": "function",
                          "function": {"name": item["name"], "arguments": item.get("arguments") or "{}"}})
    if not text and not calls:
        return None
    message = {"role": "assistant", "content": " ".join(t.strip() for t in text if t.strip())}
    if calls:
        message["tool_calls"] = calls
    cut_off = (data.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
    return {"message": message, "finish_reason": "length" if cut_off else "tool_calls" if calls else "stop"}


class RobotAgent:
    def __init__(self, robot: RobotContext):
        self.robot = robot
        if not config.OPENCODE_API_KEY:
            raise SystemExit("No OpenCode API key found. Run: export OPENCODE_API_KEY=...")
        self.client = httpx.AsyncClient(
            base_url=config.OPENCODE_BASE_URL,
            headers={"Authorization": f"Bearer {config.OPENCODE_API_KEY}", "User-Agent": USER_AGENT},
            timeout=httpx.Timeout(120, connect=15),
        )
        self.router = TaskRouter()
        self.history: list[dict] = []
        self.session = uuid.uuid4().hex
        self.use_task(self.router.current)

    def use_task(self, task: Task):
        """Switch the model to a task's tools and instructions."""
        self.task = task
        tools = tools_for(task.tools)
        self.tool_names = [t.name for t in tools]
        self.tools = [openai_tool(t) for t in tools]
        self.system = system_prompt(self.robot.mode, task)

    def reset(self):
        self.history.clear()
        self.session = uuid.uuid4().hex
        self.router.reset()
        self.use_task(self.router.current)

    async def respond(self, user_text: str, say: Say) -> None:
        """Handle one thing the person said. `say` is awaited with every bit of text the model produces."""
        task = await self.router.route(user_text, self._classify)
        print(f"[task] {task.name}")
        if task is not self.task:
            self.use_task(task)
        self.history.append({"role": "user", "content": user_text})
        for _ in range(task.max_tool_rounds):
            choice, problem = await self._ask()
            if choice is None:
                return await self._reply(say, problem)

            message = {k: v for k, v in choice["message"].items() if k in KEEP_KEYS and v is not None}
            message["role"] = "assistant"
            message.setdefault("content", "")
            self.history.append(message)

            words = (message["content"] or "").strip()
            if words:
                await say(words)

            calls = message.get("tool_calls") or []
            if not calls:
                return
            if choice.get("finish_reason") == "length":
                # Cut off mid tool call. Answer the calls so the history stays valid.
                self.history.extend(tool_message(c, {"error": "Not run: the response was cut off."})
                                    for c in calls)
                return

            results = await run_in_order(self.robot, [(c["function"]["name"], arguments(c)) for c in calls],
                                         set(self.tool_names))
            self.history.extend(tool_message(c, result) for c, (result, _) in zip(calls, results))

        await self._reply(say, "That took more steps than I'm allowed for one command. "
                               "Tell me if I should keep going.")

    async def _classify(self, system: str, prompt: str, schema: dict) -> dict | None:
        """One JSON answer, shaped by `schema`. Used by the task router."""
        system = (f"{system}\n\nAnswer with only a JSON object matching this schema, nothing else:\n"
                  f"{json.dumps(schema)}")
        try:
            choice = await self._complete(config.OPENCODE_ROUTER_MODEL, system,
                                          [{"role": "user", "content": prompt}], 4000, json_mode=True)
            text = (choice["message"].get("content") or "").strip() if choice else ""
            # some models wrap JSON in a ```json fence despite being asked not to
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(text)
        except (OpenCodeError, httpx.TransportError, json.JSONDecodeError) as e:
            print(f"[router] OpenCode call failed: {e}")
            return None

    async def _reply(self, say: Say, text: str):
        """Say something that didn't come from the model (errors, limits) and record it as
        the assistant's turn, so the history stays well formed."""
        self.history.append({"role": "assistant", "content": text})
        await say(text)

    async def _ask(self) -> tuple[dict | None, str]:
        """Returns (choice, "") or (None, what to tell the person)."""
        try:
            choice = await self._complete(config.OPENCODE_MODEL, self.system, self.history,
                                          config.OPENCODE_MAX_TOKENS, self.tools)
        except OpenCodeError as e:
            if e.status in (401, 403):
                raise SystemExit(f"OpenCode rejected the API key ({e.status}). Check OPENCODE_API_KEY.")
            if e.status == 429:
                return None, "I've hit the OpenCode rate limit. Give me a few seconds and ask again."
            print(f"[opencode] API error {e.status}: {e}")
            return None, "Something went wrong talking to the model. Try again."
        except httpx.TransportError as e:
            print(f"[opencode] network error: {e}")
            return None, "I can't reach OpenCode right now. Check the internet connection."
        if choice is None:
            return None, "Sorry, I couldn't work that one out. Could you say it another way?"
        return choice, ""

    async def _complete(self, model: str, system: str, messages: list[dict], max_tokens: int,
                        tools: list[dict] | None = None, json_mode: bool = False) -> dict | None:
        """One call to `model`, in whichever format Go serves it. Returns a chat-format
        choice ({"message": ..., "finish_reason": ...}) or None if the reply was empty."""
        if model.startswith(RESPONSES_MODELS):
            body = {"model": model, "instructions": system, "input": responses_input(messages),
                    "max_output_tokens": max_tokens, "store": False}
            if tools:
                body["tools"] = [responses_tool(t) for t in tools]
            if json_mode:
                body["text"] = {"format": {"type": "json_object"}}
            data = await self._post("/responses", body)
            choice = responses_choice(data)
        else:
            body = {"model": model, "messages": [{"role": "system", "content": system}, *messages],
                    "max_tokens": max_tokens}
            if tools:
                body["tools"] = tools
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            data = await self._post("/chat/completions", body)
            choices = data.get("choices") or []
            choice = choices[0] if choices and "message" in choices[0] else None
        if choice is None:
            print(f"[opencode] no usable reply: {json.dumps(data)[:300]}")
        return choice

    async def _post(self, path: str, body: dict) -> dict:
        """POST to OpenCode Go, riding out brief 429s / 5xx with a few retries."""
        for attempt in range(3):
            response = await self.client.post(path, json=body, headers={"x-opencode-session": self.session})
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
            if response.status_code >= 400:
                try:
                    message = response.json().get("error", {}).get("message") or response.text
                except (ValueError, AttributeError):
                    message = response.text
                raise OpenCodeError(response.status_code, message[:500])
            return response.json()


if __name__ == "__main__":
    # Text-only chat with the offline robot: checks the OpenCode + tools part on its own.
    from robot_tools import connect_robot

    async def chat():
        agent = RobotAgent(await connect_robot("offline"))
        print(f"Model: {config.OPENCODE_MODEL}\nTasks: {', '.join(agent.router.tasks)}\n"
              "Type a command (Ctrl+C to quit).")

        async def say(text: str):
            print(f"Robot: {text}")

        while True:
            await agent.respond(input("\nYou: "), say)

    try:
        asyncio.run(chat())
    except (KeyboardInterrupt, EOFError):
        pass
