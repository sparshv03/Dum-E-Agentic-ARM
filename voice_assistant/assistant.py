"""
assistant.py - runs the whole human-interaction pipeline:

    mic -> Whisper (wisper.py) -> task router (tasks.py, tasks.json) ->
    Gemini, Claude or OpenCode Go + that task's robot tools (gemini_api.py /
    claude_api.py / opencode_api.py, robot_tools.py) -> voice (tts.py)

    export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY with LLM_PROVIDER = "claude",
                                     # or OPENCODE_API_KEY with LLM_PROVIDER = "opencode"
    python voice_assistant/assistant.py

Switch stages, tools and the AI provider in config.py; define tasks in tasks.json. Ctrl+C stops the arm and quits.
"""
import asyncio
import threading

import config
from robot_tools import connect_robot
from tts import TextToSpeech


async def in_background_thread(fn, *args):
    """Run a blocking call (keyboard, mic) in a daemon thread, so Ctrl+C can quit
    even while it's still waiting."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def worker():
        try:
            result, error = fn(*args), None
        except BaseException as e:
            result, error = None, e

        def deliver():
            if future.done():
                return
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)
        try:
            loop.call_soon_threadsafe(deliver)
        except RuntimeError:  # event loop already closed
            pass

    threading.Thread(target=worker, daemon=True).start()
    return await future


async def get_command(stt) -> str | None:
    """Next command from the person, or None when the keyboard input is closed."""
    try:
        if stt is None:
            return (await in_background_thread(input, "\nYou: ")).strip()
        if config.PUSH_TO_TALK:
            typed = (await in_background_thread(input, "\n[Enter] to talk, or type a command: ")).strip()
            if typed:
                return typed
            print("[stt] speak now ...")
            heard = await in_background_thread(stt.listen, config.LISTEN_TIMEOUT_SECONDS)
        else:
            heard = await in_background_thread(stt.listen, None)
    except EOFError:
        return None
    print(f"You (heard): {heard}" if heard else "[stt] didn't catch anything")
    return heard


def normalize(text: str) -> str:
    return text.lower().strip(" .,!?")


async def main():
    tts = TextToSpeech()
    stt = None
    if config.VOICE_INPUT:
        from wisper import SpeechToText
        stt = SpeechToText()
        stt.calibrate()

    if config.LLM_PROVIDER == "gemini":
        from gemini_api import RobotAgent
    elif config.LLM_PROVIDER == "claude":
        from claude_api import RobotAgent
    elif config.LLM_PROVIDER == "opencode":
        from opencode_api import RobotAgent
    else:
        raise SystemExit(f'LLM_PROVIDER must be "gemini", "claude" or "opencode", not {config.LLM_PROVIDER!r}')

    robot = await connect_robot()
    try:
        agent = RobotAgent(robot)
        print(f"[brain] {config.LLM_PROVIDER} | [robot] mode: {robot.mode} | "
              f"tasks: {', '.join(agent.router.tasks)}")
        await tts.say(config.GREETING)
        while True:
            await tts.wait()    # never listen while talking, or the mic hears the speaker
            command = await get_command(stt)
            if command is None:
                break
            said = normalize(command)
            if not said:
                continue
            if said in config.EXIT_WORDS:
                await tts.say("Bye!")
                break
            if said in config.STOP_WORDS:
                await robot.stop()
                await tts.say("Stopped.")
                continue
            if said in config.RESET_WORDS:
                agent.reset()
                await tts.say("Okay, starting fresh.")
                continue
            print(f"[{config.LLM_PROVIDER}] thinking ...")
            await agent.respond(command, say=tts.say)
    finally:
        await robot.stop()
        await tts.wait()
        await robot.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nbye")
