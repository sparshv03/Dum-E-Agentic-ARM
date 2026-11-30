"""
tts.py - speaks Claude's replies out loud.

Engines (choose in config.TTS_ENGINE; if one can't start, the next one down is used):
    "piper"  - natural-sounding neural voice, runs offline. The voice downloads once (~60 MB).
    "system" - the OS voice (spd-say / espeak-ng / espeak on Linux, say on macOS). Robotic, zero setup.
    "print"  - no audio, text only.

    tts = TextToSpeech()
    await tts.say("Opening the gripper.")   # prints + starts speaking, returns right away
    await tts.wait()                         # until it's done talking

Test it on its own:  python tts.py "hello there"
"""
import asyncio
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import config
from audio_io import play_pcm

ENGINES = ("piper", "system", "print")


class TextToSpeech:
    def __init__(self, engine: str | None = None):
        engine = engine or (config.TTS_ENGINE if config.VOICE_OUTPUT else "print")
        for name in (engine, *(e for e in ENGINES if e != engine)):
            try:
                self._speak = getattr(self, f"_init_{name}")()
                self.engine = name
                break
            except Exception as e:
                print(f"[tts] {name} unavailable ({e}), trying the next engine")
        self._speaking: asyncio.Task | None = None
        print(f"[tts] using {self.engine}")

    # ------------------------------------------------------------- engines
    def _init_piper(self):
        from piper import PiperVoice
        from piper.download_voices import download_voice

        voice_dir = Path(config.PIPER_VOICE_DIR)
        model = voice_dir / f"{config.PIPER_VOICE}.onnx"
        if not model.exists():
            print(f"[tts] downloading Piper voice {config.PIPER_VOICE} (one time) ...")
            voice_dir.mkdir(parents=True, exist_ok=True)
            # download into a temp folder first so a dropped connection can't
            # leave a half-written voice that looks installed
            with tempfile.TemporaryDirectory(dir=voice_dir) as tmp:
                download_voice(config.PIPER_VOICE, Path(tmp))
                for f in Path(tmp).iterdir():
                    f.replace(voice_dir / f.name)
        voice = PiperVoice.load(model)

        def speak(text: str):
            chunks = [c.audio_int16_array for c in voice.synthesize(text)]
            if chunks:
                play_pcm(np.concatenate(chunks), voice.config.sample_rate)
        return speak

    def _init_system(self):
        for cmd in (["spd-say", "-w"], ["espeak-ng"], ["espeak"], ["say"]):
            if shutil.which(cmd[0]):
                return lambda text: subprocess.run([*cmd, text], check=False)
        raise RuntimeError("no spd-say, espeak or say command found")

    def _init_print(self):
        return lambda text: None

    # ----------------------------------------------------------------- api
    def speak(self, text: str):
        """Speak and block until finished."""
        self._speak(clean(text))

    async def say(self, text: str):
        """Print `text` and start speaking it in the background, after anything still being said."""
        print(f"Robot: {text}")
        await self.wait()
        self._speaking = asyncio.create_task(asyncio.to_thread(self.speak, text))

    async def wait(self):
        """Wait until everything queued with say() has been spoken."""
        if self._speaking is None:
            return
        task, self._speaking = self._speaking, None
        try:
            await task
        except Exception as e:
            print(f"[tts] {e}")


def clean(text: str) -> str:
    """Strip markdown symbols Claude might slip in, so they aren't read out."""
    return re.sub(r"[*_#`>|]", "", text).strip()


if __name__ == "__main__":
    TextToSpeech().speak(" ".join(sys.argv[1:]) or "Hello, I am your robot arm.")
