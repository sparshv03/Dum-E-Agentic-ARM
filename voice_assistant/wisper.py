"""
wisper.py - listens to the microphone and turns speech into text with Whisper
(faster-whisper: runs locally, no API key).

    stt = SpeechToText()
    text = stt.listen()     # blocks: records until you stop talking, returns the words

Test it on its own:
    python wisper.py              # speak once, prints what it heard
    python wisper.py clip.wav     # transcribe a file
"""
import os
import sys
from collections import deque
from typing import Callable

import numpy as np


def _preload_nvidia_libs():
    """faster-whisper's CUDA backend (ctranslate2) dlopen()s cuBLAS/cuDNN by
    soname at inference time. Those .so files live under pip's
    site-packages/nvidia/*/lib, not a system lib dir, and setting
    LD_LIBRARY_PATH from within the running process is too late - glibc reads
    it once at process startup. So instead, load each .so by absolute path
    (RTLD_GLOBAL) here; ctranslate2's later dlopen-by-soname then finds it
    already resident instead of searching the filesystem for it."""
    import ctypes
    import glob

    try:
        import nvidia.cublas, nvidia.cudnn
    except ImportError:
        return
    for pkg in (nvidia.cublas, nvidia.cudnn):
        lib_dir = os.path.join(list(pkg.__path__)[0], "lib")
        for so_path in sorted(glob.glob(os.path.join(lib_dir, "*.so*"))):
            try:
                ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_preload_nvidia_libs()

from faster_whisper import WhisperModel

import config
from audio_io import open_mic

BLOCK_SECONDS = 0.03
PRE_ROLL_SECONDS = 0.3   # keep a little audio from before speech started, so the first word isn't clipped


def level(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


class SpeechToText:
    def __init__(self):
        print(f"[stt] loading Whisper '{config.WHISPER_MODEL}' on {config.WHISPER_DEVICE} ...")
        self.model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                                  compute_type=config.WHISPER_COMPUTE_TYPE)
        self.rate = config.MIC_SAMPLE_RATE
        self.block = int(self.rate * BLOCK_SECONDS)
        self.threshold: float | None = None

    def calibrate(self, seconds: float = 1.0):
        """Measure room noise so speech can be told apart from background."""
        print("[stt] measuring background noise, stay quiet for a second ...")
        with open_mic(self.rate, self.block) as mic:
            levels = [level(mic.read()) for _ in range(int(seconds / BLOCK_SECONDS))]
        noise = float(np.median(levels))
        self.threshold = max(noise * config.SPEECH_THRESHOLD_MULTIPLIER, config.MIN_SPEECH_LEVEL)
        print(f"[stt] noise level {noise:.0f}, speech threshold {self.threshold:.0f}")

    def record(self, timeout: float | None = None,
               on_level: Callable[[float], None] | None = None) -> np.ndarray | None:
        """Record one utterance: waits up to `timeout` s for speech (None = forever),
        stops after config.SILENCE_SECONDS of quiet. Returns float32 audio, or None.
        `on_level` gets the level of every block (for a level meter); it may raise
        to stop recording early."""
        if self.threshold is None:
            self.calibrate()
        pre_roll = deque(maxlen=int(PRE_ROLL_SECONDS / BLOCK_SECONDS))
        chunks, waited, quiet = [], 0.0, 0.0
        with open_mic(self.rate, self.block) as mic:
            while True:
                block = mic.read()
                block_level = level(block)
                if on_level is not None:
                    on_level(block_level)
                loud = block_level > self.threshold
                if not chunks:                      # still waiting for speech to start
                    pre_roll.append(block)
                    if loud:
                        chunks.extend(pre_roll)
                        print("[stt] recording ...")
                        continue
                    waited += BLOCK_SECONDS
                    if timeout is not None and waited > timeout:
                        return None
                    continue
                chunks.append(block)
                quiet = 0.0 if loud else quiet + BLOCK_SECONDS
                if (quiet >= config.SILENCE_SECONDS
                        or len(chunks) * BLOCK_SECONDS >= config.MAX_RECORD_SECONDS):
                    break
        return np.concatenate(chunks).astype(np.float32) / 32768.0

    def transcribe(self, audio) -> str:
        """audio: float32 samples at 16 kHz, or a path to an audio file."""
        segments, _info = self.model.transcribe(
            audio, language=config.WHISPER_LANGUAGE, initial_prompt=config.WHISPER_HINT,
            vad_filter=True,   # drops non-speech, which stops Whisper inventing words from noise
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def listen(self, timeout: float | None = None,
               on_level: Callable[[float], None] | None = None) -> str:
        audio = self.record(timeout, on_level)
        return self.transcribe(audio) if audio is not None else ""


if __name__ == "__main__":
    stt = SpeechToText()
    if len(sys.argv) > 1:
        print(stt.transcribe(sys.argv[1]))
    else:
        print("Say something ...")
        print(f"Heard: {stt.listen(timeout=10)!r}")
