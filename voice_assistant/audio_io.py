"""
audio_io.py - microphone input and speaker output.

Uses sounddevice (PortAudio) when it's available, otherwise the ALSA command
line tools arecord / aplay that ship with most Linux installs.
To use sounddevice on Linux:  sudo apt install libportaudio2
"""
import shutil
import subprocess

import numpy as np

try:
    import sounddevice as sd
except OSError:  # PortAudio shared library isn't installed
    sd = None

NO_AUDIO = "install PortAudio (sudo apt install libportaudio2) or alsa-utils"


class _SoundDeviceMic:
    def __init__(self, rate: int, block: int):
        self.block = block
        self.stream = sd.InputStream(samplerate=rate, channels=1, dtype="int16", blocksize=block)

    def __enter__(self):
        self.stream.start()
        return self

    def read(self) -> np.ndarray:
        data, _overflowed = self.stream.read(self.block)
        return data[:, 0]

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()


class _ArecordMic:
    def __init__(self, rate: int, block: int):
        self.block = block
        self.cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE)
        return self

    def read(self) -> np.ndarray:
        raw = self.proc.stdout.read(self.block * 2)
        if len(raw) < self.block * 2:
            raise RuntimeError("microphone stream ended - is a mic connected?")
        return np.frombuffer(raw, dtype=np.int16)

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()


def open_mic(rate: int, block: int):
    """Context manager; .read() returns the next `block` samples as int16."""
    if sd is not None:
        return _SoundDeviceMic(rate, block)
    if shutil.which("arecord"):
        return _ArecordMic(rate, block)
    raise RuntimeError(f"No way to record audio: {NO_AUDIO}.")


def play_pcm(samples: np.ndarray, rate: int):
    """Play mono int16 audio and block until it's finished."""
    samples = samples.astype(np.int16)
    if sd is not None:
        sd.play(samples, rate)
        sd.wait()
        return
    for cmd in (["aplay", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"],
                ["pw-play", "--format", "s16", "--rate", str(rate), "--channels", "1", "-"]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, input=samples.tobytes(), check=False)
            return
    raise RuntimeError(f"No way to play audio: {NO_AUDIO}.")
