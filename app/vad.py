"""Voice activity detection: when a caller starts and stops speaking."""

from typing import Literal

from pysilero_vad import SileroVoiceActivityDetector

SAMPLE_RATE = 16_000
START_PROBABILITY = 0.5
# Lower than the start level, so speech near the limit doesn't flip back and forth.
STOP_PROBABILITY = 0.35
START_AFTER_S = 0.1  # ignores clicks and other very short sounds
STOP_AFTER_S = 0.5  # a pause shorter than this is still the same speech


class SpeechDetector:
    """Runs Silero on one caller's 16 kHz mono 16-bit PCM, given in pieces of any size."""

    def __init__(self) -> None:
        self._model = SileroVoiceActivityDetector()
        self._window_bytes = self._model.chunk_bytes()
        self._window_s = self._model.chunk_samples() / SAMPLE_RATE
        self._pending = bytearray()
        self._speaking = False
        self._changing_s = 0.0  # how long the audio has disagreed with _speaking

    def add(self, pcm: bytes) -> list[Literal["started", "stopped"]]:
        """Return the changes this audio caused, usually none."""
        changes: list[Literal["started", "stopped"]] = []
        self._pending += pcm
        while len(self._pending) >= self._window_bytes:
            window = bytes(self._pending[: self._window_bytes])
            del self._pending[: self._window_bytes]
            if self._changed(self._model.process_chunk(window)):
                changes.append("started" if self._speaking else "stopped")
        return changes

    def _changed(self, probability: float) -> bool:
        if self._speaking:
            disagrees, needed_s = probability < STOP_PROBABILITY, STOP_AFTER_S
        else:
            disagrees, needed_s = probability >= START_PROBABILITY, START_AFTER_S

        self._changing_s = self._changing_s + self._window_s if disagrees else 0.0
        if self._changing_s < needed_s:
            return False
        self._speaking = not self._speaking
        self._changing_s = 0.0
        return True
