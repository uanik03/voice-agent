"""Text-to-speech with Deepgram Flux TTS, and the audio track that plays it to the caller."""

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable
from fractions import Fraction
from urllib.parse import urlencode

from aiortc.mediastreams import MediaStreamTrack
from av import AudioFrame
from websockets.asyncio.client import ClientConnection, connect

log = logging.getLogger("uvicorn.error")

URL = "wss://api.deepgram.com/v2/speak"
RATE = 48_000  # what WebRTC uses, so the audio needs no conversion
OPTIONS = {"model": "flux-rohan-en", "encoding": "linear16", "sample_rate": RATE}
FRAME_SAMPLES = RATE // 50  # 20 ms
FRAME_BYTES = FRAME_SAMPLES * 2
SPEECH_TIMEOUT_S = 30
INTERRUPT_TIMEOUT_S = 2
ALMOST_FINISHED_BYTES = RATE * 2  # 1 s


class VoiceTrack(MediaStreamTrack):
    """Plays audio to the caller in real time, and silence when there is nothing to play."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._audio = bytearray()
        self._heard_bytes = 0  # how much of this reply has been played
        self._paused = False
        self._complete = True  # no more audio is coming for this reply
        self._played = asyncio.Event()
        self._played.set()
        self._started_at: float | None = None
        self._samples = 0

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def almost_finished(self) -> bool:
        return self._complete and len(self._audio) < ALMOST_FINISHED_BYTES

    def drop(self) -> int:
        """Throw away what is left of the reply and return how many bytes of it were played."""
        self._audio.clear()
        self.end()
        return self._heard_bytes

    def begin(self) -> None:
        self._heard_bytes = 0
        self._complete = False
        self._played.clear()

    def add(self, pcm: bytes) -> None:
        self._audio += pcm

    def end(self) -> None:
        self._complete = True
        if not self._audio:
            self._played.set()

    async def wait_until_played(self) -> None:
        await self._played.wait()

    async def recv(self) -> AudioFrame:
        # aiortc sends each frame as soon as it gets it, so the pace is set here.
        if self._started_at is None:
            self._started_at = time.monotonic()
        await asyncio.sleep(self._started_at + self._samples / RATE - time.monotonic())

        frame = AudioFrame(format="s16", layout="mono", samples=FRAME_SAMPLES)
        frame.planes[0].update(self._next_pcm())
        frame.sample_rate = RATE
        frame.time_base = Fraction(1, RATE)
        frame.pts = self._samples
        self._samples += FRAME_SAMPLES
        return frame

    def _next_pcm(self) -> bytes:
        if self._paused:
            return bytes(FRAME_BYTES)
        # Less than a full frame waits for the rest, unless it is the end of the reply.
        if len(self._audio) < FRAME_BYTES and not self._complete:
            return bytes(FRAME_BYTES)
        pcm = bytes(self._audio[:FRAME_BYTES])
        del self._audio[:FRAME_BYTES]
        self._heard_bytes += len(pcm)
        if self._complete and not self._audio:
            self._played.set()
        return pcm.ljust(FRAME_BYTES, b"\0")


class Voice:
    """Speaks the agent's replies in one call. Text can be given in pieces, as it is written."""

    def __init__(self, on_error: Callable[[str], None]) -> None:
        self.track = VoiceTrack()
        self._on_error = on_error
        self._outgoing: asyncio.Queue[str] = asyncio.Queue()
        self._speaking = False
        self._text = ""  # the current reply, as far as it has been written
        self._reply_bytes = 0  # its audio, once Deepgram has made all of it
        self._flushed = False
        self._received = asyncio.Event()  # Deepgram is done with the reply
        self._received.set()
        self._discarding = False  # audio still arriving belongs to an interrupted reply
        self._heard_text: str | None = None  # Deepgram's answer to an interruption
        self._done_id: str | None = None  # the last reply Deepgram reported as done
        self._late = False  # Deepgram still has to finish an interrupted reply
        # Deepgram counts audio from the start of the call, without the silences.
        self._earlier_bytes = 0  # before its current reply
        self._turn_bytes = 0  # received for its current reply
        self._last_interrupt_ms = -1
        self._asked_at: float | None = None
        self._task: asyncio.Task[None] | None = None
        self._failed = False
        self._failure_shown = False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        self.track.stop()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def say(self, text: str) -> None:
        if not self._speaking:
            self._speaking = True
            self._reply_bytes = 0
            self._flushed = False
            self._heard_text = None
            if self._failed:
                self._show_failure()
            else:
                self._received.clear()
                self._asked_at = time.monotonic()
                self.track.begin()
        self._text += text
        if not self._failed:
            self._send({"type": "Speak", "text": text})

    async def finish(self) -> None:
        """End the reply and wait until the caller has been played all of it."""
        if not self._speaking:
            return
        self._flush()
        try:
            await asyncio.wait_for(self._received.wait(), SPEECH_TIMEOUT_S)
        except TimeoutError:
            log.error("Text-to-speech did not finish the reply")
        self._speaking = False
        self.track.end()
        await self.track.wait_until_played()
        self._text = ""

    def pause(self) -> None:
        self.track.pause()

    def resume(self) -> None:
        self.track.resume()

    def almost_finished(self) -> bool:
        return self.track.almost_finished()

    async def interrupt(self) -> str:
        """Abandon the reply and return the part of it the caller heard."""
        if not self._text:
            return ""
        self._speaking = False
        self._asked_at = None
        heard_bytes = self.track.drop()
        if not self._received.is_set():
            self._discarding = True
            heard_ms = (self._earlier_bytes + heard_bytes) * 1000 // (RATE * 2)
            # Deepgram refuses a position that hasn't moved since the last interruption.
            self._last_interrupt_ms = max(heard_ms, self._last_interrupt_ms + 1)
            offset = {"type": "time_ms", "value": self._last_interrupt_ms}
            self._send({"type": "Interrupt", "playback_offset": offset})
            try:
                await asyncio.wait_for(self._received.wait(), INTERRUPT_TIMEOUT_S)
            except TimeoutError:
                self._late = True
                log.error("Text-to-speech did not confirm the interruption")
        text, self._text = self._text, ""
        if self._failed:
            return text  # it could only be read on the page
        if not heard_bytes:
            return ""
        if self._heard_text is not None:
            return self._heard_text.strip()
        # Deepgram had already made all the audio, so estimate from how much of it was played.
        made_bytes = self._reply_bytes or self._turn_bytes
        end = len(text) * heard_bytes // max(made_bytes, heard_bytes)
        if end < len(text):
            end = text.rfind(" ", 0, end + 1)
        return text[: max(end, 0)].strip()

    def _flush(self) -> None:
        if not self._flushed:
            self._flushed = True
            self._send({"type": "Flush"})

    def _reply_done(self, speech_id: str | None, earlier_bytes: int) -> None:
        self._done_id = speech_id
        self._earlier_bytes = earlier_bytes
        self._turn_bytes = 0
        self._discarding = False
        if self._late:  # this was the old reply; the current one comes next
            self._late = False
        else:
            self._received.set()

    def _send(self, message: dict[str, object]) -> None:
        self._outgoing.put_nowait(json.dumps(message))

    async def _run(self) -> None:
        try:
            key = os.environ.get("DEEPGRAM_API_KEY")
            if not key:
                raise RuntimeError("DEEPGRAM_API_KEY is not set in server/.env")
            headers = {"Authorization": f"Token {key}"}
            url = f"{URL}?{urlencode(OPTIONS)}"
            # The library's regular pings also keep Deepgram from closing a quiet connection.
            async with connect(url, additional_headers=headers, close_timeout=2) as ws:
                log.info("Text-to-speech connected")
                try:
                    async with asyncio.TaskGroup() as tasks:
                        tasks.create_task(self._send_all(ws))
                        tasks.create_task(self._receive_all(ws))
                finally:
                    await ws.close()  # otherwise a hang-up is reported to Deepgram as an error
        except Exception as exc:
            # The call itself carries on, with replies in text only.
            self._failed = True
            self._received.set()
            cause = exc.exceptions[0] if isinstance(exc, ExceptionGroup) else exc
            log.error("Text-to-speech stopped: %s", cause)
            if self._speaking:  # otherwise the next reply shows it: the page may not be ready yet
                self._show_failure()

    def _show_failure(self) -> None:
        if not self._failure_shown:
            self._failure_shown = True
            self._on_error("The agent's voice isn't working. Replies will be in text only.")

    async def _send_all(self, ws: ClientConnection) -> None:
        while True:
            await ws.send(await self._outgoing.get())

    async def _receive_all(self, ws: ClientConnection) -> None:
        async for message in ws:
            if isinstance(message, bytes):
                self._turn_bytes += len(message)
                if self._discarding:
                    continue
                if self._asked_at is not None:
                    log.info("Agent speaking (after %.2f s)", time.monotonic() - self._asked_at)
                    self._asked_at = None
                self.track.add(message)
                continue
            event = json.loads(message)
            if event["type"] == "SpeechMetadata":
                if event["speech_id"] != self._done_id:
                    if not self._late:
                        self._reply_bytes = self._turn_bytes
                    self._reply_done(event["speech_id"], self._earlier_bytes + self._turn_bytes)
            elif event["type"] == "SpeechInterrupted":
                speech_id = event["metadata"]["speech_id"]
                if speech_id != self._done_id:  # it may have finished just before
                    self._heard_text = event.get("text_spoken")
                    self._reply_done(speech_id, event["audio_played_ms"] * RATE * 2 // 1000)
            elif event["type"] == "Warning":
                log.warning("Text-to-speech warning: %s", event)
                if event.get("code") == "NO_ACTIVE_SPEECH":  # there was nothing to say
                    self._received.set()
                elif event.get("code") in ("NO_AUDIO_GENERATED", "INVALID_INTERRUPT_OFFSET"):
                    self._flush()  # it can't be interrupted yet, so let it end unheard
            elif event["type"] == "Error":
                raise RuntimeError(event)
        raise ConnectionError("Deepgram closed the connection")
