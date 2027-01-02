"""Speech-to-text with Deepgram Nova-3. The caller of this module decides when a turn starts and ends."""

import asyncio
import json
import logging
import os
from collections import deque
from collections.abc import Callable
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect

log = logging.getLogger("uvicorn.error")

URL = "wss://api.deepgram.com/v1/listen"
OPTIONS = {
    "model": "nova-3",
    "language": "en",
    "encoding": "linear16",
    "sample_rate": 16_000,
    "channels": 1,
    "smart_format": "true",
    "endpointing": "false",  # Silero finds the pauses, not Deepgram
}
# Speech is noticed slightly late, so audio from just before is sent too.
LEAD_IN_CHUNKS = 20  # 0.4 s of 20 ms chunks
KEEP_ALIVE_S = 4  # Deepgram hangs up after about 12 s without a message
FINALIZE_TIMEOUT_S = 1.5  # Deepgram doesn't always confirm a Finalize


class Transcriber:
    """Turns one caller's speech into text. Only audio inside a turn is sent, to save credits.

    on_text is called after every turn, with empty text if there were no words.
    """

    def __init__(self, on_text: Callable[[str], None]) -> None:
        self._on_text = on_text
        self._outgoing: asyncio.Queue[bytes | str] = asyncio.Queue()
        self._lead_in: deque[bytes] = deque(maxlen=LEAD_IN_CHUNKS)
        self._in_turn = False
        self._texts: list[str] = []
        self._finalizing: asyncio.TimerHandle | None = None
        self._unconfirmed = 0  # Finalize messages Deepgram has not answered yet
        self._task: asyncio.Task[None] | None = None
        self._failed = False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._finalizing:
            self._finalizing.cancel()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def add(self, pcm: bytes) -> None:
        if self._in_turn:
            self._send(pcm)
        else:
            self._lead_in.append(pcm)

    def start_turn(self) -> None:
        self._in_turn = True
        for pcm in self._lead_in:
            self._send(pcm)
        self._lead_in.clear()

    def end_turn(self) -> None:
        self._in_turn = False
        if self._failed:
            self._on_text("")
        self._send(json.dumps({"type": "Finalize"}))

    def _send(self, message: bytes | str) -> None:
        if not self._failed:
            self._outgoing.put_nowait(message)

    async def _run(self) -> None:
        try:
            key = os.environ.get("DEEPGRAM_API_KEY")
            if not key:
                raise RuntimeError("DEEPGRAM_API_KEY is not set in server/.env")
            headers = {"Authorization": f"Token {key}"}
            url = f"{URL}?{urlencode(OPTIONS)}"
            async with connect(url, additional_headers=headers, close_timeout=2) as ws:
                log.info("Speech-to-text connected")
                try:
                    async with asyncio.TaskGroup() as tasks:
                        tasks.create_task(self._send_all(ws))
                        tasks.create_task(self._receive_all(ws))
                finally:
                    await ws.close()  # otherwise a hang-up is reported to Deepgram as an error
        except Exception as exc:
            # The call itself carries on, without text.
            self._failed = True
            cause = exc.exceptions[0] if isinstance(exc, ExceptionGroup) else exc
            log.error("Speech-to-text stopped: %s", cause)
            self._finish_turn()

    async def _send_all(self, ws: ClientConnection) -> None:
        while True:
            try:
                message = await asyncio.wait_for(self._outgoing.get(), KEEP_ALIVE_S)
            except TimeoutError:
                await ws.send(json.dumps({"type": "KeepAlive"}))
                continue
            await ws.send(message)
            if isinstance(message, str):
                self._wait_for_final_text()

    async def _receive_all(self, ws: ClientConnection) -> None:
        async for message in ws:
            result = json.loads(message)
            if result.get("type") != "Results":
                continue
            if text := result["channel"]["alternatives"][0]["transcript"]:
                self._texts.append(text)
            if result.get("from_finalize"):
                self._unconfirmed = max(0, self._unconfirmed - 1)
                self._finish_turn()
        raise ConnectionError("Deepgram closed the connection")

    def _wait_for_final_text(self) -> None:
        if self._finalizing:
            self._finalizing.cancel()
        self._unconfirmed += 1
        loop = asyncio.get_running_loop()
        self._finalizing = loop.call_later(FINALIZE_TIMEOUT_S, self._stop_waiting)

    def _stop_waiting(self) -> None:
        self._unconfirmed = 0
        self._finish_turn()

    def _finish_turn(self) -> None:
        if self._finalizing and not self._unconfirmed:
            self._finalizing.cancel()
            self._finalizing = None
        text = " ".join(self._texts)
        self._texts.clear()
        if text:
            log.info("Caller said: %s", text)
        self._on_text(text)
