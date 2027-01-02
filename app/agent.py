"""The agent's side of one call: hears what the caller said and replies."""

import asyncio
import logging
import re
import time
from collections.abc import Callable
from contextlib import aclosing

from google.genai.interactions import StepParam

from .llm import LLMError, agent_turn, caller_turn, stream_reply
from .tts import Voice

log = logging.getLogger("uvicorn.error")

# Said to show they are listening, not to take over. Checked only while the agent is replying.
_LISTENING_SOUND = r"(m+|m+-?hm+|h+m+|uh-?huh|a+h+|o+h+|ok|okay|yeah|yep|yes|right|sure|i see|got it)"
_LISTENING = re.compile(rf"{_LISTENING_SOUND}(\s+{_LISTENING_SOUND})*")


def _is_listening_sound(text: str) -> bool:
    return bool(_LISTENING.fullmatch(re.sub(r"[^\w\s-]", "", text.lower()).strip()))


class Agent:
    """Answers the caller. The voice pauses whenever they speak; their words decide what is next."""

    def __init__(self, send: Callable[[dict[str, object]], None], voice: Voice) -> None:
        self._send = send
        self._voice = voice
        self._turns: asyncio.Queue[str] = asyncio.Queue()
        self._history: list[StepParam] = []
        self._caller_speaking = False
        self._reply_id = 0
        self._reply: asyncio.Task[None] | None = None
        self._task: asyncio.Task[None] | None = None

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def caller_started(self) -> None:
        self._caller_speaking = True
        self._voice.pause()

    def caller_stopped(self) -> None:
        self._caller_speaking = False  # still paused, until hear() gets the words

    def hear(self, text: str) -> None:
        """Take what the caller just said. Empty means there were no words, such as a cough."""
        replying = self._reply is not None and not self._reply.done()
        # Near the end of a reply, "yes" is more likely an answer to it.
        if not text or (
            replying and _is_listening_sound(text) and not self._voice.almost_finished()
        ):
            if not self._caller_speaking:
                self._voice.resume()
            return
        self._turns.put_nowait(text)
        if self._reply and replying:
            self._reply.cancel()
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        unanswered = ""
        while True:
            said = [unanswered, await self._turns.get()]
            while not self._turns.empty():
                said.append(self._turns.get_nowait())
            text = " ".join(filter(None, said))
            unanswered = ""
            before = len(self._history)
            self._history.append(caller_turn(text))
            if not self._caller_speaking:
                self._voice.resume()

            self._reply_id += 1
            self._reply = asyncio.create_task(self._answer())
            try:
                await asyncio.wait({self._reply})
            finally:  # also on a hang-up
                self._reply.cancel()
                await asyncio.gather(self._reply, return_exceptions=True)
            if not self._reply.cancelled():
                if exc := self._reply.exception():
                    log.error("The reply failed", exc_info=exc)
                continue

            # Interrupted: remember only what the caller heard.
            heard = await self._voice.interrupt()
            log.info("Agent interrupted after: %s", heard or "(nothing)")
            self._send({"type": "reply_cut", "id": self._reply_id, "text": heard})
            if heard:
                self._history[before + 1 :] = [agent_turn(heard)]
            else:  # they were probably still finishing their question, so answer it as one
                del self._history[before:]
                unanswered = text

    async def _answer(self) -> None:
        try:
            await self._stream()
        except LLMError as exc:
            log.error("No reply: %s (%r)", exc, exc.__cause__)
            self._send({"type": "reply_error", "text": str(exc)})
        await self._voice.finish()

    async def _stream(self) -> None:
        asked = time.monotonic()
        first_text_s: float | None = None
        reply = ""
        async with aclosing(stream_reply(self._history)) as pieces:
            async for piece in pieces:
                if first_text_s is None:
                    first_text_s = time.monotonic() - asked
                reply += piece
                self._send({"type": "reply", "id": self._reply_id, "text": piece})
                self._voice.say(piece)
        log.info("Agent said (first words after %.2f s): %s", first_text_s or 0, reply)
