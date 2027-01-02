"""The language model: Gemini. This is the only file that depends on which model we use."""

import os
from collections.abc import AsyncGenerator
from functools import cache

from google import genai
from google.genai.interactions import StepParam
from google.genai.types import HttpOptions, HttpRetryOptions

MODEL = "gemini-3.5-flash-lite"
TIMEOUT_MS = 20_000
PROMPT = """\
You are a warm, thoughtful guide to the Bhagavad Gita, talking with someone on a voice call.

- Your words will be spoken aloud: use plain sentences, with no markdown, lists, emojis or headings.
- Answer in one to three short sentences, unless the caller asks for more.
- Explain ideas simply and connect them to everyday life when it helps. Do not preach.
- Where traditions interpret a teaching differently, say so briefly.
- Do not quote a verse or give a chapter and verse number unless you are sure of it.
- The caller's words come from speech recognition and may contain mistakes, especially in Sanskrit \
names. Work out what they most likely meant, and ask a short question if it is unclear.
- If your last reply stops partway, the caller interrupted it. Answer what they say now, and do \
not restart the old reply unless they ask.
- If asked about something unrelated, answer briefly and kindly, and offer to return to the Gita.
"""


class LLMError(Exception):
    """The message is safe to show to the caller."""


def caller_turn(text: str) -> StepParam:
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


def agent_turn(text: str) -> StepParam:
    return {"type": "model_output", "content": [{"type": "text", "text": text}]}


async def stream_reply(history: list[StepParam]) -> AsyncGenerator[str, None]:
    """Yield the reply to the history piece by piece, then add the finished reply to the history."""
    client = _client()
    reply: dict[int, StepParam] = {}
    finished = False
    try:
        stream = await client.aio.interactions.create(
            model=MODEL,
            system_instruction=PROMPT,
            input=history,
            generation_config={"thinking_level": "minimal"},
            store=False,
            stream=True,
            automatic_continuation=False,
        )
        async with stream:
            async for event in stream:
                if event.event_type == "step.delta":
                    if event.delta.type == "text":
                        _add_text(reply, event.index, event.delta.text)
                        yield event.delta.text
                    elif event.delta.type == "thought_signature" and event.delta.signature:
                        # Gemini needs its thought steps back unchanged in the next request.
                        reply[event.index] = {
                            "type": "thought",
                            "signature": event.delta.signature,
                        }
                elif event.event_type == "interaction.completed":
                    finished = event.interaction.status != "failed"
                elif event.event_type == "error":
                    raise LLMError("The language model reported an error. Please try again.")
    except LLMError:
        raise
    except Exception as exc:  # the SDK keeps its error types private
        raise LLMError(_explain(exc)) from exc
    if not finished:
        raise LLMError("The reply was cut off. Please try again.")
    history.extend(reply[index] for index in sorted(reply))


def _add_text(reply: dict[int, StepParam], index: int, text: str) -> None:
    step = reply.setdefault(index, agent_turn(""))
    step["content"][0]["text"] += text  # type: ignore[index, typeddict-item]


@cache
def _client() -> genai.Client:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set in server/.env.")
    # One attempt: the SDK would otherwise retry several times and use up the free quota.
    options = HttpOptions(timeout=TIMEOUT_MS, retry_options=HttpRetryOptions(attempts=1))
    return genai.Client(api_key=key, http_options=options)


def _explain(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status in (401, 403) or "api key" in str(exc).lower():
        return "Gemini refused the key. Check GEMINI_API_KEY in server/.env."
    if status == 429:
        return "The Gemini usage limit was reached. Wait a while and try again."
    if status:
        return f"The language model request failed (HTTP {status})."
    return "The language model could not be reached."
