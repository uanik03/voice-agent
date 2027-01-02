# Voice Agent – Backend

FastAPI server for a real-time voice agent. It receives a caller's audio over WebRTC, turns their speech into text, and answers questions about the Bhagavad Gita out loud. Callers can interrupt it.

Frontend: [voice-agent-FE](https://github.com/uanik03/voice-agent-FE)

## Run

Needs [uv](https://docs.astral.sh/uv/).

Copy `.env.example` to `.env` and add your [Deepgram](https://console.deepgram.com) and [Gemini](https://aistudio.google.com/api-keys) keys. Then:

```sh
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

## Tech

Python 3.12, FastAPI, aiortc (WebRTC), Silero VAD, Deepgram (Nova-3 and Flux TTS), Gemini
