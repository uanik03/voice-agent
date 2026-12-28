# Voice Agent – Backend

FastAPI server for a real-time voice agent. It receives a caller's audio over WebRTC, converts it to 16 kHz mono, and currently plays it back as an echo. Speech recognition and AI replies are coming next.

Frontend: [voice-agent-FE](https://github.com/uanik03/voice-agent-FE)

## Run

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

## Tech

Python 3.12, FastAPI, aiortc (WebRTC)
