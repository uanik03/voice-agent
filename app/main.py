from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from aiortc import RTCSessionDescription
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import rtc

load_dotenv()


class Offer(BaseModel):
    type: Literal["offer"]
    sdp: str


class Answer(BaseModel):
    type: Literal["answer"]
    sdp: str


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    await rtc.close_all()


app = FastAPI(title="Voice bot", lifespan=lifespan)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/offer")
async def offer(body: Offer) -> Answer:
    try:
        answer = await rtc.accept_offer(RTCSessionDescription(sdp=body.sdp, type=body.type))
    except rtc.InvalidOffer as exc:
        raise HTTPException(400, str(exc)) from exc
    return Answer(type="answer", sdp=answer.sdp)
