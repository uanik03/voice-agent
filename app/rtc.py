"""WebRTC connections with callers."""

import asyncio
import json
import logging

from aiortc import (
    RTCConfiguration,
    RTCDataChannel,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import AudioFrame, AudioResampler

from .agent import Agent
from .stt import Transcriber
from .tts import Voice
from .vad import SpeechDetector

log = logging.getLogger("uvicorn.error")

CONNECT_TIMEOUT_S = 20
SPEECH_RATE = 16_000
SPEECH_CHUNK_SAMPLES = SPEECH_RATE // 50  # 20 ms

# Keeping a reference here also stops Python from discarding a live connection.
connections: set[RTCPeerConnection] = set()
_transcribers: dict[RTCPeerConnection, Transcriber] = {}
_agents: dict[RTCPeerConnection, Agent] = {}
_voices: dict[RTCPeerConnection, Voice] = {}
_listeners: dict[RTCPeerConnection, asyncio.Task[None]] = {}
_closing: set[asyncio.Task[None]] = set()


class InvalidOffer(Exception):
    pass


async def _listen(track: MediaStreamTrack, transcriber: Transcriber, agent: Agent) -> None:
    """Read a caller's audio for the whole call, as 16 kHz mono 16-bit PCM in 20 ms chunks."""
    resampler = AudioResampler(
        format="s16", layout="mono", rate=SPEECH_RATE, frame_size=SPEECH_CHUNK_SAMPLES
    )
    detector = SpeechDetector()
    while True:
        try:
            chunk = await track.recv()
        except MediaStreamError:  # the caller's audio ended
            return
        assert isinstance(chunk, AudioFrame)
        for speech in resampler.resample(chunk):
            # The buffer behind a frame can be longer than its audio, so cut it to size.
            pcm = bytes(speech.planes[0])[: speech.samples * speech.format.bytes]
            transcriber.add(pcm)
            for change in detector.add(pcm):
                log.info("Speech %s", change)
                if change == "started":
                    agent.caller_started()
                    transcriber.start_turn()
                else:
                    agent.caller_stopped()
                    transcriber.end_turn()


async def accept_offer(offer: RTCSessionDescription) -> RTCSessionDescription:
    """Open a connection for the browser's offer and return the answer to send back."""
    # No STUN/TURN servers: enough for localhost, needed once the server is hosted.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    connections.add(pc)

    channels: list[RTCDataChannel] = []

    @pc.on("datachannel")
    def on_channel(channel: RTCDataChannel) -> None:
        channels.append(channel)

    def send(message: dict[str, object]) -> None:
        for channel in channels:
            if channel.readyState == "open":
                channel.send(json.dumps(message))

    @pc.on("track")
    def on_track(track: MediaStreamTrack) -> None:
        if track.kind == "audio":
            voice = _voices[pc] = Voice(lambda text: send({"type": "reply_error", "text": text}))
            agent = _agents[pc] = Agent(send, voice)

            def on_text(text: str) -> None:
                if text:
                    send({"type": "transcript", "text": text})
                agent.hear(text)

            transcriber = _transcribers[pc] = Transcriber(on_text)
            _listeners[pc] = asyncio.create_task(_listen(track, transcriber, agent))
            pc.addTrack(voice.track)

    @pc.on("connectionstatechange")
    async def on_state_change() -> None:
        log.info("WebRTC connection %s", pc.connectionState)
        if pc.connectionState == "connected" and pc in _transcribers:
            _transcribers[pc].start()
            _voices[pc].start()
        if pc.connectionState in ("failed", "closed"):
            await close(pc)

    try:
        try:
            await pc.setRemoteDescription(offer)
        except Exception as exc:  # aiortc raises many different errors for a malformed offer
            raise InvalidOffer("The offer could not be read.") from exc
        if pc not in _listeners:
            raise InvalidOffer("The offer has no audio.")
        await pc.setLocalDescription(await pc.createAnswer())
    except BaseException:
        await close(pc)
        raise
    asyncio.get_running_loop().call_later(CONNECT_TIMEOUT_S, _give_up_if_not_connected, pc)
    return pc.localDescription


def _give_up_if_not_connected(pc: RTCPeerConnection) -> None:
    """Clean up after a browser that sent an offer and then disappeared."""
    if pc in connections and pc.connectionState != "connected":
        log.info("WebRTC connection timed out")
        task = asyncio.create_task(close(pc))
        _closing.add(task)
        task.add_done_callback(_closing.discard)


async def close(pc: RTCPeerConnection) -> None:
    connections.discard(pc)
    transcriber = _transcribers.pop(pc, None)
    agent = _agents.pop(pc, None)
    voice = _voices.pop(pc, None)
    listener = _listeners.pop(pc, None)
    await pc.close()
    if listener:
        listener.cancel()
    if transcriber:
        await transcriber.close()
    if agent:
        await agent.close()
    if voice:
        await voice.close()


async def close_all() -> None:
    await asyncio.gather(*(close(pc) for pc in list(connections)))
