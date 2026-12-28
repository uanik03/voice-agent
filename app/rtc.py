"""WebRTC connections with callers. For now, each caller hears their own audio back."""

import asyncio
import logging
from collections import deque

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamTrack
from av import AudioFrame, AudioResampler

log = logging.getLogger("uvicorn.error")

CONNECT_TIMEOUT_S = 20
SPEECH_RATE = 16_000
SPEECH_CHUNK_SAMPLES = SPEECH_RATE // 50  # 20 ms

# Keeping a reference here also stops Python from discarding a live connection.
connections: set[RTCPeerConnection] = set()
_closing: set[asyncio.Task[None]] = set()


class InvalidOffer(Exception):
    pass


class SpeechAudio(MediaStreamTrack):
    """A caller's audio converted to 16 kHz mono 16-bit PCM, in 20 ms chunks."""

    kind = "audio"

    def __init__(self, source: MediaStreamTrack) -> None:
        super().__init__()
        self._source = source
        self._resampler = AudioResampler(
            format="s16", layout="mono", rate=SPEECH_RATE, frame_size=SPEECH_CHUNK_SAMPLES
        )
        self._converted: deque[AudioFrame] = deque()
        self._count = 0

    async def recv(self) -> AudioFrame:
        # The converter holds back a little audio, so one chunk in is not always one chunk out.
        while not self._converted:
            chunk = await self._source.recv()
            assert isinstance(chunk, AudioFrame)
            self._converted.extend(self._resampler.resample(chunk))

        speech = self._converted.popleft()
        self._count += 1
        log.info(
            "Voice chunk %d: %d bytes (%d samples, %d Hz, %d channel, %.0f ms)",
            self._count,
            speech.samples * speech.format.bytes,
            speech.samples,
            speech.sample_rate,
            len(speech.layout.channels),
            speech.samples / speech.sample_rate * 1000,
        )
        return speech


async def accept_offer(offer: RTCSessionDescription) -> RTCSessionDescription:
    """Open a connection for the browser's offer and return the answer to send back."""
    # No STUN/TURN servers: enough for localhost, needed once the server is hosted.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    connections.add(pc)

    @pc.on("track")
    def on_track(track: MediaStreamTrack) -> None:
        if track.kind == "audio":
            pc.addTrack(SpeechAudio(track))  # echo

    @pc.on("connectionstatechange")
    async def on_state_change() -> None:
        log.info("WebRTC connection %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed"):
            await close(pc)

    try:
        try:
            await pc.setRemoteDescription(offer)
        except Exception as exc:  # aiortc raises many different errors for a malformed offer
            raise InvalidOffer("The offer could not be read.") from exc
        if not pc.getSenders():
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
    await pc.close()


async def close_all() -> None:
    await asyncio.gather(*(close(pc) for pc in list(connections)))
