"""Tests of the provider, loaded by a real server."""

import asyncio
import importlib
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from music_assistant_models.config_entries import ConfigValueOption
from music_assistant_models.enums import ProviderTier, StreamType
from music_assistant_models.translations import TRANSLATION_RESOLVER

from music_assistant.mass import MusicAssistant
from music_assistant.models.player import PlayerMedia
from tests import DOMAIN

# the server imports a community provider under its own providers package
MODULE = f"music_assistant.providers.{DOMAIN}"
HDMI = "alsa_output.pci-0000_08_00.1.hdmi-surround71-extra1"
SINKS = [HDMI, "Front", "Center", "Surround"]
PAIRS = {
    "sink_front_stereo": "Front",
    "sink_center_sub": "Center",
    "sink_rear_stereo": "Surround",
}
# one tone per channel of a 5.1 file: FL, FR, FC, LFE, SL, SR
TONES = {"Front": (200, 300), "Center": (500, 700), "Surround": (1100, 1300)}
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class FakeSink:
    """Stand-in for PASimpleStream that records what each sink receives."""

    received: ClassVar[dict[str, bytearray]] = {}
    events: ClassVar[list[tuple[str, str]]] = []
    realtime = False
    latency = 0.3
    # the keyword arguments the last stream was opened with, and each write's size
    opened_with: ClassVar[dict[str, Any]] = {}
    write_sizes: ClassVar[list[int]] = []
    # set to make writes block after this many chunks until the sink is restarted
    stall_after: int | None = None
    restarted = threading.Event()

    def __init__(self, sink_name: str, **kwargs: Any) -> None:
        """Open the fake stream."""
        self.sink = sink_name
        self.rate = kwargs["rate"]
        self.width = kwargs["bit_depth"] // 8
        FakeSink.received[sink_name] = bytearray()
        FakeSink.opened_with = kwargs

    def write(self, data: bytes) -> None:
        """Record a chunk; real sinks drain in parallel, so pace on one of them."""
        stall_at = FakeSink.stall_after
        if stall_at is not None and self.sink == "Front":
            chunk_frames = len(data) // (2 * self.width)
            if len(FakeSink.received[self.sink]) // (2 * self.width) >= stall_at * chunk_frames:
                FakeSink.restarted.wait(timeout=10)
        FakeSink.received[self.sink] += data
        if self.sink == "Front":
            FakeSink.write_sizes.append(len(data))
        if FakeSink.realtime and self.sink == "Front":
            import time  # noqa: PLC0415

            time.sleep(len(data) / (self.rate * 2 * self.width))

    def drain(self) -> None:
        """Record a drain."""
        FakeSink.events.append((self.sink, "drain"))

    def close(self) -> None:
        """Record a close."""
        FakeSink.events.append((self.sink, "close"))

    def get_latency(self) -> float:
        """Report a fixed latency."""
        FakeSink.events.append((self.sink, "latency"))
        return FakeSink.latency


@pytest.fixture(name="surround_file", scope="session")
def surround_file_fixture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a 2 second 5.1 FLAC with a different tone on each channel."""
    path = tmp_path_factory.mktemp("audio") / "tones51.flac"
    inputs = [
        arg
        for f in (200, 300, 500, 700, 1100, 1300)
        for arg in ("-f", "lavfi", "-i", f"sine=f={f}:d=2")
    ]
    mapping = "0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-SL|5.0-SR"
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            f"[0][1][2][3][4][5]join=inputs=6:channel_layout=5.1(side):map={mapping}",
            "-ar",
            "48000",
            "-sample_fmt",
            "s16",
            str(path),
        ],
        check=True,
    )
    return path


@contextmanager
def _system(*, pulse: bool = True, bit_depth: int = 32) -> Iterator[None]:
    """Stand in for the PulseAudio parts of a host this test runner does not have."""
    init_mod = importlib.import_module(MODULE)
    prov_mod = importlib.import_module(f"{MODULE}.provider")

    options = [ConfigValueOption(title=name, value=name) for name in SINKS]
    cdll: Any = MagicMock() if pulse else MagicMock(side_effect=OSError("not found"))
    with (
        patch.object(init_mod, "_get_pa_sink_options", return_value=options),
        patch.object(prov_mod.ctypes, "CDLL", cdll),
        patch.object(prov_mod, "_query_sink_format", return_value=(192000, bit_depth, 8)),
        patch.object(prov_mod, "_derive_card_name", return_value=None),
        patch.object(
            prov_mod,
            "enumerate_pa_sinks",
            return_value=[{"pa_sink_name": HDMI, "name": "HDMI Surround 7.1"}],
        ),
    ):
        yield


async def _add_provider(mass: MusicAssistant, values: dict[str, Any]) -> Any:
    """Add the provider through its setup flow, configure it and return its player protocol."""
    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    instance_id = step.result["instance_id"]
    await mass.config.save_provider_config(DOMAIN, values, instance_id=instance_id)
    for _ in range(100):
        provider = cast("Any", mass.get_provider(instance_id))
        if provider and provider._player and provider._player.player:
            return provider._player
        await asyncio.sleep(0.05)
    raise AssertionError("the player was not registered")


def _queue_item(
    stream_type: StreamType, path: str | None, channels: int, seek: float = 0, duration: int = 2
) -> Any:
    details = MagicMock(stream_type=stream_type, path=path, seek_position=seek, duration=duration)
    details.audio_format.channels = channels
    details.audio_format.sample_rate = 48000
    return MagicMock(streamdetails=details)


async def _play(mass: MusicAssistant, player: Any, item: Any, stop_after: float = 0) -> None:
    """Play one queue item on the player and wait for its playback to finish."""
    FakeSink.received.clear()
    FakeSink.events.clear()
    FakeSink.write_sizes.clear()
    with (
        patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
        patch.object(mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")),
        patch.object(mass.player_queues, "get_item", return_value=item),
    ):
        await player.play_media(PlayerMedia(uri="x", queue_item_id="qi"))
        if stop_after:
            await asyncio.sleep(stop_after)
            await player.stop()
        for _ in range(200):
            await asyncio.sleep(0.05)
            if player._playback_task is None or player._playback_task.done():
                return


def _actions(sink: str) -> list[str]:
    """Return what happened to one sink, in order."""
    return [action for s, action in FakeSink.events if s == sink]


def _peak_hz(samples: np.ndarray, rate: int) -> int:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return int(np.fft.rfftfreq(len(samples), 1 / rate)[int(np.argmax(spectrum))].round())


def _decode(data: bytes, bit_depth: int) -> np.ndarray:
    """Decode what a sink received, in the sink's own sample format, to (frames, 2)."""
    if bit_depth == 24:
        packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        wide = np.zeros((len(packed), 4), dtype=np.uint8)
        wide[:, 1:] = packed
        return wide.view("<i4").reshape(-1, 2)
    return np.frombuffer(data, dtype="<i2" if bit_depth == 16 else "<i4").reshape(-1, 2)


def _assert_pairs(rate: int, seconds: float, bit_depth: int = 32) -> None:
    for sink, expected in TONES.items():
        pcm = _decode(bytes(FakeSink.received[sink]), bit_depth)
        middle = pcm[len(pcm) // 4 : len(pcm) // 4 + rate // 4].astype(float)
        got = (_peak_hz(middle[:, 0], rate), _peak_hz(middle[:, 1], rate))
        assert all(abs(g - e) < 5 for g, e in zip(got, expected, strict=True)), (sink, got)
        assert abs(len(pcm) / rate - seconds) < 0.05, (sink, len(pcm) / rate)


async def test_provider_loads(mass: MusicAssistant) -> None:
    """The server loads the provider from this repository as a community provider."""
    assert mass.get_provider_manifest(DOMAIN).tier == ProviderTier.COMMUNITY


async def test_configured_pair_sinks(mass: MusicAssistant) -> None:
    """Configured pair sinks are used as they are, mapped to their channel pairs."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    assert player._pair_sinks == {"Front": (0, 1), "Center": (2, 3), "Surround": (4, 5)}
    assert player.flow_mode is False


async def test_two_instances(mass: MusicAssistant) -> None:
    """Two instances on one surround sink with other pair sinks get a player each."""
    other = {
        "sink_front_stereo": "Surround",
        "sink_center_sub": "Center",
        "sink_rear_stereo": "Front",
    }
    with _system():
        first = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
        second = await _add_provider(mass, {"pa_sink_name": HDMI, **other})
    # each player is named after its instance and shows the sink it plays to; the first
    # was the only instance when it registered, so its name has no number until a restart
    assert first._attr_name == "Multichannel Audio Out (5.1)"
    assert second._attr_name == "Multichannel Audio Out [2] (5.1)"
    assert first._attr_device_info.model == "5.1 on HDMI Surround 7.1"
    assert first.protocol_id != second.protocol_id
    assert second._pair_sinks == {"Surround": (0, 1), "Center": (2, 3), "Front": (4, 5)}
    assert mass.players.get_protocol(first.protocol_id) is first
    assert mass.players.get_protocol(second.protocol_id) is second


async def test_duplicate_instance(mass: MusicAssistant) -> None:
    """A second instance with the same sinks registers no player of its own."""
    with _system():
        first = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
        step = await mass.config.setup_provider(DOMAIN)
        assert step.result is not None
        instance_id = step.result["instance_id"]
        await mass.config.save_provider_config(
            DOMAIN, {"pa_sink_name": HDMI, **PAIRS}, instance_id=instance_id
        )
        # Wait for the instance reloaded with these settings to finish loading.
        for _ in range(200):
            provider = cast("Any", mass.get_provider(instance_id))
            if (
                provider
                and provider.config.get_value("pa_sink_name") == HDMI
                and provider.initialized.is_set()
            ):
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("the second instance did not load")
    assert provider._player is None
    assert mass.players.get_protocol(first.protocol_id) is first


async def test_settings_texts(mass: MusicAssistant) -> None:
    """Labels and option titles of the settings resolve from strings.json."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
        entries = await mass.config._resolve_provider_config_entries(player.provider)
    token = TRANSLATION_RESOLVER.set(partial(mass.translations.get_translation, locale="en"))
    try:
        serialized = {entry.key: entry.to_dict() for entry in entries}
    finally:
        TRANSLATION_RESOLVER.reset(token)
    assert serialized["sink_front_stereo"]["label"] == "Front L/R sink"
    assert [o["title"] for o in serialized["sink_front_stereo"]["options"]] == [
        "Auto-detect",
        *SINKS,
    ]
    assert [o["title"] for o in serialized["multichannel_layout"]["options"]] == [
        "5.1 Surround (6 channels)",
        "7.1 Surround (8 channels)",
    ]


async def test_without_pulseaudio(mass: MusicAssistant) -> None:
    """
    Without libpulse a PulseAudio sink reports a handled setup error.

    A new instance still sets up, so it can be set to AirPlay receivers instead.
    """
    with _system(pulse=False):
        step = await mass.config.setup_provider(DOMAIN)
        assert step.result is not None
        instance_id = step.result["instance_id"]
        assert mass.get_provider(instance_id) is not None
        await mass.config.save_provider_config(
            DOMAIN, {"pa_sink_name": HDMI}, instance_id=instance_id
        )
        for _ in range(100):
            if mass.get_provider(instance_id) is None:
                break
            await asyncio.sleep(0.05)
    assert mass.get_provider(instance_id) is None
    config = await mass.config.get_provider_config(instance_id)
    assert "PulseAudio" in str(config.last_error)


async def test_routing(mass: MusicAssistant) -> None:
    """A multichannel local file is read from disk; anything else uses the stream of the server."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    cases = [
        (_queue_item(StreamType.LOCAL_FILE, "/media/a.flac", 6), ("/media/a.flac", 6), False),
        (_queue_item(StreamType.LOCAL_FILE, "/media/b.flac", 2), ("http://ma/x.flac", 2), True),
        (_queue_item(StreamType.HTTP, None, 2), ("http://ma/x.flac", 2), True),
    ]
    for item, expected, uses_stream in cases:
        with (
            patch.object(type(player), "_playback_loop", AsyncMock()) as loop,
            patch.object(
                mass.streams, "resolve_stream_url", AsyncMock(return_value="http://ma/x.flac")
            ) as url,
            patch.object(
                mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")
            ),
            patch.object(mass.player_queues, "get_item", return_value=item),
        ):
            await player.play_media(PlayerMedia(uri="x", queue_item_id="qi"))
            await asyncio.sleep(0.05)
        assert loop.call_args.args[-3:-1] == expected
        assert url.called is uses_stream


@needs_ffmpeg
@pytest.mark.parametrize(("bit_depth", "seek"), [(32, 0), (32, 1.0), (24, 0), (16, 0)])
async def test_plays_each_pair(
    mass: MusicAssistant, surround_file: Path, bit_depth: int, seek: float
) -> None:
    """Each sink receives its own channel pair, in its own sample format, from the seek on."""
    with _system(bit_depth=bit_depth):
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6, seek))
    _assert_pairs(player.sample_rate, 2.0 - seek, bit_depth)
    # played out before closing, so the end of the file is heard
    for sink in TONES:
        assert _actions(sink)[-2:] == ["latency", "close"], sink


@needs_ffmpeg
async def test_reports_file_processing(mass: MusicAssistant, surround_file: Path) -> None:
    """A file read from disk is reported as decoded to the layout, unnormalized, without DSP."""
    with _system(bit_depth=24):
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    item = _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6)
    manager = MagicMock()
    with (
        patch.object(mass.streams, "audio_processing", manager, create=True),
        patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
        patch.object(mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")),
        patch.object(mass.player_queues, "get_item", return_value=item),
    ):
        await player.play_media(PlayerMedia(uri="x", queue_item_id="qi", queue_session_id="s"))
        await player.stop()
    runtime = manager.update_item_runtime.call_args
    assert runtime.args == ("q", "s", "qi")
    assert runtime.kwargs["input_format"] is item.streamdetails.audio_format
    assert runtime.kwargs["pcm_format"].bit_depth == 32
    assert runtime.kwargs["pcm_format"].channels == 6
    assert runtime.kwargs["normalization"].mode == "disabled"
    output = manager.update_output.call_args
    assert output.kwargs == {"queue_id": "q", "session_id": "s", "queue_item_id": "qi"}
    details = output.args[1].output_details
    assert details.dsp.state == "disabled"
    assert details.output_format.bit_depth == 24
    assert details.output_format.sample_rate == player.sample_rate
    assert details.output_format.channels == 6


@needs_ffmpeg
async def test_pause_keeps_audio(mass: MusicAssistant, surround_file: Path) -> None:
    """A pause holds the audio and the elapsed time; nothing is skipped on resume."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    FakeSink.realtime = True
    try:
        task = asyncio.create_task(
            _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
        )
        await asyncio.sleep(0.6)
        await player.pause()
        frozen = player.corrected_elapsed_time
        await asyncio.sleep(0.5)
        assert player.corrected_elapsed_time == frozen
        await player.play()
        await task
    finally:
        FakeSink.realtime = False
    _assert_pairs(player.sample_rate, 2.0)


@needs_ffmpeg
async def test_stop_does_not_drain(mass: MusicAssistant, surround_file: Path) -> None:
    """A stop closes the streams at once."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    FakeSink.realtime = True
    try:
        await _play(
            mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6), stop_after=0.4
        )
    finally:
        FakeSink.realtime = False
    assert not any(action == "drain" for _, action in FakeSink.events)


@needs_ffmpeg
@pytest.mark.parametrize("stop_after", [0, 0.4])
async def test_starts_next_item_at_end(
    mass: MusicAssistant, surround_file: Path, stop_after: float
) -> None:
    """On a server with playback methods, an item that ends starts the next one; a stop not."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    queue = MagicMock(queue_id="q")
    queue.current_item.queue_item_id = "qi"
    play_index = AsyncMock()
    FakeSink.realtime = bool(stop_after)
    try:
        with (
            patch(f"{MODULE}.player._PLAYBACK_METHOD", MagicMock()),
            patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
            patch.object(mass.player_queues, "get_active_queue", return_value=queue),
            patch.object(
                mass.player_queues,
                "get_item",
                return_value=_queue_item(StreamType.LOCAL_FILE, str(surround_file), 6),
            ),
            patch.object(
                mass.player_queues, "get_next_item", return_value=MagicMock(queue_item_id="next")
            ),
            patch.object(mass.player_queues, "play_index", play_index),
            patch.object(mass.player_queues, "track_loaded_in_buffer"),
        ):
            await player.play_media(PlayerMedia(uri="x", queue_item_id="qi", source_id="q"))
            if stop_after:
                await asyncio.sleep(stop_after)
                await player.stop()
            for _ in range(200):
                await asyncio.sleep(0.05)
                if player._playback_task is None:
                    break
            await asyncio.sleep(0.1)
    finally:
        FakeSink.realtime = False
    if stop_after:
        play_index.assert_not_called()
    else:
        play_index.assert_awaited_once_with("q", "next")


async def _play_queue(
    mass: MusicAssistant, player: Any, items: dict[str, Any], next_id: str
) -> tuple[AsyncMock, MagicMock]:
    """
    Play item "qi" of a queue with the given items, hand over next_id, and wait for the end.

    Returns the mocks of play_index and track_loaded_in_buffer.
    """
    queue = MagicMock(queue_id="q")
    queue.current_item.queue_item_id = "qi"
    play_index = AsyncMock()
    loaded = MagicMock()
    FakeSink.received.clear()
    FakeSink.events.clear()
    FakeSink.write_sizes.clear()
    with (
        patch(f"{MODULE}.player._PLAYBACK_METHOD", MagicMock()),
        patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
        patch.object(mass.player_queues, "get_active_queue", return_value=queue),
        patch.object(mass.player_queues, "get_item", side_effect=lambda _q, i: items[i]),
        patch.object(
            mass.player_queues,
            "get_next_item",
            return_value=MagicMock(queue_item_id=next_id, name=next_id),
        ),
        patch.object(mass.player_queues, "play_index", play_index),
        patch.object(mass.player_queues, "track_loaded_in_buffer", loaded),
        patch.object(mass.streams, "resolve_stream_url", AsyncMock(return_value="http://x/s.flac")),
    ):
        await player.play_media(PlayerMedia(uri="x", queue_item_id="qi", source_id="q"))
        await player.enqueue_next_media(PlayerMedia(uri="y", queue_item_id="qi2", source_id="q"))
        for _ in range(400):
            await asyncio.sleep(0.05)
            if player._playback_task is None:
                break
        await asyncio.sleep(0.1)
    return play_index, loaded


@needs_ffmpeg
async def test_plays_on_into_enqueued_item(mass: MusicAssistant, surround_file: Path) -> None:
    """An enqueued file plays on into the open streams: no drain or close between the two."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    item = _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6)
    switched: list[str | None] = []
    original = player._switch_media

    def _switch_media(media: PlayerMedia) -> None:
        switched.append(media.queue_item_id)
        original(media)

    FakeSink.realtime = True
    try:
        with patch.object(player, "_switch_media", side_effect=_switch_media):
            play_index, loaded = await _play_queue(mass, player, {"qi": item, "qi2": item}, "qi2")
    finally:
        FakeSink.realtime = False
    _assert_pairs(player.sample_rate, 4.0)
    # each sink played out and closed once, at the end of the second item
    for sink in TONES:
        assert [a for a in _actions(sink) if a != "latency"] == ["close"], sink
        assert _actions(sink)[-2:] == ["latency", "close"], sink
    assert switched == ["qi2"]
    assert [c.args for c in loaded.call_args_list] == [("q", "qi"), ("q", "qi2")]
    play_index.assert_not_called()


@needs_ffmpeg
@pytest.mark.parametrize("next_id", ["qi2", "other"])
async def test_reopens_for_another_item(
    mass: MusicAssistant, surround_file: Path, next_id: str
) -> None:
    """
    A handed over item that delivers other channels, or no longer follows, starts anew.

    The streams play out and close, and the queue's next item starts through play_index.
    """
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    items = {
        "qi": _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6),
        "qi2": _queue_item(StreamType.HTTP, None, 2),
    }
    play_index, _ = await _play_queue(mass, player, items, next_id)
    _assert_pairs(player.sample_rate, 2.0)
    play_index.assert_awaited_once_with("q", next_id)


@needs_ffmpeg
async def test_resume_at_end_starts_over(mass: MusicAssistant, surround_file: Path) -> None:
    """A resume at the end of a file that already played out starts it from the beginning."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6, seek=2.0))
    _assert_pairs(player.sample_rate, 2.0)


@needs_ffmpeg
async def test_stalled_card_is_restarted(mass: MusicAssistant, surround_file: Path) -> None:
    """When the card stops taking audio, its sink is suspended and resumed, and play goes on."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    kicks: list[str] = []

    def _restart(sink_name: str) -> bool:
        kicks.append(sink_name)
        FakeSink.restarted.set()
        return True

    FakeSink.restarted.clear()
    FakeSink.stall_after = 30
    try:
        with patch(f"{MODULE}.pa_simple.suspend_resume_sink", _restart):
            await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
    finally:
        FakeSink.stall_after = None
    assert kicks == [HDMI]
    _assert_pairs(player.sample_rate, 2.0)


@needs_ffmpeg
async def test_buffer_setting(mass: MusicAssistant, surround_file: Path) -> None:
    """The PulseAudio buffer setting sizes the streams and their chunks."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS, "pa_buffer_ms": 600})
    await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
    assert FakeSink.opened_with["buffer_msec"] == 600
    # 600 ms takes 20 ms chunks, each pair 2 channels of 4 bytes
    assert FakeSink.write_sizes[0] == player.sample_rate * 20 // 1000 * 2 * 4
    _assert_pairs(player.sample_rate, 2.0)


@needs_ffmpeg
async def test_position_waits_for_full_buffer(mass: MusicAssistant, surround_file: Path) -> None:
    """The position starts once the buffer is full, when PulseAudio starts playing."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS, "pa_buffer_ms": 600})
    written_at_start: list[int] = []

    def _report_audible() -> None:
        written_at_start.append(len(FakeSink.received["Front"]) // 8)

    FakeSink.realtime = True
    try:
        with patch.object(player, "_report_audible", side_effect=_report_audible):
            await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
    finally:
        FakeSink.realtime = False
    assert written_at_start
    assert written_at_start[0] >= player.sample_rate * 0.6


@needs_ffmpeg
async def test_short_item_fills_the_buffer(mass: MusicAssistant, surround_file: Path) -> None:
    """An item shorter than the buffer is topped up with silence, so PulseAudio plays it."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS, "pa_buffer_ms": 3000})
    await _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
    pcm = _decode(bytes(FakeSink.received["Front"]), 32)
    assert len(pcm) >= player.sample_rate * 3
    assert not pcm[player.sample_rate * 2 + 100 :].any()


@needs_ffmpeg
async def test_stop_ends_the_play_out(mass: MusicAssistant, surround_file: Path) -> None:
    """A stop while the buffer plays out closes the streams at once."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    FakeSink.latency = 30.0
    try:
        task = asyncio.create_task(
            _play(mass, player, _queue_item(StreamType.LOCAL_FILE, str(surround_file), 6))
        )
        for _ in range(100):
            await asyncio.sleep(0.05)
            if _actions("Surround")[-1:] == ["latency"]:
                break
        started = asyncio.get_running_loop().time()
        await player.stop()
        assert asyncio.get_running_loop().time() - started < 1
        await task
    finally:
        FakeSink.latency = 0.3
    assert _actions("Front")[-1] == "close"
