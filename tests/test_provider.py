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
from music_assistant_models.enums import ProviderTier
from music_assistant_models.translations import TRANSLATION_RESOLVER

from music_assistant.mass import MusicAssistant
from music_assistant.models.player import PlayerMedia
from tests import DOMAIN

# the server imports a community provider under its own providers package
MODULE = f"music_assistant.providers.{DOMAIN}"
HDMI = "alsa_output.pci-0000_08_00.1.hdmi-surround71-extra1"
SINKS = [HDMI, "Front", "Center", "Surround", "Side"]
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
        patch.object(prov_mod, "_derive_card", return_value=None),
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


def _queue_item(path: str | None, channels: int) -> Any:
    """Return a queue item whose stream carries the file at path, or a URL, in channels."""
    return MagicMock(stream_path=path, stream_channels=channels)


@contextmanager
def _server_stream(mass: MusicAssistant, items: dict[str, Any]) -> Iterator[None]:
    """Have the server stream each queue item as its file, in the channel count of the item."""

    async def _url(_protocol_id: str, media: PlayerMedia) -> str:
        return items[str(media.queue_item_id)].stream_path or "http://x/s.flac"

    with (
        patch.object(mass.streams, "resolve_stream_url", AsyncMock(side_effect=_url)),
        patch.object(
            mass.streams.audio,
            "queue_item_channel_count",
            side_effect=lambda item: item.stream_channels,
        ),
    ):
        yield


async def _play(mass: MusicAssistant, player: Any, item: Any, stop_after: float = 0) -> None:
    """Play one queue item on the player and wait for its playback to finish."""
    FakeSink.received.clear()
    FakeSink.events.clear()
    FakeSink.write_sizes.clear()
    with (
        patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
        patch.object(mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")),
        patch.object(mass.player_queues, "get_item", return_value=item),
        _server_stream(mass, {"qi": item}),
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
    assert "multichannel_layout" not in serialized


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
    """Every source plays from the stream of the server, in the channel count it delivers."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    cases = [(_queue_item("/media/a.flac", 6), 6), (_queue_item(None, 2), 2)]
    for item, channels in cases:
        with (
            patch.object(type(player), "_playback_loop", AsyncMock()) as loop,
            patch.object(
                mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")
            ),
            patch.object(mass.player_queues, "get_item", return_value=item),
            _server_stream(mass, {"qi": item}),
        ):
            await player.play_media(PlayerMedia(uri="x", queue_item_id="qi"))
            await asyncio.sleep(0.05)
        assert loop.call_args.args[-3:] == (item.stream_path or "http://x/s.flac", channels, 0.0)


async def test_offers_its_layout(mass: MusicAssistant) -> None:
    """The player plays stereo and its own layout in the one rate of its sinks."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    assert player.declares_supported_sample_rates
    for playable in player.playable_formats:
        assert playable.channels == (2, 6)
        assert playable.sample_rates == (player.sample_rate,)


async def test_side_pair_makes_it_7_1(mass: MusicAssistant) -> None:
    """A side sink next to the three of 5.1 makes the player offer 7.1."""
    with _system():
        player = await _add_provider(
            mass, {"pa_sink_name": HDMI, **PAIRS, "sink_side_stereo": "Side"}
        )
    assert player.layout == "7.1"
    assert player._pair_sinks == {
        "Front": (0, 1),
        "Center": (2, 3),
        "Surround": (4, 5),
        "Side": (6, 7),
    }
    assert player._attr_name == "Multichannel Audio Out (7.1)"
    assert all(playable.channels == (2, 8) for playable in player.playable_formats)


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ({}, None),
        ({"front_stereo": "a", "center_sub": "b"}, None),
        ({"front_stereo": "a", "center_sub": "b", "side_stereo": "d"}, None),
        ({"front_stereo": "a", "center_sub": "b", "rear_stereo": "c"}, "5.1"),
        ({"front_stereo": "a", "center_sub": "b", "rear_stereo": "c", "side_stereo": ""}, "5.1"),
        ({"front_stereo": "a", "center_sub": "b", "rear_stereo": "c", "side_stereo": "d"}, "7.1"),
    ],
)
async def test_layout_of_the_pairs_set(
    mass: MusicAssistant,  # noqa: ARG001 - makes the provider importable
    pairs: dict[str, str],
    expected: str | None,
) -> None:
    """The pairs that are set tell the layout; 5.1 needs three of them."""
    prov_mod = importlib.import_module(f"{MODULE}.provider")
    assert prov_mod._layout_of(pairs) == expected


@pytest.mark.parametrize(
    ("remaps", "expected"),
    [
        (["x_front_stereo", "x_center_sub", "x_rear_stereo"], ("x", "5.1")),
        (["x_front_stereo", "x_center_sub", "x_rear_stereo", "x_side_stereo"], ("x", "7.1")),
        (["x_front_stereo", "x_side_stereo"], None),
    ],
)
async def test_detects_the_layout_of_remap_sinks(
    mass: MusicAssistant,  # noqa: ARG001 - makes the provider importable
    remaps: list[str],
    expected: tuple[str, str] | None,
) -> None:
    """Detected remap sinks give the layout: a side sink next to the 5.1 ones is 7.1."""
    prov_mod = importlib.import_module(f"{MODULE}.provider")
    sinks = [{"pa_sink_name": name, "is_remap": True} for name in remaps]
    with patch.object(prov_mod, "enumerate_pa_sinks", return_value=sinks):
        assert prov_mod._derive_card(HDMI) == expected


@needs_ffmpeg
@pytest.mark.parametrize("bit_depth", [32, 24, 16])
async def test_plays_each_pair(mass: MusicAssistant, surround_file: Path, bit_depth: int) -> None:
    """Each sink receives its own channel pair, in its own sample format."""
    with _system(bit_depth=bit_depth):
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    await _play(mass, player, _queue_item(str(surround_file), 6))
    _assert_pairs(player.sample_rate, 2.0, bit_depth)
    # played out before closing, so the end of the file is heard
    for sink in TONES:
        assert _actions(sink)[-2:] == ["latency", "close"], sink


@needs_ffmpeg
async def test_pause_keeps_audio(mass: MusicAssistant, surround_file: Path) -> None:
    """A pause holds the audio and the elapsed time; nothing is skipped on resume."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    FakeSink.realtime = True
    try:
        task = asyncio.create_task(_play(mass, player, _queue_item(str(surround_file), 6)))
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
        await _play(mass, player, _queue_item(str(surround_file), 6), stop_after=0.4)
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
    item = _queue_item(str(surround_file), 6)
    FakeSink.realtime = bool(stop_after)
    try:
        with (
            patch(f"{MODULE}.player._PLAYBACK_METHOD", MagicMock()),
            patch(f"{MODULE}.pa_simple.PASimpleStream", FakeSink),
            patch.object(mass.player_queues, "get_active_queue", return_value=queue),
            patch.object(mass.player_queues, "get_item", return_value=item),
            patch.object(
                mass.player_queues, "get_next_item", return_value=MagicMock(queue_item_id="next")
            ),
            patch.object(mass.player_queues, "play_index", play_index),
            _server_stream(mass, {"qi": item}),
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
) -> AsyncMock:
    """
    Play item "qi" of a queue with the given items, hand over next_id, and wait for the end.

    Returns the mock of play_index.
    """
    queue = MagicMock(queue_id="q")
    queue.current_item.queue_item_id = "qi"
    play_index = AsyncMock()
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
        _server_stream(mass, items),
    ):
        await player.play_media(PlayerMedia(uri="x", queue_item_id="qi", source_id="q"))
        await player.enqueue_next_media(PlayerMedia(uri="y", queue_item_id="qi2", source_id="q"))
        for _ in range(400):
            await asyncio.sleep(0.05)
            if player._playback_task is None:
                break
        await asyncio.sleep(0.1)
    return play_index


@needs_ffmpeg
async def test_plays_on_into_enqueued_item(mass: MusicAssistant, surround_file: Path) -> None:
    """An enqueued file plays on into the open streams: no drain or close between the two."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    item = _queue_item(str(surround_file), 6)
    switched: list[str | None] = []
    original = player._switch_media

    def _switch_media(media: PlayerMedia) -> None:
        switched.append(media.queue_item_id)
        original(media)

    FakeSink.realtime = True
    try:
        with patch.object(player, "_switch_media", side_effect=_switch_media):
            play_index = await _play_queue(mass, player, {"qi": item, "qi2": item}, "qi2")
    finally:
        FakeSink.realtime = False
    _assert_pairs(player.sample_rate, 4.0)
    # each sink played out and closed once, at the end of the second item
    for sink in TONES:
        assert [a for a in _actions(sink) if a != "latency"] == ["close"], sink
        assert _actions(sink)[-2:] == ["latency", "close"], sink
    assert switched == ["qi2"]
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
        "qi": _queue_item(str(surround_file), 6),
        "qi2": _queue_item(None, 2),
    }
    play_index = await _play_queue(mass, player, items, next_id)
    _assert_pairs(player.sample_rate, 2.0)
    play_index.assert_awaited_once_with("q", next_id)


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
            await _play(mass, player, _queue_item(str(surround_file), 6))
    finally:
        FakeSink.stall_after = None
    assert kicks == [HDMI]
    _assert_pairs(player.sample_rate, 2.0)


@needs_ffmpeg
async def test_buffer_setting(mass: MusicAssistant, surround_file: Path) -> None:
    """The PulseAudio buffer setting sizes the streams and their chunks."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS, "pa_buffer_ms": 600})
    await _play(mass, player, _queue_item(str(surround_file), 6))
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
            await _play(mass, player, _queue_item(str(surround_file), 6))
    finally:
        FakeSink.realtime = False
    assert written_at_start
    assert written_at_start[0] >= player.sample_rate * 0.6


@needs_ffmpeg
async def test_short_item_fills_the_buffer(mass: MusicAssistant, surround_file: Path) -> None:
    """An item shorter than the buffer is topped up with silence, so PulseAudio plays it."""
    with _system():
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS, "pa_buffer_ms": 3000})
    await _play(mass, player, _queue_item(str(surround_file), 6))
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
        task = asyncio.create_task(_play(mass, player, _queue_item(str(surround_file), 6)))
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


def _pair_sinks(master: str, sample_rate: int) -> list[dict[str, Any]]:
    """Return what enumerate_pa_sinks lists: the HDMI card and the three pairs on master."""
    return [
        {"pa_sink_name": HDMI, "name": "HDMI Surround 7.1", "master": ""},
        *(
            {
                "pa_sink_name": name,
                "name": name,
                "master": master,
                "sample_rate": sample_rate,
                "bit_depth": 32,
            }
            for name in PAIRS.values()
        ),
    ]


async def test_plays_at_the_pairs_rate(mass: MusicAssistant, caplog: Any) -> None:
    """The player takes the rate of the pair sinks and warns when they are on another card."""
    prov_mod = importlib.import_module(f"{MODULE}.provider")
    other = "alsa_output.pci-0000_07_00.6.iec958-stereo"
    with (
        _system(),
        patch.object(prov_mod, "enumerate_pa_sinks", return_value=_pair_sinks(other, 48000)),
    ):
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    assert player.sample_rate == 48000
    assert f"Front on {other}" in caplog.text


async def test_pairs_on_the_card(mass: MusicAssistant, caplog: Any) -> None:
    """Pair sinks on the PulseAudio sink's card play at its rate, without a warning."""
    prov_mod = importlib.import_module(f"{MODULE}.provider")
    with (
        _system(),
        patch.object(prov_mod, "enumerate_pa_sinks", return_value=_pair_sinks(HDMI, 192000)),
    ):
        player = await _add_provider(mass, {"pa_sink_name": HDMI, **PAIRS})
    assert player.sample_rate == 192000
    assert "another card" not in caplog.text
