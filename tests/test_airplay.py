"""Tests for channel pairs played on AirPlay receivers."""

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.enums import StreamType

from music_assistant.mass import MusicAssistant
from music_assistant.models.player import PlayerMedia
from tests.test_provider import (
    MODULE,
    _add_provider,
    _decode,
    _peak_hz,
    _queue_item,
    needs_ffmpeg,
    surround_file_fixture,  # noqa: F401 - the surround_file fixture
)

FAKE_CLI = Path(__file__).with_name("fake_cliairplay.py")
# one AirPlay receiver per pair of a 5.1 file, and the tones it should play
RECEIVERS = {"apfront": (200, 300), "apcenter": (500, 700), "apsurround": (1100, 1300)}
AIRPLAY_CONFIG: dict[str, Any] = {
    "output_type": "airplay",
    "airplay_front_stereo": "apfront",
    "airplay_center_sub": "apcenter",
    "airplay_rear_stereo": "apsurround",
}


def _receiver(name: str, *, airplay2: bool = True, mode: str = "auto") -> Any:
    """Return a stand-in AirPlay player as Music Assistant's AirPlay provider has it."""
    player = MagicMock(
        available=True,
        display_name=name,
        address="192.168.1.60",
        streaming_mode=mode,
        device_password=None,
        volume_level=40,
    )
    player.name = name
    player.protocol.name = "AIRPLAY2" if airplay2 else "RAOP"
    player.airplay_discovery_info = (
        MagicMock(port=7001, server=f"{name}.local", decoded_properties={"features": "0x1"})
        if airplay2
        else None
    )
    player.raop_discovery_info = MagicMock(
        port=5001, decoded_properties={"et": "0,1", "md": "0,1,2"}
    )
    player.raop_discovery_info.name = f"ABCDEF@{name}"
    player.get_setup_value.return_value = None
    player.settings.get_value.return_value = True
    player.device_info.ip_address = "192.168.1.60"
    return player


@pytest.mark.parametrize(
    ("airplay2", "mode", "protocols"),
    [
        (True, "auto", ["airplay2-ptp", "airplay2", "airplay2-compat", "raop"]),
        (True, "ap2_compat", ["airplay2-compat", "raop"]),
        (True, "raop", ["raop"]),
        (False, "auto", ["raop"]),
    ],
)
async def test_protocols_and_cli_args(
    mass: MusicAssistant, *, airplay2: bool, mode: str, protocols: list[str]
) -> None:
    """AirPlay 2 first, unless the receiver only offers, or is set to, AirPlay 1."""
    from music_assistant.providers.multichannel_audio.airplay_out import (  # noqa: PLC0415
        build_cli_args,
        candidate_protocols,
    )

    receiver = _receiver("Front", airplay2=airplay2, mode=mode)
    assert candidate_protocols(receiver, shared_ptp=True) == protocols
    assert candidate_protocols(receiver) == [p for p in protocols if p != "airplay2-ptp"]
    for protocol in protocols:
        with (
            patch(f"{MODULE}.airplay_out.cli_binary", return_value="cliairplay"),
            patch.object(mass.streams, "get_source_ip", AsyncMock(return_value=None), create=True),
        ):
            args = await build_cli_args(
                mass, receiver, protocol, sample_rate=44100, bit_depth=16, volume=40
            )
        assert args[0] == "cliairplay"
        assert args[-1] == "192.168.1.60"
        assert args[args.index("--protocol") + 1] == protocol.removesuffix("-ptp")
        assert ("--timing" in args) == (protocol == "airplay2")
        assert ("--ptp-shared" in args) == (protocol == "airplay2-ptp")
        assert args[args.index("--samplerate") + 1] == "44100"
        assert args[args.index("--volume") + 1] == "40"
        if protocol == "raop":
            assert args[args.index("--port") + 1] == "5001"
            assert "--encrypt" in args
        else:
            assert args[args.index("--port") + 1] == "7001"
            assert args[args.index("--hostname") + 1] == "Front.local"
            assert "--encrypt" not in args


async def _play_on_receivers(  # noqa: PLR0913
    mass: MusicAssistant,
    player: Any,
    surround_file: Path,
    tmp_path: Path,
    *,
    pause_at: float = 0,
    turned_down: frozenset[str] = frozenset(),
) -> None:
    """
    Play a 5.1 file on the receivers through the fake sender and wait for the end.

    The receivers turn down the protocols in turned_down.
    """
    receivers = {name: _receiver(name) for name in RECEIVERS}

    async def fake_cli_args(_mass: Any, receiver: Any, protocol: str, **_: Any) -> list[str]:
        label = f"{receiver.name}!fail" if protocol in turned_down else receiver.name
        return [sys.executable, str(FAKE_CLI), str(tmp_path), label, receiver.address]

    with (
        patch(f"{MODULE}.airplay_out.build_cli_args", fake_cli_args),
        patch.object(mass.players, "get_protocol", side_effect=receivers.get),
        patch.object(mass.player_queues, "get_active_queue", return_value=MagicMock(queue_id="q")),
        patch.object(
            mass.player_queues,
            "get_item",
            return_value=_queue_item(StreamType.LOCAL_FILE, str(surround_file), 6),
        ),
    ):
        await player.play_media(PlayerMedia(uri="x", queue_item_id="qi"))
        if pause_at:
            await asyncio.sleep(pause_at)
            await player.pause()
            await asyncio.sleep(0.5)
            await player.play()
        for _ in range(300):
            await asyncio.sleep(0.05)
            if player._playback_task is None:
                break


@needs_ffmpeg
async def test_plays_pairs_on_receivers(
    mass: MusicAssistant, surround_file: Path, tmp_path: Path
) -> None:
    """
    Each pair plays on its own receiver, all started at one instant, then stopped.

    The receivers play at the player's volume, so the audio itself is not scaled.
    """
    player = await _add_provider(mass, AIRPLAY_CONFIG)
    assert player.sample_rate == 44100
    assert player.bit_depth == 16
    await player.volume_set(60)
    playing = asyncio.create_task(_play_on_receivers(mass, player, surround_file, tmp_path))
    # the position waits at 0 for the start, 3.3 s out with the fake's receiver clock,
    # then runs with the audio
    await asyncio.sleep(2.0)
    assert player.corrected_elapsed_time == 0
    await asyncio.sleep(2.5)
    assert 0 < player.corrected_elapsed_time < 1.5, player.corrected_elapsed_time
    await playing
    starts = set()
    latest_ready_ms = 0
    for name, expected in RECEIVERS.items():
        pcm = _decode((tmp_path / f"{name}.pcm").read_bytes(), 16)
        assert abs(len(pcm) / 44100 - 2.0) < 0.05, (name, len(pcm) / 44100)
        middle = pcm[len(pcm) // 4 : len(pcm) // 4 + 44100 // 4].astype(float)
        got = (_peak_hz(middle[:, 0], 44100), _peak_hz(middle[:, 1], 44100))
        assert all(abs(g - e) < 5 for g, e in zip(got, expected, strict=True)), (name, got)
        # the tones are at 1/8 of full scale: unscaled, not 60% of it
        assert abs(middle).max() > 3700, (name, abs(middle).max())
        commands = (tmp_path / f"{name}.cmds").read_text().splitlines()
        # the volume goes before the start and again 2 seconds after it
        assert commands[0] == commands[3] == "VOLUME=60", (name, commands)
        assert commands[2:3] + commands[4:] == ["ACTION=START", "ACTION=STOP"], (name, commands)
        starts.add(commands[1])
        # the sender held audio before it was started
        assert not (tmp_path / f"{name}.early").exists(), name
        latest_ready_ms = max(latest_ready_ms, int((tmp_path / f"{name}.ready").read_text()))
    assert len(starts) == 1
    start = starts.pop()
    assert start.startswith("START_UNIX_MS=")
    # every receiver starts on one instant, after the latest one its clock was usable
    assert int(start.split("=", 1)[1]) >= latest_ready_ms + 300


@needs_ffmpeg
async def test_pause_and_resume_reach_receivers(
    mass: MusicAssistant, surround_file: Path, tmp_path: Path
) -> None:
    """Pause and resume are sent to every receiver."""
    player = await _add_provider(mass, AIRPLAY_CONFIG)
    await _play_on_receivers(mass, player, surround_file, tmp_path, pause_at=1.0)
    for name in RECEIVERS:
        commands = [
            line
            for line in (tmp_path / f"{name}.cmds").read_text().splitlines()
            if not line.startswith("VOLUME=")
        ]
        assert commands[1:] == ["ACTION=START", "ACTION=PAUSE", "ACTION=PLAY", "ACTION=STOP"], (
            name,
            commands,
        )
        pcm = _decode((tmp_path / f"{name}.pcm").read_bytes(), 16)
        assert abs(len(pcm) / 44100 - 2.0) < 0.05, (name, len(pcm) / 44100)


@needs_ffmpeg
async def test_falls_back_to_the_next_protocol(
    mass: MusicAssistant, surround_file: Path, tmp_path: Path
) -> None:
    """A receiver that turns down AirPlay 2 with NTP plays the compatibility flow."""
    player = await _add_provider(mass, AIRPLAY_CONFIG)
    await _play_on_receivers(
        mass, player, surround_file, tmp_path, turned_down=frozenset({"airplay2"})
    )
    assert player._airplay_protocols == dict.fromkeys(RECEIVERS, "airplay2-compat")
    for name in RECEIVERS:
        pcm = _decode((tmp_path / f"{name}.pcm").read_bytes(), 16)
        assert abs(len(pcm) / 44100 - 2.0) < 0.05, (name, len(pcm) / 44100)


async def test_needs_a_receiver_for_every_pair(mass: MusicAssistant) -> None:
    """Without a receiver for every pair of the layout, no player is registered."""
    step = await mass.config.setup_provider("multichannel_audio")
    assert step.result is not None
    instance_id = step.result["instance_id"]
    config: dict[str, Any] = {**AIRPLAY_CONFIG, "airplay_rear_stereo": ""}
    await mass.config.save_provider_config("multichannel_audio", config, instance_id=instance_id)
    provider: Any = None
    # the reload can wait on the community requirements first
    for _ in range(300):
        await asyncio.sleep(0.1)
        if (provider := mass.get_provider(instance_id)) is not None:
            break
    assert provider is not None
    assert provider._player is None
