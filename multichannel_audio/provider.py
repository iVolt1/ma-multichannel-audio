"""Multichannel Audio player provider for Music Assistant."""

from __future__ import annotations

import ctypes
import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from music_assistant_models.errors import SetupFailedError

from music_assistant.models.player_provider import PlayerProvider

from .airplay_out import airplay_player_options, receiver_format
from .constants import (
    CHANNEL_MAP_FLAC,
    CONF_CHANNEL_MAP,
    CONF_CUSTOM_CHANNEL_MAP,
    CONF_OUTPUT_TYPE,
    CONF_PA_SINK_NAME,
    MULTICHANNEL_CHANNELS,
    MULTICHANNEL_LAYOUT_51,
    MULTICHANNEL_LAYOUT_71,
    OUTPUT_AIRPLAY,
    PAIR_AIRPLAY_CONF_KEYS,
    PAIR_INDICES_BY_MAP,
    PAIR_SINK_CONF_KEYS,
)
from .pa_simple import enumerate_pa_sinks
from .player import MultiChannelPlayer, get_player_uuid

if TYPE_CHECKING:
    from collections.abc import Mapping

    from music_assistant_models.config_entries import ConfigEntry


LOGGER = logging.getLogger(__name__)

_PAIR_SUFFIXES_51 = {"_front_stereo", "_center_sub", "_rear_stereo"}
_PAIR_SUFFIXES_71 = _PAIR_SUFFIXES_51 | {"_side_stereo"}


def _layout_of(pairs: Mapping[str, str]) -> str | None:
    """
    Tell the layout that the pairs set play.

    The front, center / LFE and rear pairs make 5.1, and a side pair next to them makes 7.1.

    :param pairs: What is set for each pair name, empty when the pair is not set.
    :returns: '5.1' or '7.1', or None while a pair that 5.1 needs is not set.
    """
    base = PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][MULTICHANNEL_LAYOUT_51]
    if not all(pairs.get(pair) for pair in base):
        return None
    return MULTICHANNEL_LAYOUT_71 if pairs.get("side_stereo") else MULTICHANNEL_LAYOUT_51


def _derive_card(sink_name: str) -> tuple[str, str] | None:  # noqa: C901
    """
    Auto-detect the stereo pair sink prefix and the layout by scanning PulseAudio remap sinks.

    For each candidate prefix, checks whether the remap sinks' master sink
    matches the configured surround sink name — giving an exact match rather
    than a string similarity heuristic.

    PipeWire note: PipeWire reports driver="PipeWire" for all sinks, not the
    module name. The ``is_remap`` detection in pa_simple.py uses
    ``node.group.startswith("remap-sink-")`` as an additional condition to
    correctly identify remap sinks on PipeWire-backed systems.

    A prefix with a side pair next to the three of 5.1 is 7.1.

    :param sink_name: The configured surround sink name.
    :returns: The detected prefix and its layout, or None if no match found.
    """
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    required = _PAIR_SUFFIXES_51
    try:
        sinks = enumerate_pa_sinks()
    except Exception as err:  # noqa: BLE001 - auto-detection is best effort
        LOGGER.debug("Could not enumerate PulseAudio sinks: %s", err)
        return None

    remap_names = {s["pa_sink_name"] for s in sinks if s.get("is_remap")}

    # Build candidate prefixes from remap sink names.
    candidates: dict[str, set[str]] = {}
    for name in remap_names:
        for suffix in _PAIR_SUFFIXES_71:
            if name.endswith(suffix):
                prefix = name[: -len(suffix)]
                candidates.setdefault(prefix, set()).add(suffix)

    matches = [p for p, found in candidates.items() if required.issubset(found)]
    if not matches:
        return None

    def _with_layout(prefix: str) -> tuple[str, str]:
        has_side = "_side_stereo" in candidates[prefix]
        return prefix, MULTICHANNEL_LAYOUT_71 if has_side else MULTICHANNEL_LAYOUT_51

    if len(matches) == 1:
        return _with_layout(matches[0])

    # Multiple candidates — look up master sink for each via pactl to find
    # the one whose remap sinks point at our configured surround sink.
    try:
        result = subprocess.run(
            ["pactl", "--format=json", "list", "modules"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            for mod in json.loads(result.stdout):
                arg = mod.get("argument", "") or ""
                if f"master={sink_name}" in arg:
                    for prefix in matches:
                        if any(
                            f"sink_name={prefix}{suffix.lstrip('_')}" in arg
                            or f"sink_name={prefix}{suffix}" in arg
                            for suffix in required
                        ):
                            return _with_layout(prefix)
    except Exception as err:  # noqa: BLE001 - auto-detection is best effort
        LOGGER.debug("Could not list PulseAudio modules: %s", err)

    # Fallback: prefer shorter prefix (less likely to be a generic name).
    return _with_layout(min(matches, key=len))


def _sink_description(sink_name: str) -> str:
    """
    Return the PulseAudio description of a sink, or its name when it has none.

    :param sink_name: The PulseAudio name of the sink.
    """
    try:
        sinks = enumerate_pa_sinks()
    except Exception as err:  # noqa: BLE001 - the description only labels the player
        LOGGER.debug("Could not enumerate PulseAudio sinks: %s", err)
        return sink_name
    return next(
        (str(s["name"]) for s in sinks if s.get("pa_sink_name") == sink_name and s.get("name")),
        sink_name,
    )


class MultiChannelAudioProvider(PlayerProvider):
    """Player provider that streams multichannel audio via stereo PA remap sink pairs."""

    _player: MultiChannelPlayer | None

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return the (options) config entries for this provider instance."""
        from . import get_config_entries  # noqa: PLC0415

        return await get_config_entries(self.mass, self.instance_id)

    async def handle_async_init(self) -> None:
        """Handle async initialization of the provider."""
        self._player = None
        # only a PulseAudio sink needs the PulseAudio client library: a new instance that
        # has none yet can still be set to AirPlay receivers on a server without it
        if self.config.get_value(CONF_OUTPUT_TYPE) == OUTPUT_AIRPLAY or not self.config.get_value(
            CONF_PA_SINK_NAME
        ):
            return
        try:
            ctypes.CDLL("libpulse-simple.so.0")
        except OSError as err:
            msg = (
                "PulseAudio client library (libpulse-simple.so.0) not found: "
                "output to PulseAudio sinks needs a server with PulseAudio access"
            )
            raise SetupFailedError(msg) from err

    async def loaded_in_mass(self) -> None:
        """Handle provider fully loaded in Music Assistant."""
        await self._register_player()

    async def unload(self, is_removed: bool = False) -> None:  # noqa: FBT001, FBT002 - signature set by Music Assistant
        """Handle unload/removal of the provider."""
        if self._player:
            with suppress(Exception):
                await self._player.stop_stream()
            with suppress(Exception):
                await self.mass.players.unregister(self._player.protocol_id)
            self._player = None

    async def cmd_volume_set(self, player_id: str, volume_level: int) -> None:
        """Set volume level (0-100) for the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.volume_set(volume_level)

    async def cmd_volume_mute(self, player_id: str, muted: bool) -> None:  # noqa: FBT001
        """Mute/unmute the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.volume_mute(muted)

    async def cmd_stop(self, player_id: str) -> None:
        """Send stop command to the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.stop_stream()

    async def _register_player(self) -> None:
        """Register a single multichannel player from provider configuration."""
        if self.config.get_value(CONF_OUTPUT_TYPE) == OUTPUT_AIRPLAY:
            await self._register_airplay_player()
            return
        sink_name = str(self.config.get_value(CONF_PA_SINK_NAME) or "")
        if not sink_name:
            self.logger.warning("No PA sink configured — skipping player registration")
            return

        channel_map = str(self.config.get_value(CONF_CHANNEL_MAP) or "flac")
        custom_map = str(self.config.get_value(CONF_CUSTOM_CHANNEL_MAP) or "")

        # Query native format from the surround sink via pactl.
        sample_rate, bit_depth, _ = await self.mass.loop.run_in_executor(
            None, _query_sink_format, sink_name
        )

        # Explicitly configured pair sinks win; only when every pair 5.1 needs is set do
        # we skip auto-detection, so a half-filled form keeps the old behaviour. A side
        # pair next to them makes the player 7.1.
        all_pairs = PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][MULTICHANNEL_LAYOUT_71]
        set_sinks = {
            pair: str(self.config.get_value(PAIR_SINK_CONF_KEYS[pair]) or "") for pair in all_pairs
        }
        layout = _layout_of(set_sinks)
        card_name: str | None = None
        pair_sink_names: dict[str, str] = {}
        if layout:
            card_name = "configured"
            pair_sink_names = {
                pair: set_sinks[pair] for pair in PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][layout]
            }
            self.logger.info("Using configured pair sinks: %s", pair_sink_names)
            # Instances can share a surround sink with other pair sinks, so the ID
            # includes them; with auto-detected pairs it stays the one from the sink.
            player_id = get_player_uuid("|".join([sink_name, *pair_sink_names.values()]))
        else:
            player_id = get_player_uuid(sink_name)
            # Auto-detect the stereo pair sink prefix from PA remap sinks.
            detected = await self.mass.loop.run_in_executor(None, _derive_card, sink_name)
            if detected:
                card_name, layout = detected
                self.logger.info(
                    "Auto-detected stereo pair sink prefix: %s (%s)", card_name, layout
                )
        if not card_name or not layout:
            self.logger.error(
                "Could not auto-detect stereo pair sinks — "
                "no matching remap sinks found via pactl. "
                "Ensure the Stereo Pairs addon is running and has created remap sinks."
            )
            return
        if pair_sink_names:
            sample_rate, bit_depth = await self.mass.loop.run_in_executor(
                None, self._pairs_format, sink_name, pair_sink_names, (sample_rate, bit_depth)
            )
        channels = MULTICHANNEL_CHANNELS[layout]
        sink_description = await self.mass.loop.run_in_executor(None, _sink_description, sink_name)

        if self.mass.players.get_protocol(player_id):
            self.logger.error(
                "Another Multichannel Audio instance already has a player for sink %s "
                "with these pair sinks — skipping player registration",
                sink_name,
            )
            return

        self._player = MultiChannelPlayer(
            provider=self,
            player_id=player_id,
            card_name=card_name,
            display_name=self.config.name or f"{self.default_name} ({layout})",
            model_name=f"{layout} on {sink_description}",
            channels=channels,
            layout=layout,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            channel_map=channel_map,
            custom_channel_map=custom_map,
            pair_sink_names=pair_sink_names,
        )
        await self._player.restore_state()
        await self._player.apply_restored_volume()
        await self.mass.players.register(self._player)

        self.logger.info(
            "Registered multichannel player: %s (%s, %dch, %dHz, %dbit) -> pairs: %s",
            sink_name,
            layout,
            channels,
            sample_rate,
            bit_depth,
            list(self._player._pair_sinks.keys()),  # noqa: SLF001
        )

    def _pairs_format(
        self, sink_name: str, pair_sink_names: dict[str, str], fallback: tuple[int, int]
    ) -> tuple[int, int]:
        """
        Return the rate and bit depth the configured pair sinks play at.

        The audio goes to the pair sinks, so their format is the player's, whatever the
        PulseAudio sink setting says; a pair on another card than that sink is logged, since
        pairs on two cards drift apart and a stall resets the wrong card.

        :param sink_name: The configured PulseAudio sink.
        :param pair_sink_names: The pair sinks per pair name.
        :param fallback: Rate and bit depth to use when the pair sinks can't be read.
        """
        try:
            sinks = {s["pa_sink_name"]: s for s in enumerate_pa_sinks()}
        except Exception as err:  # noqa: BLE001 - reading sinks must never stop the player
            self.logger.debug("Could not read the pair sinks: %s", err)
            return fallback
        pairs = [sinks[name] for name in pair_sink_names.values() if name in sinks]
        if not pairs:
            return fallback
        other_cards = {
            pair["pa_sink_name"]: pair["master"]
            for pair in pairs
            if pair["master"] and pair["master"] != sink_name
        }
        if other_cards:
            self.logger.warning(
                "Pair sinks play on another card than the PulseAudio sink %s: %s. Set the "
                "PulseAudio sink to the card of the pairs; pairs on different cards drift apart",
                sink_name,
                ", ".join(f"{pair} on {card}" for pair, card in other_cards.items()),
            )
        formats = {(pair["sample_rate"], pair["bit_depth"]) for pair in pairs}
        if len(formats) > 1:
            self.logger.warning(
                "Pair sinks run at different formats (%s); playing at the first pair's",
                ", ".join(f"{pair['pa_sink_name']} {pair['sample_rate']} Hz" for pair in pairs),
            )
        rate, depth = pairs[0]["sample_rate"], pairs[0]["bit_depth"]
        if (rate, depth) != fallback:
            self.logger.info(
                "Playing at the pair sinks' %d Hz %d-bit (the PulseAudio sink runs at %d Hz %d-bit)",
                rate,
                depth,
                *fallback,
            )
        return int(rate), int(depth)

    async def _register_airplay_player(self) -> None:
        """Register the player of an instance whose channel pairs play on AirPlay receivers."""
        all_pairs = PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][MULTICHANNEL_LAYOUT_71]
        set_receivers = {
            pair: str(self.config.get_value(PAIR_AIRPLAY_CONF_KEYS[pair]) or "")
            for pair in all_pairs
        }
        layout = _layout_of(set_receivers)
        if not layout:
            base = PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][MULTICHANNEL_LAYOUT_51]
            self.logger.error(
                "Set an AirPlay receiver for the front, center / LFE and rear pairs; not set: %s",
                ", ".join(pair for pair in base if not set_receivers[pair]),
            )
            return
        outputs = {
            pair: set_receivers[pair] for pair in PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][layout]
        }
        if len(set(outputs.values())) != len(outputs):
            self.logger.error("Each channel pair needs its own AirPlay receiver")
            return
        player_id = get_player_uuid("|".join(["airplay", *outputs.values()]))
        if self.mass.players.get_protocol(player_id):
            self.logger.error(
                "Another Multichannel Audio instance already has a player for these "
                "AirPlay receivers — skipping player registration"
            )
            return
        names = dict(airplay_player_options(self.mass))
        sample_rate, bit_depth = receiver_format(
            [self.mass.players.get_protocol(protocol_id) for protocol_id in outputs.values()],
            self.logger,
        )
        self._player = MultiChannelPlayer(
            provider=self,
            player_id=player_id,
            card_name="airplay",
            display_name=self.config.name or f"{self.default_name} ({layout})",
            model_name=f"{layout} on AirPlay: "
            + ", ".join(names.get(protocol_id, protocol_id) for protocol_id in outputs.values()),
            channels=MULTICHANNEL_CHANNELS[layout],
            layout=layout,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            channel_map=str(self.config.get_value(CONF_CHANNEL_MAP) or "flac"),
            custom_channel_map=str(self.config.get_value(CONF_CUSTOM_CHANNEL_MAP) or ""),
            pair_sink_names=outputs,
            airplay=True,
        )
        await self._player.restore_state()
        await self._player.apply_restored_volume()
        await self.mass.players.register(self._player)
        self.logger.info(
            "Registered multichannel player on AirPlay (%s, %d Hz %d-bit): %s",
            layout,
            sample_rate,
            bit_depth,
            {pair: names.get(protocol_id, protocol_id) for pair, protocol_id in outputs.items()},
        )


def _query_sink_format(sink_name: str) -> tuple[int, int, int]:
    """
    Query native sample rate, bit depth, and channel count for a PA sink via pactl.

    :param sink_name: The PulseAudio sink name.
    :returns: Tuple of (sample_rate, bit_depth, channels). Falls back to (48000, 16, 0).
    """
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    try:
        result = subprocess.run(
            ["pactl", "--format=json", "list", "sinks"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            for sink in json.loads(result.stdout):
                if sink.get("name") == sink_name:
                    spec_str: str = sink.get("sample_specification", "")
                    parts = spec_str.split()
                    fmt = parts[0]
                    channels = int(parts[1].replace("ch", ""))
                    sample_rate = int(parts[2].replace("Hz", ""))
                    bit_depth = int("".join(filter(str.isdigit, fmt.split("le")[0].split("be")[0])))
                    return sample_rate, bit_depth, channels
    except Exception as err:  # noqa: BLE001 - fall back to defaults below
        LOGGER.debug("Could not read format of sink %s: %s", sink_name, err)
    return 48000, 16, 0
