"""Multichannel Audio Player implementation."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import numpy as np
from music_assistant_models.enums import (
    ContentType,
    IdentifierType,
    PlaybackState,
    PlayerFeature,
    PlayerType,
    StreamType,
)
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.player import DeviceInfo

from music_assistant import constants as ma_constants
from music_assistant.models.player import PlayerMedia
from music_assistant.models.player_protocol import PlayerProtocol

from .constants import (
    AIRPLAY_PREFILL_MS,
    AIRPLAY_READY_SLACK_MS,
    AIRPLAY_START_LEAD_MS,
    CACHE_CATEGORY_PREV_STATE,
    CHANNEL_MAP_CUSTOM,
    CHANNEL_MAP_FLAC,
    CONF_PA_BUFFER_MS,
    CONF_PA_SINK_NAME,
    DEFAULT_HARDWARE_VOLUME_CEILING,
    DEFAULT_PLAYER_VOLUME,
    DEVICE_UUID_NAMESPACE,
    MAX_STALL_KICKS,
    PA_BUFFER_MS_DEFAULT,
    PAIR_INDICES_BY_MAP,
    VOLUME_CONTROL_SOFTWARE,
    WRITE_STALL_SECONDS,
)
from .processing import publish_file_processing

if TYPE_CHECKING:
    from .provider import MultiChannelAudioProvider


def get_player_uuid(pa_sink_name: str) -> str:
    """
    Generate a stable UUID for a multichannel player from its PA sink name.

    :param pa_sink_name: The PulseAudio sink name.
    """
    return str(uuid.uuid5(DEVICE_UUID_NAMESPACE, pa_sink_name))


def _parse_custom_map(
    card_name: str, layout: str, custom_str: str
) -> dict[str, tuple[int, int]] | None:
    """
    Parse a custom channel map string into a pair-sinks dict.

    Expected format: flat comma-separated indices, two per sink pair, in order:
    front_stereo, center_sub, rear_stereo[, side_stereo].
    e.g. "0,1,2,3,4,5" for FLAC 5.1  or  "0,1,3,2,4,5" for DVD 5.1.

    Returns None if the string is empty or malformed.
    """
    if not custom_str.strip():
        return None
    try:
        indices = [int(x.strip()) for x in custom_str.split(",")]
    except ValueError:
        return None
    suffixes_51 = ["front_stereo", "center_sub", "rear_stereo"]
    suffixes_71 = ["front_stereo", "center_sub", "rear_stereo", "side_stereo"]
    suffixes = suffixes_71 if layout == "7.1" else suffixes_51
    expected = len(suffixes) * 2
    if len(indices) < expected:
        return None
    return {
        f"{card_name}_{suffix}": (indices[i * 2], indices[i * 2 + 1])
        for i, suffix in enumerate(suffixes)
    }


# a server from 2.11 on plays a queue by the playback method its player offers; an older one
# has none and moves the queue on when the player goes idle
_PLAYBACK_METHOD: Any = getattr(ma_constants, "PlaybackMethod", None)


def _build_pair_sinks(
    card_name: str,
    layout: str,
    channel_map: str = CHANNEL_MAP_FLAC,
    custom_channel_map: str = "",
) -> dict[str, tuple[int, int]]:
    """
    Build mapping of PA sink name -> (ch_index_left, ch_index_right).

    Resolves the channel index map from the configured preset or custom string.

    :param card_name: Card name prefix used in remap sink names e.g. 'Creative_X_Fi'.
    :param layout: Layout string '5.1' or '7.1'.
    :param channel_map: Channel map preset identifier ('flac', 'dvd', 'custom').
    :param custom_channel_map: Custom flat index string, used when channel_map='custom'.
    """
    if channel_map == CHANNEL_MAP_CUSTOM:
        parsed = _parse_custom_map(card_name, layout, custom_channel_map)
        if parsed is not None:
            return parsed
        # Fall through to FLAC default if custom string is missing/invalid

    pairs = PAIR_INDICES_BY_MAP.get(channel_map, {}).get(
        layout, PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][layout]
    )
    return {f"{card_name}_{pair}": indices for pair, indices in pairs.items()}


class MultiChannelPlayer(PlayerProtocol):
    """
    Player for a multichannel surround output via stereo PA remap sink pairs.

    Receives an 8ch (7.1) or 6ch (5.1) PCM stream from MA, demuxes it into
    stereo pairs, and writes each pair to its dedicated PA remap sink
    simultaneously. All remap sinks share the same underlying ALSA hardware
    clock so the pairs stay in sync.
    """

    def __init__(  # noqa: PLR0917, PLR0913
        self,
        provider: MultiChannelAudioProvider,
        player_id: str,
        card_name: str,
        display_name: str,
        channels: int,
        layout: str,
        sample_rate: int,
        bit_depth: int,
        channel_map: str = CHANNEL_MAP_FLAC,
        custom_channel_map: str = "",
        pair_sink_names: dict[str, str] | None = None,
        model_name: str | None = None,
        *,
        airplay: bool = False,
    ) -> None:
        """
        Initialize the Multichannel Audio player.

        :param provider: The Multichannel Audio provider instance.
        :param player_id: Stable player ID.
        :param card_name: Card name prefix used in PA remap sink names.
        :param display_name: Human-readable name shown in the MA UI.
        :param channels: Number of source channels (6 for 5.1, 8 for 7.1).
        :param layout: Layout identifier '5.1' or '7.1'.
        :param sample_rate: Native sample rate of the PA sinks.
        :param bit_depth: Bit depth (16, 24, or 32).
        :param channel_map: Channel map preset ('flac', 'dvd', 'custom').
        :param custom_channel_map: Custom flat index string when channel_map='custom'.
        :param pair_sink_names: Explicit PA sink per pair name (e.g. 'front_stereo'),
            used instead of the '<card_name>_<pair>' remap sink names.
        :param model_name: What the player plays to, shown under its name; the display
            name when not given.
        :param airplay: True when every pair plays on an AirPlay receiver, named by the
            protocol id of its AirPlay player in pair_sink_names, instead of a PA sink.
        """
        super().__init__(provider, player_id)
        self._attr_type = PlayerType.PLAYER
        self._attr_name = display_name
        self._attr_available = True
        self._attr_supported_features = {
            PlayerFeature.PLAY_MEDIA,
            PlayerFeature.VOLUME_SET,
            PlayerFeature.VOLUME_MUTE,
            PlayerFeature.PAUSE,
        }
        if _PLAYBACK_METHOD is not None:
            # the player queue method plays on into the open streams, without a gap
            self._attr_supported_features.add(PlayerFeature.ENQUEUE)
        self._attr_device_info = DeviceInfo(
            model=model_name or display_name,
            manufacturer="Multichannel Audio",
        )
        self._attr_device_info.add_identifier(IdentifierType.UUID, player_id)
        self._attr_volume_level = DEFAULT_PLAYER_VOLUME

        self.card_name = card_name
        self.channels = channels
        self.layout = layout
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth

        # Map of PA sink name -> (left_ch_index, right_ch_index)
        self._pair_sinks: dict[str, tuple[int, int]] = _build_pair_sinks(
            card_name, layout, channel_map, custom_channel_map
        )
        if pair_sink_names:
            self._pair_sinks = {
                pair_sink_names.get(key.removeprefix(f"{card_name}_"), key): indices
                for key, indices in self._pair_sinks.items()
            }

        self._playback_task: asyncio.Task[None] | None = None
        self._paused = False
        self._airplay = airplay
        # the protocol each AirPlay receiver connected with, tried first the next time
        self._airplay_protocols: dict[str, str] = {}
        # frames handed to the outputs before they play (the AirPlay senders' start, the
        # PulseAudio streams' full buffer); -1 once they play
        self._prefill_frames = -1
        self._prefill_target_ms = AIRPLAY_PREFILL_MS
        # seconds of audio the outputs held when they started playing
        self._prefilled_seconds = 0.0
        # the outputs of the playback that runs, so pause and resume can command them
        self._outputs: dict[str, Any] = {}
        # the next queue item the queue handed over, and the pending switch to it
        self._next_media: PlayerMedia | None = None
        self._switch_handle: asyncio.TimerHandle | None = None
        self._audible_handle: asyncio.TimerHandle | None = None

    @property
    def needs_poll(self) -> bool:
        """Return if the player needs to be polled for state updates."""
        return False

    @property
    def volume_control_mode(self) -> str:
        """Return the volume control mode. Always software (numpy PCM scaling)."""
        return VOLUME_CONTROL_SOFTWARE

    @property
    def supported_sample_rates(self) -> list[tuple[int, int]]:
        """
        Declare the only sample rate this player actually supports.

        The PA remap sinks are fixed at self.sample_rate/self.bit_depth — they
        do not resample. Declaring this (rather than falling back to the
        generic CONF_SAMPLE_RATES list, which usually includes 44100/48000)
        forces select_flow_pcm_format's 'smart'/'bit_perfect' anchoring to
        always snap up to self.sample_rate instead of passing a lower source
        rate straight through, which previously caused sped-up ("chipmunk")
        playback for 48kHz sources.
        """
        return [(self.sample_rate, self.bit_depth)]

    if _PLAYBACK_METHOD is None:

        @property
        def requires_flow_mode(self) -> bool:
            """Return False: play_media must see each queue item to open its source file."""
            return False

    else:

        @property
        def playback_methods(self) -> set[Any]:
            """
            Return track by track and the player queue, which plays an album without gaps.

            The continuous stream is left out: play_media must see each item to open its file.
            """
            return {_PLAYBACK_METHOD.TRACK_BY_TRACK, _PLAYBACK_METHOD.PLAYER_QUEUE}

        @property
        def default_playback_method(self) -> Any:
            """Return track by track, unless the user picks the player queue for gapless."""
            return _PLAYBACK_METHOD.TRACK_BY_TRACK

        @property
        def requests_next_item(self) -> bool:
            """
            Return True: the player starts the next item itself when one ended.

            The queue only moves on by itself after an item that went out through its own
            stream, and a multichannel file is read straight from disk instead.
            """
            return True

    # --- MA mandatory player interface ---

    async def play_media(self, media: PlayerMedia) -> None:
        """Handle PLAY_MEDIA command."""
        await self._stop_playback()
        url, channels, seek_position = await self._resolve_source(media)
        self._attr_current_media = media
        self._attr_playback_state = PlaybackState.PLAYING
        self._paused = False
        self.update_state()
        self._playback_task = self.mass.create_task(
            self._playback_loop(url, channels, seek_position)
        )

    async def enqueue_next_media(self, media: PlayerMedia) -> None:
        """
        Hold the next queue item, to play on into the open streams once the current one ends.

        :param media: The queue item that follows the one playing now.
        """
        self._next_media = media

    async def stop(self) -> None:
        """Handle STOP command."""
        await self._stop_playback()
        self._attr_playback_state = PlaybackState.IDLE
        self._attr_current_media = None
        self.update_state()

    async def pause(self) -> None:
        """Handle PAUSE command."""
        self._paused = True
        await self._command_outputs(ACTION="PAUSE")
        if self._attr_elapsed_time is not None and self._attr_elapsed_time_last_updated:
            now = time.time()
            self._attr_elapsed_time += now - self._attr_elapsed_time_last_updated
            # PulseAudio still plays what its streams hold, so the audio stops there
            self._attr_elapsed_time += await self._pa_buffered_seconds()
            self._attr_elapsed_time_last_updated = now
        self._attr_playback_state = PlaybackState.PAUSED
        self.update_state()

    async def play(self) -> None:
        """Handle PLAY/resume command."""
        await self._command_outputs(ACTION="PLAY")
        self._paused = False
        if self._attr_elapsed_time is not None:
            self._attr_elapsed_time_last_updated = time.time()
        self._attr_playback_state = PlaybackState.PLAYING
        self.update_state()

    async def stop_stream(self) -> None:
        """Stop streaming — alias for stop() used by provider unload."""
        await self._stop_playback()

    # --- Volume control ---

    async def volume_set(self, volume_level: int) -> None:
        """Handle VOLUME_SET command: software PCM scaling, or the AirPlay receivers' volume."""
        self._attr_volume_level = volume_level
        await self._command_outputs(VOLUME=self._receiver_volume())
        await self._save_state()
        self.update_state()

    async def volume_mute(self, muted: bool) -> None:  # noqa: FBT001 - signature set by Music Assistant
        """Handle VOLUME_MUTE command: software PCM scaling, or the AirPlay receivers' volume."""
        self._attr_volume_muted = muted
        await self._command_outputs(VOLUME=self._receiver_volume())
        await self._save_state()
        self.update_state()

    async def apply_restored_volume(self) -> None:
        """
        Clamp restored volume to DEFAULT_HARDWARE_VOLUME_CEILING on startup.

        Ensures a corrupt or missing cache entry never causes full-blast output.
        Volume is applied to the PCM stream via software scaling during playback.
        """
        volume = min(
            self._attr_volume_level or DEFAULT_PLAYER_VOLUME,
            DEFAULT_HARDWARE_VOLUME_CEILING,
        )
        self._attr_volume_level = volume
        self.logger.debug(
            "Restored volume %d%% muted=%s",
            volume,
            self._attr_volume_muted,
        )

    # --- State persistence ---

    async def restore_state(self) -> None:
        """Restore cached volume/mute state from a previous session."""
        if last_state := await self.mass.cache.get(
            key=self.protocol_id,
            provider=self.provider_id,
            category=CACHE_CATEGORY_PREV_STATE,
        ):
            self._attr_volume_muted = last_state[0]
            self._attr_volume_level = last_state[1]
        else:
            self._attr_volume_muted = False
            self._attr_volume_level = DEFAULT_PLAYER_VOLUME

    # --- Playback loop ---

    async def _playback_loop(  # noqa: C901, PLR0912, PLR0915
        self, url: str, source_channels: int = 0, seek_position: float = 0.0
    ) -> None:
        """
        Fetch the MA PCM stream and demux it to stereo PA sink pairs.

        MA delivers s32le PCM at self.sample_rate with source_channels channels
        via the patched select_flow_pcm_format. Sequential demux writes to all
        PA remap sinks in a single executor thread keeping them frame-aligned.
        PA buffers are sized to absorb full ffmpeg burst chunks without blocking.
        """
        from music_assistant.helpers.ffmpeg import FFMpeg  # noqa: PLC0415

        from .pa_simple import PASimpleStream  # noqa: PLC0415

        if source_channels == 0:
            source_channels = self.channels

        # ffmpeg always delivers s32le at the sink's rate: volume and demux work on
        # int32 samples, and each pair is converted to the sink's own bit depth on write
        output_format = AudioFormat(
            content_type=ContentType.PCM_S32LE,
            sample_rate=self.sample_rate,
            bit_depth=32,
            channels=source_channels,
        )
        self.logger.debug(
            "Requesting output format: %dch %dHz %dbit %s (source=%d player=%d)",
            output_format.channels,
            output_format.sample_rate,
            output_format.bit_depth,
            output_format.content_type,
            source_channels,
            self.channels,
        )

        buffer_msec = self._pa_buffer_ms()
        # Small chunks (10ms) for the default PA buffer (300ms): large chunks make
        # pa_simple_write block on the first sink while the buffer fills, starving the
        # sinks after it. A larger buffer takes larger chunks (up to 50ms), so a busy
        # host hands fewer of them through the executor.
        chunk_ms = min(50, max(10, buffer_msec // 30))
        chunk_size = int(self.sample_rate * chunk_ms / 1000) * source_channels * 4
        chunk_size = max(
            (chunk_size // (source_channels * 4)) * (source_channels * 4), source_channels * 4
        )

        streams: dict[str, Any] = {}
        ffmpeg_proc: FFMpeg | None = None
        media = self._attr_current_media
        played_to_end = False
        # AirPlay senders start once they hold AIRPLAY_PREFILL_MS of audio; a PA stream
        # starts playing once its buffer is full
        self._prefill_frames = 0
        self._prefill_target_ms = AIRPLAY_PREFILL_MS if self._airplay else buffer_msec
        try:
            if self._airplay:
                streams = await self._open_airplay_outputs(source_channels)
                self._outputs = streams
            for sink_name, (left_idx, right_idx) in self._pair_sinks.items():
                if self._airplay:
                    break
                if left_idx >= source_channels or right_idx >= source_channels:
                    continue
                stream = await self.mass.loop.run_in_executor(
                    None,
                    functools.partial(
                        PASimpleStream,
                        sink_name=sink_name,
                        app_name="music-assistant-multichannel",
                        rate=self.sample_rate,
                        channels=2,
                        bit_depth=self.bit_depth,
                        buffer_msec=buffer_msec,
                    ),
                )
                streams[sink_name] = stream
                self.logger.debug("Opened PA stream for %s", sink_name)
            self._outputs = streams

            self.logger.info(
                "Multichannel playback started: %d active pairs, %dch source, %dHz, %dbit",
                len(streams),
                source_channels,
                self.sample_rate,
                self.bit_depth,
            )
            pending_media: PlayerMedia | None = None
            while True:
                # resolve_stream_url's CONF_OUTPUT_CODEC resolution is non-deterministic
                # across player (re)registration/restart cycles — sometimes it resolves
                # to our intended explicit PCM string (sometimes even with the wrong
                # rate/channels params), and sometimes it falls all the way back to
                # plain "flac". We can't assume either outcome; we have to look at what
                # the URL actually says was served. Forcing ContentType.UNKNOWN here
                # makes ffmpeg auto-probe undeclared multichannel PCM and reject it
                # outright ("Invalid data found", returncode=183); forcing PCM
                # unconditionally (as before) makes ffmpeg silently misread genuine
                # FLAC-compressed bytes as raw PCM samples, producing hissy static
                # instead of music. So: parse the real extension/codec MA put in the
                # URL and only force explicit PCM params when MA is actually serving
                # PCM; otherwise let ffmpeg auto-probe (it correctly identifies FLAC,
                # AAC, MP3, etc. from the byte stream on its own).
                url_fmt_str = url.rsplit(".", 1)[-1] if "." in url.rsplit("/", 1)[-1] else ""
                url_content_type = ContentType.try_parse(url_fmt_str)
                if url_content_type.is_pcm():
                    # MA is serving raw PCM — declare the real format explicitly so
                    # ffmpeg doesn't have to (and can't reliably) probe it from
                    # undeclared multichannel bytes.
                    actual_input_format = AudioFormat(
                        content_type=ContentType.from_bit_depth(self.bit_depth),
                        sample_rate=self.sample_rate,
                        bit_depth=self.bit_depth,
                        channels=source_channels,
                    )
                else:
                    # MA is serving a compressed/encoded format (flac, aac, mp3, ...) —
                    # let ffmpeg auto-probe and decode it normally, same as MA's own
                    # internal pipeline does for the source file itself.
                    actual_input_format = AudioFormat(content_type=ContentType.UNKNOWN)
                self.logger.debug(
                    "Resolved stream format from URL: url_content_type=%s -> input_format=%s",
                    url_content_type,
                    actual_input_format.content_type,
                )
                ffmpeg_proc = FFMpeg(
                    audio_input=url,
                    input_format=actual_input_format,
                    output_format=output_format,
                    extra_input_args=["-ss", f"{seek_position:.3f}"] if seek_position else None,
                    extra_output_args=["-flush_packets", "1"],
                    collect_log_history=True,
                )
                await ffmpeg_proc.start()
                self.logger.debug(
                    "ffmpeg started: pid=%s chunk_size=%d",
                    ffmpeg_proc.proc.pid if ffmpeg_proc.proc else None,
                    chunk_size,
                )

                first_chunk = True
                clock_started = False
                ct_val: str = ""
                is_float = False
                first_demux_logged = False
                async for chunk in ffmpeg_proc.iter_chunked(chunk_size):
                    if first_chunk:
                        ct_val = str(output_format.content_type.value).lower()
                        is_float = "f32" in ct_val or "float" in ct_val
                        self.logger.debug(
                            "First PCM chunk: len=%d channels=%d content_type=%s",
                            len(chunk),
                            source_channels,
                            output_format.content_type,
                        )
                        first_chunk = False

                    # hold the chunk while paused; dropping it would skip audio on resume
                    while self._paused:  # noqa: ASYNC110 - a 50 ms poll while paused is enough
                        await asyncio.sleep(0.05)

                    pcm = self._apply_software_volume(chunk)
                    if not first_demux_logged:
                        first_demux_logged = True
                        self.logger.debug(
                            "First demux: pair_sinks=%s streams=%s source_channels=%d",
                            list(self._pair_sinks.keys()),
                            list(streams.keys()),
                            source_channels,
                        )
                    write = self.mass.loop.run_in_executor(
                        None, self._demux_and_write_all, pcm, streams, is_float, source_channels
                    )
                    await self._await_write(write)
                    if not await self._prefilled(len(chunk) // (source_channels * 4), streams):
                        continue
                    if not clock_started and streams:
                        # elapsed is reported relative to the start of this stream (the queue
                        # adds the item's seek_position itself). The first write is only heard
                        # once the buffer ahead of it has played out (seconds for AirPlay), so
                        # the position stays at 0 until then and is anchored again at that
                        # moment: the queue takes a clamped position as it is, and would run
                        # ahead of the audio by the whole wait.
                        clock_started = True
                        latency = await self.mass.loop.run_in_executor(
                            None, next(iter(streams.values())).get_latency
                        )
                        if not self._airplay:
                            # a PA stream's latency runs to the last frame written; its
                            # first frame plays as the full buffer starts
                            latency = max(0.0, latency - self._prefilled_seconds)
                        self.logger.debug("Stream latency at start: %.3fs", latency)
                        self._attr_elapsed_time = 0
                        self._attr_elapsed_time_last_updated = time.time() + latency
                        self.update_state()
                        self._audible_handle = self.mass.loop.call_later(
                            latency, self._report_audible
                        )
                    if pending_media is not None and streams:
                        # the next item is heard once what the streams still hold of the one
                        # before has played out: switch the reported item at that moment
                        latency = await self.mass.loop.run_in_executor(
                            None, next(iter(streams.values())).get_latency
                        )
                        self._switch_handle = self.mass.loop.call_later(
                            latency, self._switch_media, pending_media
                        )
                        pending_media = None

                # play on into the open streams when the queue handed over its next item
                await ffmpeg_proc.close()
                await self._prefilled(0, streams, source_ended=True)
                handover = await self._take_enqueued_item(media, source_channels)
                if handover is None:
                    break
                media, url, seek_position = handover
                pending_media = media

            # the source has ended: let every pair play out what PA still buffers before
            # the streams are freed (freeing discards it) and IDLE moves the queue on
            await self._play_out(streams, source_channels)
            played_to_end = True

        except asyncio.CancelledError:
            pass
        except Exception:
            self.logger.exception("Playback error")
        finally:
            if ffmpeg_proc is not None:
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "ffmpeg exit: returncode=%s closed=%s log_history=%s",
                        ffmpeg_proc.returncode,
                        ffmpeg_proc.closed,
                        list(ffmpeg_proc.log_history),
                    )
                with suppress(Exception):
                    await ffmpeg_proc.close()
            for sink_name, stream in streams.items():
                try:
                    await self.mass.loop.run_in_executor(None, stream.close)
                except Exception as err:  # noqa: BLE001 - the other streams still need closing
                    self.logger.debug("Could not close %s: %s", sink_name, err)
                self.logger.debug("Closed PA stream for %s", sink_name)
            self._outputs = {}
            if self._switch_handle is not None:
                self._switch_handle.cancel()
                self._switch_handle = None
            if self._audible_handle is not None:
                self._audible_handle.cancel()
                self._audible_handle = None
            self._attr_playback_state = PlaybackState.IDLE
            self._attr_current_media = None
            self.update_state()
            if self._playback_task is asyncio.current_task():
                self._playback_task = None
            if played_to_end and media is not None and _PLAYBACK_METHOD is not None:
                self.mass.create_task(self._play_next_item(media))

    async def _resolve_source(self, media: PlayerMedia) -> tuple[str, int, float]:
        """
        Return what ffmpeg reads for a queue item, the channel count it delivers and the seek.

        :param media: The queue item to play.
        """
        source_channels = 2
        file_path: str | None = None
        file_format: AudioFormat | None = None
        seek_position = 0.0
        queue = None
        try:
            queue = (
                self.mass.player_queues.get_active_queue(self.player.player_id)
                if self.player
                else None
            )
            item = None
            if queue and media.queue_item_id:
                item = self.mass.player_queues.get_item(queue.queue_id, media.queue_item_id)
            sd = item.streamdetails if item else None
            self.logger.debug(
                "play_media: queue_item_id=%s item_found=%s sd_present=%s",
                media.queue_item_id,
                item is not None,
                sd is not None,
            )
            if sd:
                self.logger.debug(
                    "streamdetails: stream_type=%s path=%s channels=%d sample_rate=%d",
                    sd.stream_type,
                    sd.path,
                    sd.audio_format.channels,
                    sd.audio_format.sample_rate,
                )
                # MA folds anything wider than stereo down to 2 channels before it reaches
                # a player, so a multichannel local file is read straight from disk instead
                if (
                    sd.stream_type == StreamType.LOCAL_FILE
                    and isinstance(sd.path, str)
                    and sd.audio_format.channels > 2
                ):
                    file_path = sd.path
                    file_format = sd.audio_format
                    source_channels = sd.audio_format.channels
                    seek_position = float(sd.seek_position or 0)
                    if sd.duration and seek_position >= sd.duration:
                        # a resume at or past the end (the track already played out)
                        # would play nothing: start the file from the beginning
                        self.logger.debug(
                            "Seek %.1fs is at or past the end (%ss); starting from 0",
                            seek_position,
                            sd.duration,
                        )
                        seek_position = 0.0
        except Exception as err:  # noqa: BLE001 - fall back to MA's stream URL
            self.logger.debug("Could not read streamdetails: %s", err)
        if not file_path:
            url = await self.mass.streams.resolve_stream_url(self.protocol_id, media)
            self.logger.info("Starting multichannel playback from %s", url)
            return url, source_channels, seek_position
        self.logger.info(
            "Starting multichannel playback from file %s (%dch, seek %.1fs)",
            file_path,
            source_channels,
            seek_position,
        )
        if queue and media.queue_item_id and _PLAYBACK_METHOD is not None:
            # MA's stream reports the items it serves; a file read from disk is reported
            # here, so the queue loads the details of the item after it in time
            self.mass.player_queues.track_loaded_in_buffer(queue.queue_id, media.queue_item_id)
        if queue and file_format is not None:
            publish_file_processing(
                self.mass,
                player_id=self.player.player_id if self.player else self.protocol_id,
                queue_id=queue.queue_id,
                media=media,
                input_format=file_format,
                channels=self.channels,
                sample_rate=self.sample_rate,
                bit_depth=self.bit_depth,
            )
        # ffmpeg reads a local file itself; have it lay the file out on the player's own layout
        # This way, 4.0, 5.0, 5.1 and 7.1 sources all land on the right pairs with one map
        return file_path, self.channels, seek_position

    async def _take_enqueued_item(
        self, media: PlayerMedia | None, channels: int
    ) -> tuple[PlayerMedia, str, float] | None:
        """
        Return the queue item handed over to follow the given one, when it can play on.

        It plays on into the open streams when it still follows that item in the queue and
        delivers the same channel count; otherwise the streams are closed and it starts anew.

        :param media: The queue item that just ended.
        :param channels: The channel count the open streams were opened for.
        """
        next_media, self._next_media = self._next_media, None
        if next_media is None or media is None or media.queue_item_id is None or not self.player:
            return None
        queue = self.mass.player_queues.get_active_queue(self.player.player_id)
        expected = (
            self.mass.player_queues.get_next_item(queue.queue_id, media.queue_item_id)
            if queue and media.source_id == queue.queue_id
            else None
        )
        if expected is None or expected.queue_item_id != next_media.queue_item_id:
            return None
        url, next_channels, seek_position = await self._resolve_source(next_media)
        if next_channels != channels:
            self.logger.debug(
                "Next item delivers %d channels, not %d: reopening the streams",
                next_channels,
                channels,
            )
            return None
        self.logger.debug("Playing on into the next item without a gap: %s", expected.name)
        return next_media, url, seek_position

    def _report_audible(self) -> None:
        """Anchor the reported position at 0 now that the first audio is heard."""
        self._audible_handle = None
        if self._paused:
            return
        self._attr_elapsed_time = 0
        self._attr_elapsed_time_last_updated = time.time()
        self.update_state()

    def _switch_media(self, media: PlayerMedia) -> None:
        """
        Report the given queue item as playing, from its start.

        :param media: The queue item that is heard from now on.
        """
        self._switch_handle = None
        self._attr_current_media = media
        self._attr_elapsed_time = 0
        self._attr_elapsed_time_last_updated = time.time()
        self.update_state()

    async def _play_next_item(self, media: PlayerMedia) -> None:
        """
        Start the next item of the queue after the given one played to its end.

        Nothing happens when the queue moved on meanwhile or has no next item.

        :param media: The queue item that played to its end.
        """
        if self.player is None:
            return
        queue = self.mass.player_queues.get_active_queue(self.player.player_id)
        if (
            queue is None
            or queue.current_item is None
            or media.queue_item_id is None
            or media.source_id != queue.queue_id
            or media.queue_item_id != queue.current_item.queue_item_id
        ):
            return
        next_item = self.mass.player_queues.get_next_item(queue.queue_id, media.queue_item_id)
        if next_item is None:
            return
        self.logger.debug("Item ended, playing the next one: %s", next_item.name)
        await self.mass.player_queues.play_index(queue.queue_id, next_item.queue_item_id)

    def _demux_and_write_all(  # noqa: C901
        self,
        pcm_data: bytes,
        streams: dict[str, Any],
        is_float: bool,  # noqa: FBT001
        source_channels: int,
    ) -> None:
        """
        Demux interleaved PCM and write each pair to its PA sink sequentially.

        PA buffers are sized to absorb the full chunk so each write returns
        immediately. Sequential writes keep all sinks frame-aligned.

        :param pcm_data: Interleaved multichannel PCM bytes (s32le or f32).
        :param streams: Map of sink_name -> open PASimpleStream.
        :param is_float: True if pcm_data is float32.
        :param source_channels: Channel count in pcm_data.
        """
        channels = source_channels if source_channels > 0 else self.channels
        if is_float:
            samples = np.frombuffer(pcm_data, dtype=np.float32)
            num_frames = len(samples) // channels
            if num_frames == 0:
                return
            samples = samples[: num_frames * channels].reshape(num_frames, channels)
            for sink_name, (left_idx, right_idx) in self._pair_sinks.items():
                if sink_name not in streams:
                    continue
                if left_idx >= channels or right_idx >= channels:
                    continue
                pair = np.column_stack((samples[:, left_idx], samples[:, right_idx]))
                streams[sink_name].write(
                    self._to_sink_format(
                        np.clip(pair * 2147483647.0, -2147483648, 2147483647).astype(np.int32)
                    )
                )
        else:
            samples = np.frombuffer(pcm_data, dtype=np.int32)
            num_frames = len(samples) // channels
            if num_frames == 0:
                return
            samples = samples[: num_frames * channels].reshape(num_frames, channels)
            # Always log on first chunk — local var, not instance state
            debug_first = True
            for sink_name, (left_idx, right_idx) in self._pair_sinks.items():
                if sink_name not in streams:
                    continue
                if left_idx >= channels or right_idx >= channels:
                    continue
                pair = np.column_stack((samples[:, left_idx], samples[:, right_idx]))
                if debug_first:
                    self.logger.debug(
                        "demux %s: idx=(%d,%d) frames=%d max_abs=%d",
                        sink_name,
                        left_idx,
                        right_idx,
                        len(pair),
                        int(np.abs(pair).max()),
                    )
                streams[sink_name].write(self._to_sink_format(pair))

    async def _open_airplay_outputs(self, source_channels: int) -> dict[str, Any]:
        """
        Start a sender for every pair on its AirPlay receiver, all at one start instant.

        Each receiver tries its protocols best first, starting from the one that connected
        last time.

        :param source_channels: Channel count of the PCM the pairs are taken from.
        :raises AirPlayOutputError: When a receiver is gone or does not connect; the
            senders already started are closed.
        """
        from .airplay_out import (  # noqa: PLC0415
            AirPlayOutput,
            build_cli_args,
            candidate_protocols,
            connect_first,
        )

        shared_ptp = bool(getattr(self.mass.get_provider("airplay"), "ptp_daemon_ready", False))
        attempts: dict[str, tuple[str, list[tuple[str, list[str]]]]] = {}
        for protocol_id, (left_idx, right_idx) in self._pair_sinks.items():
            if left_idx >= source_channels or right_idx >= source_channels:
                continue
            airplay_player = self._airplay_player(protocol_id)
            protocols = candidate_protocols(
                airplay_player, shared_ptp=shared_ptp, hires=self.bit_depth == 24
            )
            if (known := self._airplay_protocols.get(protocol_id)) in protocols:
                protocols = protocols[protocols.index(known) :]
            volume = self._receiver_volume()
            attempts[protocol_id] = (
                airplay_player.display_name,
                [
                    (
                        protocol,
                        await build_cli_args(
                            self.mass,
                            airplay_player,
                            protocol,
                            sample_rate=self.sample_rate,
                            bit_depth=self.bit_depth,
                            volume=volume,
                            debug=self.logger.isEnabledFor(logging.DEBUG),
                        ),
                    )
                    for protocol in protocols
                ],
            )
        results = await asyncio.gather(
            *(
                self.mass.loop.run_in_executor(
                    None, connect_first, protocol_attempts, name, self.logger
                )
                for name, protocol_attempts in attempts.values()
            ),
            return_exceptions=True,
        )
        outputs: dict[str, AirPlayOutput] = {}
        errors: list[BaseException] = []
        for protocol_id, result in zip(attempts, results, strict=True):
            if isinstance(result, BaseException):
                errors.append(result)
                continue
            self._airplay_protocols[protocol_id], outputs[protocol_id] = result
        if errors:
            for output in outputs.values():
                await self.mass.loop.run_in_executor(None, output.close)
            raise errors[0]
        return outputs

    async def _prefilled(
        self, frames: int, streams: dict[str, Any], *, source_ended: bool = False
    ) -> bool:
        """
        Count audio handed to the outputs, and start the AirPlay senders once they hold enough.

        A PulseAudio stream starts by itself once its buffer is full.

        :param frames: Frames just written.
        :param streams: The outputs.
        :param source_ended: Whether no more audio of this item comes, so the AirPlay senders
            start now.
        :return: Whether the outputs play.
        """
        if self._prefill_frames < 0:
            return True
        self._prefill_frames += frames
        # a PA stream only plays once full, so a short item counts on into the next one,
        # and the last one is topped up with silence (_play_out)
        if (
            not (source_ended and self._airplay)
            and self._prefill_frames * 1000 < self._prefill_target_ms * self.sample_rate
        ):
            return False
        self._prefilled_seconds = self._prefill_frames / self.sample_rate
        self._prefill_frames = -1
        if self._airplay:
            await self._start_airplay_outputs(streams)
        return True

    def _pa_buffer_ms(self) -> int:
        """Return the configured PulseAudio buffer in milliseconds."""
        try:
            value = int(str(self.provider.config.get_value(CONF_PA_BUFFER_MS)))
        except TypeError, ValueError:
            return PA_BUFFER_MS_DEFAULT
        return value if value > 0 else PA_BUFFER_MS_DEFAULT

    async def _pa_buffered_seconds(self) -> float:
        """Return how long the PulseAudio streams still play what they hold (0 for AirPlay)."""
        if self._airplay or not self._outputs or self._prefill_frames >= 0:
            return 0.0
        stream = next(iter(self._outputs.values()))
        return float(await self.mass.loop.run_in_executor(None, stream.get_latency))

    async def _play_out(self, streams: dict[str, Any], source_channels: int) -> None:
        """
        Wait until the outputs have played what they hold, without blocking a stop.

        :param streams: The outputs.
        :param source_channels: Channel count of the PCM the streams are fed.
        """
        if self._airplay:
            await asyncio.gather(
                *(self.mass.loop.run_in_executor(None, s.drain) for s in streams.values())
            )
            return
        if not streams:
            return
        if self._prefill_frames >= 0:
            # a PA stream plays once its buffer is full: top up an item shorter than
            # the buffer with silence so it starts
            missing = self._prefill_target_ms * self.sample_rate // 1000 - self._prefill_frames
            if missing > 0:
                silence = bytes(missing * source_channels * 4)
                await self.mass.loop.run_in_executor(
                    None,
                    functools.partial(
                        self._demux_and_write_all,
                        silence,
                        streams,
                        is_float=False,
                        source_channels=source_channels,
                    ),
                )
            self._prefill_frames = -1
        # sleep, rather than drain in a thread, so a stop or skip ends the wait at once
        latency = max(
            await asyncio.gather(
                *(self.mass.loop.run_in_executor(None, s.get_latency) for s in streams.values())
            )
        )
        await asyncio.sleep(latency)

    async def _start_airplay_outputs(self, outputs: dict[str, Any]) -> None:
        """
        Start every AirPlay sender at one instant, once each reports the audio it holds.

        :param outputs: The senders (AirPlayOutput), by AirPlay player id.
        """
        from .airplay_out import timeline_now_ms  # noqa: PLC0415

        # the senders buffer stdin from the start of the process; like the AirPlay
        # provider, they are fed first and started once every one reports audio
        await asyncio.gather(
            *(
                self.mass.loop.run_in_executor(None, output.wait_audio)
                for output in outputs.values()
            )
        )
        # an AirPlay 2 receiver takes its level from a volume command, not from the
        # connection, and some ignore the first one: send it before the start and again
        # 2 seconds later, as the AirPlay provider does
        for output in outputs.values():
            output.command(VOLUME=self._receiver_volume())
            self.mass.loop.call_later(2, self._send_receiver_volume, output)
        # a receiver whose clock is not seated yet renders silence at the start instant,
        # so the start waits for the latest instant any receiver's clock can be used
        ready_at_ms = await asyncio.gather(
            *(
                self.mass.loop.run_in_executor(None, output.wait_clock_ready)
                for output in outputs.values()
            )
        )
        now_ms = timeline_now_ms(self.mass)
        start_at_ms = max(now_ms + AIRPLAY_START_LEAD_MS, max(ready_at_ms) + AIRPLAY_READY_SLACK_MS)
        for output in outputs.values():
            await self.mass.loop.run_in_executor(None, output.start, start_at_ms, now_ms)
        self.logger.info(
            "AirPlay outputs start together in %d ms (receiver clocks usable at %s)",
            start_at_ms - now_ms,
            ready_at_ms,
        )

    def _airplay_player(self, protocol_id: str) -> Any:
        """
        Return the AirPlay player (protocol) with the given id.

        :param protocol_id: Protocol id of the AirPlay player.
        :raises AirPlayOutputError: When it is gone or not available.
        """
        from .airplay_out import AirPlayOutputError  # noqa: PLC0415

        airplay_player = self.mass.players.get_protocol(protocol_id)
        if airplay_player is None or not airplay_player.available:
            raise AirPlayOutputError(f"AirPlay player {protocol_id} is not available")
        return airplay_player

    async def _command_outputs(self, **values: object) -> None:
        """
        Send a command to every AirPlay sender of the playback that runs.

        :param values: The command lines, such as ACTION="PAUSE".
        """
        if not self._airplay:
            return
        for output in list(self._outputs.values()):
            await self.mass.loop.run_in_executor(None, functools.partial(output.command, **values))

    async def _stop_playback(self) -> None:
        """Cancel and await the playback task if running."""
        if self._playback_task and not self._playback_task.done():
            self._playback_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._playback_task
        self._playback_task = None

    def _send_receiver_volume(self, output: Any) -> None:
        """
        Send the player's volume to one AirPlay sender.

        :param output: The sender (an AirPlayOutput).
        """
        output.command(VOLUME=self._receiver_volume())

    def _receiver_volume(self) -> int:
        """Return the volume (0-100) every AirPlay receiver of this player plays at."""
        if self._attr_volume_muted:
            return 0
        return int(self._attr_volume_level or 0)

    def _apply_software_volume(self, pcm_data: bytes) -> bytes:
        """Apply software volume scaling to s32le PCM data."""
        # the AirPlay receivers take the player's volume themselves
        if self.volume_control_mode != VOLUME_CONTROL_SOFTWARE or self._airplay:
            return pcm_data
        if self._attr_volume_muted:
            return b"\x00" * len(pcm_data)
        volume = self._attr_volume_level
        if volume is None or volume >= 100:
            return pcm_data
        scale = volume / 100.0
        samples = np.frombuffer(pcm_data, dtype=np.int32).copy()
        scaled = np.clip(samples.astype(np.float64) * scale, -2147483648, 2147483647)
        return scaled.astype(np.int32).tobytes()

    async def _save_state(self) -> None:
        """Persist current volume/mute state to cache."""
        await self.mass.cache.set(
            key=self.protocol_id,
            data=[self._attr_volume_muted, self._attr_volume_level],
            provider=self.provider_id,
            category=CACHE_CATEGORY_PREV_STATE,
        )

    def _to_sink_format(self, pair: np.ndarray) -> bytes:
        """
        Convert an int32 stereo pair to the sample format of the outputs.

        PA sinks take packed s24le for 24-bit; an AirPlay sender takes it as s32le.

        :param pair: Array of int32 samples, shaped (frames, 2).
        """
        if self.bit_depth == 16:
            return (pair >> 16).astype("<i2").tobytes()
        if self.bit_depth == 24 and not self._airplay:
            # packed s24le: the three high bytes of each little-endian int32 sample
            return pair.astype("<i4").view(np.uint8).reshape(-1, 4)[:, 1:].tobytes()
        return pair.astype("<i4").tobytes()

    async def _await_write(self, write: asyncio.Future[None]) -> None:
        """
        Wait for one round of pair writes, restarting a stalled sound card if needed.

        A write blocks only until PA has room, which takes a few ms. When it blocks for
        WRITE_STALL_SECONDS the card has stopped playing out (the snd_ctxfi DMA stall), so
        the master sink is suspended and resumed, as running pactl by hand clears it.

        :param write: The executor future of the writes.
        """
        from .pa_simple import suspend_resume_sink  # noqa: PLC0415

        if self._airplay:
            # an AirPlay sender takes input as fast as it plays it, from its start instant on
            await write
            return
        for attempt in range(1, MAX_STALL_KICKS + 1):
            done, _ = await asyncio.wait({write}, timeout=WRITE_STALL_SECONDS)
            if done:
                break
            master = str(self.provider.config.get_value(CONF_PA_SINK_NAME) or "")
            self.logger.warning(
                "Writes to PulseAudio stalled for %.0fs; suspending and resuming %s (%d/%d)",
                WRITE_STALL_SECONDS,
                master,
                attempt,
                MAX_STALL_KICKS,
            )
            await self.mass.loop.run_in_executor(None, suspend_resume_sink, master)
        await write
