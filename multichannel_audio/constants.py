"""Constants for the Multichannel Audio player provider."""

from __future__ import annotations

import uuid

# Distinct UUID namespace from local_audio to avoid player ID collisions
DEVICE_UUID_NAMESPACE = uuid.UUID("3413d5ed-7099-426e-9367-da3a6b057ec5")

# Category for caching previous player state (volume/mute)
CACHE_CATEGORY_PREV_STATE = 1

# Multichannel layout identifiers
MULTICHANNEL_LAYOUT_51 = "5.1"
MULTICHANNEL_LAYOUT_71 = "7.1"

# Channel counts per layout
MULTICHANNEL_CHANNELS: dict[str, int] = {
    MULTICHANNEL_LAYOUT_51: 6,
    MULTICHANNEL_LAYOUT_71: 8,
}

# PulseAudio channel map strings — must match the PA sink channel_map
PA_CHANNEL_MAP_51 = "front-left,front-right,front-center,lfe,rear-left,rear-right"
PA_CHANNEL_MAP_71 = (
    "front-left,front-right,front-center,lfe,rear-left,rear-right,side-left,side-right"
)
PA_CHANNEL_MAPS: dict[str, str] = {
    MULTICHANNEL_LAYOUT_51: PA_CHANNEL_MAP_51,
    MULTICHANNEL_LAYOUT_71: PA_CHANNEL_MAP_71,
}

# Volume control mode constants (internal use only — not exposed in config)
VOLUME_CONTROL_HARDWARE = "hardware"
VOLUME_CONTROL_SOFTWARE = "software"

# Channel map preset identifiers
CHANNEL_MAP_FLAC = "flac"  # FL FR FC LFE RL RR [SL SR] — FLAC/PCM standard, MA default
CHANNEL_MAP_DVD = "dvd"  # FL FR LFE FC RL RR [SL SR] — DVD/AC3 order (FC↔LFE swapped)
CHANNEL_MAP_CUSTOM = "custom"  # User-specified index pairs

# Per-layout channel pair index maps for each preset.
# Each entry maps PA sink name suffix -> (left_ch_index, right_ch_index)
# in the interleaved PCM stream delivered by MA.
_PAIRS_FLAC_71 = {
    "front_stereo": (0, 1),  # FL, FR
    "center_sub": (2, 3),  # FC, LFE
    "rear_stereo": (4, 5),  # RL, RR
    "side_stereo": (6, 7),  # SL, SR
}
_PAIRS_FLAC_51 = {
    "front_stereo": (0, 1),  # FL, FR
    "center_sub": (2, 3),  # FC, LFE
    "rear_stereo": (4, 5),  # RL, RR
}
_PAIRS_DVD_71 = {
    "front_stereo": (0, 1),  # FL, FR
    "center_sub": (3, 2),  # FC(idx3), LFE(idx2) — DVD swaps FC↔LFE vs FLAC
    "rear_stereo": (4, 5),  # RL, RR
    "side_stereo": (6, 7),  # SL, SR
}
_PAIRS_DVD_51 = {
    "front_stereo": (0, 1),  # FL, FR
    "center_sub": (3, 2),  # FC(idx3), LFE(idx2)
    "rear_stereo": (4, 5),  # RL, RR
}

PAIR_INDICES_BY_MAP: dict[str, dict[str, dict[str, tuple[int, int]]]] = {
    CHANNEL_MAP_FLAC: {
        MULTICHANNEL_LAYOUT_71: _PAIRS_FLAC_71,
        MULTICHANNEL_LAYOUT_51: _PAIRS_FLAC_51,
    },
    CHANNEL_MAP_DVD: {
        MULTICHANNEL_LAYOUT_71: _PAIRS_DVD_71,
        MULTICHANNEL_LAYOUT_51: _PAIRS_DVD_51,
    },
}

# Config entry keys
CONF_PA_SINK_NAME = "pa_sink_name"
CONF_MULTICHANNEL_LAYOUT = "multichannel_layout"
CONF_CHANNEL_MAP = "channel_map"
CONF_CUSTOM_CHANNEL_MAP = "custom_channel_map"
CONF_SINK_FRONT = "sink_front_stereo"
CONF_SINK_CENTER = "sink_center_sub"
CONF_SINK_REAR = "sink_rear_stereo"
CONF_SINK_SIDE = "sink_side_stereo"

# Pair name (as used in PAIR_INDICES_BY_MAP) -> config key holding its PA sink name
PAIR_SINK_CONF_KEYS: dict[str, str] = {
    "front_stereo": CONF_SINK_FRONT,
    "center_sub": CONF_SINK_CENTER,
    "rear_stereo": CONF_SINK_REAR,
    "side_stereo": CONF_SINK_SIDE,
}

# Output type: PulseAudio sinks on this host, or AirPlay receivers (one per stereo pair)
CONF_OUTPUT_TYPE = "output_type"
OUTPUT_PULSEAUDIO = "pulseaudio"
OUTPUT_AIRPLAY = "airplay"

# How much audio each PulseAudio pair stream holds ahead of what is heard
CONF_PA_BUFFER_MS = "pa_buffer_ms"
PA_BUFFER_MS_DEFAULT = 300
PA_BUFFER_MS_RANGE = (100, 5000)

CONF_AIRPLAY_FRONT = "airplay_front_stereo"
CONF_AIRPLAY_CENTER = "airplay_center_sub"
CONF_AIRPLAY_REAR = "airplay_rear_stereo"
CONF_AIRPLAY_SIDE = "airplay_side_stereo"

# Pair name -> config key holding the AirPlay player (protocol id) that plays it
PAIR_AIRPLAY_CONF_KEYS: dict[str, str] = {
    "front_stereo": CONF_AIRPLAY_FRONT,
    "center_sub": CONF_AIRPLAY_CENTER,
    "rear_stereo": CONF_AIRPLAY_REAR,
    "side_stereo": CONF_AIRPLAY_SIDE,
}

# AirPlay receivers take 44.1 kHz 16-bit, the base format of Music Assistant's own AirPlay;
# receivers its AirPlay sends 24-bit to get that (48 kHz for shairport-sync) instead
AIRPLAY_SAMPLE_RATE = 44100
AIRPLAY_BIT_DEPTH = 16
AIRPLAY_HIRES_SAMPLE_RATE = 48000
AIRPLAY_HIRES_BIT_DEPTH = 24
# How far ahead the shared start instant lies, so every receiver is connected and buffered
AIRPLAY_START_LEAD_MS = 2500
# audio each AirPlay sender holds before the start: it pre-fills the receiver from it
AIRPLAY_PREFILL_MS = 1000
# start this long after the latest instant a receiver reports its clock usable
AIRPLAY_READY_SLACK_MS = 300

# Defaults
DEFAULT_PLAYER_VOLUME = 25
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BIT_DEPTH = 24
DEFAULT_HARDWARE_VOLUME_CEILING = 85

# A round of pair writes normally blocks for a few ms; this long means the card stalled
WRITE_STALL_SECONDS = 1.0
MAX_STALL_KICKS = 3
