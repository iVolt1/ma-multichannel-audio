# Multichannel Audio Out for Music Assistant

A [Music Assistant](https://music-assistant.io) community provider that plays discrete 5.1 and
7.1 audio with every channel pair going to its own speakers: either through a surround sound
card or HDMI output, or over AirPlay, with each pair on its own AirPlay receiver (a HomePod, an
AirPlay speaker or a shairport-sync zone), all started together on one shared clock.

The player tells Music Assistant that it takes 5.1, or 7.1 when it has a side pair. Choose that
layout in the player's **Output channel mode** setting and Music Assistant streams every source
in it, with its volume normalization, DSP and crossfade. This provider sends each channel pair (front, center/LFE,
surround, side) to its own PulseAudio stereo sink, or to its own AirPlay receiver through Music
Assistant's own AirPlay sender, preferring AirPlay 2. With **Output channel mode** on stereo,
the default, the player plays the stereo mix on the front pair; **Stereo upmix** can place it
on the other speakers too.

## What you need

- For PulseAudio sinks: a Music Assistant server with access to PulseAudio, such as the Music
  Assistant app on Home Assistant OS; a multichannel output, a surround sound card (for example
  a Creative X-Fi) or HDMI to an AV receiver, set to a 5.1 or 7.1 profile; and one PulseAudio
  remap sink per channel pair on that output, for example created by an app that sets up stereo
  pairs, or by `module-remap-sink` lines in your PulseAudio configuration.
- For AirPlay: one AirPlay receiver per channel pair, each an AirPlay player in Music Assistant.
- Music Assistant 2.12 or later, which has the multi-channel support, and
  multichannel music from a source that reports its channel count: local files, Plex, Jellyfin,
  Emby, OpenSubsonic or a URL. Streaming services stay stereo.

## Setup

Add **Multichannel Audio Out** in Music Assistant under Settings > Players, then set:

| Setting | What to choose |
|---|---|
| PulseAudio sink | The 5.1 or 7.1 sink of the card or HDMI output. |
| Channel map | How the pairs are wired: FLAC / PCM standard for almost all cards; DVD / AC3 if your card has center and LFE swapped. The stream itself always comes in the FLAC order. |
| Front, Center / LFE, Rear, Side sinks | The remap sink that plays each channel pair. Leave them all on Auto-detect if your remap sinks are named `<prefix>_front_stereo`, `<prefix>_center_sub`, `<prefix>_rear_stereo` and `<prefix>_side_stereo`. Keep all pairs on the card of the PulseAudio sink: pairs on different cards drift apart. The player plays at the pair sinks' rate, and the log warns when a pair is on another card. |
| PulseAudio buffer (advanced) | 300 ms by default. Raise it, up to 5000 ms, if playback drops out while the host is busy or over a network sink such as a PulseAudio tunnel. |

There is no layout setting: the pairs decide what the player offers. Front, Center / LFE and Rear
make a 5.1 player, and a Side sink next to them (set, or found by Auto-detect) makes it 7.1. With
one of the three missing, Auto-detect looks for remap sinks instead, and without them the player
is not added. An S/PDIF output, optical or coaxial,
carries stereo only, because 5.1 over S/PDIF has to be compressed and this provider plays
uncompressed audio.

The provider adds one player, named after the provider instance if you gave it a name.
Otherwise it takes the instance's default name and the layout, such as
**Multichannel Audio Out [2] (7.1)**, so each player matches its instance on the settings pages.
Under the name, the player shows the layout and the sink it plays to, such as
**7.1 on Creative X-Fi Analog Surround 7.1**.

### On AirPlay receivers

Instead of PulseAudio sinks, each channel pair can play on its own AirPlay receiver, such as a
HomePod, an AirPlay speaker or a shairport-sync zone. Set **Output** to **AirPlay receivers**,
pick the channel map as above, and pick an AirPlay player for Front, Center / LFE and Rear and,
for 7.1, Side, a different one for each pair. Without a Side receiver the player is 5.1. The
receivers must be AirPlay players in Music Assistant.

- Each pair plays through Music Assistant's own AirPlay sender (cliairplay), and all of them start
  at one shared instant, so the receivers play in step.
- A receiver plays AirPlay 2 timed by the PTP clock of Music Assistant's AirPlay provider, as
  that provider plays it itself. A receiver that turns this down gets AirPlay 2 with NTP timing,
  then the AirPlay 2 compatibility flow, then AirPlay 1 (RAOP); the next playback starts from the
  protocol that worked. A receiver that only offers AirPlay 1, or whose **Streaming mode** setting
  in Music Assistant is AirPlay 1, gets AirPlay 1 only.
- Each sender gets a second of audio before the start, and the start waits until every
  receiver's clock can be used, so none of them misses it.
- The receivers get the format Music Assistant's own AirPlay would send them: 24-bit (48 kHz for
  shairport-sync) when it sends every one of them the same 24-bit format, set by each receiver's
  24-bit setting in Music Assistant, and 44.1 kHz 16-bit otherwise. 24-bit only plays over
  AirPlay 2, so a 24-bit receiver does not fall back to the compatibility flow or AirPlay 1. The
  format is chosen when the player is set up; after changing a receiver's 24-bit setting, reload
  this provider.
- The player's volume is the receivers' volume: every receiver plays at it, and the audio itself
  is not scaled.
- Receivers differ in how late they play: to line them up, use each receiver's own latency
  offset where it has one, such as `audio_backend_latency_offset_in_seconds` in shairport-sync.
- While this player plays to a receiver, do not play to the same receiver from elsewhere: as with
  an iPhone, the last sender takes it over.
- One instance plays either to PulseAudio sinks or to AirPlay receivers, not to both.

For more than one surround setup, add **Multichannel Audio Out** again: each instance has its own
settings and adds its own player. Two instances can use the same surround sink as long as their
pair sinks differ.

## Good to know

- Seek, pause and the progress bar work as they do for any player.
- An album plays without gaps when the player's **Playback method** setting (in its **Generic**
  settings) is **Track by track, queued on the player**: the next track plays on into the open
  sinks. The default, **Track by track, started by Music Assistant**, leaves a short gap
  between tracks. A track with a different channel count than the one before, such as a stereo
  track after a 5.1 file, always starts after a short gap. This needs a server with playback
  methods (the 2.11 nightlies on); an older server plays track by track.
- The player does not join sync groups with other players.
- A larger PulseAudio buffer takes that much longer to start, since PulseAudio plays once the
  buffer is full; the progress bar starts at that moment. A pause or a volume change is heard
  that much later too, as PulseAudio still plays what it holds, and a resume refills the buffer
  first. A stop or skip ends the playback at once.
- Audio is resampled to the rate of the output sink.
- Only a player that plays alone gets a 5.1 or 7.1 stream. In a group, Music Assistant sends
  the members the stereo mix.

## Support

Report problems and ideas in the [issues of this repository](https://github.com/iVolt1/ma-multichannel-audio/issues).
This provider is maintained by its author, not by the Music Assistant team.

## Development

This repository follows the
[community provider template](https://github.com/music-assistant/community-provider-template):
the provider is in `multichannel_audio/`, and `uv run pytest`, `uv run ruff check .`,
`uv run ruff format .`, `uv run mypy` and `uv run codespell` must pass. The tests stand in for
PulseAudio, so they run without a sound card; two of them need ffmpeg. The
[community catalog rules](https://github.com/music-assistant/.github/blob/main/COMMUNITY_CATALOG_RULES.md)
say what a community provider may do.
