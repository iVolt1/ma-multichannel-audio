"""Report what the player does to a local file in Music Assistant's audio processing details."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant
    from music_assistant.models.player import PlayerMedia

LOGGER = logging.getLogger(__name__)


def publish_file_processing(  # noqa: PLR0913
    mass: MusicAssistant,
    *,
    player_id: str,
    queue_id: str,
    media: PlayerMedia,
    input_format: AudioFormat,
    channels: int,
    sample_rate: int,
    bit_depth: int,
) -> None:
    """
    Report the processing of a local file this player reads itself, as MA's stream does.

    The file is decoded to 32-bit PCM on the player's channel layout and played at the
    player's format, with no volume normalization and no DSP. A server without the audio
    processing details is left alone.

    :param mass: The Music Assistant server.
    :param player_id: The player the details belong to.
    :param queue_id: The queue that plays the item.
    :param media: The queue item.
    :param input_format: The format of the file.
    :param channels: The channel count of the player's layout.
    :param sample_rate: The sample rate the player plays at.
    :param bit_depth: The bit depth the player plays at.
    """
    manager = getattr(mass.streams, "audio_processing", None)
    session_id = getattr(media, "queue_session_id", None)
    if manager is None or not session_id or not media.queue_item_id:
        return
    try:
        from music_assistant_models.audio_processing import (  # noqa: PLC0415
            AudioDSPDetails,
            AudioNormalizationDetails,
            AudioOutputDetails,
        )
        from music_assistant_models.dsp import DSPState  # noqa: PLC0415
        from music_assistant_models.enums import VolumeNormalizationMode  # noqa: PLC0415

        from music_assistant.controllers.streams.audio_processing import (  # noqa: PLC0415
            AudioOutputPlan,
        )
    except ImportError:
        return
    pcm_format = AudioFormat(
        content_type=ContentType.PCM_S32LE,
        sample_rate=sample_rate,
        bit_depth=32,
        channels=channels,
    )
    output_format = AudioFormat(
        content_type=ContentType.from_bit_depth(bit_depth),
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=channels,
    )
    try:
        manager.update_item_runtime(
            queue_id,
            session_id,
            media.queue_item_id,
            input_format=input_format,
            pcm_format=pcm_format,
            normalization=AudioNormalizationDetails(mode=VolumeNormalizationMode.DISABLED),
            playback_speed=1.0,
        )
        manager.update_output(
            player_id,
            AudioOutputPlan(
                filter_params=[],
                output_details=AudioOutputDetails(
                    player_ids=[player_id],
                    dsp=AudioDSPDetails(state=DSPState.DISABLED),
                    output_format=output_format,
                ),
                input_format=pcm_format,
            ),
            queue_id=queue_id,
            session_id=session_id,
            queue_item_id=media.queue_item_id,
        )
    except (AttributeError, TypeError) as err:
        # the details of another server version take other arguments
        LOGGER.debug("Could not report the audio processing: %s", err)
