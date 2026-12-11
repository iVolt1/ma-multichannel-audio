"""
Stereo pair outputs on AirPlay receivers, sent with Music Assistant's own cliairplay binary.

Each pair plays on one receiver through its own cliairplay process: stereo PCM goes in on
its stdin, commands through a named pipe. Every process of a player is given the same
start instant, so the receivers start together; the binary keeps each one on that timeline.
Timing is NTP, never PTP: the PTP ports belong to the AirPlay provider's own clock daemon.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import platform
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

LOGGER = logging.getLogger(__name__)

# The binary's own playback lead when it reports none
DEFAULT_LEAD_S = 2.0
CONNECT_TIMEOUT_S = 15.0

# Values of Music Assistant's AirPlay provider (its constants module needs pyatv, which is
# only there once that provider loaded, so they are repeated here)
STREAMING_MODE_RAOP = "raop"
STREAMING_MODE_AP2_COMPAT = "ap2_compat"
CONF_ENCRYPTION = "encryption"
CONF_AIRPLAY_CREDENTIALS = "airplay_credentials"
CONF_RAOP_CREDENTIALS = "raop_credentials"


class AirPlayOutputError(Exception):
    """An AirPlay output could not be started."""


def airplay_player_options(mass: MusicAssistant) -> list[tuple[str, str]]:
    """
    Return (protocol id, name) of every AirPlay player Music Assistant knows of.

    :param mass: The Music Assistant instance.
    """
    prov = mass.get_provider("airplay")
    protocols = getattr(prov, "protocols", None) or []
    return sorted(
        (
            (str(p.protocol_id), str(getattr(p, "display_name", None) or p.name))
            for p in protocols
            if hasattr(p, "airplay_discovery_info") or hasattr(p, "raop_discovery_info")
        ),
        key=lambda option: option[1].lower(),
    )


def cli_binary() -> str:
    """
    Return the path of the cliairplay binary that comes with Music Assistant's AirPlay.

    :raises AirPlayOutputError: When there is none for this platform.
    """
    system = platform.system().lower().replace("darwin", "macos")
    machine = platform.machine().lower()
    arch = "x86_64" if machine in ("amd64", "x86_64") else machine
    if arch in ("aarch64", "arm64"):
        arch = "arm64" if system == "macos" else "aarch64"
    spec = importlib.util.find_spec("music_assistant.providers.airplay")
    folders = list(spec.submodule_search_locations or []) if spec else []
    for folder in folders:
        path = Path(folder) / "bin" / f"cliairplay-{system}-{arch}"
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise AirPlayOutputError(f"No cliairplay binary for {system}/{arch}")


def _txt_records(discovery_info: Any) -> str:
    """
    Return the TXT record of a receiver as cliairplay's --txt takes it.

    :param discovery_info: The _airplay._tcp discovery info of the receiver.
    """
    return " ".join(
        f"{key}={value}"
        for key, value in discovery_info.decoded_properties.items()
        if value is not None and not any(c.isspace() for c in f"{key}{value}")
    )


def choose_protocol(player: Any) -> str:
    """
    Return the cliairplay --protocol for an AirPlay player: AirPlay 2 unless it cannot.

    AirPlay 1 (RAOP) when the receiver offers no AirPlay 2, or its Streaming mode setting
    in Music Assistant is AirPlay 1; the AirPlay 2 compatibility flow where Music Assistant
    picks it (a shairport-sync receiver on this host).

    :param player: The AirPlay player (protocol) of Music Assistant's AirPlay provider.
    """
    mode = str(getattr(player, "streaming_mode", "") or "")
    protocol = getattr(player, "protocol", None)
    airplay2 = getattr(protocol, "name", "") == "AIRPLAY2"
    if not airplay2 or mode == STREAMING_MODE_RAOP or player.airplay_discovery_info is None:
        return "raop"
    if mode == STREAMING_MODE_AP2_COMPAT:
        return "airplay2-compat"
    return "airplay2"


async def build_cli_args(
    mass: MusicAssistant, player: Any, sample_rate: int, bit_depth: int, volume: int
) -> list[str]:
    """
    Return the cliairplay arguments that play stereo PCM on an AirPlay player.

    They follow what the AirPlay provider passes for the same receiver, with NTP timing.

    :param mass: The Music Assistant instance.
    :param player: The AirPlay player (protocol) of Music Assistant's AirPlay provider.
    :param sample_rate: Sample rate of the PCM written to stdin.
    :param bit_depth: Bit depth of the PCM written to stdin.
    :param volume: Volume (0-100) the receiver starts at.
    """
    protocol = choose_protocol(player)
    airplay_info = player.airplay_discovery_info
    raop_info = player.raop_discovery_info
    args = [
        cli_binary(),
        "--protocol",
        protocol,
        "--dacp",
        secrets.token_hex(8).upper(),
        "--activeremote",
        str(secrets.randbelow(10**9)),
        "--client-name",
        "Music Assistant",
        "--samplerate",
        str(sample_rate),
        "--bitdepth",
        str(bit_depth),
        "--volume",
        str(max(1, min(100, volume))),
    ]
    if protocol == "airplay2":
        args += ["--timing", "ntp"]
    if protocol != "raop":
        args += ["--port", str(airplay_info.port or 7000)]
        args += ["--name", str(getattr(player, "display_name", "") or player.name)]
        args += ["--hostname", str(airplay_info.server)]
    elif raop_info is not None:
        args += ["--port", str(raop_info.port or 5000)]
    if raop_info is not None:
        args += _raop_args(raop_info, protocol)
    if protocol == "raop" and player.settings.get_value(CONF_ENCRYPTION, default=True):
        args += ["--encrypt"]
    if airplay_info is not None and (txt := _txt_records(airplay_info)):
        args += ["--txt", txt]
    args += _credential_args(player)
    get_source_ip = getattr(mass.streams, "get_source_ip", None)
    if get_source_ip is not None and (
        if_arg := await get_source_ip(str(player.device_info.ip_address))
    ):
        args += ["--if", if_arg]
    args.append(player.address)
    return args


def _raop_args(raop_info: Any, protocol: str) -> list[str]:
    """
    Return the arguments taken from a receiver's _raop._tcp record.

    :param raop_info: The _raop._tcp discovery info of the receiver.
    :param protocol: The cliairplay --protocol the receiver plays.
    """
    args = ["--udn", raop_info.name]
    for prop in ("et", "am", "pk", "pw", "cn"):
        if value := raop_info.decoded_properties.get(prop):
            args += [f"--{prop}", value]
    # a legacy receiver without an md key takes no metadata; AirPlay 2 keeps the default
    metadata_caps = raop_info.decoded_properties.get("md")
    if metadata_caps or protocol == "raop":
        args += ["--md", metadata_caps or ""]
    return args


def _credential_args(player: Any) -> list[str]:
    """
    Return the pairing and password arguments of an AirPlay player.

    :param player: The AirPlay player (protocol) of Music Assistant's AirPlay provider.
    """
    args: list[str] = []
    if (creds := player.get_setup_value(CONF_AIRPLAY_CREDENTIALS)) and len(str(creds)) == 192:
        args += ["--auth", str(creds)]
    if raop_creds := player.get_setup_value(CONF_RAOP_CREDENTIALS):
        args += ["--secret", str(raop_creds).split(":", 1)[-1]]
    if password := getattr(player, "device_password", None):
        args += ["--password", password]
    return args


class AirPlayOutput:
    """
    One stereo pair on one AirPlay receiver: a cliairplay process fed on its stdin.

    It offers what the playback loop uses of a PulseAudio stream (write, drain, close,
    get_latency), plus the commands that start, pause and resume it. All methods block.
    """

    def __init__(self, args: list[str], name: str, logger: logging.Logger = LOGGER) -> None:
        """
        Start the sender.

        :param args: The cliairplay arguments, the receiver's address last.
        :param name: Name of the output, for the log.
        :param logger: Logger to report to.
        """
        self.name = name
        self._logger = logger
        self._dir = tempfile.mkdtemp(prefix="multichannel-airplay-")
        self._cmd_path = str(Path(self._dir) / "cmd")
        os.mkfifo(self._cmd_path)
        self._cmd_fd: int | None = None
        self.lead = DEFAULT_LEAD_S
        self.start_at = 0.0
        self.error: str | None = None
        self._connected = threading.Event()
        self._eof = threading.Event()
        self._logger.debug("Starting AirPlay output %s: %s", name, " ".join(args))
        self._proc = subprocess.Popen(  # noqa: S603 - Music Assistant's own binary
            [*args[:-1], "--cmdpipe", self._cmd_path, args[-1]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        threading.Thread(target=self._read_status, name=f"airplay-{name}", daemon=True).start()

    def wait_connected(self, timeout: float = CONNECT_TIMEOUT_S) -> None:
        """
        Wait until the receiver accepted the connection, then open the command pipe.

        :param timeout: Seconds to wait.
        :raises AirPlayOutputError: When the receiver did not connect.
        """
        if not self._connected.wait(timeout) or self.error:
            raise AirPlayOutputError(f"{self.name}: {self.error or 'no connection'}")
        deadline = time.monotonic() + 5
        while self._cmd_fd is None:
            try:
                self._cmd_fd = os.open(self._cmd_path, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as err:
                if time.monotonic() > deadline:
                    raise AirPlayOutputError(f"{self.name}: command pipe not open") from err
                time.sleep(0.05)
        os.set_blocking(self._cmd_fd, True)

    def command(self, **values: object) -> None:
        """
        Send key=value command lines, in the given order.

        :param values: The commands, such as ACTION="PAUSE".
        """
        if self._cmd_fd is None:
            return
        lines = "".join(f"{key}={value}\n" for key, value in values.items())
        try:
            os.write(self._cmd_fd, lines.encode())
        except OSError as err:
            self._logger.debug("AirPlay output %s took no command: %s", self.name, err)

    def start(self, at_unix_ms: int) -> None:
        """
        Make the first sample audible at the given wall clock instant.

        :param at_unix_ms: The instant, in milliseconds since the epoch.
        """
        self.start_at = at_unix_ms / 1000
        self.command(START_UNIX_MS=at_unix_ms, ACTION="START")

    def write(self, data: bytes) -> None:
        """
        Write stereo PCM; blocks while the sender holds as much as it plays ahead.

        :param data: Interleaved stereo PCM in the format the sender was started with.
        """
        if self._proc.stdin is None or self.error:
            raise AirPlayOutputError(f"{self.name}: {self.error or 'closed'}")
        self._proc.stdin.write(data)

    def drain(self) -> None:
        """End the input and wait until the receiver played everything it was sent."""
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            self._proc.stdin.close()
        self._eof.wait(self.lead + 5)

    def close(self) -> None:
        """Stop the sender and free its command pipe."""
        if self._proc.poll() is None:
            self.command(ACTION="STOP")
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
            try:
                self._proc.wait(3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(3)
        if self._cmd_fd is not None:
            os.close(self._cmd_fd)
            self._cmd_fd = None
        shutil.rmtree(self._dir, ignore_errors=True)

    def get_latency(self) -> float:
        """Return seconds until what is written now is heard."""
        return max(self.start_at - time.time(), self.lead)

    def _read_status(self) -> None:
        """Follow the sender's output: connection, playback lead, end of input, errors."""
        assert self._proc.stdout is not None
        for raw in self._proc.stdout:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("[STATUS]"):
                continue
            self._logger.debug("AirPlay output %s: %s", self.name, line)
            if line.startswith("[STATUS] connected"):
                self._connected.set()
            elif line.startswith("[STATUS] latency lead_ms="):
                self.lead = int(line.split("=", 1)[1].split()[0]) / 1000
            elif line.startswith("[STATUS] eof"):
                self._eof.set()
            elif line.startswith("[STATUS] error"):
                self.error = line.removeprefix("[STATUS] error").strip() or "error"
                self._logger.warning("AirPlay output %s: %s", self.name, line)
                self._connected.set()
        if not self._connected.is_set():
            self.error = self.error or f"exited with code {self._proc.wait()}"
            self._connected.set()
        self._eof.set()
