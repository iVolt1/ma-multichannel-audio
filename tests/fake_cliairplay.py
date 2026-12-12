"""
Stand-in for cliairplay: records its arguments, commands and audio, and reports status.

    fake_cliairplay.py <output dir> <label> ... --cmdpipe <path> ... <address>

A label ending in "!fail" turns the connection down, as a receiver does a protocol it lacks.

Audio is buffered from stdin from the start, as the binary does, and reported with
"[STATUS] audio"; from the START_UNIX_MS instant it goes at the pace it would play (44.1 kHz 16-bit stereo)
into <label>.pcm, and a START before any audio is recorded in <label>.early. Commands go to
<label>.cmds; ACTION=STOP ends the process.
"""

import os
import queue
import sys
import threading
import time
from pathlib import Path

out = Path(sys.argv[1])
label = sys.argv[2]
if label.endswith("!fail"):
    # a receiver that turns this protocol down, as shairport-sync does AirPlay 2 with NTP
    sys.stdout.write('[STATUS] error code=connect_failed http=400 detail="session SETUP"\n')
    sys.exit(1)
cmd_path = Path(sys.argv[sys.argv.index("--cmdpipe") + 1])
(out / f"{label}.args").write_text("\n".join(sys.argv[3:]))
started = threading.Event()
start_at_ms = [0]


def status(line: str) -> None:
    """Report a status line, as the binary does on stdout."""
    sys.stdout.write(f"[STATUS] {line}\n")
    sys.stdout.flush()


def read_commands() -> None:
    """Record each command; START lets the audio flow, STOP ends the process."""
    with cmd_path.open() as commands:
        for line in commands:
            with (out / f"{label}.cmds").open("a") as log:
                log.write(line)
            if line.startswith("START_UNIX_MS="):
                start_at_ms[0] = int(line.strip().split("=", 1)[1])
            if line.strip() == "ACTION=START":
                if not audio_seen.is_set():
                    (out / f"{label}.early").write_text("START before audio")
                started.set()
                status("started")
            elif line.strip() == "ACTION=STOP":
                os._exit(0)


status("connected")
status("latency lead_ms=200 device_min_frames=0 device_max_frames=0")
# a receiver whose clock is usable only after the default start lead
ready_at_ms = int(time.time() * 1000) + 3000
(out / f"{label}.ready").write_text(str(ready_at_ms))
status(f"clock_ready mode=ptp state=probing streak_ms=0 exchanges=1 ready_at_unix_ms={ready_at_ms}")
threading.Thread(target=read_commands, daemon=True).start()
audio: queue.Queue[bytes | None] = queue.Queue()
audio_seen = threading.Event()


def buffer_stdin() -> None:
    """Take stdin in as it comes; the first chunk is reported, as the binary does."""
    while chunk := os.read(sys.stdin.fileno(), 4096):
        if not audio_seen.is_set():
            audio_seen.set()
            status("audio buffered_ms=10")
        audio.put(chunk)
    audio.put(None)


threading.Thread(target=buffer_stdin, daemon=True).start()
started.wait(10)
# the first sample is heard at the start instant
time.sleep(max(0.0, start_at_ms[0] / 1000 - time.time()))
with (out / f"{label}.pcm").open("wb") as pcm:
    while (chunk := audio.get()) is not None:
        pcm.write(chunk)
        pcm.flush()
        time.sleep(len(chunk) / (44100 * 4))
status("eof")
time.sleep(30)
