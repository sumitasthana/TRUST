"""Send compact progress to the launcher's terminal while stdout/stderr go to disk."""
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def _terminal():
    descriptor = os.environ.get("MUSE_PROGRESS_FD")
    if descriptor:
        return os.fdopen(os.dup(int(descriptor)), "w", buffering=1)
    return sys.stderr


_output = _terminal()
_started = float(os.environ.get("MUSE_RUN_STARTED", time.time()))


def eastern(timestamp):
    return datetime.fromtimestamp(timestamp, ZoneInfo("America/New_York")).strftime("%b %d %H:%M %Z")


def run_estimate(remaining):
    """Estimate remaining student work from completed students in this launch."""
    history = os.environ.get("MUSE_STUDENT_TIMES")
    if not history or not Path(history).exists():
        return "pending"
    durations = [float(x) for x in Path(history).read_text().splitlines()]
    if not durations:
        return "pending"
    return eastern(time.time() + remaining * sum(durations) / len(durations))


def record_student(seconds):
    history = os.environ.get("MUSE_STUDENT_TIMES")
    if history:
        with open(history, "a") as handle:
            print(seconds, file=handle)


@contextmanager
def progress(label, total=None):
    from tqdm import tqdm

    class TimedBar(tqdm):
        @property
        def format_dict(self):
            values = super().format_dict
            rate = values["rate"]
            values["eta"] = (eastern(time.time() + (self.total - self.n) / rate)
                             if self.total and rate else "pending")
            return values

    timing = f"Started {eastern(_started)}"
    if "MUSE_PROGRESS_FD" in os.environ:
        print(f"{timing} | {label}", flush=True)
    if not _output.isatty():
        print(f"{timing} | {label}", file=_output, flush=True)
    layout = ("{desc} | {n_fmt}/{total_fmt} | step ETA {eta} |{bar}| {rate_fmt}"
              if total else "{desc}")
    with TimedBar(total=total, desc=label, file=_output, disable=not _output.isatty(),
                  bar_format=layout, dynamic_ncols=True, leave=False, mininterval=1, unit="step") as bar:
        yield bar
