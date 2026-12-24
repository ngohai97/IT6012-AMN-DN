"""Small stdout/stderr tee used by the command-line scripts."""

import datetime
import os
import platform
import sys


class _TeeStream:
    def __init__(self, console, logfile):
        self._console = console
        self._logfile = logfile

    @property
    def encoding(self):
        return self._console.encoding

    @property
    def errors(self):
        return self._console.errors

    def write(self, text):
        try:
            self._console.write(text)
        except UnicodeEncodeError:
            encoding = self.encoding or "utf-8"
            escaped = text.encode(encoding, errors="backslashreplace").decode(encoding)
            self._console.write(escaped)
        self._logfile.write(text)
        self._logfile.flush()
        return len(text)

    def flush(self):
        self._console.flush()
        self._logfile.flush()

    def isatty(self):
        return self._console.isatty()


def start_log(path):
    """Write subsequent stdout/stderr to both the console and the given file."""
    log_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logfile = open(log_path, "w", encoding="utf-8")

    logfile.write(f"Started: {datetime.datetime.now().astimezone().isoformat()}\n")
    logfile.write(f"Command: {sys.argv!r}\n")
    logfile.write(f"Python: {sys.version.split()[0]}\n")
    logfile.write(f"OS: {platform.platform()}\n\n")
    logfile.flush()

    sys.stdout = _TeeStream(sys.stdout, logfile)
    sys.stderr = _TeeStream(sys.stderr, logfile)
