"""Mirror the console to a file and drop MJWarp's solver-overflow chatter.

MJWarp prints two lines per unconverged solver step directly from a kernel
(``solver iterations limit reached`` plus a hint on how to mute it). The
tracking config caps the solver at 10 iterations on purpose, so on a 512-env
humanoid batch this fires constantly and buries the training output.

Setting ``wp_model.opt.warn_overflow = 0`` is not enough here: the option is
read inside captured CUDA graphs, so the captured value stays in force.
Filtering the stream is the reliable fix, and it keeps the numerics untouched.
"""

from __future__ import annotations

import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator

# Both lines MJWarp emits. Matched without a trailing newline because the print
# is glued onto whatever the progress bar wrote last.
_SOLVER_NOISE = re.compile(
  r"(?:solver|linesearch) iterations limit reached[^\n]*\n?"
  r"|To disable the print warning:[^\n]*\n?"
)


class FilteredTee:
  """Writes to the original stream and a log file, minus the solver noise."""

  def __init__(self, stream: IO[str], log: IO[str]) -> None:
    self._stream = stream
    self._log = log

  def write(self, text: str) -> int:
    cleaned = _SOLVER_NOISE.sub("", text)
    if cleaned:
      self._stream.write(cleaned)
      self._log.write(cleaned)
    return len(text)

  def flush(self) -> None:
    self._stream.flush()
    self._log.flush()

  def __getattr__(self, name: str) -> object:
    # isatty(), encoding, fileno() and friends must reach the real console so
    # tqdm-style \r rendering and ANSI colours keep working.
    return getattr(self._stream, name)


@contextmanager
def console_log(path: str | os.PathLike[str]) -> Iterator[Path]:
  """Mirror stdout and stderr into ``path`` for the duration of the block."""
  target = Path(path)
  target.parent.mkdir(parents=True, exist_ok=True)
  handle = target.open("w", encoding="utf-8", errors="replace", buffering=1)
  original_out, original_err = sys.stdout, sys.stderr
  sys.stdout = FilteredTee(original_out, handle)
  sys.stderr = FilteredTee(original_err, handle)
  try:
    yield target
  finally:
    sys.stdout, sys.stderr = original_out, original_err
    handle.close()
